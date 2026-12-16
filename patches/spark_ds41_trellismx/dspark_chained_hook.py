# SPDX-License-Identifier: Apache-2.0
"""Confidence-gated Adaptive Chained 2-Block DSpark speculative decoding hook.

Background:
    DeepSeek-V4.1-Flash-1214 ships a 3-layer parallel DSpark drafter with
    ``block_size = 5`` and a calibrated ``DSparkConfidenceHead``.  On
    2x DGX Spark (GB10), running one 3-layer draft forward takes ~1.5 ms while
    one 40-layer target verification pass takes ~42-55 ms.  On high-confidence
    spans (structured code, JSON, mathematical derivations, repetitive API
    scaffolding where Block-1 acceptance probability is high even without an
    exact prompt copy match), chaining a 2nd 5-token draft block (``2 x 5 = 10``
    draft tokens) before a single target verification pass amortizes the 40-layer
    weight read over up to 11 output tokens per step.

Exact Lossless Parity Guarantee:
    Every chained token (positions ``5..9``) is verified by the full 40-layer
    target model via standard block rejection sampling.  Drafts only change
    throughput, never the output distribution (``temperature=0`` outputs remain
    bit-exact with ``k=5``).

Safety & Integration Contract:
    - Opt-in via ``SPARK_DSPARK_CHAINED=1`` (default ``0`` until enabled in v2.0
      turbo profile).
    - Activates ONLY when:
        1. Not capturing CUDA graphs (``not torch.cuda.is_current_stream_capturing()``),
        2. Concurrency is within the low-concurrency target (``num_reqs <= max_reqs``,
           default ``10``),
        3. Verification width accommodates at least ``2 * block_size`` (``>= 10``,
           e.g. when ``COPY_DRAFTS_MAX_DRAFTS >= 10`` with ``sparse_cudagraph_hook``),
        4. Block-1 calibrated confidence meets BOTH the tail-position threshold
           (``p[block_size - 1] >= tail_tau``) AND the cumulative survival
           threshold (``S_1 = prod(p[:block_size]) >= cum_tau``),
        5. The request is NOT already receiving longer drafts from ``CopyDrafter``.
    - Block-2 confidences are scaled by Block-1 cumulative survival
      (``P(accept d_{5+j}) = S_1 * conf_2[j]``) so vLLM's
      ``AdaptiveVerificationManager`` trims unprofitable tail positions cleanly.
    - Block-2 runs without mutating Block-1's committed draft KV cache entries
      (uses ``PAD_SLOT_ID`` / non-destructive scratch slots) and restores any
      temporary speculator input buffers before returning.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_HOOK_INSTALLED: bool = False


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class ChainedDSparkConfig:
    """Runtime knobs for confidence-gated 2-block chained DSpark."""

    enabled: bool = False
    num_blocks: int = 2
    max_reqs: int = 10
    tail_tau: float = 0.72
    cum_tau: float = 0.35
    min_block2_conf: float = 0.20
    condition_mode: str = "reconditioned"  # "reconditioned" | "anchor_only"

    @classmethod
    def from_env(cls) -> "ChainedDSparkConfig":
        mode = os.environ.get(
            "SPARK_DSPARK_CHAINED_CONDITION_MODE", "reconditioned"
        ).strip().lower()
        if mode not in ("reconditioned", "anchor_only"):
            mode = "reconditioned"
        blocks = max(1, min(2, _env_int("SPARK_DSPARK_CHAINED_BLOCKS", 2)))
        return cls(
            enabled=_env_bool("SPARK_DSPARK_CHAINED", False),
            num_blocks=blocks,
            max_reqs=max(1, _env_int("SPARK_DSPARK_CHAINED_MAX_REQS", 10)),
            tail_tau=max(0.0, min(1.0, _env_float("SPARK_DSPARK_CHAINED_TAIL_TAU", 0.72))),
            cum_tau=max(0.0, min(1.0, _env_float("SPARK_DSPARK_CHAINED_CUM_TAU", 0.35))),
            min_block2_conf=max(
                0.0, min(1.0, _env_float("SPARK_DSPARK_CHAINED_MIN_BLOCK2_CONF", 0.20))
            ),
            condition_mode=mode,
        )


@dataclass
class ChainedDSparkStats:
    """Lightweight counters exposed for real-silicon A/B verification."""

    steps_observed: int = 0
    steps_chained: int = 0
    reqs_eligible: int = 0
    reqs_chained: int = 0
    block2_tokens_proposed: int = 0
    fallback_errors: int = 0
    last_mean_survival: float = 0.0
    last_mean_block2_joint_conf: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "steps_observed": self.steps_observed,
            "steps_chained": self.steps_chained,
            "reqs_eligible": self.reqs_eligible,
            "reqs_chained": self.reqs_chained,
            "block2_tokens_proposed": self.block2_tokens_proposed,
            "fallback_errors": self.fallback_errors,
            "chain_step_rate": round(
                self.steps_chained / max(1, self.steps_observed), 4
            ),
            "last_mean_survival": round(self.last_mean_survival, 4),
            "last_mean_block2_joint_conf": round(self.last_mean_block2_joint_conf, 4),
        }


_GLOBAL_STATS = ChainedDSparkStats()


def get_chained_dspark_stats() -> ChainedDSparkStats:
    return _GLOBAL_STATS


def select_chain_eligible_requests(
    block1_confidences: Any,
    *,
    block_size: int,
    config: ChainedDSparkConfig,
    existing_draft_widths: Any | None = None,
) -> tuple[list[int], list[float]]:
    """Evaluate the confidence gate on Block-1 calibrated acceptance probabilities.

    Works on either ``torch.Tensor`` (2-D ``[num_reqs, >=block_size]``) or plain
    Python nested lists/sequences so offline CPU unit tests can verify exact
    gating & joint survival calibration without PyTorch.

    Returns:
        ``(eligible_req_indices, survival_probs_per_req)`` where
        ``survival_probs_per_req`` has length ``num_reqs``.
    """
    if not config.enabled or config.num_blocks < 2:
        return [], []

    # Convert tensor or nested list to Python floats (tiny: num_reqs <= 10, block_size=5)
    if hasattr(block1_confidences, "detach"):
        rows = block1_confidences[:, :block_size].detach().float().cpu().tolist()
    else:
        rows = [[float(x) for x in r[:block_size]] for r in block1_confidences]

    num_reqs = len(rows)
    if num_reqs == 0 or num_reqs > config.max_reqs:
        return [], [0.0] * num_reqs

    widths: list[int] | None = None
    if existing_draft_widths is not None:
        if hasattr(existing_draft_widths, "detach"):
            widths = [int(v) for v in existing_draft_widths.detach().cpu().tolist()]
        else:
            widths = [int(v) for v in existing_draft_widths]

    eligible: list[int] = []
    survivals: list[float] = []
    for req_i, probs in enumerate(rows):
        if len(probs) < block_size:
            survivals.append(0.0)
            continue
        clamped = [max(0.0, min(1.0, float(p))) for p in probs[:block_size]]
        surv = 1.0
        for p in clamped:
            surv *= p
        survivals.append(surv)
        # Never override requests where CopyDrafter already drafted > block_size tokens
        if widths is not None and req_i < len(widths) and widths[req_i] > block_size:
            continue
        if clamped[-1] >= config.tail_tau and surv >= config.cum_tau:
            eligible.append(req_i)

    return eligible, survivals


def calibrate_block2_joint_confidences(
    block1_survival: float,
    block2_raw_conf: list[float],
    *,
    min_block2_conf: float = 0.20,
) -> list[float]:
    """Scale Block-2 marginal confidences by Block-1 cumulative survival ``S_1``.

    Because target verification commits a contiguous prefix, position ``5 + j``
    can only be accepted if all Block-1 tokens ``0..4`` were accepted (with
    probability ``S_1``) AND positions ``5..5+j`` match.  Any tail entry whose
    joint probability drops below ``min_block2_conf`` is zeroed so
    ``AdaptiveVerificationManager`` trims unprofitable trailing rows.
    """
    s1 = max(0.0, min(1.0, float(block1_survival)))
    out: list[float] = []
    running = s1
    for p in block2_raw_conf:
        pc = max(0.0, min(1.0, float(p)))
        # Preserve monotonic non-increasing joint acceptance curve
        joint = min(running, s1 * pc)
        if joint < min_block2_conf:
            out.append(0.0)
            running = 0.0
        else:
            out.append(joint)
            running = joint
    return out


def merge_chained_draft_tokens_and_confidences(
    block1_tokens: Any,
    block1_conf: Any,
    block2_tokens_by_req: dict[int, list[int]],
    block2_joint_conf_by_req: dict[int, list[float]],
    *,
    target_width: int,
    pad_token_id: int = -1,
) -> tuple[Any, Any]:
    """Merge Block-1 and Block-2 draft tokens & calibrated confidences.

    Supports both ``torch.Tensor`` and plain Python lists (for CPU unit tests).
    """
    is_tensor = hasattr(block1_tokens, "shape") and hasattr(block1_tokens, "new_full")
    if is_tensor:
        import torch

        num_reqs, b1_cols = int(block1_tokens.shape[0]), int(block1_tokens.shape[1])
        out_cols = max(b1_cols, int(target_width))
        out_tokens = block1_tokens.new_full((num_reqs, out_cols), int(pad_token_id))
        out_tokens[:, :b1_cols].copy_(block1_tokens)

        conf_cols = int(block1_conf.shape[1])
        out_conf_cols = max(conf_cols, out_cols)
        out_conf = block1_conf.new_zeros((num_reqs, out_conf_cols))
        out_conf[:, :conf_cols].copy_(block1_conf)

        for req_i, b2_toks in block2_tokens_by_req.items():
            if not (0 <= req_i < num_reqs):
                continue
            b2_conf = block2_joint_conf_by_req.get(req_i, [])
            usable = min(len(b2_toks), out_cols - b1_cols)
            if usable <= 0:
                continue
            # Only fill positions that are still pad (-1) so CopyDrafter wins on conflict
            active_toks = []
            active_confs = []
            for j in range(usable):
                c_val = float(b2_conf[j]) if j < len(b2_conf) else 0.0
                if c_val <= 0.0:
                    active_toks.append(int(pad_token_id))
                    active_confs.append(0.0)
                else:
                    active_toks.append(int(b2_toks[j]))
                    active_confs.append(c_val)
            tok_t = torch.tensor(
                active_toks, dtype=out_tokens.dtype, device=out_tokens.device
            )
            conf_t = torch.tensor(
                active_confs, dtype=out_conf.dtype, device=out_conf.device
            )
            existing_slice = out_tokens[req_i, b1_cols : b1_cols + usable]
            keep_mask = existing_slice == int(pad_token_id)
            out_tokens[req_i, b1_cols : b1_cols + usable] = torch.where(
                keep_mask, tok_t, existing_slice
            )
            existing_c = out_conf[req_i, b1_cols : b1_cols + usable]
            out_conf[req_i, b1_cols : b1_cols + usable] = torch.where(
                keep_mask, conf_t, existing_c
            )
        return out_tokens, out_conf

    # Pure-Python path (CPU CI tests)
    num_reqs = len(block1_tokens)
    b1_cols = len(block1_tokens[0]) if num_reqs else 0
    out_cols = max(b1_cols, int(target_width))
    out_tokens_py = [
        list(row) + [int(pad_token_id)] * (out_cols - len(row))
        for row in block1_tokens
    ]
    out_conf_py = [
        [float(x) for x in row] + [0.0] * (out_cols - len(row))
        for row in block1_conf
    ]
    for req_i, b2_toks in block2_tokens_by_req.items():
        if not (0 <= req_i < num_reqs):
            continue
        b2_conf = block2_joint_conf_by_req.get(req_i, [])
        usable = min(len(b2_toks), out_cols - b1_cols)
        for j in range(usable):
            col = b1_cols + j
            if out_tokens_py[req_i][col] != int(pad_token_id):
                continue
            c_val = float(b2_conf[j]) if j < len(b2_conf) else 0.0
            if c_val > 0.0:
                out_tokens_py[req_i][col] = int(b2_toks[j])
                out_conf_py[req_i][col] = c_val
    return out_tokens_py, out_conf_py


PAD_SLOT_ID: int = -1


def _build_block2_scratch_metadata(
    speculator: Any,
    input_batch: Any,
    *,
    num_reqs: int,
    q_per_req: int,
    q_pos: Any,
    device: Any,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Construct non-destructive scratch Block-2 attention metadata & ``PAD_SLOT_ID``
    slot mappings without mutating any live speculator buffer or committed draft KV slot.

    Raises ``RuntimeError`` (fail-closed) if required speculator/vLLM metadata
    builders are unavailable.
    """
    import torch

    from vllm.v1.worker.gpu.attn_utils import (
        build_attn_metadata,
        build_slot_mappings_by_layer,
    )

    attn_groups = getattr(speculator, "attn_groups", None)
    block_tables_obj = getattr(speculator, "block_tables", None)
    kv_cache_config = getattr(speculator, "kv_cache_config", None)
    in_bufs = getattr(speculator, "input_buffers", None)
    if (
        not attn_groups
        or block_tables_obj is None
        or kv_cache_config is None
        or in_bufs is None
    ):
        raise RuntimeError(
            "Speculator missing attn_groups/block_tables/kv_cache_config/input_buffers"
        )

    seq_lens_ub = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
    if seq_lens_ub is None:
        raise RuntimeError("input_batch missing seq_lens_cpu_upper_bound")

    num_q_tokens = int(num_reqs * q_per_req)
    query_start_loc_cpu = torch.arange(
        0, num_q_tokens + 1, q_per_req, dtype=torch.int32, device="cpu"
    )
    query_start_loc_gpu = query_start_loc_cpu.to(device=device)

    live_slots = block_tables_obj.slot_mappings
    num_kv_groups = int(live_slots.shape[0])
    pad_slots = torch.full(
        (num_kv_groups, num_q_tokens),
        PAD_SLOT_ID,
        dtype=live_slots.dtype,
        device=device,
    )
    pad_slot_mappings_by_layer = build_slot_mappings_by_layer(
        pad_slots, kv_cache_config
    )

    max_model_len = int(getattr(speculator, "max_model_len", 524288))
    draft_seq_lens_ub = torch.zeros(num_reqs, dtype=torch.int32, device="cpu")
    torch.add(seq_lens_ub[:num_reqs], q_per_req, out=draft_seq_lens_ub)
    draft_seq_lens_ub.clamp_(max=max_model_len)
    max_seq_len = min(int(draft_seq_lens_ub.max().item()), max_model_len)

    block_tables = [x[:num_reqs] for x in block_tables_obj.input_block_tables]
    is_prefilling = getattr(speculator, "draft_is_prefilling", None)
    is_prefilling_slice = (
        is_prefilling[:num_reqs]
        if is_prefilling is not None
        else torch.zeros(num_reqs, dtype=torch.bool, device=device)
    )
    causal = getattr(speculator, "_group_causal", False)

    prepare_draft = getattr(
        getattr(speculator, "model_state", None), "prepare_draft_attn_metadata", None
    )
    model_specific_attn_metadata = (
        prepare_draft(
            idx_mapping=speculator.idx_mapping,
            num_reqs=num_reqs,
            num_reqs_padded=num_reqs,
            draft_index=q_per_req,
        )
        if callable(prepare_draft)
        else None
    )

    draft_attn_metadata = build_attn_metadata(
        attn_groups=attn_groups,
        num_reqs=num_reqs,
        num_tokens=num_q_tokens,
        query_start_loc_gpu=query_start_loc_gpu,
        query_start_loc_cpu=query_start_loc_cpu,
        max_query_len=q_per_req,
        seq_lens=in_bufs.seq_lens[:num_reqs],
        dcp_local_seq_lens=None,
        max_seq_len=max_seq_len,
        block_tables=block_tables,
        slot_mappings=pad_slots,
        kv_cache_config=kv_cache_config,
        causal=causal,
        seq_lens_cpu_upper_bound=draft_seq_lens_ub,
        positions=q_pos,
        is_prefilling=is_prefilling_slice,
        model_specific_attn_metadata=model_specific_attn_metadata,
    )
    is_padding = torch.zeros(num_q_tokens, dtype=torch.bool, device=device)
    return draft_attn_metadata, pad_slot_mappings_by_layer, is_padding


def _run_dspark_block2_eager(
    speculator: Any,
    eligible_reqs: list[int],
    block1_tokens: Any,
    *,
    block_size: int,
    config: ChainedDSparkConfig,
    input_batch: Any | None = None,
) -> tuple[dict[int, list[int]], dict[int, list[float]]]:
    """Execute a non-destructive eager Block-2 forward on the 3-layer DSpark model.

    Uses the already-populated target auxiliary KV context in the draft model's
    sliding-window caches.  Builds uniform queries across ``0..num_reqs-1`` so
    ``block_tables[:num_reqs]`` and ``seq_lens[:num_reqs]`` align 1-to-1, writes
    scratch query KVs exclusively to ``PAD_SLOT_ID = -1`` (never mutating live
    ``block_tables.slot_mappings`` or committed draft KV cache entries), and
    samples Block-2 tokens strictly for ``eligible_reqs``.

    Fail-closed: if ``vllm_config`` or scratch ``PAD_SLOT_ID`` attention metadata
    cannot be built, returns ``({}, {})`` cleanly without running ``model(...)``
    outside ``set_forward_context``.
    """
    import torch

    device = block1_tokens.device
    model = getattr(speculator, "model", None)
    vllm_cfg = getattr(speculator, "vllm_config", None)
    if model is None or vllm_cfg is None or input_batch is None:
        return {}, {}

    noise_id = int(
        getattr(
            speculator,
            "parallel_drafting_token_id",
            getattr(
                getattr(model, "config", None), "dspark_noise_token_id", 128799
            ),
        )
    )
    num_elig = len(eligible_reqs)
    num_reqs = int(block1_tokens.shape[0])
    if num_elig == 0 or num_reqs == 0:
        return {}, {}

    # Read Block-1 anchor positions from speculator.input_buffers.positions
    in_bufs = getattr(speculator, "input_buffers", None)
    anchor_idx = getattr(speculator, "_anchor_idx", None)
    if in_bufs is None or anchor_idx is None:
        return {}, {}

    base_positions = in_bufs.positions[anchor_idx[:num_reqs]]
    recond = config.condition_mode == "reconditioned" and block_size >= 2
    q_per_req = (2 * block_size - 1) if recond else block_size

    q_ids_list = []
    q_pos_list = []
    sample_offsets = []
    elig_set = set(eligible_reqs)
    elig_ordered: list[int] = []
    for req_i in range(num_reqs):
        b1_row = block1_tokens[req_i, :block_size]
        p0 = int(base_positions[req_i].item())
        noise_tail = torch.full(
            (block_size - 1,), noise_id, dtype=b1_row.dtype, device=device
        )
        if recond:
            seq_ids = torch.cat([b1_row, noise_tail], dim=0)
            seq_pos = torch.arange(
                p0 + 1, p0 + 1 + q_per_req, dtype=base_positions.dtype, device=device
            )
            sample_start = req_i * q_per_req + (block_size - 1)
        else:
            anchor_tok = b1_row[block_size - 1 : block_size]
            seq_ids = torch.cat([anchor_tok, noise_tail], dim=0)
            seq_pos = torch.arange(
                p0 + block_size,
                p0 + block_size + q_per_req,
                dtype=base_positions.dtype,
                device=device,
            )
            sample_start = req_i * q_per_req
        q_ids_list.append(seq_ids)
        q_pos_list.append(seq_pos)
        if req_i in elig_set:
            elig_ordered.append(req_i)
            sample_offsets.extend(range(sample_start, sample_start + block_size))

    if not elig_ordered:
        return {}, {}

    q_ids = torch.cat(q_ids_list, dim=0)
    q_pos = torch.cat(q_pos_list, dim=0)
    sample_idx = torch.tensor(sample_offsets, dtype=torch.long, device=device)

    # Strictly fail-closed: build fresh PAD_SLOT_ID (-1) attention metadata &
    # slot_mapping and run inside set_forward_context(..., CUDAGraphMode.NONE).
    # Never reuse Block-1's live attn_metadata or retry outside set_forward_context!
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, set_forward_context

    draft_attn_metadata, pad_slot_mappings_by_layer, is_padding = (
        _build_block2_scratch_metadata(
            speculator,
            input_batch,
            num_reqs=num_reqs,
            q_per_req=q_per_req,
            q_pos=q_pos,
            device=device,
        )
    )
    num_q_tokens = int(q_ids.shape[0])
    batch_descriptor = BatchDescriptor(num_tokens=num_q_tokens)
    with set_forward_context(
        draft_attn_metadata,
        vllm_cfg,
        num_tokens=num_q_tokens,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        num_tokens_across_dp=None,
        slot_mapping=pad_slot_mappings_by_layer,
        batch_descriptor=batch_descriptor,
        is_padding=is_padding,
    ):
        head_hidden = model(q_ids, q_pos)
    sample_hidden = head_hidden[sample_idx]  # [len(elig_ordered) * block_size, hidden]

    # Compute base draft logits & run greedy Markov decoding across block_size steps
    base_logits = model.compute_draft_logits(sample_hidden)
    vocab_size = int(base_logits.shape[-1])
    n_el = len(elig_ordered)
    base_logits = base_logits.view(n_el, block_size, vocab_size)

    prev = torch.stack(
        [block1_tokens[req_i, block_size - 1] for req_i in elig_ordered], dim=0
    )
    sampled_cols = []
    markov_embeds = []
    for step_j in range(block_size):
        m_emb = model.markov_embed(prev)
        markov_embeds.append(m_emb)
        bias = model.markov_bias(m_emb)
        logits_j = base_logits[:, step_j, :] + bias
        tok_j = torch.argmax(logits_j, dim=-1)
        tok_j = model.map_draft_to_target(tok_j)
        sampled_cols.append(tok_j)
        prev = tok_j

    b2_tokens_tensor = torch.stack(sampled_cols, dim=1)  # [n_el, block_size]

    # Evaluate calibrated DSparkConfidenceHead on Block-2 outputs
    b2_conf_tensor = None
    if hasattr(model, "compute_confidence"):
        conf_embeds = torch.stack(markov_embeds, dim=1).reshape(n_el * block_size, -1)
        conf_out = torch.empty((n_el * block_size,), dtype=torch.float32, device=device)
        model.compute_confidence(sample_hidden, conf_embeds, out=conf_out)
        b2_conf_tensor = conf_out.view(n_el, block_size)
    else:
        # Fallback proxy from softmax top-1 probability if confidence head unavailable
        probs_list = []
        for step_j in range(block_size):
            m_emb = markov_embeds[step_j]
            logits_j = base_logits[:, step_j, :] + model.markov_bias(m_emb)
            p_max = torch.softmax(logits_j.float(), dim=-1).max(dim=-1).values
            probs_list.append(p_max)
        b2_conf_tensor = torch.stack(probs_list, dim=1)

    b2_toks_cpu = b2_tokens_tensor.detach().cpu().tolist()
    b2_conf_cpu = b2_conf_tensor.detach().float().cpu().tolist()

    tok_map: dict[int, list[int]] = {}
    conf_map: dict[int, list[float]] = {}
    for idx, req_i in enumerate(elig_ordered):
        tok_map[req_i] = [int(t) for t in b2_toks_cpu[idx]]
        conf_map[req_i] = [float(c) for c in b2_conf_cpu[idx]]
    return tok_map, conf_map


def maybe_extend_dspark_with_block2(
    speculator: Any,
    block1_tokens: Any,
    block1_confidences: Any,
    *,
    verify_width: int,
    existing_draft_widths: Any | None = None,
    config: ChainedDSparkConfig | None = None,
    block2_runner: Any | None = None,
    stats: ChainedDSparkStats | None = None,
    input_batch: Any | None = None,
) -> tuple[Any, Any, bool]:
    """Attempt confidence-gated Block-2 chaining on top of Block-1 DSpark outputs.

    Returns ``(draft_tokens, confidences, did_chain)``.  On any safety gate
    miss or runtime exception, cleanly returns ``(block1_tokens, block1_confidences, False)``
    so inference never fails or degrades.
    """
    cfg = config or ChainedDSparkConfig.from_env()
    st = stats or _GLOBAL_STATS
    st.steps_observed += 1

    if not cfg.enabled or cfg.num_blocks < 2:
        return block1_tokens, block1_confidences, False

    block_size = int(getattr(speculator, "num_speculative_steps", 5))
    if verify_width < block_size * 2:
        return block1_tokens, block1_confidences, False

    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return block1_tokens, block1_confidences, False
    except ImportError:
        pass

    eligible, survivals = select_chain_eligible_requests(
        block1_confidences,
        block_size=block_size,
        config=cfg,
        existing_draft_widths=existing_draft_widths,
    )
    st.reqs_eligible += len(eligible)
    if survivals:
        st.last_mean_survival = sum(survivals) / len(survivals)
    if not eligible:
        return block1_tokens, block1_confidences, False

    runner = block2_runner or _run_dspark_block2_eager
    try:
        if block2_runner is None:
            raw_tok_map, raw_conf_map = _run_dspark_block2_eager(
                speculator,
                eligible,
                block1_tokens,
                block_size=block_size,
                config=cfg,
                input_batch=input_batch,
            )
        else:
            raw_tok_map, raw_conf_map = runner(
                speculator,
                eligible,
                block1_tokens,
                block_size=block_size,
                config=cfg,
            )
    except Exception as exc:
        st.fallback_errors += 1
        if st.fallback_errors == 1:
            logger.warning(
                "Chained DSpark Block-2 skipped on first attempt (%s: %s)",
                type(exc).__name__,
                exc,
            )
        else:
            logger.debug("Chained DSpark Block-2 skipped (eager fallback)", exc_info=True)
        return block1_tokens, block1_confidences, False

    if not raw_tok_map:
        return block1_tokens, block1_confidences, False

    joint_conf_map: dict[int, list[float]] = {}
    joint_vals: list[float] = []
    proposed_count = 0
    for req_i, b2_toks in raw_tok_map.items():
        s1 = survivals[req_i] if req_i < len(survivals) else 0.0
        joint = calibrate_block2_joint_confidences(
            s1,
            raw_conf_map.get(req_i, []),
            min_block2_conf=cfg.min_block2_conf,
        )
        joint_conf_map[req_i] = joint
        nonzero = [c for c in joint if c > 0.0]
        proposed_count += len(nonzero)
        joint_vals.extend(nonzero)

    if proposed_count == 0:
        return block1_tokens, block1_confidences, False

    target_cols = min(int(verify_width), block_size * cfg.num_blocks)
    merged_tokens, merged_conf = merge_chained_draft_tokens_and_confidences(
        block1_tokens,
        block1_confidences,
        raw_tok_map,
        joint_conf_map,
        target_width=target_cols,
    )

    st.steps_chained += 1
    st.reqs_chained += len(raw_tok_map)
    st.block2_tokens_proposed += proposed_count
    if joint_vals:
        st.last_mean_block2_joint_conf = sum(joint_vals) / len(joint_vals)
    return merged_tokens, merged_conf, True


_LAST_CHAINED_STATE: dict[str, Any] = {
    "pending_tokens": None,
    "pending_conf": None,
    "block_size": 5,
    "hot_slots": set(),
}


def resolve_verify_width(speculator: Any, copy_drafter: Any | None = None) -> int:
    """Resolve effective verification width across vLLM config, CopyDrafter, and env."""
    candidates: list[int] = [int(getattr(speculator, "num_speculative_steps", 5))]
    if copy_drafter is not None:
        la = getattr(copy_drafter, "lookahead", None)
        if la is not None:
            candidates.append(int(la))
    vllm_cfg = getattr(speculator, "vllm_config", None)
    if vllm_cfg is not None:
        nv = getattr(vllm_cfg, "num_verification_tokens", None)
        if nv is not None:
            candidates.append(int(nv))
        spec_cfg = getattr(vllm_cfg, "speculative_config", None)
        if spec_cfg is not None:
            cd = getattr(spec_cfg, "copy_drafts", None)
            if cd is not None and getattr(cd, "max_drafts", None) is not None:
                candidates.append(int(cd.max_drafts))
    env_max = os.environ.get("COPY_DRAFTS_MAX_DRAFTS")
    if env_max and env_max.strip().isdigit():
        candidates.append(int(env_max.strip()))
    return max(candidates)


def apply_chained_block2_to_copy_output(
    drafts: Any,
    confidences: Any,
    planned: Any,
    pending_tokens: Any,
    pending_conf: Any,
    *,
    block_size: int = 5,
    pad_token_id: int = -1,
) -> tuple[Any, Any, Any, int]:
    """Splice chained Block-2 tokens/confidences into ``CopyDrafter.propose`` outputs
    ONLY for rows where ``CopyDrafter`` did not already supply a longer copy match."""
    is_tensor = hasattr(drafts, "shape") and hasattr(drafts, "copy_")
    applied_rows = 0
    if is_tensor:
        num_reqs = min(int(drafts.shape[0]), int(pending_tokens.shape[0]))
        lookahead = int(drafts.shape[1])
        p_cols = int(pending_tokens.shape[1])
        extra = min(lookahead, p_cols) - block_size
        if extra <= 0:
            return drafts, confidences, planned, 0
        for req_i in range(num_reqs):
            # If CopyDrafter already drafted > block_size tokens, preserve CopyDrafter!
            if int(drafts[req_i, block_size].item()) != int(pad_token_id):
                continue
            b2_slice = pending_tokens[req_i, block_size : block_size + extra]
            if bool((b2_slice == int(pad_token_id)).all().item()):
                continue
            b2_conf = pending_conf[req_i, block_size : block_size + extra]
            drafts[req_i, block_size : block_size + extra].copy_(b2_slice.to(drafts.dtype))
            confidences[req_i, block_size : block_size + extra].copy_(
                b2_conf.to(confidences.dtype)
            )
            if planned is not None and int(planned.shape[1]) >= block_size + extra:
                planned[req_i, block_size : block_size + extra].copy_(
                    b2_conf.to(planned.dtype)
                )
            applied_rows += 1
        return drafts, confidences, planned, applied_rows

    # Pure-Python path (CPU CI tests)
    num_reqs = min(len(drafts), len(pending_tokens))
    for req_i in range(num_reqs):
        lookahead = len(drafts[req_i])
        p_cols = len(pending_tokens[req_i])
        extra = min(lookahead, p_cols) - block_size
        if extra <= 0 or drafts[req_i][block_size] != pad_token_id:
            continue
        b2_toks = pending_tokens[req_i][block_size : block_size + extra]
        if all(t == pad_token_id for t in b2_toks):
            continue
        b2_confs = pending_conf[req_i][block_size : block_size + extra]
        for j in range(extra):
            drafts[req_i][block_size + j] = b2_toks[j]
            confidences[req_i][block_size + j] = b2_confs[j]
            if planned is not None and block_size + j < len(planned[req_i]):
                planned[req_i][block_size + j] = b2_confs[j]
        applied_rows += 1
    return drafts, confidences, planned, applied_rows


def install_dspark_chained_hook(
    *,
    speculator_cls: Any | None = None,
    copy_drafter_cls: Any | None = None,
) -> bool:
    """Idempotently hook ``DSparkSpeculator.propose``, ``DSparkSpeculator.__init__``
    (optional Top-2 Markov branch margin tuning), and ``CopyDrafter``
    (``prepare_alloc`` slot widening + ``propose`` Block-2 splice)."""
    global _HOOK_INSTALLED
    is_default = speculator_cls is None and copy_drafter_cls is None
    if is_default and _HOOK_INSTALLED:
        return True

    if speculator_cls is None and is_default:
        try:
            from spark_ds41.spec_decode.dspark import (
                DSparkSpeculator as _DSparkSpeculator,
            )

            speculator_cls = _DSparkSpeculator
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False

    if copy_drafter_cls is None and is_default:
        try:
            from spark_ds41.sampling.copy_drafts import CopyDrafter as _CopyDrafter

            copy_drafter_cls = _CopyDrafter
        except (ImportError, AttributeError, RuntimeError, OSError):
            copy_drafter_cls = None

    if speculator_cls is None:
        return False

    # Optional env override for DSpark's native CUDA-graph Top-2 Markov branching
    orig_init = getattr(speculator_cls, "__init__", None)
    if callable(orig_init) and not getattr(orig_init, "_ds41_1214_top2_patched", False):

        def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            raw_margin = os.environ.get("SPARK_DSPARK_TOP2_BRANCH_MARGIN")
            if raw_margin is not None and raw_margin.strip():
                self._top2_branch_margin = max(0.0, float(raw_margin.strip()))
            raw_weight = os.environ.get("SPARK_DSPARK_TOP2_BRANCH_WEIGHT")
            if raw_weight is not None and raw_weight.strip():
                self._top2_branch_weight = max(0.0, float(raw_weight.strip()))

        _patched_init._ds41_1214_top2_patched = True  # type: ignore[attr-defined]
        speculator_cls.__init__ = _patched_init

    orig_propose = getattr(speculator_cls, "propose", None)
    if not callable(orig_propose):
        return False
    if not getattr(orig_propose, "_ds41_1214_chained_patched", False):

        def _chained_propose(self: Any, *args: Any, **kwargs: Any) -> Any:
            _LAST_CHAINED_STATE["pending_tokens"] = None
            _LAST_CHAINED_STATE["pending_conf"] = None
            input_batch = args[0] if args else kwargs.get("input_batch")
            draft_tokens = orig_propose(self, *args, **kwargs)
            if kwargs.get("dummy_run", False) or kwargs.get("is_profile", False):
                return draft_tokens
            cfg = ChainedDSparkConfig.from_env()
            if not cfg.enabled:
                return draft_tokens
            verify_width = resolve_verify_width(self)
            conf = getattr(self, "draft_token_confidence_probs", None)
            if conf is None:
                return draft_tokens
            num_reqs = (
                int(draft_tokens.shape[0])
                if hasattr(draft_tokens, "shape")
                else len(draft_tokens)
            )
            block_size = int(getattr(self, "num_speculative_steps", 5))
            merged_tokens, merged_conf, did_chain = maybe_extend_dspark_with_block2(
                self,
                draft_tokens,
                conf[:num_reqs],
                verify_width=verify_width,
                config=cfg,
                input_batch=input_batch,
            )
            if did_chain:
                self._chained_last_confidences = merged_conf
                _LAST_CHAINED_STATE["pending_tokens"] = merged_tokens
                _LAST_CHAINED_STATE["pending_conf"] = merged_conf
                _LAST_CHAINED_STATE["block_size"] = block_size
                # Track hot request slots so CopyDrafter.prepare_alloc widens
                # the scheduler's verification placeholder budget to 2*block_size.
                idx_np = getattr(input_batch, "idx_mapping_np", None)
                if idx_np is not None:
                    hot = set()
                    for req_i in range(min(num_reqs, len(idx_np))):
                        if int(merged_tokens[req_i, block_size].item()) != -1:
                            hot.add(int(idx_np[req_i]))
                    _LAST_CHAINED_STATE["hot_slots"] = hot
                if hasattr(conf, "shape") and int(conf.shape[1]) >= int(merged_conf.shape[1]):
                    conf[:num_reqs, : merged_conf.shape[1]].copy_(merged_conf)
                return merged_tokens
            _LAST_CHAINED_STATE["hot_slots"] = set()
            return draft_tokens

        _chained_propose._ds41_1214_chained_patched = True  # type: ignore[attr-defined]
        speculator_cls.propose = _chained_propose

    # Coordinate with CopyDrafter so chained Block-2 tokens survive copy_apply
    # AND scheduler widens placeholders to 2 * block_size (10) on hot slots.
    if copy_drafter_cls is not None:
        orig_cd_prep = getattr(copy_drafter_cls, "prepare_alloc", None)
        if callable(orig_cd_prep) and not getattr(
            orig_cd_prep, "_ds41_1214_chained_cd_patched", False
        ):

            def _wrapped_cd_prepare_alloc(
                self: Any,
                idx_mapping: Any,
                num_sampled: Any,
                verified: Any,
                dead_row_cut: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                res = orig_cd_prep(
                    self, idx_mapping, num_sampled, verified, dead_row_cut, *args, **kwargs
                )
                cfg = ChainedDSparkConfig.from_env()
                hot_slots: set[int] = _LAST_CHAINED_STATE.get("hot_slots") or set()
                if cfg.enabled and hot_slots and hasattr(self, "alloc"):
                    try:
                        import torch

                        if not (
                            torch.cuda.is_available()
                            and torch.cuda.is_current_stream_capturing()
                        ):
                            target_w = min(
                                int(getattr(self, "lookahead", 10)),
                                int(_LAST_CHAINED_STATE["block_size"]) * cfg.num_blocks,
                            )
                            slots = (
                                idx_mapping.detach().cpu().tolist()
                                if hasattr(idx_mapping, "detach")
                                else list(idx_mapping)
                            )
                            for b_i, s_id in enumerate(slots):
                                if int(s_id) in hot_slots and b_i < int(self.alloc.shape[0]):
                                    if int(self.alloc[b_i].item()) < target_w:
                                        self.alloc[b_i] = target_w
                    except Exception:
                        logger.debug("Chained alloc widening skipped", exc_info=True)
                return res

            _wrapped_cd_prepare_alloc._ds41_1214_chained_cd_patched = True  # type: ignore[attr-defined]
            copy_drafter_cls.prepare_alloc = _wrapped_cd_prepare_alloc

        orig_cd_prop = getattr(copy_drafter_cls, "propose", None)
        if callable(orig_cd_prop) and not getattr(
            orig_cd_prop, "_ds41_1214_chained_cd_patched", False
        ):

            def _wrapped_cd_propose(
                self: Any,
                idx_mapping: Any,
                dspark_drafts: Any,
                dspark_confidences: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                drafts, confidences, planned = orig_cd_prop(
                    self, idx_mapping, dspark_drafts, dspark_confidences, *args, **kwargs
                )
                pending_toks = _LAST_CHAINED_STATE.get("pending_tokens")
                pending_conf = _LAST_CHAINED_STATE.get("pending_conf")
                if pending_toks is not None and pending_conf is not None:
                    try:
                        drafts, confidences, planned, _ = apply_chained_block2_to_copy_output(
                            drafts,
                            confidences,
                            planned,
                            pending_toks,
                            pending_conf,
                            block_size=int(_LAST_CHAINED_STATE["block_size"]),
                        )
                    except Exception:
                        logger.debug("Chained CopyDrafter splice skipped", exc_info=True)
                    finally:
                        _LAST_CHAINED_STATE["pending_tokens"] = None
                        _LAST_CHAINED_STATE["pending_conf"] = None
                return drafts, confidences, planned

            _wrapped_cd_propose._ds41_1214_chained_cd_patched = True  # type: ignore[attr-defined]
            copy_drafter_cls.propose = _wrapped_cd_propose

    if is_default:
        _HOOK_INSTALLED = True
    return True
