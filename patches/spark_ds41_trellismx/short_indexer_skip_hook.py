# SPDX-License-Identifier: Apache-2.0
"""Short-context exact visible-prefix Indexer bypass for DeepSeek-V4.1-Flash-1214 (v0.6.0).

Inspired by MiaAI-Lab patch U0050 (``dsv41_iota_vis``), adapted to ``spark_ds41``'s
sparse MLA attention & indexer architecture:

When every row in a non-captured step has compressed visible length
``<= index_topk`` (``512`` compressed keys: i.e. ``seq_len <= 512`` for ratio-1
indexer layers and ``seq_len <= 1024`` for ratio-2 indexer layers):
  - Every visible compressed key ``0 .. L-1`` is mathematically guaranteed to be
    selected in ascending order, padded with ``-1``.
  - ``index_k_cache`` has ALREADY been written before ``_run_indexer`` is invoked,
    so future long-context steps keep full exact index keys.
  - Bypassing ``tl_metadata.pages`` + ``indexer_score_v41`` + ``IndexerTopK``
    with a single zero-sync GPU ``iota_vis`` fill is **100% 0-ULP bit-exact**
    and cuts short-context TTFT & eager extend latency across all 8 indexer layers.

Also guards ``candidate_source_layer`` (writing exact ``0 .. ceil(L/8)-1``
candidate block IDs + exact ``candidate_lengths``) so downstream reindex layers
see bit-identical candidate tables.

Zero host-device syncs: checks only CPU-resident ``im.max_seq_len`` (already
computed on host by vLLM's attention metadata builder) and skips inside
``torch.cuda.is_current_stream_capturing()`` so FULL CUDA Graphs stay untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_HOOK_INSTALLED: bool = False
_PATCHED_ATTR = "_ds41_1214_short_indexer_skip_patched"
_INDEX_TOPK = 512
_CANDIDATE_BLOCKS = 2048
_CANDIDATE_BLOCK = 8

_IOTA_CACHE: dict[tuple[str, int, int], Any] = {}
_NEG_ONE_CACHE: dict[tuple[str, int], Any] = {}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _v071_eager_diag_enabled() -> bool:
    return _env_bool("SPARK_V071_EAGER_DIAG", False)


@dataclass
class ShortIndexerSkipStats:
    bypass_calls: int = 0
    passthrough_calls: int = 0
    split_bypass_calls: int = 0
    sp_full_bypass_calls: int = 0
    eager_diag_events: int = 0
    last_diag: dict[str, Any] | None = None


_STATS = ShortIndexerSkipStats()


def get_short_indexer_skip_stats() -> ShortIndexerSkipStats:
    return _STATS


def reset_short_indexer_skip_stats() -> None:
    _STATS.bypass_calls = 0
    _STATS.passthrough_calls = 0
    _STATS.split_bypass_calls = 0
    _STATS.sp_full_bypass_calls = 0
    _STATS.eager_diag_events = 0
    _STATS.last_diag = None


def _get_iota_range(device: Any, width: int):
    import torch

    key = (str(device), int(getattr(device, "index", 0) or 0), int(width))
    t = _IOTA_CACHE.get(key)
    if t is None:
        t = torch.arange(width, dtype=torch.int32, device=device)
        _IOTA_CACHE[key] = t
    return t


def _get_minus_one(device: Any):
    import torch

    key = (str(device), int(getattr(device, "index", 0) or 0))
    t = _NEG_ONE_CACHE.get(key)
    if t is None:
        t = torch.full((1,), -1, dtype=torch.int32, device=device)
        _NEG_ONE_CACHE[key] = t
    return t


def fill_short_iota_indices(
    lengths: Any,
    out_indices: Any,
    *,
    rows: int,
    topk: int = _INDEX_TOPK,
    candidate_out: Any | None = None,
    candidate_lengths_out: Any | None = None,
    candidate_blocks: int = _CANDIDATE_BLOCKS,
    candidate_block_size: int = _CANDIDATE_BLOCK,
) -> None:
    """Bit-exact visible-prefix iota fill matching ``IndexerTopK`` ascending order."""
    import torch

    dev = out_indices.device
    neg_one = _get_minus_one(dev)
    lens = lengths[:rows].clamp(min=0, max=topk).unsqueeze(1)  # [rows, 1] int32
    cols = _get_iota_range(dev, topk).unsqueeze(0)  # [1, topk] int32
    torch.where(cols < lens, cols, neg_one, out=out_indices[:rows, :topk])

    if candidate_out is not None and candidate_lengths_out is not None:
        n_pos = lengths[:rows].clamp(min=0, max=candidate_blocks * candidate_block_size)
        candidate_lengths_out[:rows].copy_(n_pos)
        n_blks = ((n_pos + (candidate_block_size - 1)) // candidate_block_size).unsqueeze(1)
        bcols = _get_iota_range(dev, candidate_blocks).unsqueeze(0)
        torch.where(
            bcols < n_blks,
            bcols,
            neg_one,
            out=candidate_out[:rows, :candidate_blocks],
        )


def install_short_indexer_skip_hook(attn_cls: Any | None = None) -> bool:
    """Idempotently wrap ``DeepseekV4Attention._run_indexer`` with exact short-context bypass."""
    global _HOOK_INSTALLED

    if not _env_bool("SPARK_SHORT_INDEXER_SKIP", True):
        return False

    if attn_cls is None:
        if _HOOK_INSTALLED:
            return True
        try:
            from spark_ds41.model.attention import DeepseekV4Attention as _AttnCls
        except Exception:
            return False
        attn_cls = _AttnCls

    orig_fn = getattr(attn_cls, "_run_indexer", None)
    if orig_fn is None:
        return False
    if getattr(orig_fn, _PATCHED_ATTR, False):
        if attn_cls.__name__ == "DeepseekV4Attention":
            _HOOK_INSTALLED = True
        return True

    def _wrapped_run_indexer(
        self: Any,
        mode: str,
        rows: int,
        decode_rows: int,
        device: Any,
        metadata: Any,
        index_query: Any,
        pad_mask: Any,
        pending_aux: Any,
        issue_pending_aux: Any,
        *,
        sp_full: bool = False,
        local_start: int = 0,
        local_real: int = 0,
        **extra_kwargs: Any,
    ):
        import torch

        bypass_prepared = False
        bypass_kind = "unsplit"
        split_selected = None
        capturing = bool(torch.cuda.is_current_stream_capturing())
        split = None
        diag_max_seq = 0
        try:
            if (
                rows > 0
                and not capturing
                and index_query is not None
                and len(index_query) >= 2
            ):
                split = index_query[-2]
                reference = index_query[-1]
                if reference is None:
                    im = self._query_metadata(metadata[self.indexer.k_cache.prefix])
                    ratio = max(1, int(getattr(self, "compress_ratio", 1) or 1))
                    max_seq = int(getattr(im, "max_seq_len", 0) or 0)
                    diag_max_seq = max_seq
                    # Conservative check: compressed visible count cdiv(max_seq, ratio) <= _INDEX_TOPK (512)
                    if 0 < max_seq and ((max_seq + ratio - 1) // ratio) <= _INDEX_TOPK:
                        im_lengths = (
                            self._masked_cache_lengths(im.cache_lengths, pad_mask, rows)
                            if pad_mask is not None
                            else im.cache_lengths
                        )
                        is_cand_src = getattr(self, "layer_id", -1) == getattr(
                            self, "candidate_source_layer", -2
                        )
                        if sp_full:
                            if local_real > 0:
                                cand_out = (
                                    self._candidates[local_start : local_start + local_real]
                                    if is_cand_src
                                    else None
                                )
                                cand_lens = (
                                    self._candidate_lens[
                                        local_start : local_start + local_real
                                    ]
                                    if is_cand_src
                                    else None
                                )
                                fill_short_iota_indices(
                                    im_lengths[local_start : local_start + local_real],
                                    self.topk_indices_buffer[
                                        local_start : local_start + local_real
                                    ],
                                    rows=local_real,
                                    topk=_INDEX_TOPK,
                                    candidate_out=cand_out,
                                    candidate_lengths_out=cand_lens,
                                )
                            bypass_prepared = True
                            bypass_kind = "sp_full"
                        elif split is not None:
                            # P0-1: On TP-split steps, fill ONLY this rank's owned slice
                            # [split.start : split.start + split.real_rows] into a local
                            # (split.local_rows, 512) buffer and preserve the EXACT SAME
                            # split.gather / split.gather_many_async collective as orig_fn.
                            # Even if a transient rank-local failure makes one rank fall back
                            # to orig_fn while its peer bypasses scoring, BOTH ranks execute
                            # the identical collective in lockstep with zero deadlock!
                            if (
                                getattr(self, "topk_indices_buffer", None) is not None
                                and im_lengths is not None
                                and (
                                    not is_cand_src
                                    or (
                                        getattr(self, "_candidates", None) is not None
                                        and getattr(self, "_candidate_lens", None)
                                        is not None
                                    )
                                )
                            ):
                                sp_start = int(split.start)
                                sp_real = int(split.real_rows)
                                sp_local = int(split.local_rows)
                                selected_buf = torch.empty(
                                    (sp_local, _INDEX_TOPK),
                                    dtype=torch.int32,
                                    device=device,
                                )
                                if sp_real > 0:
                                    cand_out = (
                                        self._candidates[sp_start : sp_start + sp_real]
                                        if is_cand_src
                                        else None
                                    )
                                    cand_lens = (
                                        self._candidate_lens[
                                            sp_start : sp_start + sp_real
                                        ]
                                        if is_cand_src
                                        else None
                                    )
                                    fill_short_iota_indices(
                                        im_lengths[sp_start : sp_start + sp_real],
                                        selected_buf[:sp_real],
                                        rows=sp_real,
                                        topk=_INDEX_TOPK,
                                        candidate_out=cand_out,
                                        candidate_lengths_out=cand_lens,
                                    )
                                split_selected = selected_buf
                                bypass_prepared = True
                                bypass_kind = "split"
                        else:
                            cand_out = self._candidates[:rows] if is_cand_src else None
                            cand_lens = (
                                self._candidate_lens[:rows] if is_cand_src else None
                            )
                            # Complete all validation & iota writes BEFORE invoking
                            # issue_pending_aux() so a pre-launch fallback into orig_fn
                            # can never double-issue pending aux work.
                            fill_short_iota_indices(
                                im_lengths,
                                self.topk_indices_buffer,
                                rows=rows,
                                topk=_INDEX_TOPK,
                                candidate_out=cand_out,
                                candidate_lengths_out=cand_lens,
                            )
                            bypass_prepared = True
                            bypass_kind = "unsplit"
        except Exception:
            logger.debug(
                "Short indexer bypass fallback on L%s",
                getattr(self, "layer_id", "?"),
                exc_info=True,
            )

        if _v071_eager_diag_enabled():
            _STATS.eager_diag_events += 1
            _STATS.last_diag = {
                "layer_id": int(getattr(self, "layer_id", -1)),
                "mode": mode,
                "rows": int(rows),
                "decode_rows": int(decode_rows),
                "capturing": capturing,
                "split": split is not None,
                "sp_full": bool(sp_full),
                "bypassed": bypass_prepared,
                "bypass_kind": bypass_kind if bypass_prepared else "none",
                "max_seq_len": diag_max_seq,
            }

        if bypass_prepared:
            # Past the point of fallback: propagate any auxiliary launch, collective,
            # or stream synchronization error directly rather than swallowing it.
            ret_aux = issue_pending_aux()
            if ret_aux is not None:
                pending_aux = ret_aux
            if bypass_kind == "split":
                assert split is not None and split_selected is not None
                gathered_selected = None
                wait_selected = None
                if hasattr(split, "gather_many_async") and getattr(
                    split, "can_gather_async", lambda *_: False
                )(device):
                    (gathered_selected,), wait_selected = split.gather_many_async(
                        split_selected
                    )
                else:
                    self.topk_indices_buffer[:rows].copy_(split.gather(split_selected))
                _STATS.bypass_calls += 1
                _STATS.split_bypass_calls += 1
                return gathered_selected, wait_selected, pending_aux
            if pending_aux is not None:
                torch.cuda.current_stream(device).wait_stream(pending_aux)
                pending_aux = None
            _STATS.bypass_calls += 1
            if bypass_kind == "sp_full":
                _STATS.sp_full_bypass_calls += 1
            return None, None, pending_aux

        _STATS.passthrough_calls += 1
        if sp_full or local_start or local_real or extra_kwargs:
            return orig_fn(
                self,
                mode,
                rows,
                decode_rows,
                device,
                metadata,
                index_query,
                pad_mask,
                pending_aux,
                issue_pending_aux,
                sp_full=sp_full,
                local_start=local_start,
                local_real=local_real,
                **extra_kwargs,
            )
        return orig_fn(
            self,
            mode,
            rows,
            decode_rows,
            device,
            metadata,
            index_query,
            pad_mask,
            pending_aux,
            issue_pending_aux,
        )

    setattr(_wrapped_run_indexer, _PATCHED_ATTR, True)
    setattr(_wrapped_run_indexer, "_orig_fn", orig_fn)
    setattr(attn_cls, "_run_indexer", _wrapped_run_indexer)

    if attn_cls.__name__ == "DeepseekV4Attention":
        _HOOK_INSTALLED = True

    logger.info(
        "Installed short-context exact Indexer bypass hook (max_seq_len <= ratio * %d)",
        _INDEX_TOPK,
    )
    return True
