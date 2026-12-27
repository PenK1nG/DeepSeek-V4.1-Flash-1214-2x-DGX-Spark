# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verification for DSpark speculative decoding."""

import os
import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.utils import CpuGpuBuffer
from spark_ds41.sampling import tilelang_inputs
from vllm.v1.worker.gpu.async_utils import stream
from vllm.v1.worker.gpu.attn_utils import (
    get_attn_cg_support,
    get_query_lens_mismatch_unsupported_backend,
)
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdmittedDraftCounts
from spark_ds41.cluster_features import (
    get_additional_config,
    get_dead_rows_tau,
    get_expert_offload_config,
)
from spark_ds41.sampling.tilelang_inputs import DeadRows

logger = init_logger(__name__)
# Dead rows: verification rows past the first draft whose survival (running
# product of this step's confidences) falls below this threshold are marked
# as padding, so routed MoE skips them, and the request commits at most one
# token past its last live row. Decided on device, inside the draft combine,
# from the current drafts' confidences; the batch shape is unchanged. 0 = off.
_DEAD_ROWS_TAU = get_dead_rows_tau()
_CONFIGURED_FROM_VLLM_CONFIG = False


def configure_from_vllm_config(vllm_config: Any = None) -> float:
    """Update module ``_DEAD_ROWS_TAU`` from ``vllm_config.additional_config``."""
    global _DEAD_ROWS_TAU, _CONFIGURED_FROM_VLLM_CONFIG
    add_cfg = get_additional_config(vllm_config)
    if "dead_rows_tau" in add_cfg and add_cfg["dead_rows_tau"] is not None:
        _DEAD_ROWS_TAU = float(add_cfg["dead_rows_tau"])
        _CONFIGURED_FROM_VLLM_CONFIG = True
    elif _CONFIGURED_FROM_VLLM_CONFIG:
        _DEAD_ROWS_TAU = get_dead_rows_tau(vllm_config)
        _CONFIGURED_FROM_VLLM_CONFIG = False
    return _DEAD_ROWS_TAU


def dead_rows_enabled(vllm_config: Any = None) -> bool:
    """Whether an adaptive verification manager marks dead verification rows."""
    from spark_ds41.lite import get_lite_config

    tcfg = get_lite_config(vllm_config)
    if tcfg.enabled and (tcfg.speculative.dead_rows_tau or 0.0) > 0.0:
        return True
    if vllm_config is not None:
        return get_dead_rows_tau(vllm_config) > 0.0
    add_cfg = get_additional_config()
    if "dead_rows_tau" in add_cfg and add_cfg["dead_rows_tau"] is not None:
        return float(add_cfg["dead_rows_tau"]) > 0.0
    return _DEAD_ROWS_TAU > 0.0 or get_dead_rows_tau() > 0.0


if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.attn_utils import AttentionCGSupportInfo
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup


# Consecutive steps that may schedule drafts yet verify none before one step
# verifies a draft per request anyway (see ``get_num_tokens``).
EXPLORE_AFTER_IDLE_STEPS = 32

# Two-slope verification row-cost knee: once a step crosses one 16-row Tensor
# Core MMA tile, additional verification rows share the already-launched expert
# and dense weight tiles at a reduced marginal cost.
HIGH_ROW_COST_KNEE = 16
HIGH_ROW_COST_SCALE = 0.55
SINGLE_REQ_TILE_SPILL_SCALE = 2.0
# For single-request (c1) DSpark verification, cold-L2 routed MoE touches ~5.5
# distinct experts per live draft row (~+2.5-4.1 ms/row) without cross-request
# coalescing; scale the calibrated c1 row cost accordingly while leaving
# multi-request concurrency (c2..c16) and long copy-draft proposals untouched.
SINGLE_REQ_CALIBRATED_ROW_COST_SCALE = 2.5
WIDE_ROW_COST_KNEE = 32
CALIBRATED_HIGH_ROW_COST_SCALE = 0.65
CALIBRATED_WIDE_ROW_COST_SCALE = 0.50
SMALL_BATCH_L2_ROW_COST_BONUS = 0.76
SMALL_BATCH_COALESCE_REQS = 8
CALIBRATED_TILE_COST_SHARE = 0.30
CALIBRATED_STEP_TAU_CAP = 0.25
CALIBRATED_STALE_FIRST_DRAFT_SHRINK = 0.25
# Deterministic zero-timing Dinkelbach EMA for single-request (c1) DeadRows:
# tracks expected tokens / expected cost from TP-broadcast stale confidences
# anchored at the single-row routed-MoE marginal cost (C1_DINKELBACH_RC_SCALE *
# row_cost), so tau_c1 = R_ema * rc_dk adapts smoothly (~0.16-0.18 on prose,
# ~0.23-0.26 on code at row_cost=0.035) without over-pruning c1 drafts.
C1_DINKELBACH_ALPHA = 0.05
C1_DINKELBACH_RC_SCALE = 2.5
C1_DINKELBACH_RC_CAP = 0.25
C1_DINKELBACH_TAU_MAX = 0.38
C1_DINKELBACH_TAU_FLOOR = 0.14
_SPARK_V070_ADAPTIVE_VERIFICATION_OVERLAY = True
_SPARK_V080_SPEC_EWMA_OVERLAY = True
V070_C1_DINKELBACH_RC_SCALE_DEFAULT = 2.75
V070_C1_DINKELBACH_TAU_MIN_DEFAULT = 0.22
V070_C1_DINKELBACH_TAU_MAX_DEFAULT = 0.38
V070_C1_DINKELBACH_RC_CAP_DEFAULT = 0.35
V070_ROW_PRICE_BONUS_DEFAULT = 0.24
V070_ROW_PRICE_MIN_REQS = 2
V070_ROW_PRICE_MAX_REQS = 4
V080_BASE_DRAFT_STEPS = 5
V080_WIDE_DRAFT_STEPS = 7
V080_HIGH_CONC_CAP_FROM = 5


def _v070_env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _v070_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default
_ONLINE_COST_DECAY = 0.97
_ONLINE_COST_MIN_RC = 0.02
_ONLINE_COST_MAX_RC = 0.50


class OnlineStepCostModel:
    """Exponentially decayed weighted least-squares fit of ``step_s = a + s * rows``
    for single-rank expert-offload shapes, where NVMe miss latency dominates marginal
    verification row cost and varies across prompts (e.g. code vs prose).

    A concurrency-scaled prior of 2 pseudo-passes at ``x_bar +/- num_reqs``
    passing through the observed mean ``(x_bar, y_bar)`` with relative slope
    ``min(prior_row_cost, 0.18)`` keeps the fit well-conditioned before 2+
    distinct row counts arrive without introducing off-center leverage or
    fixed-intercept distortion at multi-request concurrencies (c2..c16).
    """

    def __init__(
        self,
        prior_row_cost: float,
        *,
        decay: float = _ONLINE_COST_DECAY,
        prior_base_s: float = 0.10,
        min_row_cost: float = _ONLINE_COST_MIN_RC,
        max_row_cost: float = _ONLINE_COST_MAX_RC,
    ) -> None:
        self.prior_row_cost = max(min_row_cost, min(max_row_cost, float(prior_row_cost)))
        self.decay = float(decay)
        self.prior_base_s = float(prior_base_s)
        self.min_row_cost = float(min_row_cost)
        self.max_row_cost = float(max_row_cost)
        self._rc_init = min(self.prior_row_cost, 0.18)
        # Per-concurrency running sufficient statistics: [w, wx, wxx, wy, wxy].
        self._stats: dict[int, list[float]] = {}
        self._last_t: float | None = None
        self._last_reqs: int = 0
        self._last_rows: int = 0
        self._last_pure_decode: bool = False

    def observe(
        self,
        *,
        now_s: float,
        num_reqs: int,
        rows: int,
        pure_decode: bool,
    ) -> None:
        if (
            self._last_t is not None
            and self._last_pure_decode
            and self._last_reqs > 0
            and self._last_rows > 0
        ):
            dt = float(now_s - self._last_t)
            if 0.005 <= dt <= 1.5:
                st = self._stats.get(self._last_reqs)
                if st is None:
                    st = [0.0, 0.0, 0.0, 0.0, 0.0]
                    self._stats[self._last_reqs] = st
                g = self.decay
                x = float(self._last_rows)
                st[0] = st[0] * g + 1.0
                st[1] = st[1] * g + x
                st[2] = st[2] * g + x * x
                st[3] = st[3] * g + dt
                st[4] = st[4] * g + x * dt
        self._last_t = float(now_s)
        self._last_reqs = int(num_reqs)
        self._last_rows = int(rows)
        self._last_pure_decode = bool(pure_decode)

    def row_cost(self, num_reqs: int) -> float:
        n = max(1, int(num_reqs))
        st = self._stats.get(n)
        if st is None or st[0] < 1.0:
            return self.prior_row_cost
        w = st[0]
        x_bar = st[1] / w
        y_bar = st[3] / w
        s_xx = max(0.0, st[2] - w * x_bar * x_bar)
        s_xy = st[4] - w * x_bar * y_bar
        rc_init = self._rc_init
        a0 = y_bar / (1.0 + rc_init * x_bar) if y_bar > 0.0 else self.prior_base_s
        s0 = a0 * rc_init
        p_xx = 2.0 * (float(n) ** 2)
        denom = s_xx + p_xx
        if denom <= 1e-9:
            return self.prior_row_cost
        s = (s_xy + p_xx * s0) / denom
        a = y_bar - s * x_bar
        if a <= 0.005 or s <= 0.0:
            return self.min_row_cost if s <= 0.0 else self.prior_row_cost
        rc = s / a
        return max(self.min_row_cost, min(self.max_row_cost, float(rc)))
CALIBRATED_STALE_FIRST_DRAFT_PRIOR = 0.60
_CALIBRATED_INIT_PROBS: tuple[float, ...] = (0.68, 0.55, 0.50, 0.48, 0.46)


def _wave_padded_rows(rows: np.ndarray, num_reqs: int) -> np.ndarray:
    """Round admitted draft counts up to full active-request waves."""
    r = np.asarray(rows, dtype=np.int64)
    if r.size == 0 or num_reqs <= 1:
        return r.astype(np.float64)
    base = int(r.reshape(-1)[0])
    drafts = np.maximum(r - base, 0)
    padded = base + ((drafts + num_reqs - 1) // num_reqs) * num_reqs
    return padded.astype(np.float64)


def resolve_adaptive_cudagraph_mode(
    mode: CUDAGraphMode, *, piecewise_capture_available: bool
) -> CUDAGraphMode:
    """Select a separate decode route for variable-length verification."""
    if not mode.has_full_cudagraphs():
        return mode
    if mode == CUDAGraphMode.FULL_DECODE_ONLY or not piecewise_capture_available:
        return CUDAGraphMode.FULL_DECODE_ONLY
    return CUDAGraphMode.FULL_AND_PIECEWISE


def preparation_tail_sizes(
    capture_sizes: Iterable[int], max_num_tokens: int
) -> tuple[int, ...]:
    """Exact eager token counts past the capture limit, warmed once at startup."""
    capture_sizes = tuple(capture_sizes)
    size = capture_sizes[-1] if capture_sizes else 0
    tail_sizes = set()
    if size:
        tail_sizes.add(min(size + size // 2, max_num_tokens))
        while size < max_num_tokens:
            size = min(size * 2, max_num_tokens)
            tail_sizes.add(size)
        tail_sizes -= set(capture_sizes)
    return tuple(sorted(tail_sizes))


class AdaptiveVerificationManager:
    def __init__(
        self,
        req_states: "RequestState",
        query_start_loc: torch.Tensor,
        num_bonus_tokens: int,
        max_total_logits: int,
        row_cost: float,
        planned_confidences: bool = False,
        num_draft_steps: int | None = None,
        *,
        tp_invariant_confidence: bool = False,
        calibrated_confidence: bool | Callable[[], bool] = False,
        single_req_calibrated_row_cost_scale: float = SINGLE_REQ_CALIBRATED_ROW_COST_SCALE,
        calibrated_high_row_cost_scale: float = CALIBRATED_HIGH_ROW_COST_SCALE,
        wide_row_cost_knee: int = WIDE_ROW_COST_KNEE,
        calibrated_wide_row_cost_scale: float = CALIBRATED_WIDE_ROW_COST_SCALE,
        c1_concave: bool = False,
        online_row_cost: bool = False,
        utility_dead_rows: bool = False,
        max_cudagraph_tokens: int = 0,
        copy_admitted_drafts_to_host: bool = False,
        pp_size: int = 1,
        dead_rows_tau: float | None = None,
        lite_dead_rows_tau: float | None = None,
    ):
        self.req_states = req_states
        self.num_speculative_steps = req_states.num_speculative_steps
        self.num_draft_steps = num_draft_steps or self.num_speculative_steps
        self.step_steps = self.num_speculative_steps
        device = req_states.device
        self._copy_stream = torch.cuda.Stream(device)

        self.num_bonus_tokens = num_bonus_tokens
        # Rejection sampling verifies logits in one contiguous chunk; the
        # chunked path indexes by scheduled (untrimmed) offsets and cannot
        # address the compacted layout, so the budget must fit one chunk.
        self._max_total_logits = max_total_logits
        # The cost of one more verification row as a fraction of a step's fixed
        # cost: a recipe constant, so the budget is a rule of the inputs, the same
        # on every build and boot, with nothing timed.
        self.row_cost = row_cost
        self.high_row_cost_knee = HIGH_ROW_COST_KNEE
        self.high_row_cost_scale = HIGH_ROW_COST_SCALE
        self.single_req_tile_spill_scale = SINGLE_REQ_TILE_SPILL_SCALE
        self.tp_invariant_confidence = tp_invariant_confidence
        self.calibrated_confidence = calibrated_confidence
        self.planned_confidences = bool(planned_confidences)
        self.single_req_calibrated_row_cost_scale = float(
            single_req_calibrated_row_cost_scale
        )
        self.calibrated_high_row_cost_scale = float(calibrated_high_row_cost_scale)
        self.wide_row_cost_knee = int(wide_row_cost_knee)
        self.calibrated_wide_row_cost_scale = float(calibrated_wide_row_cost_scale)
        self.c1_concave = bool(c1_concave)
        self._online_cost: OnlineStepCostModel | None = (
            OnlineStepCostModel(row_cost) if online_row_cost and row_cost > 0.0 else None
        )
        self.utility_dead_rows = bool(utility_dead_rows)
        self._pending_c1_obs: tuple[int, int, int, float, bool] | None = None
        self.max_cudagraph_tokens = int(max_cudagraph_tokens)
        self.pp_size = int(pp_size)
        self.dead_rows_tau = float(
            _DEAD_ROWS_TAU if dead_rows_tau is None else dead_rows_tau
        )
        self.lite_dead_rows_tau = (
            None if lite_dead_rows_tau is None else float(lite_dead_rows_tau)
        )
        self._lite_req_ids: set[str] | None = None
        self._has_admitted_drafts = False
        self._step_dead_rows_tau: float | None = None
        self._step_dead_rows_rc: float | None = None
        self._c1_dinkelbach_rate: float | None = None
        self._draft_depth_provider: Callable[[np.ndarray], np.ndarray] | None = None
        self._batch_max_query_len: int | None = None
        self._dead_row_cut = torch.empty(
            req_states.max_num_reqs, dtype=torch.int32, device=device
        )
        if self.dead_rows_tau > 0:
            logger.info(
                "DSpark dead verification rows below survival %.3g", self.dead_rows_tau
            )
        self.query_start_loc = query_start_loc
        self._batch_budget: tuple[dict[str, int], dict[str, int], int] | None = None
        max_num_reqs = req_states.max_num_reqs
        self._v080_ewma_meta_rows = 1 if self._v080_spec_ewma_enabled() else 0
        conf_total_rows = max_num_reqs + self._v080_ewma_meta_rows
        # Current per-slot confidences, and with copy drafts (planned_confidences)
        # the confidences a later step's budget reads: a copy's are those of the
        # proposal after the current one, whose rows the scheduler lays out from
        # the same copy state. One buffer, so one broadcast keeps both TP-wide.
        # Under SPARK_V080_SPEC_EWMA=1, one trailing metadata row carries Rank-0's
        # EWMA allow_wide snapshot inside the exact same tp_group.broadcast!
        self._confidence_buffer = torch.zeros(
            (1 + planned_confidences, conf_total_rows, self.num_speculative_steps),
            dtype=torch.float32,
            device=device,
        )
        self._confidence_probs = self._confidence_buffer[0, :max_num_reqs]
        self._planned_probs = self._confidence_buffer[-1, :max_num_reqs]
        self._ewma_ctrl_gpu_row = (
            self._confidence_buffer[-1, max_num_reqs]
            if self._v080_ewma_meta_rows > 0
            else None
        )
        self._ewma_ctrl_host_ring = (
            torch.zeros(
                (4, self.num_speculative_steps),
                dtype=torch.float32,
                pin_memory=device.type == "cuda",
            )
            if self._v080_ewma_meta_rows > 0
            else None
        )
        self._ewma_ctrl_ring_idx = 0
        if self._ewma_ctrl_gpu_row is not None and self.num_speculative_steps >= 2:
            self._ewma_ctrl_gpu_row[:2].fill_(1.0)
        self._v080_ewma_ctrl: Any = None
        self._v080_speculator_ref: Any = None
        self._realloc_ring_size = 4
        self._realloc_ring_idx = 0
        self._realloc_host_ring = torch.empty(
            (self._realloc_ring_size, 2 * max_num_reqs),
            dtype=torch.int32,
            pin_memory=device.type == "cuda",
        )
        self._realloc_host_np = self._realloc_host_ring.numpy()
        self._realloc_gpu_ring = torch.zeros(
            (self._realloc_ring_size, 2 * max_num_reqs),
            dtype=torch.int32,
            device=device,
        )
        self._batch_draft_capacity = self._realloc_gpu_ring[0, :max_num_reqs]
        self._num_non_draft_tokens = self._realloc_gpu_ring[
            0, max_num_reqs : 2 * max_num_reqs
        ]
        self._cu_num_logits = torch.empty_like(query_start_loc)
        self._copy_admitted_drafts_to_host = bool(copy_admitted_drafts_to_host)
        self.step_admitted_draft_tokens: AdmittedDraftCounts | None = None
        if self._copy_admitted_drafts_to_host:
            self._admitted_drafts_cpu = torch.empty(
                max_num_reqs,
                dtype=torch.int32,
                pin_memory=device.type == "cuda",
            )
            self._admitted_drafts_event = torch.cuda.Event(blocking=True)

        # Three D2H slots form a non-blocking ring so record_confidences never
        # stalls waiting for the previous step's DSpark copy; sync is deferred
        # to get_num_tokens(), after Step N-1 has already completed on GPU.
        self._stale_ring_size = 3
        self._stale_confidences = [
            CpuGpuBuffer(
                conf_total_rows,
                self.num_speculative_steps,
                dtype=torch.float32,
                device=device,
            )
            for _ in range(self._stale_ring_size)
        ]
        self._copy_events = [
            torch.cuda.Event(blocking=True) for _ in range(self._stale_ring_size)
        ]
        self._slot_in_flight = [False] * self._stale_ring_size
        self._slot_event_recorded = [False] * self._stale_ring_size
        self._slot_pending_resets: list[list[int]] = [
            [] for _ in range(self._stale_ring_size)
        ]
        self._pending_resets: list[int] = []
        # Generation- & step-qualified per-slot proposal-source metadata (0=NONE, 1=DSPARK, 2=COPY)
        self._internal_step_seq: int = 0
        self._slot_gen = np.ones(max_num_reqs, dtype=np.int64)
        self._slot_proposal_gen = np.zeros(max_num_reqs, dtype=np.int64)
        self._slot_proposal_source = np.zeros(max_num_reqs, dtype=np.int8)
        self._slot_proposal_step = np.zeros(max_num_reqs, dtype=np.int64)
        self._slot_last_model_step = np.zeros(max_num_reqs, dtype=np.int64)
        self._latest_prov_buf = CpuGpuBuffer(
            max_num_reqs, dtype=torch.float32, device=device
        )
        self._latest_prov_event = torch.cuda.Event(blocking=True)
        self._latest_prov_pending = False
        self._latest_prov_slots: list[int] = []
        self._latest_prov_gens: list[int] = []
        self._latest_prov_step: int = 0
        self._proposal_provenance_provider: (
            Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None
        ) = None
        # The new requests' confidence rows, set to 1 together (apply_staged_writes).
        self._new_rows: list[int] = []
        self._stale_idx = 0
        self._last_write_idx: int | None = None
        self._pending_sync_idx: int | None = None
        self._pp_calibrated_override: bool | None = None
        init_stale = self._initial_stale_values()
        for slot in self._stale_confidences:
            slot.np[:max_num_reqs] = init_stale
            if self._v080_ewma_meta_rows > 0:
                slot.np[max_num_reqs:] = 0.0
                if self.num_speculative_steps >= 2:
                    slot.np[max_num_reqs, :2] = 1.0

    def _ring_state(self) -> tuple[int, list[bool], list[list[int]]]:
        ring_len = len(self._stale_confidences)
        in_flight = getattr(self, "_slot_in_flight", None)
        if in_flight is None or len(in_flight) != ring_len:
            in_flight = [False] * ring_len
            self._slot_in_flight = in_flight
        slot_resets = getattr(self, "_slot_pending_resets", None)
        if slot_resets is None or len(slot_resets) != ring_len:
            slot_resets = [[] for _ in range(ring_len)]
            self._slot_pending_resets = slot_resets
        return ring_len, in_flight, slot_resets

    def _ensure_stale_synced(self) -> None:
        """Complete any deferred D2H copy for ``self._stale_idx`` before CPU
        budgeting reads it."""
        if getattr(self, "_pp_async_copy_pending", False):
            with gpu_sync_allowed():
                self._copy_events[self._stale_idx].synchronize()
            self._pp_async_copy_pending = False
            ev_rec = getattr(self, "_slot_event_recorded", None)
            if isinstance(ev_rec, list) and self._stale_idx < len(ev_rec):
                ev_rec[self._stale_idx] = False
        sync_idx = getattr(self, "_pending_sync_idx", None)
        if sync_idx is None:
            return
        self._pending_sync_idx = None
        ring_len, in_flight, slot_resets = self._ring_state()
        if sync_idx < ring_len:
            if in_flight[sync_idx]:
                with gpu_sync_allowed():
                    self._copy_events[sync_idx].synchronize()
                in_flight[sync_idx] = False
                ev_rec = getattr(self, "_slot_event_recorded", None)
                if isinstance(ev_rec, list) and sync_idx < len(ev_rec):
                    ev_rec[sync_idx] = False
            resets = slot_resets[sync_idx]
            legacy_resets = getattr(self, "_pending_resets", None)
            if resets or legacy_resets:
                init_val = self._initial_stale_values()
                if resets:
                    self._stale_confidences[sync_idx].np[resets] = init_val
                    resets.clear()
                if legacy_resets:
                    self._stale_confidences[sync_idx].np[legacy_resets] = init_val
                    legacy_resets.clear()

    def _initial_stale_values(self) -> np.ndarray:
        if self._is_calibrated():
            priors = _CALIBRATED_INIT_PROBS
            return np.array(
                [
                    priors[min(i, len(priors) - 1)]
                    for i in range(self.num_speculative_steps)
                ],
                dtype=np.float32,
            )
        return np.ones(self.num_speculative_steps, dtype=np.float32)

    def _ensure_proposal_provenance_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        max_reqs = int(self.req_states.max_num_reqs)
        s_gen = getattr(self, "_slot_gen", None)
        if s_gen is None or len(s_gen) != max_reqs:
            s_gen = np.ones(max_reqs, dtype=np.int64)
            self._slot_gen = s_gen
        p_gen = getattr(self, "_slot_proposal_gen", None)
        if p_gen is None or len(p_gen) != max_reqs:
            p_gen = np.zeros(max_reqs, dtype=np.int64)
            self._slot_proposal_gen = p_gen
        p_src = getattr(self, "_slot_proposal_source", None)
        if p_src is None or len(p_src) != max_reqs:
            p_src = np.zeros(max_reqs, dtype=np.int8)
            self._slot_proposal_source = p_src
        p_stp = getattr(self, "_slot_proposal_step", None)
        if p_stp is None or len(p_stp) != max_reqs:
            self._slot_proposal_step = np.zeros(max_reqs, dtype=np.int64)
        l_stp = getattr(self, "_slot_last_model_step", None)
        if l_stp is None or len(l_stp) != max_reqs:
            self._slot_last_model_step = np.zeros(max_reqs, dtype=np.int64)
        return s_gen, p_gen, p_src

    def _next_internal_step(self, explicit_step: int | None = None) -> int:
        cur = int(getattr(self, "_internal_step_seq", 0))
        if explicit_step is not None and int(explicit_step) > 0:
            nxt = int(explicit_step)
            if nxt > cur:
                self._internal_step_seq = nxt
            return nxt
        nxt = cur + 1
        self._internal_step_seq = nxt
        return nxt

    def note_step_without_proposal(
        self,
        slots: np.ndarray | list[int] | tuple[int, ...],
        *,
        step_id: int | None = None,
    ) -> None:
        """Advance ``_slot_last_model_step`` when a step runs without proposing drafts (e.g. skip_drafts)."""
        if not self._v080_spec_ewma_enabled():
            return
        self._ensure_proposal_provenance_arrays()
        eff_step = self._next_internal_step(step_id)
        max_reqs = int(self.req_states.max_num_reqs)
        slots_arr = np.atleast_1d(np.asarray(slots, dtype=np.int32))
        for raw_s in slots_arr.tolist():
            s_i = int(raw_s)
            if 0 <= s_i < max_reqs:
                self._slot_last_model_step[s_i] = eff_step

    def _sync_latest_proposal_provenance(self) -> None:
        if not self._v080_spec_ewma_enabled():
            return
        if not bool(getattr(self, "_latest_prov_pending", False)):
            return
        self._latest_prov_pending = False
        ev = getattr(self, "_latest_prov_event", None)
        buf = getattr(self, "_latest_prov_buf", None)
        if ev is not None:
            with gpu_sync_allowed():
                ev.synchronize()
        if buf is None:
            return
        s_gen, p_gen, p_src = self._ensure_proposal_provenance_arrays()
        p_stp = self._slot_proposal_step
        pend_slots = list(getattr(self, "_latest_prov_slots", ()) or ())
        pend_gens = list(getattr(self, "_latest_prov_gens", ()) or ())
        pend_step = int(getattr(self, "_latest_prov_step", 0) or 0)
        raw_np = buf.np
        max_reqs = int(self.req_states.max_num_reqs)
        for slot_i, exp_g in zip(pend_slots, pend_gens):
            if not (0 <= slot_i < max_reqs):
                continue
            if int(s_gen[slot_i]) != int(exp_g):
                continue
            if int(self._slot_last_model_step[slot_i]) > pend_step:
                continue
            val_f = float(raw_np[slot_i])
            code = 2 if val_f >= 1.5 else (1 if val_f >= 0.5 else 0)
            p_gen[slot_i] = int(exp_g) if code != 0 else 0
            p_src[slot_i] = code
            p_stp[slot_i] = pend_step if code != 0 else 0

    def get_slot_generation(self, req_idx: int) -> int:
        s_gen, _, _ = self._ensure_proposal_provenance_arrays()
        return int(s_gen[int(req_idx)])

    def record_proposal_provenance(
        self,
        slots: int | np.ndarray | list[int] | tuple[int, ...],
        sources: bool | int | str | np.ndarray | list[Any] | tuple[Any, ...],
        *,
        slot_gens: int | np.ndarray | list[int] | tuple[int, ...] | None = None,
        proposal_step: int | None = None,
    ) -> None:
        """Record explicit generation- & step-qualified proposal-source metadata (1=DSPARK, 2=COPY)."""
        s_gen, p_gen, p_src = self._ensure_proposal_provenance_arrays()
        p_stp = self._slot_proposal_step
        l_stp = self._slot_last_model_step
        eff_step = self._next_internal_step(proposal_step)
        slots_arr = np.atleast_1d(np.asarray(slots, dtype=np.int32))
        if slots_arr.size == 0:
            return
        if isinstance(sources, (bool, int, str)):
            src_list: list[Any] = [sources] * int(slots_arr.size)
        else:
            src_list = list(sources)
        if slot_gens is None:
            gens_arr: np.ndarray | None = None
        else:
            gens_arr = np.atleast_1d(np.asarray(slot_gens, dtype=np.int64))
        max_reqs = int(self.req_states.max_num_reqs)
        for i, raw_slot in enumerate(slots_arr.tolist()):
            slot_i = int(raw_slot)
            if not (0 <= slot_i < max_reqs) or i >= len(src_list):
                continue
            cur_g = int(s_gen[slot_i])
            if gens_arr is not None:
                exp_g = int(gens_arr[i if i < gens_arr.size else 0])
                if exp_g != cur_g:
                    continue
            val = src_list[i]
            if isinstance(val, (bool, np.bool_)):
                code = 2 if bool(val) else 1
            elif isinstance(val, (int, np.integer)):
                code = 2 if int(val) == 2 else (1 if int(val) == 1 else 0)
            elif isinstance(val, str):
                norm = val.strip().lower()
                code = (
                    2
                    if norm in ("copy", "copy_drafter", "cross_session_copy")
                    else (1 if norm in ("dspark", "draft") else 0)
                )
            else:
                code = 0
            l_stp[slot_i] = eff_step
            p_gen[slot_i] = cur_g if code != 0 else 0
            p_src[slot_i] = code
            p_stp[slot_i] = eff_step if code != 0 else 0

    def _stage_step_proposal_provenance(
        self,
        input_batch: Any,
        proposal_sources: Any,
        proposal_step: int | None,
        mid_prefill_set: set[int],
    ) -> None:
        if not self._v080_spec_ewma_enabled():
            return
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        if idx_np is None or len(idx_np) == 0:
            return
        s_gen, p_gen, p_src = self._ensure_proposal_provenance_arrays()
        p_stp = self._slot_proposal_step
        l_stp = self._slot_last_model_step
        eff_step = self._next_internal_step(proposal_step)
        max_reqs = int(self.req_states.max_num_reqs)
        slots_list = [int(s) for s in idx_np.tolist()]
        for s_i in slots_list:
            if 0 <= s_i < max_reqs:
                l_stp[s_i] = eff_step
                if s_i in mid_prefill_set:
                    p_gen[s_i] = 0
                    p_src[s_i] = 0
                    p_stp[s_i] = 0
        if proposal_sources is None:
            return

        # Device tensor path (production GPUModelRunner with CopyDrafter):
        if isinstance(proposal_sources, torch.Tensor):
            prov_buf = getattr(self, "_latest_prov_buf", None)
            prov_ev = getattr(self, "_latest_prov_event", None)
            if prov_buf is not None and getattr(proposal_sources, "is_cuda", False):
                if bool(getattr(self, "_latest_prov_pending", False)) and prov_ev is not None:
                    with gpu_sync_allowed():
                        prov_ev.synchronize()
                    self._latest_prov_pending = False
                src_f32 = proposal_sources.to(torch.float32)
                tp_grp = get_tp_group()
                if tp_grp.world_size > 1:
                    tp_grp.broadcast(src_f32, src=0)
                # Direct 1D index scatter on current_stream + async D2H on _copy_stream
                idx_dev = input_batch.idx_mapping
                cur_stream = torch.cuda.current_stream(self.req_states.device)
                if prov_ev is not None and hasattr(cur_stream, "wait_event"):
                    cur_stream.wait_event(prov_ev)
                if hasattr(prov_buf.gpu, "index_copy_"):
                    prov_buf.gpu.index_copy_(0, idx_dev.long(), src_f32)
                else:
                    for row_i, s_i in enumerate(slots_list):
                        if 0 <= s_i < max_reqs:
                            prov_buf.gpu[s_i] = src_f32[row_i]
                self._copy_stream.wait_stream(cur_stream)
                with stream(self._copy_stream, cur_stream):
                    prov_buf.cpu.copy_(prov_buf.gpu, non_blocking=True)
                    if prov_ev is not None:
                        prov_ev.record()
                valid_pairs = [
                    (s_i, int(s_gen[s_i]))
                    for s_i in slots_list
                    if 0 <= s_i < max_reqs and s_i not in mid_prefill_set
                ]
                self._latest_prov_slots = [p[0] for p in valid_pairs]
                self._latest_prov_gens = [p[1] for p in valid_pairs]
                self._latest_prov_step = eff_step
                self._latest_prov_pending = True
                return
            with gpu_sync_allowed():
                cpu_vals = proposal_sources.detach().cpu().numpy().tolist()
            active_slots = [s_i for s_i in slots_list if s_i not in mid_prefill_set]
            active_vals = [
                cpu_vals[i]
                for i, s_i in enumerate(slots_list)
                if s_i not in mid_prefill_set and i < len(cpu_vals)
            ]
            if active_slots:
                self.record_proposal_provenance(
                    active_slots, active_vals, proposal_step=eff_step
                )
            return

        # Host scalar / sequence path (e.g. DSpark-only without CopyDrafter or CPU tensors):
        if isinstance(proposal_sources, (bool, int, str)):
            active_slots = [
                s_i for s_i in slots_list if 0 <= s_i < max_reqs and s_i not in mid_prefill_set
            ]
            if active_slots:
                self.record_proposal_provenance(
                    active_slots, proposal_sources, proposal_step=eff_step
                )
        else:
            seq_vals = list(proposal_sources)
            a_slots = []
            a_vals = []
            for i, s_i in enumerate(slots_list):
                if 0 <= s_i < max_reqs and s_i not in mid_prefill_set and i < len(seq_vals):
                    a_slots.append(s_i)
                    a_vals.append(seq_vals[i])
            if a_slots:
                self.record_proposal_provenance(
                    a_slots, a_vals, proposal_step=eff_step
                )

    def add_request(self, req_idx: int) -> None:
        s_gen, p_gen, p_src = self._ensure_proposal_provenance_arrays()
        if 0 <= int(req_idx) < len(s_gen):
            s_gen[int(req_idx)] += 1
            p_gen[int(req_idx)] = 0
            p_src[int(req_idx)] = 0
            self._slot_proposal_step[int(req_idx)] = 0
            self._slot_last_model_step[int(req_idx)] = 0
        ring_len, in_flight, slot_resets = self._ring_state()
        init_val = self._initial_stale_values()
        for slot_i in range(ring_len):
            if in_flight[slot_i]:
                slot_resets[slot_i].append(req_idx)
            else:
                self._stale_confidences[slot_i].np[req_idx] = init_val
        self._pending_resets.append(req_idx)
        self._new_rows.append(req_idx)

    def apply_staged_writes(self) -> None:
        """Set the new requests' confidences to 1 in one launch."""
        if self._new_rows:
            rows = async_tensor_h2d(
                self._new_rows, dtype=torch.int64, device=self._confidence_probs.device
            )
            tilelang_inputs.fill_rows(rows, self._confidence_probs, 1.0)
            if self._confidence_buffer.shape[0] > 1:
                # Nothing of the slot's previous request reaches a later budget.
                tilelang_inputs.fill_rows(rows, self._planned_probs, 1.0)
            self._new_rows.clear()

    def warm_tail_shapes(
        self, run_dummy: Callable[..., object], capture_sizes: list[int]
    ) -> None:
        """Run each eager token count past the capture limit once, untimed, so its
        kernels compile before the first long prefill does."""
        max_num_tokens = self.req_states.max_num_batched_tokens
        for num_tokens in preparation_tail_sizes(capture_sizes, max_num_tokens):
            run_dummy(num_tokens=num_tokens)
            if torch.cuda.is_available():
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()

    def warmup_budget_kernel(self) -> None:
        self.load_draft_budget_kernels()

    def load_draft_budget_kernels(self) -> None:
        """Run the draft-budget selection once at its smallest and largest shapes,
        so its kernels are loaded at startup rather than on the first step that
        trims a budget."""
        device = self._confidence_probs.device
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        probs = torch.ones_like(self._confidence_probs)
        max_reqs = probs.shape[0]
        for steps in dict.fromkeys((num_draft_steps, self.num_speculative_steps)):
            step_probs = probs[:, :steps]
            for num_reqs, draft_budget in ((1, 1), (max_reqs, max_reqs * steps - 1)):
                if not 0 < draft_budget < num_reqs * steps:
                    continue
                capacities = torch.full(
                    (num_reqs,),
                    steps,
                    dtype=self._batch_draft_capacity.dtype,
                    device=device,
                )
                idx_mapping = torch.arange(num_reqs, dtype=torch.int64, device=device)
                tilelang_inputs.assign_draft_budget(
                    step_probs, idx_mapping, capacities, draft_budget, steps
                )
        torch.cuda.synchronize(device)

    def record_confidences(
        self,
        confidence_probs: torch.Tensor,
        input_batch: "InputBatch",
        planned: torch.Tensor | None = None,
        *,
        proposal_sources: Any = None,
        proposal_step: int | None = None,
    ) -> None:
        """Publish this step's raw confidences for the ranking kernel and start
        copying them to the CPU, where a later step's budget reads them; with
        copy drafts, ``planned`` holds what that budget reads instead."""
        ring_len, in_flight, slot_resets = self._ring_state()
        prev_write = getattr(self, "_last_write_idx", None)
        if prev_write is not None and prev_write < ring_len:
            # Promote the previous step's in-flight slot without stalling here;
            # get_num_tokens() will synchronize it after that step finishes.
            self._stale_idx = prev_write
            self._pending_sync_idx = prev_write
        write_idx = (self._stale_idx + 1) % ring_len
        ev_rec = getattr(self, "_slot_event_recorded", None)
        if not isinstance(ev_rec, list) or len(ev_rec) != ring_len:
            ev_rec = [False] * ring_len
            self._slot_event_recorded = ev_rec
        if in_flight[write_idx]:
            # Only triggered if record_confidences() ran ring_len times without
            # an intervening get_num_tokens() (e.g. warmup or synthetic loops).
            with gpu_sync_allowed():
                self._copy_events[write_idx].synchronize()
            in_flight[write_idx] = False
            ev_rec[write_idx] = False
        slot_resets[write_idx].clear()

        assert (planned is not None) == (self._confidence_buffer.shape[0] > 1)
        if planned is not None and confidence_probs.is_cuda:
            tilelang_inputs.scatter_rows_pair(
                input_batch.idx_mapping,
                confidence_probs,
                self._confidence_probs,
                planned,
                self._planned_probs,
            )
        else:
            tilelang_inputs.scatter_rows(
                input_batch.idx_mapping, confidence_probs, self._confidence_probs
            )
            if planned is not None:
                tilelang_inputs.scatter_rows(
                    input_batch.idx_mapping, planned, self._planned_probs
                )
        mid_prefill_set: set[int] = set()
        if getattr(input_batch, "has_prefill", False):
            # Requests still mid-prefill after this step have not reached the
            # end of their prompt; keep their confidences at 1 until their
            # final prefill chunk emits a real draft proposal.
            incomplete_prefill_np = (
                input_batch.num_computed_prefill_tokens_np
                + input_batch.num_scheduled_tokens
                < input_batch.prefill_len_np
            )
            if incomplete_prefill_np.any():
                mid_prefill_slots = input_batch.idx_mapping_np[
                    incomplete_prefill_np
                ].tolist()
                mid_prefill_set.update(int(s) for s in mid_prefill_slots)
                if self._v080_spec_ewma_enabled():
                    _, p_gen_mid, p_src_mid = self._ensure_proposal_provenance_arrays()
                    p_gen_mid[mid_prefill_slots] = 0
                    p_src_mid[mid_prefill_slots] = 0
                    self._slot_proposal_step[mid_prefill_slots] = 0
                if in_flight[self._stale_idx] and self.req_states.device.type == "cuda":
                    slot_resets[self._stale_idx].extend(mid_prefill_slots)
                else:
                    self._stale_confidences[self._stale_idx].np[mid_prefill_slots] = (
                        self._initial_stale_values()
                    )
                    if in_flight[self._stale_idx]:
                        slot_resets[self._stale_idx].extend(mid_prefill_slots)
                self._pending_resets.extend(mid_prefill_slots)
                self._new_rows.extend(mid_prefill_slots)
                self.apply_staged_writes()
        v080_ewma = self._v080_spec_ewma_enabled()
        if v080_ewma:
            self._stage_step_proposal_provenance(
                input_batch, proposal_sources, proposal_step, mid_prefill_set
            )
        # Replicated projections may differ through unordered floating-point
        # reductions unless both the TP group's reductions and the confidence
        # head are rank-invariant. Both CPU graph selection and GPU request
        # compaction must consume one TP-wide confidence snapshot.
        tp_group = get_tp_group()
        if (
            v080_ewma
            and self._ewma_ctrl_gpu_row is not None
            and self._ewma_ctrl_host_ring is not None
            and getattr(tp_group, "rank_in_group", 0) == 0
        ):
            ctrl = self._get_or_init_v080_ewma_controller()
            if ctrl is not None:
                h_idx = (self._ewma_ctrl_ring_idx + 1) % 4
                self._ewma_ctrl_ring_idx = h_idx
                packed = ctrl.encode_broadcast_row(self.num_speculative_steps)
                h_row = self._ewma_ctrl_host_ring[h_idx]
                for col_i, val_f in enumerate(packed[: self.num_speculative_steps]):
                    h_row[col_i] = float(val_f)
                self._ewma_ctrl_gpu_row.copy_(h_row, non_blocking=True)
        force_tp_bcast = (
            self._v070_adaptive_tau_enabled()
            or self._v070_row_price_enabled()
            or v080_ewma
        )
        if tp_group.world_size > 1 and (
            force_tp_bcast
            or not (
                getattr(self, "tp_invariant_confidence", False)
                and getattr(
                    getattr(tp_group, "device_communicator", None),
                    "rank_order_reduce_scatter",
                    False,
                )
            )
        ):
            tp_group.broadcast(self._confidence_buffer, src=0)
        write_slot = self._stale_confidences[write_idx]
        write_cpu = getattr(write_slot, "cpu", None)
        write_gpu = getattr(write_slot, "gpu", None)
        current_stream = torch.cuda.current_stream(self.req_states.device)
        total_rows = int(self._planned_probs.shape[0])
        active_slots = getattr(self.req_states, "req_id_to_index", None)
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        if (
            not v080_ewma
            and active_slots
            and idx_np is not None
            and len(idx_np) > 0
        ):
            copy_rows = min(
                max(max(active_slots.values()), int(idx_np.max())) + 1,
                total_rows,
            )
        else:
            copy_rows = int(self._confidence_buffer.shape[1])
        src_planned = self._confidence_buffer[-1, :copy_rows]
        # P0-6 Fix: NEVER let `_copy_stream` read directly from mutable `_confidence_buffer`
        # while the next step's `current_stream` can overwrite `_confidence_buffer` (`tp_group.broadcast`!).
        # Stage an immutable per-slot GPU snapshot into `write_slot.gpu[:copy_rows]` ON `current_stream`
        # (after stream-waiting on any prior `_copy_events[write_idx]`), then D2H from `write_slot.gpu`
        # to `write_cpu` on `_copy_stream`.
        if ev_rec[write_idx] and hasattr(current_stream, "wait_event"):
            current_stream.wait_event(self._copy_events[write_idx])
        if write_gpu is not None:
            write_gpu[:copy_rows].copy_(src_planned)
            self._copy_stream.wait_stream(current_stream)
            with stream(self._copy_stream, current_stream):
                if write_cpu is not None:
                    write_cpu[:copy_rows].copy_(
                        write_gpu[:copy_rows], non_blocking=True
                    )
                else:
                    write_slot.copy_to_cpu()
                self._copy_events[write_idx].record()
        elif write_cpu is not None:
            staged_gpu = src_planned.clone()
            self._copy_stream.wait_stream(current_stream)
            with stream(self._copy_stream, current_stream):
                write_cpu[:copy_rows].copy_(staged_gpu, non_blocking=True)
                self._copy_events[write_idx].record()
        in_flight[write_idx] = True
        ev_rec[write_idx] = True
        self._last_write_idx = write_idx

    def prepare_pp_confidences(
        self,
        confidence_probs: torch.Tensor,
        input_batch: "InputBatch",
        planned: torch.Tensor | None = None,
        *,
        proposal_sources: Any = None,
        proposal_step: int | None = None,
    ) -> tuple[torch.Tensor, bool]:
        """Prepare TP-agreed per-batch confidence slice (plus optional EWMA row) for lockstep PP broadcast."""
        planes = self._confidence_buffer.shape[0]
        assert (planned is not None) == (planes > 1)
        if planes > 1:
            assert planned is not None
            slice_buf = torch.stack(
                (confidence_probs.to(torch.float32), planned.to(torch.float32)), dim=0
            ).contiguous()
        else:
            slice_buf = confidence_probs.to(torch.float32).unsqueeze(0).contiguous()
        mid_prefill_set: set[int] = set()
        if getattr(input_batch, "has_prefill", False):
            incomplete_prefill_np = (
                input_batch.num_computed_prefill_tokens_np
                + input_batch.num_scheduled_tokens
                < input_batch.prefill_len_np
            )
            if incomplete_prefill_np.any():
                mid_prefill_slots = input_batch.idx_mapping_np[
                    incomplete_prefill_np
                ].tolist()
                mid_prefill_set.update(int(s) for s in mid_prefill_slots)
                if self._v080_spec_ewma_enabled():
                    _, p_gen_mid, p_src_mid = self._ensure_proposal_provenance_arrays()
                    p_gen_mid[mid_prefill_slots] = 0
                    p_src_mid[mid_prefill_slots] = 0
                    self._slot_proposal_step[mid_prefill_slots] = 0
                mid_idx = async_tensor_h2d(
                    np.flatnonzero(incomplete_prefill_np),
                    dtype=torch.int64,
                    device=slice_buf.device,
                )
                slice_buf[:, mid_idx, :] = 1.0
        if self._v080_spec_ewma_enabled():
            self._stage_step_proposal_provenance(
                input_batch, proposal_sources, proposal_step, mid_prefill_set
            )
        tp_group = get_tp_group()
        has_meta = int(getattr(self, "_v080_ewma_meta_rows", 0)) > 0
        if has_meta:
            meta_plane = torch.zeros(
                (planes, 1, self.num_speculative_steps),
                dtype=torch.float32,
                device=slice_buf.device,
            )
            if getattr(tp_group, "rank_in_group", 0) == 0:
                ctrl = self._get_or_init_v080_ewma_controller()
                if ctrl is not None:
                    packed = ctrl.encode_broadcast_row(self.num_speculative_steps)
                    if (
                        self._ewma_ctrl_host_ring is not None
                        and self._ewma_ctrl_gpu_row is not None
                    ):
                        h_idx = (self._ewma_ctrl_ring_idx + 1) % 4
                        self._ewma_ctrl_ring_idx = h_idx
                        h_row = self._ewma_ctrl_host_ring[h_idx]
                        for col_i, val_f in enumerate(
                            packed[: self.num_speculative_steps]
                        ):
                            h_row[col_i] = float(val_f)
                        meta_plane[-1, 0].copy_(h_row, non_blocking=True)
                    else:
                        meta_plane[-1, 0] = torch.tensor(
                            packed[: self.num_speculative_steps],
                            dtype=torch.float32,
                            device=slice_buf.device,
                        )
            slice_buf = torch.cat((slice_buf, meta_plane), dim=1).contiguous()
        force_tp_bcast = (
            self._v070_adaptive_tau_enabled()
            or self._v070_row_price_enabled()
            or self._v080_spec_ewma_enabled()
            or has_meta
        )
        if tp_group.world_size > 1 and (
            force_tp_bcast
            or not (
                getattr(self, "tp_invariant_confidence", False)
                and getattr(
                    getattr(tp_group, "device_communicator", None),
                    "rank_order_reduce_scatter",
                    False,
                )
            )
        ):
            tp_group.broadcast(slice_buf, src=0)
        calibrated = getattr(self, "calibrated_confidence", False)
        is_cal = bool(calibrated()) if callable(calibrated) else bool(calibrated)
        return slice_buf, is_cal

    def apply_pp_confidences(
        self,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        conf_slice: torch.Tensor,
        is_calibrated_tensor: torch.Tensor,
    ) -> None:
        """Apply broadcasted PP confidences (and any trailing EWMA row) identically on every PP stage."""
        batch_rows = int(idx_mapping.shape[0])
        batch_slice = conf_slice[:, :batch_rows, :]
        has_meta_in_slice = (
            int(conf_slice.shape[1]) > batch_rows
            and int(getattr(self, "_v080_ewma_meta_rows", 0)) > 0
        )
        if idx_mapping.is_cuda:
            tilelang_inputs.scatter_rows(
                idx_mapping, batch_slice[0], self._confidence_probs
            )
            if self._confidence_buffer.shape[0] > 1:
                tilelang_inputs.scatter_rows(
                    idx_mapping, batch_slice[-1], self._planned_probs
                )
        else:
            idx_long = idx_mapping.long()
            self._confidence_probs.index_copy_(0, idx_long, batch_slice[0])
            if self._confidence_buffer.shape[0] > 1:
                self._planned_probs.index_copy_(0, idx_long, batch_slice[-1])
        if has_meta_in_slice and self._ewma_ctrl_gpu_row is not None:
            self._ewma_ctrl_gpu_row.copy_(conf_slice[-1, batch_rows])
        if getattr(self, "_pp_calibrated_override", None) is None:
            with gpu_sync_allowed():
                self._pp_calibrated_override = bool(int(is_calibrated_tensor.item()))
        if idx_mapping.is_cuda and getattr(self, "_copy_stream", None) is not None:
            write_idx = 1 - self._stale_idx
            write_slot = self._stale_confidences[write_idx]
            copy_rows = min(
                int(self._confidence_buffer.shape[1]),
                int(write_slot.cpu.shape[0]),
            )
            current_stream = torch.cuda.current_stream(self.req_states.device)
            ev_rec = getattr(self, "_slot_event_recorded", None)
            if (
                isinstance(ev_rec, list)
                and write_idx < len(ev_rec)
                and ev_rec[write_idx]
                and hasattr(current_stream, "wait_event")
            ):
                current_stream.wait_event(self._copy_events[write_idx])
            write_gpu = getattr(write_slot, "gpu", None)
            src_all = self._confidence_buffer[-1, :copy_rows]
            if write_gpu is not None:
                write_gpu[:copy_rows].copy_(src_all)
                self._copy_stream.wait_stream(current_stream)
                with torch.cuda.stream(self._copy_stream):
                    write_slot.cpu[:copy_rows].copy_(
                        write_gpu[:copy_rows], non_blocking=True
                    )
                    self._copy_events[write_idx].record(self._copy_stream)
            else:
                staged_pp = src_all.clone()
                self._copy_stream.wait_stream(current_stream)
                with torch.cuda.stream(self._copy_stream):
                    write_slot.cpu[:copy_rows].copy_(staged_pp, non_blocking=True)
                    self._copy_events[write_idx].record(self._copy_stream)
            if isinstance(ev_rec, list) and write_idx < len(ev_rec):
                ev_rec[write_idx] = True
            self._stale_idx = write_idx
            self._pp_async_copy_pending = True
        else:
            with gpu_sync_allowed():
                planned_np = batch_slice[-1].detach().cpu().numpy()
                meta_np = (
                    conf_slice[-1, batch_rows].detach().cpu().numpy()
                    if has_meta_in_slice
                    else None
                )
            self._stale_confidences[self._stale_idx].np[idx_mapping_np] = planned_np
            if meta_np is not None:
                meta_row_idx = int(self.req_states.max_num_reqs)
                if meta_row_idx < self._stale_confidences[self._stale_idx].np.shape[0]:
                    self._stale_confidences[self._stale_idx].np[meta_row_idx] = meta_np

    def _is_calibrated(self) -> bool:
        override = getattr(self, "_pp_calibrated_override", None)
        if override is not None:
            return override
        calibrated = getattr(self, "calibrated_confidence", False)
        if callable(calibrated):
            return bool(calibrated())
        return bool(calibrated)

    def _v070_adaptive_tau_enabled(self) -> bool:
        override = getattr(self, "_v070_adaptive_tau", None)
        if override is not None:
            return bool(override)
        return _v070_env_bool("SPARK_V070_ADAPTIVE_TAU", False)

    def _v070_row_price_enabled(self) -> bool:
        override = getattr(self, "_v070_row_price", None)
        if override is not None:
            return bool(override)
        return _v070_env_bool("SPARK_V070_ROW_PRICE", False)

    def _v080_spec_ewma_enabled(self) -> bool:
        if int(getattr(self, "pp_size", 1) or 1) > 1:
            return False
        override = getattr(self, "_v080_spec_ewma", None)
        if override is not None:
            return bool(override)
        return _v070_env_bool("SPARK_V080_SPEC_EWMA", False)

    def _get_or_init_v080_ewma_controller(self) -> Any:
        ctrl = getattr(self, "_v080_ewma_ctrl", None)
        if ctrl is not None:
            return ctrl
        cls_ctrl = getattr(type(self), "_v080_spec_ewma_controller", None)
        if cls_ctrl is not None:
            self._v080_ewma_ctrl = cls_ctrl
            return cls_ctrl
        try:
            from spark_ds41_trellismx.v080_online_spec_controller import (
                get_online_spec_ewma_controller,
            )

            ctrl = get_online_spec_ewma_controller()
            self._v080_ewma_ctrl = ctrl
            return ctrl
        except Exception:
            return None

    def _calibrated_row_cost(self, *, num_reqs: int = 1) -> float:
        if not (self.row_cost > 0.0 and self._is_calibrated()):
            return self.row_cost
        online = getattr(self, "_online_cost", None)
        if online is not None:
            return online.row_cost(max(1, int(num_reqs)))
        if num_reqs <= 1:
            c1_scale = float(
                getattr(
                    self,
                    "single_req_calibrated_row_cost_scale",
                    SINGLE_REQ_CALIBRATED_ROW_COST_SCALE,
                )
            )
            return self.row_cost * c1_scale
        if (
            self._v070_row_price_enabled()
            and V070_ROW_PRICE_MIN_REQS <= int(num_reqs) <= V070_ROW_PRICE_MAX_REQS
        ):
            l2_bonus = float(
                getattr(
                    self,
                    "v070_row_price_bonus",
                    _v070_env_float(
                        "SPARK_V070_ROW_PRICE_BONUS", V070_ROW_PRICE_BONUS_DEFAULT
                    ),
                )
            )
            return self.row_cost * (1.0 + l2_bonus / float(num_reqs))
        l2_bonus = float(
            getattr(
                self,
                "small_batch_l2_row_cost_bonus",
                SMALL_BATCH_L2_ROW_COST_BONUS,
            )
        )
        req_scale = (
            1.0 + l2_bonus / float(num_reqs)
            if num_reqs < SMALL_BATCH_COALESCE_REQS
            else 1.0
        )
        return self.row_cost * req_scale

    def _c1_calibrated_row_cost(self, *, num_reqs: int = 1, max_rows: int = 0) -> float:
        del max_rows
        return self._calibrated_row_cost(num_reqs=num_reqs)

    def _step_cost(
        self, rows: np.ndarray, *, num_sampling_requests: int = 1
    ) -> np.ndarray:
        """Relative verification step cost with Tensor Core MMA and MoE knees.

        With calibrated confidences, prices each base-block / post-knee region
        continuously without discontinuities across batch sizes or TP ranks.
        """
        knee = getattr(self, "high_row_cost_knee", HIGH_ROW_COST_KNEE)
        if self._is_calibrated() and self.row_cost > 0.0:
            if num_sampling_requests <= 1:
                base_block = int(
                    getattr(self, "num_bonus_tokens", 1)
                    + getattr(
                        self,
                        "num_draft_steps",
                        getattr(self, "num_speculative_steps", 5),
                    )
                )
                c1_rc = self._calibrated_row_cost(num_reqs=1)
                spill = float(
                    getattr(
                        self,
                        "single_req_tile_spill_scale",
                        SINGLE_REQ_TILE_SPILL_SCALE,
                    )
                )
                r1 = np.minimum(rows, base_block)
                if knee > base_block:
                    if getattr(self, "c1_concave", False):
                        hi_scale = float(
                            getattr(
                                self,
                                "calibrated_high_row_cost_scale",
                                CALIBRATED_HIGH_ROW_COST_SCALE,
                            )
                        )
                        wide_knee = int(
                            getattr(self, "wide_row_cost_knee", WIDE_ROW_COST_KNEE)
                        )
                        wide_scale = float(
                            getattr(
                                self,
                                "calibrated_wide_row_cost_scale",
                                CALIBRATED_WIDE_ROW_COST_SCALE,
                            )
                        )
                        r2 = np.maximum(np.minimum(rows, knee) - base_block, 0)
                        if wide_knee > knee:
                            r3 = np.maximum(np.minimum(rows, wide_knee) - knee, 0)
                            r4 = np.maximum(rows - wide_knee, 0)
                            return (
                                1.0
                                + c1_rc * r1
                                + self.row_cost * r2
                                + (self.row_cost * hi_scale) * r3
                                + (self.row_cost * wide_scale) * r4
                            )
                        r3 = np.maximum(rows - knee, 0)
                        return (
                            1.0
                            + c1_rc * r1
                            + self.row_cost * r2
                            + (self.row_cost * hi_scale) * r3
                        )
                    r2 = np.maximum(np.minimum(rows, knee) - base_block, 0)
                    r3 = np.maximum(rows - knee, 0)
                    return 1.0 + c1_rc * r1 + self.row_cost * r2 + (c1_rc * spill) * r3
                return (
                    1.0
                    + c1_rc * r1
                    + (c1_rc * spill) * np.maximum(rows - base_block, 0)
                )
            eff_rc = self._calibrated_row_cost(num_reqs=num_sampling_requests)
            custom_hi = getattr(self, "high_row_cost_scale", HIGH_ROW_COST_SCALE)
            if custom_hi != HIGH_ROW_COST_SCALE:
                hi_scale = float(custom_hi)
            else:
                hi_scale = float(
                    getattr(
                        self,
                        "calibrated_high_row_cost_scale",
                        CALIBRATED_HIGH_ROW_COST_SCALE,
                    )
                )
            wide_knee = int(getattr(self, "wide_row_cost_knee", WIDE_ROW_COST_KNEE))
            wide_scale = float(
                getattr(
                    self,
                    "calibrated_wide_row_cost_scale",
                    CALIBRATED_WIDE_ROW_COST_SCALE,
                )
            )
            tile_share = float(
                getattr(self, "calibrated_tile_cost_share", CALIBRATED_TILE_COST_SHARE)
            )
            eff_knee = (
                min(int(knee), 2 * int(num_sampling_requests))
                if (
                    knee > 0
                    and self._v070_row_price_enabled()
                    and V070_ROW_PRICE_MIN_REQS
                    <= int(num_sampling_requests)
                    <= V070_ROW_PRICE_MAX_REQS
                )
                else knee
            )
            if eff_knee > 0:

                def _piecewise(x: np.ndarray) -> np.ndarray:
                    r1 = np.minimum(x, eff_knee)
                    if wide_knee > eff_knee:
                        r2 = np.maximum(np.minimum(x, wide_knee) - eff_knee, 0)
                        r3 = np.maximum(x - wide_knee, 0)
                        return r1 + hi_scale * r2 + wide_scale * r3
                    return r1 + hi_scale * np.maximum(x - eff_knee, 0)

                rows_f64 = np.asarray(rows, dtype=np.float64)
                effective_rows = (1.0 - tile_share) * _piecewise(rows_f64)
                if tile_share > 0.0:
                    effective_rows = effective_rows + tile_share * _piecewise(
                        _wave_padded_rows(rows, int(num_sampling_requests))
                    )
            else:
                effective_rows = rows
            return 1.0 + eff_rc * effective_rows

        if num_sampling_requests <= 1:
            scale = getattr(
                self,
                "single_req_tile_spill_scale",
                SINGLE_REQ_TILE_SPILL_SCALE,
            )
        else:
            scale = getattr(self, "high_row_cost_scale", HIGH_ROW_COST_SCALE)
        if knee > 0 and scale != 1.0:
            effective_rows = np.minimum(rows, knee) + scale * np.maximum(
                rows - knee, 0
            )
        else:
            effective_rows = rows
        return 1.0 + self.row_cost * effective_rows

    def effective_dead_rows_tau(self, num_reqs: int = 1) -> float:
        """Survival threshold for dead-row pruning on host and device."""
        tau = float(getattr(self, "dead_rows_tau", 0.0))
        if tau <= 0.0:
            return 0.0
        if self._is_calibrated() and self.row_cost > 0.0:
            eff_row_cost = self._calibrated_row_cost(num_reqs=num_reqs)
            return min(tau, 2.0 * eff_row_cost / (1.0 + 3.0 * eff_row_cost))
        return tau

    def _c1_dinkelbach_tau(self, stale_row: np.ndarray, base_tau: float) -> float:
        """Deterministic TP-invariant Dinkelbach survival cut for c1 DSpark steps.

        Computes tau = R_ema * rc_dk using only TP-broadcast stale confidences
        (zero wall-clock timing, bitwise identical on every TP rank). Adapts
        automatically across workloads (~0.22 on prose, ~0.32 on code) while
        staying strictly within [tau_floor, C1_DINKELBACH_TAU_MAX].
        """
        eff_rc = self._calibrated_row_cost(num_reqs=1)
        if self._v070_adaptive_tau_enabled():
            rc_scale = float(
                getattr(
                    self,
                    "v070_c1_dinkelbach_rc_scale",
                    _v070_env_float(
                        "SPARK_V070_C1_DINKELBACH_RC_SCALE",
                        V070_C1_DINKELBACH_RC_SCALE_DEFAULT,
                    ),
                )
            )
            tau_min = float(
                getattr(
                    self,
                    "v070_c1_dinkelbach_tau_min",
                    _v070_env_float(
                        "SPARK_V070_C1_DINKELBACH_TAU_MIN",
                        V070_C1_DINKELBACH_TAU_MIN_DEFAULT,
                    ),
                )
            )
            tau_max = float(
                getattr(
                    self,
                    "v070_c1_dinkelbach_tau_max",
                    _v070_env_float(
                        "SPARK_V070_C1_DINKELBACH_TAU_MAX",
                        V070_C1_DINKELBACH_TAU_MAX_DEFAULT,
                    ),
                )
            )
            rc_cap = float(
                getattr(
                    self,
                    "v070_c1_dinkelbach_rc_cap",
                    _v070_env_float(
                        "SPARK_V070_C1_DINKELBACH_RC_CAP",
                        V070_C1_DINKELBACH_RC_CAP_DEFAULT,
                    ),
                )
            )
            if tau_max < tau_min:
                tau_max = tau_min
            rc_dk = min(rc_cap, max(eff_rc, rc_scale * float(self.row_cost)))
            rate = getattr(self, "_c1_dinkelbach_rate", None)
            if rate is None:
                rate = 2.0 / (1.0 + 3.0 * rc_dk)
            tau_floor = min(tau_max, max(tau_min, float(base_tau)))
            tau_now = min(tau_max, max(tau_floor, float(rate) * rc_dk))
        else:
            rc_dk = min(
                C1_DINKELBACH_RC_CAP,
                max(eff_rc, C1_DINKELBACH_RC_SCALE * float(self.row_cost)),
            )
            rate = getattr(self, "_c1_dinkelbach_rate", None)
            if rate is None:
                rate = 2.0 / (1.0 + 3.0 * rc_dk)
            tau_floor = min(base_tau, C1_DINKELBACH_TAU_FLOOR)
            tau_now = min(C1_DINKELBACH_TAU_MAX, max(tau_floor, rate * rc_dk))
        if stale_row.size > 0:
            surv = np.cumprod(stale_row.astype(np.float64, copy=False))
            live = int(np.count_nonzero(surv >= tau_now))
            exp_k = 1.0 + float(surv[:live].sum())
            exp_c = 1.0 + rc_dk * (live + 1.0)
            rate = (1.0 - C1_DINKELBACH_ALPHA) * rate + C1_DINKELBACH_ALPHA * (
                exp_k / exp_c
            )
            self._c1_dinkelbach_rate = float(rate)
        return float(tau_now)

    def get_num_tokens(
        self,
        num_tokens_per_req: dict[str, int],
        draft_tokens: dict[str, list[int]],
        *,
        proposal_provenance: dict[str, tuple[int, Any] | tuple[int, int, Any]] | None = None,
        verification_step: int | None = None,
    ) -> int:
        """Token count once the draft budget is trimmed to fit.

        The budget maximises expected tokens per unit of step cost: the step's
        sampling requests plus the survival probabilities of the admitted draft
        slots (best first), over ``1 + row_cost * rows``, where ``rows`` counts
        the step's non-draft rows and admitted draft rows; within the one-chunk
        logits limit. Stashes it in ``_batch_budget`` for the compaction and
        reallocation that follow in the same step.
        """
        req_ids = list(num_tokens_per_req)
        num_reqs = len(req_ids)
        scheduled_tokens = np.fromiter(
            num_tokens_per_req.values(), dtype=np.int32, count=num_reqs
        )
        scheduled_drafts = np.fromiter(
            (len(draft_tokens.get(req_id, ())) for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_non_draft_tokens = scheduled_tokens - scheduled_drafts
        slots = np.fromiter(
            (self.req_states.req_id_to_index[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=len(req_ids),
        )
        # The scheduler's drafts, not a rank's own view of the latest proposal:
        # the budget reads only what every rank holds alike (these and the
        # confidence snapshot), so every rank lays out the same step (#852).
        # When dynamic DSpark draft depth (5 <-> 7) is active, every TP rank
        # proposed the exact same depth on the previous step, so capping
        # DSpark requests to that TP-identical depth avoids running wider
        # target graphs on base-depth (5-draft) steps.
        self._ensure_stale_synced()
        v080_ewma_on = self._v080_spec_ewma_enabled()
        if v080_ewma_on:
            self._sync_latest_proposal_provenance()
        stale_ring_np = self._stale_confidences[self._stale_idx].np
        bcast_allow_c1 = True
        bcast_allow_c2 = True
        if v080_ewma_on and getattr(self, "_v080_ewma_meta_rows", 0) > 0:
            meta_row_idx = int(self.req_states.max_num_reqs)
            if meta_row_idx < stale_ring_np.shape[0] and stale_ring_np.shape[1] >= 2:
                m_row = stale_ring_np[meta_row_idx]
                bcast_allow_c1 = bool(not np.isnan(m_row[0]) and float(m_row[0]) >= 0.5)
                bcast_allow_c2 = bool(not np.isnan(m_row[1]) and float(m_row[1]) >= 0.5)
                spec_owner = getattr(
                    getattr(self, "_draft_depth_provider", None), "__self__", None
                )
                if spec_owner is not None:
                    setattr(spec_owner, "_v080_broadcast_ewma_row", m_row.tolist())

        eligible_drafts = scheduled_drafts
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        depth_provider = getattr(self, "_draft_depth_provider", None)
        slot_depths_arr: np.ndarray | None = None
        if callable(depth_provider) and num_reqs > 0:
            cand_depths = np.asarray(depth_provider(slots), dtype=np.int32)
            if cand_depths.shape == (num_reqs,):
                slot_depths_arr = cand_depths

        # P1-8 Fix (#553/#558): Gate ALL provenance processing & 0.95 confidence
        # replacement strictly behind `v080_ewma_on` so `SPARK_V080_SPEC_EWMA=0`
        # preserves exact `8cea148` verification scheduling (e.g. 6 vs 7 tokens)!
        is_copy_run = np.zeros(num_reqs, dtype=bool)
        if v080_ewma_on and num_reqs > 0:
            s_gen_all, p_gen_all, p_src_all = self._ensure_proposal_provenance_arrays()
            p_step_all = self._slot_proposal_step
            last_step_all = self._slot_last_model_step
            cur_gens = s_gen_all[slots]
            cur_p_steps = p_step_all[slots]
            cur_last_steps = last_step_all[slots]
            step_fresh = (cur_p_steps > 0) & (cur_p_steps == cur_last_steps)
            if verification_step is not None and int(verification_step) > 0:
                step_fresh = step_fresh & (cur_p_steps < int(verification_step))
            prov_valid = (
                (p_gen_all[slots] == cur_gens)
                & (p_src_all[slots] != 0)
                & step_fresh
            )
            prov_is_copy = prov_valid & (p_src_all[slots] == 2)

            prov_fn = getattr(self, "_proposal_provenance_provider", None)
            if callable(prov_fn):
                cb_out = prov_fn(slots, cur_gens)
                if len(cb_out) == 3:
                    cb_sources, cb_gens, cb_steps = cb_out
                    cb_steps_arr = np.asarray(cb_steps, dtype=np.int64)
                    cb_step_ok = cb_steps_arr > 0
                    if verification_step is not None and int(verification_step) > 0:
                        cb_step_ok = cb_step_ok & (cb_steps_arr < int(verification_step))
                else:
                    cb_sources, cb_gens = cb_out
                    cb_step_ok = np.ones(num_reqs, dtype=bool)
                cb_gens_arr = np.asarray(cb_gens, dtype=np.int64)
                cb_src_arr = np.asarray(cb_sources)
                if cb_gens_arr.shape == (num_reqs,) and cb_src_arr.shape == (num_reqs,):
                    gen_ok = (cb_gens_arr == cur_gens) & cb_step_ok
                    if cb_src_arr.dtype == np.bool_:
                        prov_valid = np.where(gen_ok, True, prov_valid)
                        prov_is_copy = np.where(gen_ok, cb_src_arr, prov_is_copy)
                    else:
                        cb_codes = cb_src_arr.astype(np.int8, copy=False)
                        known = gen_ok & (cb_codes != 0)
                        prov_valid = np.where(known, True, prov_valid)
                        prov_is_copy = np.where(known, cb_codes == 2, prov_is_copy)

            if proposal_provenance:
                for i, rid in enumerate(req_ids):
                    if rid not in proposal_provenance:
                        continue
                    prov_entry = proposal_provenance[rid]
                    if len(prov_entry) == 3:
                        exp_g, exp_step, raw_src = prov_entry
                        step_ok_i = int(exp_step) > 0 and (
                            verification_step is None
                            or int(verification_step) <= 0
                            or int(exp_step) < int(verification_step)
                        )
                    else:
                        exp_g, raw_src = prov_entry
                        step_ok_i = True
                    if int(exp_g) != int(cur_gens[i]) or not step_ok_i:
                        # Generation or step mismatch: reject stale provenance!
                        prov_valid[i] = True
                        prov_is_copy[i] = False
                        continue
                    if isinstance(raw_src, (bool, np.bool_)):
                        code_i = 2 if bool(raw_src) else 1
                    elif isinstance(raw_src, (int, np.integer)):
                        code_i = 2 if int(raw_src) == 2 else (1 if int(raw_src) == 1 else 0)
                    elif isinstance(raw_src, str):
                        norm_s = raw_src.strip().lower()
                        code_i = (
                            2
                            if norm_s in ("copy", "copy_drafter", "cross_session_copy")
                            else (1 if norm_s in ("dspark", "draft") else 0)
                        )
                    else:
                        code_i = 0
                    if code_i != 0:
                        prov_valid[i] = True
                        prov_is_copy[i] = code_i == 2

            is_copy_run = (scheduled_drafts > 0) & np.where(
                prov_valid,
                prov_is_copy,
                scheduled_drafts > num_draft_steps,
            )

        if v080_ewma_on and num_reqs > 0:
            base_q = min(int(V080_BASE_DRAFT_STEPS), int(num_draft_steps))
            eff_slot_depths = (
                slot_depths_arr
                if slot_depths_arr is not None
                else np.full(num_reqs, int(num_draft_steps), dtype=np.int32)
            )
            dspark_only = (scheduled_drafts > 0) & ~is_copy_run
            if np.any(dspark_only):
                allow_wide_step = (
                    (bcast_allow_c1 if num_reqs == 1 else bcast_allow_c2)
                    if num_reqs <= 2
                    else False
                )
                max_dspark = np.maximum(eff_slot_depths, 0)
                if num_reqs >= V080_HIGH_CONC_CAP_FROM or not allow_wide_step:
                    max_dspark = np.minimum(max_dspark, base_q)
                eligible_drafts = scheduled_drafts.copy()
                eligible_drafts[dspark_only] = np.minimum(
                    scheduled_drafts[dspark_only],
                    max_dspark[dspark_only],
                )
        elif slot_depths_arr is not None:
            dspark_sched = (
                (scheduled_drafts > 0)
                & ~is_copy_run
                & (scheduled_drafts <= num_draft_steps)
            )
            if np.any(dspark_sched):
                eligible_drafts = scheduled_drafts.copy()
                eligible_drafts[dspark_sched] = np.minimum(
                    scheduled_drafts[dspark_sched],
                    np.maximum(slot_depths_arr[dspark_sched], 0),
                )
        step_steps = (
            num_draft_steps
            if int(eligible_drafts.max(initial=0)) <= num_draft_steps
            else self.num_speculative_steps
        )
        max_draft_budget = min(
            int(eligible_drafts.sum()),
            max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),
        )
        max_cg = int(getattr(self, "max_cudagraph_tokens", 0))
        non_draft_total = int(num_non_draft_tokens.sum())
        max_non_draft = int(num_non_draft_tokens.max(initial=0))
        if (
            max_cg > 0
            and num_reqs > 0
            and max_non_draft <= self.num_bonus_tokens
            and non_draft_total <= max_cg
        ):
            # Keep pure-decode verification (e.g. concurrent CopyDrafter bursts)
            # within max_cudagraph_capture_size instead of spilling to eager.
            max_draft_budget = min(max_draft_budget, max_cg - non_draft_total)
        num_drafts_per_req = {
            req_id: int(num_drafts)
            for req_id, num_drafts in zip(req_ids, eligible_drafts, strict=True)
        }
        num_non_draft_tokens_per_req = {
            req_id: int(num_tokens)
            for req_id, num_tokens in zip(req_ids, num_non_draft_tokens, strict=True)
        }
        num_sampling_requests = np.count_nonzero(
            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
            >= self.req_states.prefill_len.np[slots]
        )
        verifying_mask = eligible_drafts > 0
        num_verification_reqs = int(np.count_nonzero(verifying_mask))
        eff_reqs = num_verification_reqs if num_verification_reqs > 0 else num_reqs
        if getattr(self, "pp_size", 1) > 1:
            eff_reqs = max(eff_reqs, len(self.req_states.req_id_to_index))
        tau = self.effective_dead_rows_tau(num_reqs=eff_reqs)
        lite_ids = getattr(self, "_lite_req_ids", None)
        raw_lite_tau = getattr(self, "lite_dead_rows_tau", None)
        lite_tau = float(raw_lite_tau) if raw_lite_tau is not None else 0.0
        req_is_lite = (
            np.array([rid in lite_ids for rid in req_ids], dtype=bool)
            if (lite_ids and lite_tau > tau)
            else None
        )
        all_verifying_lite = bool(
            req_is_lite is not None
            and num_verification_reqs > 0
            and np.all(req_is_lite[verifying_mask])
        )
        step_base_tau = max(tau, lite_tau) if all_verifying_lite else tau
        idle = getattr(self, "_steps_without_drafts", 0)
        dspark_verifying = (
            verifying_mask & ~is_copy_run & (eligible_drafts <= num_draft_steps)
        )
        stale_confidences = stale_ring_np[
            slots, :step_steps
        ]
        if (
            num_reqs == 1
            and self._is_calibrated()
            and step_base_tau > 0.0
            and int(eligible_drafts.max(initial=0)) <= num_draft_steps
            and int(num_sampling_requests) > 0
        ):
            # All <=num_draft_steps DSpark slots fit in the single 16-row Tensor Core tile;
            # let device DeadRows prune on current-step confidences rather than
            # intersecting against 1-step-stale host confidences (p_k^2).
            draft_budget = max_draft_budget
            if (
                getattr(self, "utility_dead_rows", False)
                and self.row_cost > 0.0
                and not all_verifying_lite
            ):
                self._step_dead_rows_rc = float(self._calibrated_row_cost(num_reqs=1))
                self._step_dead_rows_tau = None
            elif (
                self._v070_adaptive_tau_enabled()
                and self.row_cost > 0.0
                and not all_verifying_lite
            ):
                self._step_dead_rows_rc = None
                stale_row = (
                    stale_confidences[0]
                    if stale_confidences.shape[0] > 0
                    else np.empty((0,), dtype=np.float64)
                )
                self._step_dead_rows_tau = self._c1_dinkelbach_tau(
                    stale_row, step_base_tau
                )
            else:
                self._step_dead_rows_rc = None
                self._step_dead_rows_tau = step_base_tau
        else:
            self._step_dead_rows_rc = None
            stale_f64 = stale_confidences.astype(np.float64, copy=True)
            if v080_ewma_on and np.any(is_copy_run) and stale_f64.shape[1] > 0:
                # On the first step a slot transitions from 5-token DSpark to a >=6-token
                # CopyDrafter proposal, the 1-step-stale ring slot still holds DSpark's
                # trailing 0.0 padding at cols >= 5; seed unpopulated copy columns with
                # CopyDrafter's exact initial prior (PRIOR_HITS / PRIOR_TRIALS = 19/20 = 0.95).
                for r_idx in range(num_reqs):
                    if not bool(is_copy_run[r_idx]):
                        continue
                    lim_c = min(int(eligible_drafts[r_idx]), int(stale_f64.shape[1]))
                    if lim_c > 0:
                        row_slice = stale_f64[r_idx, :lim_c]
                        stale_f64[r_idx, :lim_c] = np.where(
                            row_slice > 0.0, row_slice, 0.95
                        )
            if self._is_calibrated() and stale_f64.shape[1] > 0 and idle < 2:
                dspark_mask = (~is_copy_run) & (eligible_drafts <= num_draft_steps)
                shrink0 = float(
                    getattr(
                        self,
                        "calibrated_stale_first_draft_shrink",
                        CALIBRATED_STALE_FIRST_DRAFT_SHRINK,
                    )
                )
                prior0 = float(
                    getattr(
                        self,
                        "calibrated_stale_first_draft_prior",
                        CALIBRATED_STALE_FIRST_DRAFT_PRIOR,
                    )
                )
                if shrink0 > 0.0 and np.any(dspark_mask):
                    stale_f64[dspark_mask, 0] = (
                        1.0 - shrink0
                    ) * stale_f64[dspark_mask, 0] + shrink0 * prior0
            survival_probability = np.cumprod(stale_f64, axis=1)
            steps = np.arange(step_steps)
            valid = steps[None, :] < eligible_drafts[:, None]
            if req_is_lite is not None:
                per_req_tau = np.where(req_is_lite, max(tau, lite_tau), tau)
                valid &= survival_probability >= per_req_tau[:, None]
            elif tau > 0:
                # Never admit draft slots on the host that the device dead-row
                # threshold will immediately mask as padding.
                valid &= survival_probability >= tau
            scores = np.sort(survival_probability[valid])[::-1]
            scores = scores[:max_draft_budget]
            if 0 < num_verification_reqs < num_reqs:
                # Isolate decode-draft utility from sunk concurrent prefill rows.
                base_tokens = num_verification_reqs * self.num_bonus_tokens
                expected_tokens = np.concatenate(
                    ([base_tokens], base_tokens + np.cumsum(scores))
                )
                rows = int(num_non_draft_tokens[verifying_mask].sum()) + np.arange(
                    len(scores) + 1
                )
                costs = self._step_cost(
                    rows, num_sampling_requests=num_verification_reqs
                )
            else:
                expected_tokens = np.concatenate(
                    ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))
                )
                rows = int(num_non_draft_tokens.sum()) + np.arange(len(scores) + 1)
                costs = self._step_cost(
                    rows, num_sampling_requests=int(num_sampling_requests)
                )
            utilities = expected_tokens / costs
            draft_budget = int(np.argmax(utilities))
            if (
                0 < num_verification_reqs < num_reqs
                and self._is_calibrated()
                and step_base_tau > 0.0
                and draft_budget > 0
                and len(scores) > 0
            ):
                k_ref = min(draft_budget, len(scores) - 1)
                marginal_s = float(
                    expected_tokens[k_ref]
                    * (costs[k_ref + 1] - costs[k_ref])
                    / costs[k_ref]
                )
                step_cap = float(
                    getattr(self, "calibrated_step_tau_cap", CALIBRATED_STEP_TAU_CAP)
                )
                self._step_dead_rows_tau = max(
                    step_base_tau, min(step_cap, marginal_s)
                )
            else:
                self._step_dead_rows_tau = step_base_tau
        # The confidences come from an estimator that learns only from admitted
        # live drafts, so a long run of empty budgets -- or of device DeadRows
        # pruning every DSpark draft to 0 -- would leave it without the evidence
        # to ever admit one again. Periodically verify with DeadRows disabled
        # to keep it grounded.
        step_rc = getattr(self, "_step_dead_rows_rc", None)
        step_tau = getattr(self, "_step_dead_rows_tau", None)
        if step_rc is not None and step_rc > 0.0:
            dead_cutoff = float(step_rc) / (1.0 + float(step_rc))
            dead_rows_strict_gt = True
        elif step_tau is not None and step_tau > 0.0:
            dead_cutoff = float(step_tau)
            dead_rows_strict_gt = False
        else:
            dead_cutoff = 0.0
            dead_rows_strict_gt = False

        has_dspark_verifying = bool(np.any(dspark_verifying))
        dead_rows_starved = False
        if (
            dead_cutoff > 0.0
            and has_dspark_verifying
            and stale_confidences.shape[1] > 0
        ):
            raw_p0 = stale_confidences[dspark_verifying, 0]
            if dead_rows_strict_gt:
                dead_rows_starved = bool(np.all(~(raw_p0 > dead_cutoff)))
            else:
                dead_rows_starved = bool(np.all(~(raw_p0 >= dead_cutoff)))

        if (draft_budget == 0 and max_draft_budget > 0) or dead_rows_starved:
            idle += 1
            if idle >= EXPLORE_AFTER_IDLE_STEPS:
                if draft_budget == 0:
                    draft_budget = min(num_reqs, max_draft_budget)
                elif dead_rows_starved and num_reqs > 1:
                    copy_drafts = int(eligible_drafts[~dspark_verifying].sum())
                    min_dspark_budget = min(
                        copy_drafts + int(np.count_nonzero(dspark_verifying)),
                        max_draft_budget,
                    )
                    draft_budget = max(draft_budget, min_dspark_budget)
                self._step_dead_rows_tau = 0.0
                self._step_dead_rows_rc = None
                idle = 0
        elif max_draft_budget > 0 and (dead_cutoff <= 0.0 or has_dspark_verifying):
            idle = 0
        self._steps_without_drafts = idle
        logger.debug(
            "DSpark adaptive verification selected %d/%d draft rows for %d "
            "requests at row cost %.3g",
            draft_budget,
            int(scheduled_drafts.sum()),
            num_reqs,
            self.row_cost,
        )
        self._batch_budget = (
            num_drafts_per_req,
            num_non_draft_tokens_per_req,
            draft_budget,
        )
        if num_reqs > 0:
            self._batch_max_query_len = int(
                np.max(
                    num_non_draft_tokens
                    + np.minimum(eligible_drafts, draft_budget)
                )
            )
        else:
            self._batch_max_query_len = None
        total_out_tokens = sum(num_non_draft_tokens_per_req.values()) + draft_budget
        if v080_ewma_on:
            tp_grp = get_tp_group()
            if getattr(tp_grp, "rank_in_group", 0) == 0:
                ctrl = self._get_or_init_v080_ewma_controller()
                if ctrl is not None:
                    pure_dspark = bool(
                        num_reqs in (1, 2)
                        and max_non_draft <= self.num_bonus_tokens
                        and int(num_sampling_requests) == num_reqs
                        and not bool(np.any(is_copy_run))
                        and int(eligible_drafts.max(initial=0)) <= num_draft_steps
                    )
                    prev_slots = getattr(self, "_v080_prev_slots", None)
                    prev_comp = getattr(self, "_v080_prev_computed", None)
                    accepted_prev = 0
                    if (
                        prev_slots is not None
                        and prev_comp is not None
                        and len(prev_slots) == len(prev_comp)
                    ):
                        cur_comp = self.req_states.num_computed_tokens_np[prev_slots]
                        diffs = cur_comp - prev_comp
                        if np.all(diffs > 0) and np.all(diffs <= num_draft_steps + 2):
                            accepted_prev = int(diffs.sum())
                    self._v080_prev_slots = slots.copy() if num_reqs > 0 else None
                    self._v080_prev_computed = (
                        self.req_states.num_computed_tokens_np[slots].copy()
                        if num_reqs > 0
                        else None
                    )
                    next_depth_obs = (
                        int(eligible_drafts.max(initial=0)) if num_reqs > 0 else 0
                    )
                    ctrl.step_boundary_observe_wallclock(
                        now_s=time.perf_counter(),
                        next_conc=num_reqs,
                        next_depth=next_depth_obs,
                        prev_accepted_tokens_total=accepted_prev,
                        next_pure_dspark=pure_dspark,
                    )
        online = getattr(self, "_online_cost", None)
        if online is not None:
            pending = getattr(self, "_pending_c1_obs", None)
            if (
                pending is not None
                and online._last_pure_decode
                and online._last_reqs == 1
            ):
                prev_non_draft, prev_budget, prev_slot, prev_param, prev_is_util = pending
                c_prev = self._stale_confidences[self._stale_idx].np[
                    prev_slot, :prev_budget
                ].astype(np.float64, copy=False)
                surv_prev = np.cumprod(c_prev)
                if prev_is_util:
                    k_vec = np.concatenate(([1.0], 1.0 + np.cumsum(surv_prev)))
                    c_vec = 1.0 + prev_param * (
                        1.0 + np.arange(len(c_prev) + 1, dtype=np.float64)
                    )
                    live_prev = int(np.argmax(k_vec / c_vec))
                else:
                    live_prev = int(np.count_nonzero(surv_prev >= prev_param))
                online._last_rows = prev_non_draft + live_prev

            pure_decode = (
                num_reqs > 0
                and max_non_draft <= self.num_bonus_tokens
                and int(num_sampling_requests) == num_reqs
            )
            obs_rows = total_out_tokens
            step_rc_now = getattr(self, "_step_dead_rows_rc", None)
            step_tau_now = getattr(self, "_step_dead_rows_tau", None)
            if (
                pure_decode
                and num_reqs == 1
                and draft_budget > 0
                and int(eligible_drafts.max(initial=0)) <= num_draft_steps
                and ((step_rc_now or 0.0) > 0.0 or (step_tau_now or 0.0) > 0.0)
            ):
                if (step_rc_now or 0.0) > 0.0:
                    self._pending_c1_obs = (
                        non_draft_total,
                        draft_budget,
                        int(slots[0]),
                        float(step_rc_now),
                        True,
                    )
                else:
                    self._pending_c1_obs = (
                        non_draft_total,
                        draft_budget,
                        int(slots[0]),
                        float(step_tau_now),
                        False,
                    )
            else:
                self._pending_c1_obs = None
            online.observe(
                now_s=time.perf_counter(),
                num_reqs=num_reqs,
                rows=obs_rows,
                pure_decode=pure_decode,
            )
        return total_out_tokens

    def compact_batch(
        self,
        num_draft_tokens_per_req: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        cu_num_logits_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compact the CPU batch to the chosen draft budget.

        Returns the compacted per-request token counts and the CPU cu_num_logits_np.
        If the draft budget is 0, we can know cu_num_logits_np exactly, otherwise
        its unchanged/an-upper-bound.
        """
        batch_budget = self._batch_budget
        assert batch_budget is not None
        _, _, draft_budget = batch_budget
        num_drafts = int(num_draft_tokens_per_req.sum())
        if draft_budget == num_drafts:
            return num_scheduled_tokens, cu_num_logits_np

        num_non_draft_tokens = num_scheduled_tokens - num_draft_tokens_per_req
        if draft_budget == 0:
            # The draft budget is 0, so we can know cu_num_logits_np exactly. This helps
            # when we would exceed the sampler logit chunk size.
            num_reqs = num_scheduled_tokens.shape[0]
            cu_num_logits_np = (
                np.arange(num_reqs + 1, dtype=cu_num_logits_np.dtype)
                * self.num_bonus_tokens
            )
            return num_non_draft_tokens, cu_num_logits_np

        is_verification_request = num_draft_tokens_per_req > 0
        num_verification_reqs = int(is_verification_request.sum())
        # sort_batch_req_ids keeps verification requests at the front.
        assert np.all(is_verification_request[:num_verification_reqs])
        # for the CPU side buffer we distribute draft tokens evenly
        draft_lens_cpu = np.zeros_like(num_non_draft_tokens)
        draft_lens_cpu[:num_verification_reqs] = draft_budget // num_verification_reqs
        draft_lens_cpu[: draft_budget % num_verification_reqs] += 1
        return num_non_draft_tokens + draft_lens_cpu, cu_num_logits_np

    def dead_row_args(
        self,
        is_padding: torch.Tensor,
        num_reqs: int,
        *,
        padded_rows: int = 0,
    ) -> DeadRows | None:
        """Arguments for the fused dead-row marking, or None when disabled.

        The confidences are the current drafts', broadcast from rank 0, so
        every rank marks the same rows.
        """
        step_rc = getattr(self, "_step_dead_rows_rc", None)
        self._step_dead_rows_rc = None
        step_tau = getattr(self, "_step_dead_rows_tau", None)
        self._step_dead_rows_tau = None
        self._verified_clamped = False
        if not getattr(self, "_has_admitted_drafts", True):
            return None
        cap_arg = (
            self._batch_draft_capacity[:num_reqs] if padded_rows > 0 else None
        )
        if (
            step_rc is not None
            and step_rc > 0.0
            and float(getattr(self, "dead_rows_tau", 0.0)) > 0.0
        ):
            self._verified_clamped = cap_arg is not None
            return DeadRows(
                self._confidence_probs,
                is_padding,
                self._dead_row_cut[:num_reqs],
                float(step_rc),
                int(padded_rows),
                cap_arg,
            )
        tau = (
            self.effective_dead_rows_tau(num_reqs=num_reqs)
            if step_tau is None
            else float(step_tau)
        )
        if tau <= 0:
            return None
        self._verified_clamped = cap_arg is not None
        return DeadRows(
            self._confidence_probs,
            is_padding,
            self._dead_row_cut[:num_reqs],
            float(np.log(tau)),
            int(padded_rows),
            cap_arg,
        )

    def get_verified_draft_counts(
        self, num_reqs: int, dead_row_cut: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the device-selected live draft count for each request."""
        capacities = self._batch_draft_capacity[:num_reqs]
        clamped = getattr(self, "_verified_clamped", False)
        self._verified_clamped = False
        if dead_row_cut is not None and not clamped:
            torch.minimum(capacities, dead_row_cut[:num_reqs], out=capacities)
        return capacities

    def reallocate_drafts(
        self, req_ids: list[str], idx_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """The step's logits offsets, query starts and draft budget, and its
        expanded state indices and positions (``expand_idx_mapping``'s), all
        from the admitted drafts."""
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        num_drafts_per_req, num_non_draft_tokens_per_req, draft_budget = batch_budget
        num_reqs = idx_mapping.shape[0]
        scheduled_drafts = np.fromiter(
            (num_drafts_per_req[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_non_draft_tokens = np.fromiter(
            (num_non_draft_tokens_per_req[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_tokens = int(num_non_draft_tokens.sum()) + draft_budget

        # Rank draft slots by survival probability and admit the best prefix.
        # capacities enters holding each request's valid draft count (the kernel
        # uses it to bound eligible slots) and leaves holding the admitted count.
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        step_steps = (
            num_draft_steps
            if int(scheduled_drafts.max(initial=0)) <= num_draft_steps
            else self.num_speculative_steps
        )
        self.step_steps = step_steps
        self._has_admitted_drafts = draft_budget > 0
        self._verified_clamped = False
        if draft_budget and num_reqs == 1:
            scheduled_drafts[0] = draft_budget
        ring_size = getattr(self, "_realloc_ring_size", 0)
        if ring_size > 0 and num_reqs <= self._realloc_host_np.shape[1] // 2:
            slot = (getattr(self, "_realloc_ring_idx", 0) + 1) % ring_size
            self._realloc_ring_idx = slot
            host_np = self._realloc_host_np[slot]
            host_np[:num_reqs] = scheduled_drafts
            host_np[num_reqs : 2 * num_reqs] = num_non_draft_tokens
            gpu_slot = self._realloc_gpu_ring[slot]
            if draft_budget:
                gpu_slot[: 2 * num_reqs].copy_(
                    self._realloc_host_ring[slot, : 2 * num_reqs],
                    non_blocking=True,
                )
            else:
                gpu_slot[num_reqs : 2 * num_reqs].copy_(
                    self._realloc_host_ring[slot, num_reqs : 2 * num_reqs],
                    non_blocking=True,
                )
            max_reqs = self._realloc_host_np.shape[1] // 2
            self._batch_draft_capacity = gpu_slot[:max_reqs]
            capacities = gpu_slot[:num_reqs]
            num_non_draft_tokens_gpu = gpu_slot[num_reqs : 2 * num_reqs]
            if draft_budget and draft_budget < int(scheduled_drafts.sum()):
                tilelang_inputs.assign_draft_budget(
                    self._confidence_probs[:, :step_steps],
                    idx_mapping,
                    capacities,
                    draft_budget,
                    step_steps,
                )
        else:
            capacities = self._batch_draft_capacity[:num_reqs]
            if draft_budget:
                async_tensor_h2d(scheduled_drafts, out=capacities)
                if draft_budget < int(scheduled_drafts.sum()):
                    tilelang_inputs.assign_draft_budget(
                        self._confidence_probs[:, :step_steps],
                        idx_mapping,
                        capacities,
                        draft_budget,
                        step_steps,
                    )
            num_non_draft_tokens_gpu = self._num_non_draft_tokens[:num_reqs]
            async_tensor_h2d(num_non_draft_tokens, out=num_non_draft_tokens_gpu)
        # Both prefix sums, query_start_loc's tail and the expanded logits rows in
        # one kernel, which zeroes capacities on a step without drafts.
        expanded_idx_mapping, expanded_local_pos = tilelang_inputs.adaptive_offsets(
            capacities,
            num_non_draft_tokens_gpu,
            self._cu_num_logits,
            self.query_start_loc,
            idx_mapping,
            num_reqs * self.num_bonus_tokens + draft_budget,
            step_steps + self.num_bonus_tokens,
            self.num_bonus_tokens,
            num_tokens,
            drafted=draft_budget > 0,
        )
        admitted_drafts: AdmittedDraftCounts | None = None
        if self._copy_admitted_drafts_to_host and (
            0 < draft_budget < int(scheduled_drafts.sum())
        ):
            admitted_cpu = self._admitted_drafts_cpu[:num_reqs]
            if capacities.is_cuda:
                current_stream = torch.cuda.current_stream(self.req_states.device)
                self._copy_stream.wait_stream(current_stream)
                with stream(self._copy_stream, current_stream):
                    admitted_cpu.copy_(capacities, non_blocking=True)
                    self._admitted_drafts_event.record()
            else:
                admitted_cpu.copy_(capacities)
            admitted_drafts = AdmittedDraftCounts(
                admitted_cpu, self._admitted_drafts_event
            )
        self.step_admitted_draft_tokens = admitted_drafts
        return (
            self._cu_num_logits[: num_reqs + 1],
            self.query_start_loc,
            draft_budget,
            expanded_idx_mapping,
            expanded_local_pos,
        )


def maybe_create_adaptive_verification_manager(
    *,
    enable_adaptive_verification: bool,
    attn_groups: list[list["AttentionGroup"]],
    attn_cg_support: "AttentionCGSupportInfo | None" = None,
    req_states: "RequestState",
    query_start_loc: torch.Tensor,
    num_bonus_tokens: int,
    max_total_logits: int,
    vllm_config: "VllmConfig",
    adaptive_verification_row_cost: float = 0.02,
    adaptive_verification_single_req_row_cost_scale: float = SINGLE_REQ_CALIBRATED_ROW_COST_SCALE,
    adaptive_verification_high_row_cost_scale: float = CALIBRATED_HIGH_ROW_COST_SCALE,
    adaptive_verification_wide_row_cost_knee: int = WIDE_ROW_COST_KNEE,
    adaptive_verification_wide_row_cost_scale: float = CALIBRATED_WIDE_ROW_COST_SCALE,
    adaptive_verification_c1_concave: bool | None = None,
    target_layer_names: set[str] | None = None,
    additional_attn_cg_support: tuple[AttentionCGSupport, str | None] | None = None,
    planned_confidences: bool = False,
    tp_invariant_confidence: bool = False,
    calibrated_confidence: bool | Callable[[], bool] = False,
    copy_admitted_drafts_to_host: bool = False,
) -> AdaptiveVerificationManager | None:
    if not enable_adaptive_verification:
        return None

    # The selector rejects unsupported backends, but models that
    # hard-wire theirs (e.g. DeepSeek-V4) never go through it.
    backend = get_query_lens_mismatch_unsupported_backend(
        attn_groups,
        checked_layer_names=target_layer_names,
    )
    if backend is not None:
        raise ValueError(
            "Adaptive verification trims verification requests on device, which"
            f" the {backend} attention backend does not support. Pass "
            "enable_adaptive_verification=false in the speculative config, or "
            "use a backend that does."
        )

    target_attn_cg_support = attn_cg_support
    if target_attn_cg_support is None or target_layer_names is not None:
        target_attn_cg_support = get_attn_cg_support(
            attn_groups,
            vllm_config,
            checked_layer_names=target_layer_names,
        )
        if additional_attn_cg_support is not None:
            target_attn_cg_support = target_attn_cg_support.narrow(
                *additional_attn_cg_support
            )
    varlen_unsupported = []
    groups_to_check = (
        attn_groups
        if target_attn_cg_support.min_cg_support != AttentionCGSupport.ALWAYS
        else []
    )
    for groups in groups_to_check:
        for group in groups:
            if target_layer_names is not None and target_layer_names.isdisjoint(
                group.layer_names
            ):
                continue
            builder = group.get_metadata_builder(0)
            support = builder.get_cudagraph_support(vllm_config, group.kv_cache_spec)
            if support != AttentionCGSupport.ALWAYS and not (
                support == AttentionCGSupport.UNIFORM_BATCH
                and getattr(builder, "supports_varlen_decode_cudagraph", False)
            ):
                varlen_unsupported.append(group.backend.__name__)
    if (
        additional_attn_cg_support is not None
        and additional_attn_cg_support[0] != AttentionCGSupport.ALWAYS
    ):
        varlen_unsupported.append(str(additional_attn_cg_support[1]))
    if varlen_unsupported:
        raise ValueError(
            "Adaptive verification requires variable-length decode CUDA graphs; "
            f"unsupported target backends: {', '.join(varlen_unsupported)}. Pass "
            "enable_adaptive_verification=false in the speculative config, or "
            "use a backend that does."
        )

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if adaptive_verification_c1_concave is None:
        c1_concave = bool(
            getattr(spec_cfg, "adaptive_verification_c1_concave", False)
        ) or (
            getattr(getattr(spec_cfg, "copy_drafts", None), "max_drafts", 0)
            > HIGH_ROW_COST_KNEE
        )
    else:
        c1_concave = bool(adaptive_verification_c1_concave)

    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    tp_size = int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1)
    pp_size = int(getattr(parallel_cfg, "pipeline_parallel_size", 1) or 1)
    expert_slots = get_expert_offload_config(vllm_config).slots
    online_row_cost = expert_slots > 0 and tp_size == 1 and pp_size == 1
    utility_dead_rows = expert_slots != 0
    tau = configure_from_vllm_config(vllm_config)
    from spark_ds41.lite import get_lite_config

    tcfg = get_lite_config(vllm_config)
    lite_tau = tcfg.speculative.dead_rows_tau if tcfg.enabled else None

    return AdaptiveVerificationManager(
        req_states,
        query_start_loc,
        num_bonus_tokens,
        max_total_logits=max_total_logits,
        row_cost=adaptive_verification_row_cost,
        planned_confidences=planned_confidences,
        num_draft_steps=getattr(
            spec_cfg,
            "num_speculative_tokens",
            None,
        )
        or None,
        tp_invariant_confidence=tp_invariant_confidence,
        calibrated_confidence=calibrated_confidence,
        single_req_calibrated_row_cost_scale=(
            adaptive_verification_single_req_row_cost_scale
        ),
        calibrated_high_row_cost_scale=(
            adaptive_verification_high_row_cost_scale
        ),
        wide_row_cost_knee=adaptive_verification_wide_row_cost_knee,
        calibrated_wide_row_cost_scale=(
            adaptive_verification_wide_row_cost_scale
        ),
        c1_concave=c1_concave,
        online_row_cost=online_row_cost,
        utility_dead_rows=utility_dead_rows,
        max_cudagraph_tokens=int(
            getattr(
                getattr(vllm_config, "compilation_config", None),
                "max_cudagraph_capture_size",
                None,
            )
            or 0
        ),
        copy_admitted_drafts_to_host=copy_admitted_drafts_to_host,
        pp_size=pp_size,
        dead_rows_tau=tau,
        lite_dead_rows_tau=lite_tau,
    )
