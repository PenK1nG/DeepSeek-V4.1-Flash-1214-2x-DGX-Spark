# SPDX-License-Identifier: Apache-2.0
"""v0.7.0 Speculation & AsyncOutput Fast-Path Runtime Hooks (100% 0-ULP Lossless).

Pure-stdlib CPU CI safe (zero eager ``torch`` or ``numpy`` imports at module load).
Registers attach_ledger entries and runtime hooks for all retained v0.7.0
speculation & output slices (all default ``0`` until silicon A/B promotion):
  - Wave 1 ``SPARK_V070_ADAPTIVE_TAU=1`` (S2a):
    Wires ``_c1_dinkelbach_tau`` (``SPARK_V070_C1_DINKELBACH_RC_SCALE=2.75``,
    clamped ``[0.22, 0.38]``) into ``AdaptiveVerificationManager.get_num_tokens``
    while strictly retaining TP confidence broadcast (``tp_group.broadcast``)
    and fixed sampling RNG consumption.
  - Wave 1 ``SPARK_V070_ROW_PRICE=1`` (S2b):
    ``c=2..4`` early-knee verification pricing (``SPARK_V070_ROW_PRICE_BONUS=0.24``,
    effective knee ``2 * num_sampling_requests``, ``0.65x`` across waves ``2..5``,
    strictly invariant for ``c >= 6``) while retaining TP confidence broadcast.
  - Wave 1 ``SPARK_V070_OUTPUT_SLICE=1`` (S1 trimmed):
    ``AsyncOutput.get_output`` valid-row/column slicing
    ``sampled_token_ids[:num_reqs, :max_ns]`` before ``.tolist()`` and fast-zero
    ``bool(sink_events.any())`` guard preserving event sync and NaN checks.
  - Wave 2 ``SPARK_V070_COPY_524K=1`` (S4 trimmed):
    524K 18-bit stride-2 CopyDrafter index (explicit ``delta in {0, 1}`` odd-pos
    handling ``<= 524,286``, clear before 13-bit ``8191 -> 1`` generation wrap,
    ``-1`` slot mask, cross-window n-gram prohibition, full match verification).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any, Callable, Sequence

from .attach_ledger import record_hook_status
from .copy_drafter_dual_window_hook import (
    COPY_524K_MAX_ANCHOR,
    COPY_524K_MAX_GEN,
    COPY_524K_POS_BITS,
    DualWindowCopyConfig,
    install_copy_drafter_dual_window_hook,
)

logger = logging.getLogger(__name__)

HOOK_ADAPTIVE_TAU = "v070_adaptive_tau_hook"
HOOK_ROW_PRICE = "v070_row_price_hook"
HOOK_OUTPUT_SLICE = "v070_output_slice_hook"
HOOK_COPY_524K = "v070_copy_524k_hook"
HOOK_COPY_V3 = "v080_copy_v3_hook"

COPY_V3_PRIOR_HITS = 19.0
COPY_V3_PRIOR_TRIALS = 20.0
COPY_V3_DECAY = 0.9
COPY_V3_MAX_DOUBLINGS = 16
COPY_V3_RUN_DOUBLE2 = 16
COPY_V3_RUN_DOUBLE3 = 32
COPY_V3_MIN_EST = 0.85

V070_C1_DINKELBACH_ALPHA = 0.05
V070_C1_DINKELBACH_RC_SCALE_DEFAULT = 2.75
V070_C1_DINKELBACH_TAU_MIN_DEFAULT = 0.22
V070_C1_DINKELBACH_TAU_MAX_DEFAULT = 0.38
V070_C1_DINKELBACH_RC_CAP_DEFAULT = 0.35

V070_ROW_PRICE_BONUS_DEFAULT = 0.24
V070_ROW_PRICE_MIN_REQS = 2
V070_ROW_PRICE_MAX_REQS = 4
STOCK_SMALL_BATCH_L2_BONUS = 0.76
STOCK_SMALL_BATCH_COALESCE_REQS = 8
STOCK_HIGH_ROW_COST_KNEE = 16
STOCK_WIDE_ROW_COST_KNEE = 32
STOCK_CALIBRATED_HIGH_SCALE = 0.65
STOCK_CALIBRATED_WIDE_SCALE = 0.50
STOCK_CALIBRATED_TILE_SHARE = 0.30

_PATCHED_ADAPTIVE_TAU_ATTR = "_ds41_1214_v070_adaptive_tau_patched"
_PATCHED_ROW_PRICE_ATTR = "_ds41_1214_v070_row_price_patched"
_PATCHED_TP_BCAST_ATTR = "_ds41_1214_v070_tp_bcast_patched"
_PATCHED_OUTPUT_SLICE_ATTR = "_ds41_1214_v070_output_slice_patched"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class V070SpecConfig:
    """Feature-flag and parameter snapshot for v0.7.0 speculation & output hooks."""

    adaptive_tau: bool = False
    c1_dinkelbach_rc_scale: float = V070_C1_DINKELBACH_RC_SCALE_DEFAULT
    c1_dinkelbach_tau_min: float = V070_C1_DINKELBACH_TAU_MIN_DEFAULT
    c1_dinkelbach_tau_max: float = V070_C1_DINKELBACH_TAU_MAX_DEFAULT
    c1_dinkelbach_rc_cap: float = V070_C1_DINKELBACH_RC_CAP_DEFAULT
    row_price: bool = False
    row_price_bonus: float = V070_ROW_PRICE_BONUS_DEFAULT
    output_slice: bool = False
    copy_524k: bool = False
    copy_v3: bool = False

    @classmethod
    def from_env(cls) -> "V070SpecConfig":
        tau_min = _env_float(
            "SPARK_V070_C1_DINKELBACH_TAU_MIN", V070_C1_DINKELBACH_TAU_MIN_DEFAULT
        )
        tau_max = _env_float(
            "SPARK_V070_C1_DINKELBACH_TAU_MAX", V070_C1_DINKELBACH_TAU_MAX_DEFAULT
        )
        if tau_max < tau_min:
            tau_max = tau_min
        return cls(
            adaptive_tau=_env_bool("SPARK_V070_ADAPTIVE_TAU", False),
            c1_dinkelbach_rc_scale=_env_float(
                "SPARK_V070_C1_DINKELBACH_RC_SCALE",
                V070_C1_DINKELBACH_RC_SCALE_DEFAULT,
            ),
            c1_dinkelbach_tau_min=tau_min,
            c1_dinkelbach_tau_max=tau_max,
            c1_dinkelbach_rc_cap=_env_float(
                "SPARK_V070_C1_DINKELBACH_RC_CAP", V070_C1_DINKELBACH_RC_CAP_DEFAULT
            ),
            row_price=_env_bool("SPARK_V070_ROW_PRICE", False),
            row_price_bonus=_env_float(
                "SPARK_V070_ROW_PRICE_BONUS", V070_ROW_PRICE_BONUS_DEFAULT
            ),
            output_slice=_env_bool("SPARK_V070_OUTPUT_SLICE", False),
            copy_524k=_env_bool("SPARK_V070_COPY_524K", False),
            copy_v3=_env_bool("SPARK_V080_COPY_V3", False),
        )


# ---------------------------------------------------------------------------
# Pure-stdlib mathematical reference kernels (zero numpy / torch dependency)
# ---------------------------------------------------------------------------


def should_broadcast_tp_confidences(
    *,
    world_size: int,
    tp_invariant_confidence: bool,
    rank_order_reduce_scatter: bool,
    adaptive_tau_enabled: bool = False,
    row_price_enabled: bool = False,
) -> bool:
    """Return True iff ``tp_group.broadcast`` must run for confidence synchronization.

    Under #416 / #419 S2 contract, enabling ``SPARK_V070_ADAPTIVE_TAU`` or
    ``SPARK_V070_ROW_PRICE`` strictly retains ``tp_group.broadcast`` whenever
    ``world_size > 1`` rather than inferring TP float equality from
    ``tp_invariant_confidence and rank_order_reduce_scatter``.
    """
    if int(world_size) <= 1:
        return False
    if adaptive_tau_enabled or row_price_enabled:
        return True
    return not (bool(tp_invariant_confidence) and bool(rank_order_reduce_scatter))


def compute_c1_dinkelbach_tau_step(
    stale_probs: Sequence[float],
    base_tau: float,
    *,
    row_cost: float = 0.08,
    c1_scale: float = 1.09375,
    prev_rate: float | None = None,
    rc_scale: float = V070_C1_DINKELBACH_RC_SCALE_DEFAULT,
    tau_min: float = V070_C1_DINKELBACH_TAU_MIN_DEFAULT,
    tau_max: float = V070_C1_DINKELBACH_TAU_MAX_DEFAULT,
    rc_cap: float = V070_C1_DINKELBACH_RC_CAP_DEFAULT,
    alpha: float = V070_C1_DINKELBACH_ALPHA,
) -> tuple[float, float | None]:
    """Pure-Python bit-exact single-step ``_c1_dinkelbach_tau`` returning ``(tau_now, next_rate)``."""
    hi = max(float(tau_min), float(tau_max))
    lo = float(tau_min)
    eff_rc = float(row_cost) * float(c1_scale)
    rc_dk = min(float(rc_cap), max(eff_rc, float(rc_scale) * float(row_cost)))
    rate = (2.0 / (1.0 + 3.0 * rc_dk)) if prev_rate is None else float(prev_rate)
    tau_floor = min(hi, max(lo, float(base_tau)))
    tau_now = min(hi, max(tau_floor, rate * rc_dk))

    probs = [float(p) for p in stale_probs]
    if not probs:
        return float(tau_now), prev_rate

    surv: list[float] = []
    prod = 1.0
    for p in probs:
        prod *= p
        surv.append(prod)
    live = sum(1 for s in surv if s >= tau_now)
    exp_k = 1.0 + sum(surv[:live])
    exp_c = 1.0 + rc_dk * (live + 1.0)
    next_rate = (1.0 - float(alpha)) * rate + float(alpha) * (exp_k / exp_c)
    return float(tau_now), float(next_rate)


def compute_v070_calibrated_row_cost(
    row_cost: float,
    num_reqs: int,
    *,
    c1_scale: float = 1.09375,
    row_price_enabled: bool = False,
    row_price_bonus: float = V070_ROW_PRICE_BONUS_DEFAULT,
    default_l2_bonus: float = STOCK_SMALL_BATCH_L2_BONUS,
    coalesce_reqs: int = STOCK_SMALL_BATCH_COALESCE_REQS,
) -> float:
    """Pure-Python calibrated per-row cost matching ``AdaptiveVerificationManager._calibrated_row_cost``."""
    rc = float(row_cost)
    if rc <= 0.0:
        return rc
    n = int(num_reqs)
    if n <= 1:
        return rc * float(c1_scale)
    if row_price_enabled and V070_ROW_PRICE_MIN_REQS <= n <= V070_ROW_PRICE_MAX_REQS:
        return rc * (1.0 + float(row_price_bonus) / float(n))
    req_scale = (
        1.0 + float(default_l2_bonus) / float(n) if n < int(coalesce_reqs) else 1.0
    )
    return rc * req_scale


def _wave_padded_rows_py(rows: Sequence[int], num_reqs: int) -> list[float]:
    if not rows or num_reqs <= 1:
        return [float(r) for r in rows]
    base = int(rows[0])
    out: list[float] = []
    for r in rows:
        drafts = max(int(r) - base, 0)
        padded = base + ((drafts + num_reqs - 1) // num_reqs) * num_reqs
        out.append(float(padded))
    return out


def compute_v070_step_cost(
    rows: Sequence[int],
    *,
    row_cost: float = 0.08,
    num_sampling_requests: int = 1,
    c1_scale: float = 1.09375,
    row_price_enabled: bool = False,
    row_price_bonus: float = V070_ROW_PRICE_BONUS_DEFAULT,
    default_l2_bonus: float = STOCK_SMALL_BATCH_L2_BONUS,
    high_knee: int = STOCK_HIGH_ROW_COST_KNEE,
    wide_knee: int = STOCK_WIDE_ROW_COST_KNEE,
    hi_scale: float = STOCK_CALIBRATED_HIGH_SCALE,
    wide_scale: float = STOCK_CALIBRATED_WIDE_SCALE,
    tile_share: float = STOCK_CALIBRATED_TILE_SHARE,
) -> list[float]:
    """Pure-Python multi-request step cost matching ``AdaptiveVerificationManager._step_cost``."""
    n_req = int(num_sampling_requests)
    eff_rc = compute_v070_calibrated_row_cost(
        row_cost,
        n_req,
        c1_scale=c1_scale,
        row_price_enabled=row_price_enabled,
        row_price_bonus=row_price_bonus,
        default_l2_bonus=default_l2_bonus,
    )
    eff_knee = (
        min(int(high_knee), 2 * n_req)
        if (
            high_knee > 0
            and row_price_enabled
            and V070_ROW_PRICE_MIN_REQS <= n_req <= V070_ROW_PRICE_MAX_REQS
        )
        else int(high_knee)
    )

    def _piecewise_scalar(x: float) -> float:
        if eff_knee <= 0:
            return x
        r1 = min(x, float(eff_knee))
        if wide_knee > eff_knee:
            r2 = max(min(x, float(wide_knee)) - float(eff_knee), 0.0)
            r3 = max(x - float(wide_knee), 0.0)
            return r1 + float(hi_scale) * r2 + float(wide_scale) * r3
        return r1 + float(hi_scale) * max(x - float(eff_knee), 0.0)

    padded_rows = _wave_padded_rows_py(rows, n_req)
    out: list[float] = []
    for r, rp in zip(rows, padded_rows):
        eff_r = (1.0 - float(tile_share)) * _piecewise_scalar(float(r))
        if tile_share > 0.0:
            eff_r += float(tile_share) * _piecewise_scalar(rp)
        out.append(1.0 + eff_rc * eff_r)
    return out


def compute_copy_alloc_step_v3(
    *,
    length: int,
    source: int,
    best_run: int,
    slot_gen: int = 1,
    prev_doublings: int = 0,
    prev_pending: int = 0,
    prev_hits: float = 0.0,
    prev_trials: float = 0.0,
    num_sampled: int = 0,
    verified: int = 0,
    cut: int = 0,
    min_match: int = 12,
    initial: int = 6,
    lookahead: int = 31,
    block: int = 5,
    fast_ramp: bool = False,
    min_est: float = COPY_V3_MIN_EST,
) -> dict[str, Any]:
    """Pure-Python bit-exact mirror of ``V/tilelang_copy.py:copy_alloc_kernel`` (v0.8.0-S2).

    Applies verified-run acceleration (``best_run >= 16 -> doublings >= 2``,
    ``best_run >= 32 -> doublings >= 3``) BEFORE ``cap = min(initial << doublings, lookahead)``
    using updated acceptance estimate ``>= min_est``, complete-match bounds
    (``0 <= best_run <= source < length``), positive ``slot_gen > 0``, and
    non-rejection guard on the previous step.
    """
    doublings = int(prev_doublings)
    pending = int(prev_pending)
    hits = float(prev_hits)
    trials = float(prev_trials)
    just_rejected = False
    if pending > 0 and int(num_sampled) > 0:
        live = min(pending, min(int(verified), int(cut)))
        if live > 0:
            accepted = min(int(num_sampled) - 1, live)
            if accepted < live:
                just_rejected = True
            if accepted >= live:
                doublings = min(doublings + 1, COPY_V3_MAX_DOUBLINGS)
            elif accepted >= int(initial):
                doublings = max(doublings - 1, 0)
            else:
                doublings = 0
            hits = hits * COPY_V3_DECAY + float(accepted)
            trials = trials * COPY_V3_DECAY + float(min(accepted + 1, live))

    est_now = (hits + COPY_V3_PRIOR_HITS) / (trials + COPY_V3_PRIOR_TRIALS)
    is_full_copy = (
        int(source) >= 0
        and int(source) < int(length)
        and int(best_run) >= int(min_match)
    )
    if (
        fast_ramp
        and is_full_copy
        and int(source) >= int(best_run)
        and int(slot_gen) > 0
        and not just_rejected
        and est_now >= float(min_est)
    ):
        if int(best_run) >= COPY_V3_RUN_DOUBLE3:
            ramp_d = 3
        elif int(best_run) >= COPY_V3_RUN_DOUBLE2:
            ramp_d = 2
        else:
            ramp_d = doublings
        doublings = min(max(doublings, ramp_d), COPY_V3_MAX_DOUBLINGS)

    is_splice = (
        int(source) >= 0
        and int(source) < int(length)
        and int(best_run) < int(min_match)
    )
    cap = min(int(initial) << doublings, int(lookahead))
    distance = int(length) - int(source)
    offered = min(cap, distance) if is_full_copy else 0
    after = min(min(2 * cap, int(lookahead)), distance) if is_full_copy else 0
    splice_avail = min(int(block), distance) if is_splice else 0

    return {
        "doublings": doublings if is_full_copy else 0,
        "offered": offered,
        "after": after,
        "chosen_offered": (-splice_avail if is_splice else offered),
        "estimate": est_now,
        "alloc": max(after, int(block)),
        "hits": hits,
        "trials": trials,
        "just_rejected": just_rejected,
    }


def _seq_len_0(arr: Any) -> int:
    shape = getattr(arr, "shape", None)
    if shape is not None:
        return int(shape[0])
    return len(arr)


def _to_1d_int_list(arr: Any, limit: int) -> list[int]:
    if limit <= 0:
        return []
    sliced = arr[:limit]
    tolist_fn = getattr(sliced, "tolist", None)
    raw = tolist_fn() if callable(tolist_fn) else list(sliced)
    return [int(x) for x in raw]


def _slice_2d_to_lists(arr: Any, rows: int, cols: int) -> list[list[int]]:
    if rows <= 0 or cols <= 0:
        return [[] for _ in range(max(0, rows))]
    shape = getattr(arr, "shape", None)
    if shape is not None:
        sub = arr[:rows, :cols]
        tolist_fn = getattr(sub, "tolist", None)
        if callable(tolist_fn):
            return tolist_fn()
    # Pure-Python 2D list / custom sequence fallback
    return [[int(v) for v in row[:cols]] for row in arr[:rows]]


def _has_any_nonzero(arr: Any, rows: int) -> bool:
    if rows <= 0:
        return False
    sub = arr[:rows]
    any_fn = getattr(sub, "any", None)
    if callable(any_fn):
        return bool(any_fn())
    for row in sub:
        if isinstance(row, (list, tuple)):
            if any(int(v) != 0 for v in row):
                return True
        elif int(row) != 0:
            return True
    return False


def slice_async_output_tokens(
    sampled_token_ids: Any,
    num_sampled_tokens_np: Any,
    req_ids: Sequence[str] | None = None,
) -> list[list[int]]:
    """Slice ``sampled_token_ids[:num_reqs, :max_ns]`` before Python list conversion."""
    raw_rows = _seq_len_0(sampled_token_ids)
    cnt_rows = _seq_len_0(num_sampled_tokens_np)
    num_reqs = (
        min(len(req_ids), raw_rows, cnt_rows)
        if req_ids is not None
        else min(raw_rows, cnt_rows)
    )
    if num_reqs <= 0:
        return []
    counts = _to_1d_int_list(num_sampled_tokens_np, num_reqs)
    max_ns = max(0, max(counts, default=0))
    if max_ns <= 0:
        return [[] for _ in range(num_reqs)]
    out = _slice_2d_to_lists(sampled_token_ids, num_reqs, max_ns)
    for token_ids, num_tokens in zip(out, counts):
        if num_tokens < max_ns:
            del token_ids[max(0, num_tokens) :]
    return out


def extract_sink_events_fast(
    sink_events: Any,
    req_ids: Sequence[str] | None,
    *,
    events_to_dict_fn: Callable[..., Any] | None = None,
    recovered_logprobs: Any = None,
    recovered_ranks: Any = None,
) -> Any:
    """Guard ``events_to_dict`` behind ``bool(sink_events[:num_reqs].any())``."""
    if sink_events is None:
        return None
    total_ev = _seq_len_0(sink_events)
    n_ev = min(len(req_ids), total_ev) if req_ids is not None else total_ev
    if n_ev <= 0 or not _has_any_nonzero(sink_events, n_ev):
        return None
    if events_to_dict_fn is None:
        from spark_ds41.sampling.sink import events_to_dict as _ev_fn

        events_to_dict_fn = _ev_fn
    ev_slice = sink_events[:n_ev]
    ev_list = (
        ev_slice.tolist()
        if callable(getattr(ev_slice, "tolist", None))
        else [list(r) for r in ev_slice]
    )
    lp_list = None
    if recovered_logprobs is not None:
        lp_sub = recovered_logprobs[:n_ev]
        lp_list = (
            lp_sub.tolist()
            if callable(getattr(lp_sub, "tolist", None))
            else list(lp_sub)
        )
    rk_list = None
    if recovered_ranks is not None:
        rk_sub = recovered_ranks[:n_ev]
        rk_list = (
            rk_sub.tolist()
            if callable(getattr(rk_sub, "tolist", None))
            else list(rk_sub)
        )
    return events_to_dict_fn(ev_list, list(req_ids or ()), lp_list, rk_list)


# ---------------------------------------------------------------------------
# Runtime Hook Installers & attach_ledger Recorders
# ---------------------------------------------------------------------------


def _resolve_adaptive_verification(
    av_cls: Any | None,
) -> tuple[Any | None, bool]:
    """Return ``(AdaptiveVerificationManager_or_None, has_v070_overlay)``."""
    if av_cls is not None:
        mod_name = getattr(av_cls, "__module__", "")
        mod = os.sys.modules.get(mod_name) if mod_name else None
        has_overlay = bool(
            getattr(av_cls, "_v070_adaptive_tau_enabled", None) is not None
            or getattr(mod, "_SPARK_V070_ADAPTIVE_VERIFICATION_OVERLAY", False)
        )
        return av_cls, has_overlay
    try:
        import spark_ds41.spec_decode.adaptive_verification as av_mod

        cls = getattr(av_mod, "AdaptiveVerificationManager", None)
        has_overlay = bool(
            getattr(av_mod, "_SPARK_V070_ADAPTIVE_VERIFICATION_OVERLAY", False)
        )
        return cls, has_overlay
    except Exception:
        return None, False


def _ensure_tp_confidence_broadcast_patched(av_cls: Any) -> None:
    """Runtime fallback patch guaranteeing TP confidence broadcast on un-overlaid classes."""
    if getattr(av_cls, _PATCHED_TP_BCAST_ATTR, False):
        return
    for method_name in ("record_confidences", "prepare_pp_confidences"):
        orig_fn = getattr(av_cls, method_name, None)
        if not callable(orig_fn):
            continue

        def _make_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
            def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
                saved = getattr(self, "tp_invariant_confidence", False)
                setattr(self, "tp_invariant_confidence", False)
                try:
                    return fn(self, *args, **kwargs)
                finally:
                    setattr(self, "tp_invariant_confidence", saved)

            return _wrapped

        setattr(av_cls, method_name, _make_wrapper(orig_fn))
    setattr(av_cls, _PATCHED_TP_BCAST_ATTR, True)


def install_v070_adaptive_tau_hook(
    av_cls: Any | None = None,
    *,
    config: V070SpecConfig | None = None,
) -> bool:
    """Attach / verify Wave-1 ``SPARK_V070_ADAPTIVE_TAU`` (S2a)."""
    cfg = config or V070SpecConfig.from_env()
    if not cfg.adaptive_tau:
        record_hook_status(
            HOOK_ADAPTIVE_TAU,
            "idle",
            reason="SPARK_V070_ADAPTIVE_TAU=0 (opt-in disabled)",
        )
        return False

    cls, has_overlay = _resolve_adaptive_verification(av_cls)
    if cls is None:
        record_hook_status(
            HOOK_ADAPTIVE_TAU,
            "off",
            reason="spark_ds41 AdaptiveVerificationManager not importable",
            fix="Run inside spark-ds41f container or pass av_cls explicitly",
        )
        return False

    if not has_overlay and not getattr(cls, _PATCHED_ADAPTIVE_TAU_ATTR, False):
        _ensure_tp_confidence_broadcast_patched(cls)

        def _patched_c1_dinkelbach_tau(
            self: Any, stale_row: Any, base_tau: float
        ) -> float:
            c1_scale = float(
                getattr(self, "single_req_calibrated_row_cost_scale", 1.09375)
            )
            probs = (
                stale_row.tolist()
                if callable(getattr(stale_row, "tolist", None))
                else list(stale_row)
            )
            tau_now, next_rate = compute_c1_dinkelbach_tau_step(
                probs,
                base_tau,
                row_cost=float(self.row_cost),
                c1_scale=c1_scale,
                prev_rate=getattr(self, "_c1_dinkelbach_rate", None),
                rc_scale=cfg.c1_dinkelbach_rc_scale,
                tau_min=cfg.c1_dinkelbach_tau_min,
                tau_max=cfg.c1_dinkelbach_tau_max,
                rc_cap=cfg.c1_dinkelbach_rc_cap,
            )
            if next_rate is not None:
                setattr(self, "_c1_dinkelbach_rate", next_rate)
            return tau_now

        setattr(cls, "_c1_dinkelbach_tau", _patched_c1_dinkelbach_tau)
        setattr(cls, _PATCHED_ADAPTIVE_TAU_ATTR, True)

    record_hook_status(
        HOOK_ADAPTIVE_TAU,
        "on",
        detail={
            "overlay": has_overlay,
            "rc_scale": cfg.c1_dinkelbach_rc_scale,
            "tau_min": cfg.c1_dinkelbach_tau_min,
            "tau_max": cfg.c1_dinkelbach_tau_max,
            "tp_confidence_broadcast_retained": True,
        },
    )
    return True


def install_v070_row_price_hook(
    av_cls: Any | None = None,
    *,
    config: V070SpecConfig | None = None,
) -> bool:
    """Attach / verify Wave-1 ``SPARK_V070_ROW_PRICE`` (S2b)."""
    cfg = config or V070SpecConfig.from_env()
    if not cfg.row_price:
        record_hook_status(
            HOOK_ROW_PRICE,
            "idle",
            reason="SPARK_V070_ROW_PRICE=0 (opt-in disabled)",
        )
        return False

    cls, has_overlay = _resolve_adaptive_verification(av_cls)
    if cls is None:
        record_hook_status(
            HOOK_ROW_PRICE,
            "off",
            reason="spark_ds41 AdaptiveVerificationManager not importable",
            fix="Run inside spark-ds41f container or pass av_cls explicitly",
        )
        return False

    if not has_overlay and not getattr(cls, _PATCHED_ROW_PRICE_ATTR, False):
        _ensure_tp_confidence_broadcast_patched(cls)
        orig_cal_rc = getattr(cls, "_calibrated_row_cost", None)
        orig_step_cost = getattr(cls, "_step_cost", None)

        if callable(orig_cal_rc):

            def _patched_cal_rc(self: Any, *, num_reqs: int = 1) -> float:
                if (
                    V070_ROW_PRICE_MIN_REQS <= int(num_reqs) <= V070_ROW_PRICE_MAX_REQS
                    and getattr(self, "row_cost", 0.0) > 0.0
                    and bool(self._is_calibrated())
                    and getattr(self, "_online_cost", None) is None
                ):
                    return float(self.row_cost) * (
                        1.0 + float(cfg.row_price_bonus) / float(num_reqs)
                    )
                return orig_cal_rc(self, num_reqs=num_reqs)

            setattr(cls, "_calibrated_row_cost", _patched_cal_rc)

        if callable(orig_step_cost):

            def _patched_step_cost(
                self: Any, rows: Any, *, num_sampling_requests: int = 1
            ) -> Any:
                n_req = int(num_sampling_requests)
                if (
                    V070_ROW_PRICE_MIN_REQS <= n_req <= V070_ROW_PRICE_MAX_REQS
                    and getattr(self, "row_cost", 0.0) > 0.0
                    and bool(self._is_calibrated())
                ):
                    saved_knee = getattr(
                        self, "high_row_cost_knee", STOCK_HIGH_ROW_COST_KNEE
                    )
                    setattr(self, "high_row_cost_knee", min(int(saved_knee), 2 * n_req))
                    try:
                        return orig_step_cost(
                            self, rows, num_sampling_requests=num_sampling_requests
                        )
                    finally:
                        setattr(self, "high_row_cost_knee", saved_knee)
                return orig_step_cost(
                    self, rows, num_sampling_requests=num_sampling_requests
                )

            setattr(cls, "_step_cost", _patched_step_cost)

        setattr(cls, _PATCHED_ROW_PRICE_ATTR, True)

    record_hook_status(
        HOOK_ROW_PRICE,
        "on",
        detail={
            "overlay": has_overlay,
            "row_price_bonus": cfg.row_price_bonus,
            "active_reqs_range": [V070_ROW_PRICE_MIN_REQS, V070_ROW_PRICE_MAX_REQS],
            "invariant_from_reqs": 6,
            "tp_confidence_broadcast_retained": True,
        },
    )
    return True


def install_v070_output_slice_hook(
    async_output_cls: Any | None = None,
    *,
    config: V070SpecConfig | None = None,
    events_to_dict_fn: Callable[..., Any] | None = None,
) -> bool:
    """Attach / verify Wave-1 ``SPARK_V070_OUTPUT_SLICE`` (S1 trimmed)."""
    cfg = config or V070SpecConfig.from_env()
    if not cfg.output_slice:
        record_hook_status(
            HOOK_OUTPUT_SLICE,
            "idle",
            reason="SPARK_V070_OUTPUT_SLICE=0 (opt-in disabled)",
        )
        return False

    has_overlay = False
    cls = async_output_cls
    if cls is None:
        try:
            import vllm.v1.worker.gpu.async_utils as async_mod

            cls = getattr(async_mod, "AsyncOutput", None)
            has_overlay = bool(
                getattr(async_mod, "_SPARK_V070_ASYNC_UTILS_OVERLAY", False)
            )
        except Exception:
            cls = None
    else:
        mod_name = getattr(cls, "__module__", "")
        mod = os.sys.modules.get(mod_name) if mod_name else None
        has_overlay = bool(getattr(mod, "_SPARK_V070_ASYNC_UTILS_OVERLAY", False))

    if cls is None:
        record_hook_status(
            HOOK_OUTPUT_SLICE,
            "off",
            reason="vllm.v1.worker.gpu.async_utils.AsyncOutput not importable",
            fix="Run inside vLLM container or pass async_output_cls explicitly",
        )
        return False

    if not has_overlay and not getattr(cls, _PATCHED_OUTPUT_SLICE_ATTR, False):
        orig_get_output = getattr(cls, "get_output", None)
        if not callable(orig_get_output):
            record_hook_status(
                HOOK_OUTPUT_SLICE,
                "off",
                reason="AsyncOutput.get_output not found",
            )
            return False

        orig_globals: dict[str, Any] = getattr(orig_get_output, "__globals__", {}) or {}

        def _wrapped_get_output(self: Any) -> Any:
            if getattr(self, "_copy_deferred", False):
                enqueue = getattr(self, "_enqueue_d2h_copies", None)
                if callable(enqueue):
                    stream_ctx = orig_globals.get("stream")
                    if (
                        callable(stream_ctx)
                        and getattr(self, "_copy_stream", None) is not None
                        and getattr(self, "_main_stream", None) is not None
                    ):
                        with stream_ctx(self._copy_stream, self._main_stream):
                            enqueue(wait_main=True, record_copy_event=True)
                    else:
                        enqueue(wait_main=True, record_copy_event=True)
            synced_draft_alloc = bool(
                getattr(self, "copy_draft_alloc_np", None) is not None
                and getattr(self, "copy_draft_alloc_event", None) is not None
                and getattr(self, "_copy_draft_alloc_same_stream", False)
            )
            try:
                if synced_draft_alloc:
                    self.copy_draft_alloc_event.synchronize()
                else:
                    self.copy_event.synchronize()
            finally:
                taker = getattr(self, "take_kv_transfer_results", None)
                if taker is not None:
                    taker(self.model_runner_output)

            req_ids = getattr(self.model_runner_output, "req_ids", None)
            self.model_runner_output.sampled_token_ids = slice_async_output_tokens(
                self.sampled_token_ids,
                self.num_sampled_tokens_np,
                req_ids,
            )
            if getattr(self, "num_drafted_tokens_per_req_np", None) is not None:
                self.model_runner_output.num_drafted_tokens_per_req = (
                    self.num_drafted_tokens_per_req_np.tolist()
                )
            if getattr(self, "num_verified_tokens_per_req_np", None) is not None:
                self.model_runner_output.num_verified_tokens_per_req = (
                    self.num_verified_tokens_per_req_np.tolist()
                )
            if getattr(self, "copy_draft_alloc_np", None) is not None:
                assert getattr(self, "copy_draft_alloc_event", None) is not None
                if not synced_draft_alloc:
                    self.copy_draft_alloc_event.synchronize()
                self.model_runner_output.copy_draft_alloc = (
                    self.copy_draft_alloc_np.tolist()
                )
            if getattr(self, "sampling_mask_tensors", None) is not None:
                self.model_runner_output.sampling_masks = (
                    self.sampling_mask_tensors.tolists(self.num_sampled_tokens_np)
                )
            if getattr(self, "num_nans", None) is not None:
                self.model_runner_output.num_nans_in_logits = dict(
                    zip(req_ids or (), self.num_nans.tolist())
                )
            if getattr(self, "sink_events", None) is not None:
                self.model_runner_output.sink_events = extract_sink_events_fast(
                    self.sink_events,
                    req_ids,
                    events_to_dict_fn=events_to_dict_fn,
                    recovered_logprobs=getattr(self, "sink_recovered_logprobs", None),
                    recovered_ranks=getattr(self, "sink_recovered_ranks", None),
                )
                envs_mod = orig_globals.get("envs")
                raise_nan_fn = orig_globals.get("raise_if_nan_logits")
                if envs_mod is None:
                    envs_mod = os.sys.modules.get("vllm.envs")
                if raise_nan_fn is None:
                    w_utils = os.sys.modules.get("vllm.v1.worker.utils")
                    raise_nan_fn = getattr(w_utils, "raise_if_nan_logits", None)
                if bool(
                    getattr(envs_mod, "VLLM_RAISE_ON_LOGIT_NANS", False)
                    or getattr(self, "_raise_on_logit_nans", False)
                ) and callable(raise_nan_fn):
                    raise_nan_fn(
                        getattr(self.model_runner_output, "num_nans_in_logits", None)
                    )
            if getattr(self, "logprobs_tensors", None) is not None:
                self.model_runner_output.logprobs = self.logprobs_tensors.tolists()
            if hasattr(self, "prompt_logprobs_dict"):
                self.model_runner_output.prompt_logprobs_dict = self.prompt_logprobs_dict
            if hasattr(self, "prompt_token_id_logprobs_dict"):
                self.model_runner_output.prompt_token_id_logprobs_dict = (
                    self.prompt_token_id_logprobs_dict
                )
            pending_aux = getattr(self, "pending_aux_output", None)
            if pending_aux is not None:
                self.model_runner_output.aux_output_connector_output = (
                    pending_aux.process_output()
                )
                self.model_runner_output.aux_dropped_objects = (
                    pending_aux.take_dropped_objects()
                )
            has_fault = getattr(self, "_has_fault", None)
            if has_fault is not None:
                item_fn = getattr(has_fault, "item", None)
                faulted = bool(item_fn()) if callable(item_fn) else bool(has_fault)
                if faulted:
                    ep_mgr_fn = orig_globals.get("get_ep_all2all_manager")
                    if ep_mgr_fn is None:
                        a2a_mod = os.sys.modules.get(
                            "vllm.model_executor.layers.fused_moe.all2all_utils"
                        )
                        ep_mgr_fn = getattr(a2a_mod, "get_ep_all2all_manager", None)
                    if callable(ep_mgr_fn):
                        mask = ep_mgr_fn().query_active_mask()
                        mask_list = (
                            mask.cpu().tolist()
                            if hasattr(mask, "cpu")
                            else (
                                mask.tolist()
                                if callable(getattr(mask, "tolist", None))
                                else list(mask)
                            )
                        )
                        raise RuntimeError(
                            "Fault detected in EP all2all communication: "
                            "one or more ranks timed out during dispatch/combine. "
                            f"Mask: {mask_list}"
                        )
                    raise RuntimeError(
                        "Fault detected in EP all2all communication: "
                        "one or more ranks timed out during dispatch/combine."
                    )
            return self.model_runner_output

        setattr(cls, "get_output", _wrapped_get_output)
        setattr(cls, _PATCHED_OUTPUT_SLICE_ATTR, True)

    record_hook_status(
        HOOK_OUTPUT_SLICE,
        "on",
        detail={
            "overlay": has_overlay,
            "sink_events_fast_zero_guard": True,
            "late_admission_bypass": "deferred",
        },
    )
    return True


def install_v070_copy_524k_hook(
    copy_drafter_cls: Any | None = None,
    tilelang_copy_mod: Any | None = None,
    *,
    config: V070SpecConfig | None = None,
) -> bool:
    """Attach / verify Wave-2 ``SPARK_V070_COPY_524K`` (S4 trimmed)."""
    cfg = config or V070SpecConfig.from_env()
    if not cfg.copy_524k:
        record_hook_status(
            HOOK_COPY_524K,
            "idle",
            reason="SPARK_V070_COPY_524K=0 (opt-in disabled)",
        )
        return False

    dw_base = DualWindowCopyConfig.from_env()
    dw_cfg = DualWindowCopyConfig(
        enabled=True,
        enable_524k=True,
        head_window_tokens=dw_base.head_window_tokens,
        recent_window_tokens=dw_base.recent_window_tokens,
        dense_scan_limit=dw_base.dense_scan_limit,
        max_verify_len=dw_base.max_verify_len,
    )
    ok = install_copy_drafter_dual_window_hook(
        copy_drafter_cls=copy_drafter_cls,
        tilelang_copy_mod=tilelang_copy_mod,
        config=dw_cfg,
    )
    if not ok:
        record_hook_status(
            HOOK_COPY_524K,
            "off",
            reason="CopyDrafter / tilelang_copy not importable for 524K index",
            fix="Run inside spark-ds41f GPU worker container",
        )
        return False

    record_hook_status(
        HOOK_COPY_524K,
        "on",
        detail={
            "pos_bits": COPY_524K_POS_BITS,
            "max_anchor": COPY_524K_MAX_ANCHOR,
            "max_gen": COPY_524K_MAX_GEN,
            "odd_pos_deltas": [0, 1],
            "cross_window_ngrams": "prohibited",
        },
    )
    return True


def install_v080_copy_v3_hook(
    tilelang_copy_mod: Any | None = None,
    *,
    config: V070SpecConfig | None = None,
) -> bool:
    """Attach / verify Wave-2 ``SPARK_V080_COPY_V3`` (v0.8.0-S2 fast-ramp)."""
    cfg = config or V070SpecConfig.from_env()
    if not cfg.copy_v3:
        record_hook_status(
            HOOK_COPY_V3,
            "idle",
            reason="SPARK_V080_COPY_V3=0 (opt-in disabled)",
        )
        return False

    mod = tilelang_copy_mod
    if mod is None:
        try:
            import spark_ds41.sampling.tilelang_copy as _tc_mod

            mod = _tc_mod
        except Exception:
            mod = None

    has_overlay = bool(
        mod is not None and getattr(mod, "_SPARK_V080_COPY_V3_OVERLAY", False)
    )
    if not has_overlay:
        record_hook_status(
            HOOK_COPY_V3,
            "off",
            reason="spark_ds41.sampling.tilelang_copy v0.8.0 overlay not loaded",
            fix="Deploy patches/v070_upstream/tilelang_copy.py overlay in container",
        )
        return False

    record_hook_status(
        HOOK_COPY_V3,
        "on",
        detail={
            "overlay": True,
            "run_double2": COPY_V3_RUN_DOUBLE2,
            "run_double3": COPY_V3_RUN_DOUBLE3,
            "min_acceptance_estimate": COPY_V3_MIN_EST,
            "applied_before_cap": True,
        },
    )
    return True


def install_v070_spec_hooks(
    *,
    config: V070SpecConfig | None = None,
) -> dict[str, bool]:
    """Install all v0.7.0 speculation & output hooks and record attach_ledger status."""
    cfg = config or V070SpecConfig.from_env()
    return {
        HOOK_ADAPTIVE_TAU: install_v070_adaptive_tau_hook(config=cfg),
        HOOK_ROW_PRICE: install_v070_row_price_hook(config=cfg),
        HOOK_OUTPUT_SLICE: install_v070_output_slice_hook(config=cfg),
        HOOK_COPY_524K: install_v070_copy_524k_hook(config=cfg),
    }


def install_v080_spec_hooks(
    *,
    config: V070SpecConfig | None = None,
) -> dict[str, bool]:
    """Install all v0.7.0 + v0.8.0 speculation & output hooks and record attach_ledger status."""
    cfg = config or V070SpecConfig.from_env()
    from .v080_online_spec_controller import (
        HOOK_V080_SPEC_EWMA,
        install_v080_online_spec_controller_hook,
    )

    out = install_v070_spec_hooks(config=cfg)
    out[HOOK_COPY_V3] = install_v080_copy_v3_hook(config=cfg)
    out[HOOK_V080_SPEC_EWMA] = install_v080_online_spec_controller_hook()
    return out
