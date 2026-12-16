# SPDX-License-Identifier: Apache-2.0
"""Zero-sync Python ctypes / PyTorch wrapper + bit-exact CPU reference for libexpert_budget.so.

Wraps the single-CTA ``sm_121a`` batch hot-expert budget CUDA kernel
(``csrc/expert_budget_kernel.cu``):
  - ``ds41_expert_budget_apply_i32``: in-place ``int32`` ``topk_ids [M, K]`` + ``fp32`` ``topk_weights [M, K]``
  - ``ds41_expert_budget_apply_i64``: in-place ``int64`` ``topk_ids [M, K]`` + ``fp32`` ``topk_weights [M, K]``

FULL CUDA Graph capture safe:
  - ``ExpertBudgetState`` pins static device tensors ``ctrl`` (``int32[8]``),
    ``sched`` (``int64[8]``), and ``stats`` (``int64[17, 8]``) once at init.
  - ``apply(...)`` launches on ``torch.cuda.current_stream(device).cuda_stream``
    with zero host synchronization and zero dynamic allocations.
  - ``set_schedule(...)`` / ``schedule_switch(...)`` stages a synchronized
    ``at_calls`` transition in device memory so all TP ranks flip config on the
    exact same layer & step inside live CUDA Graphs without recapture.
  - Pure-Python ``apply_expert_budget_cpu_ref(...)`` matches the CUDA kernel
    bit-for-bit on CPU (works with PyTorch CPU tensors or plain Python lists).
"""

from __future__ import annotations

import ctypes
import math
import os
import struct
from pathlib import Path
from typing import Any

# ABI & compile-time bounds (must match csrc/expert_budget_kernel.h)
ABI_VERSION = 1
MAX_EXPERTS = 512
MAX_K = 16
QSCALE = 4096.0
DEFAULT_MAX_M = 512
MAX_SLOT_WEIGHT_CLAMP = 16384.0

# Device control buffer: int32[8] (32 B)
CTRL_WORDS = 8
CTRL_ARMED = 0
CTRL_P_BITS = 1
CTRL_KCAP = 2
CTRL_MAX_M = 3
CTRL_MIN_M = 4
CTRL_FLAGS = 5
CTRL_GENERATION = 6
CTRL_RESERVED = 7

# Control flags (ctrl[CTRL_FLAGS])
FLAG_DISABLE_STATS = 1

# Device synchronized schedule buffer: int64[8] (64 B)
SCHED_WORDS = 8
SCHED_CALL_COUNT = 0
SCHED_PENDING = 1
SCHED_AT_CALLS = 2
SCHED_NEXT_ARMED = 3
SCHED_NEXT_P_BITS = 4
SCHED_NEXT_KCAP = 5
SCHED_NEXT_MAX_M = 6
SCHED_NEXT_MIN_M = 7

# Device telemetry buffer: int64[17, 8] (1,088 B)
STAT_BUCKETS = 17
STAT_COLS = 8
STAT_CALLS = 0
STAT_ACTIVE_CALLS = 1
STAT_TOKENS = 2
STAT_EXPERTS_BEFORE = 3
STAT_EXPERTS_AFTER = 4
STAT_SLOTS_DROPPED = 5
STAT_ROWS_RESCUED = 6
STAT_MASS_KEPT_BPS = 7

STAT_BUCKET_LABELS: tuple[str, ...] = (
    "all",
    "1",
    "2",
    "3-4",
    "5-6",
    "7-8",
    "9-12",
    "13-16",
    "17-24",
    "25-32",
    "33-48",
    "49-64",
    "65-96",
    "97-128",
    "129-256",
    "257-512",
    ">512",
)


_F32_MAX = 3.4028234663852886e38


def _f32(x: float) -> float:
    """Round a Python float to IEEE-754 binary32 (round-to-nearest-even)."""
    if not math.isfinite(x):
        return x
    if x > _F32_MAX:
        return float("inf")
    if x < -_F32_MAX:
        return float("-inf")
    return struct.unpack("<f", struct.pack("<f", x))[0]


def float_to_i32_bits(value: float) -> int:
    """Pack a Python float into a signed 32-bit IEEE-754 bit pattern."""
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def i32_bits_to_float(bits: int) -> float:
    """Unpack a signed or unsigned 32-bit IEEE-754 bit pattern into a Python float."""
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


def m_bucket_index(m: int) -> int:
    """Map token batch size M >= 1 to telemetry bucket index 1..16 (matches CUDA)."""
    if m <= 1:
        return 1
    if m == 2:
        return 2
    if m <= 4:
        return 3
    if m <= 6:
        return 4
    if m <= 8:
        return 5
    if m <= 12:
        return 6
    if m <= 16:
        return 7
    if m <= 24:
        return 8
    if m <= 32:
        return 9
    if m <= 48:
        return 10
    if m <= 64:
        return 11
    if m <= 96:
        return 12
    if m <= 128:
        return 13
    if m <= 256:
        return 14
    if m <= 512:
        return 15
    return 16


def find_library(lib_path: str | Path | None = None) -> Path:
    """Locate compiled ``libexpert_budget.so`` via explicit path, env vars, or standard locations."""
    candidates: list[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    for env_key in ("DS41_EXPERT_BUDGET_LIB", "SPARK_EXPERT_BUDGET_LIB"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            candidates.append(Path(env_val))
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "build" / "libexpert_budget.so",
        here / "libexpert_budget.so",
        Path("/usr/local/lib/libexpert_budget.so"),
        Path("/opt/deepseek-v41-1214/csrc/build/libexpert_budget.so"),
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"libexpert_budget.so not found (searched: {searched}). "
        "Build on CUDA sm_121a with: make -C csrc libexpert_budget.so"
    )


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def load_library(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Load and bind ``libexpert_budget.so`` via ctypes (cached per resolved path)."""
    resolved = find_library(lib_path).resolve()
    if resolved in _LIB_CACHE:
        return _LIB_CACHE[resolved]

    lib = ctypes.CDLL(str(resolved))

    lib.ds41_expert_budget_abi_version.argtypes = []
    lib.ds41_expert_budget_abi_version.restype = ctypes.c_int

    abi = int(lib.ds41_expert_budget_abi_version())
    if abi != ABI_VERSION:
        raise RuntimeError(
            f"libexpert_budget.so ABI mismatch: library={abi}, expected={ABI_VERSION} ({resolved})"
        )

    apply_argtypes = [
        ctypes.c_void_p,  # topk_ids
        ctypes.c_void_p,  # topk_weights
        ctypes.c_uint32,  # M
        ctypes.c_uint32,  # K
        ctypes.c_uint32,  # E
        ctypes.c_void_p,  # ctrl_dev
        ctypes.c_void_p,  # sched_dev
        ctypes.c_void_p,  # stats_dev
        ctypes.c_void_p,  # cuda_stream
    ]
    lib.ds41_expert_budget_apply_i32.argtypes = apply_argtypes
    lib.ds41_expert_budget_apply_i32.restype = ctypes.c_int
    lib.ds41_expert_budget_apply_i64.argtypes = apply_argtypes
    lib.ds41_expert_budget_apply_i64.restype = ctypes.c_int

    _LIB_CACHE[resolved] = lib
    return lib


def is_available(lib_path: str | Path | None = None) -> bool:
    """Return True if ``libexpert_budget.so`` can be located and loaded cleanly."""
    try:
        load_library(lib_path)
        return True
    except (FileNotFoundError, OSError, RuntimeError):
        return False


def _is_torch_tensor(obj: Any) -> bool:
    return (
        hasattr(obj, "data_ptr")
        and hasattr(obj, "device")
        and hasattr(obj, "dtype")
        and hasattr(obj, "shape")
    )


def _resolve_cuda_stream(device: Any, stream: int | None) -> int:
    if stream is not None:
        return int(stream)
    import torch

    return int(torch.cuda.current_stream(device).cuda_stream)


def _stats_row_to_dict(row: list[int]) -> dict[str, Any]:
    calls = int(row[STAT_CALLS])
    active_calls = int(row[STAT_ACTIVE_CALLS])
    tokens = int(row[STAT_TOKENS])
    exp_before = int(row[STAT_EXPERTS_BEFORE])
    exp_after = int(row[STAT_EXPERTS_AFTER])
    slots_dropped = int(row[STAT_SLOTS_DROPPED])
    rows_rescued = int(row[STAT_ROWS_RESCUED])
    mass_bps_sum = int(row[STAT_MASS_KEPT_BPS])

    if active_calls > 0:
        avg_before = exp_before / active_calls
        avg_after = exp_after / active_calls
        avg_saved_pct = (
            (100.0 * (exp_before - exp_after) / exp_before) if exp_before > 0 else 0.0
        )
        avg_mass_kept_pct = (mass_bps_sum / active_calls) / 100.0
    else:
        avg_before = 0.0
        avg_after = 0.0
        avg_saved_pct = 0.0
        avg_mass_kept_pct = 100.0

    rescue_rate = (rows_rescued / tokens) if tokens > 0 else 0.0
    return {
        "calls": calls,
        "active_calls": active_calls,
        "tokens": tokens,
        "experts_before": exp_before,
        "experts_after": exp_after,
        "slots_dropped": slots_dropped,
        "rows_rescued": rows_rescued,
        "mass_kept_bps_sum": mass_bps_sum,
        "avg_experts_before": round(avg_before, 3),
        "avg_experts_after": round(avg_after, 3),
        "avg_experts_saved_pct": round(avg_saved_pct, 2),
        "avg_mass_kept_pct": round(avg_mass_kept_pct, 3),
        "rescue_rate": round(rescue_rate, 6),
    }


def decode_stats_table(
    raw_stats: Any,
    *,
    include_empty_buckets: bool = False,
) -> dict[str, Any]:
    """Decode a ``[17, 8]`` (or flat ``136``) stats table into a JSON-serializable summary."""
    if _is_torch_tensor(raw_stats):
        rows = raw_stats.detach().to("cpu").reshape(STAT_BUCKETS, STAT_COLS).tolist()
    elif len(raw_stats) == STAT_BUCKETS * STAT_COLS and not isinstance(raw_stats[0], (list, tuple)):
        rows = [
            [int(raw_stats[b * STAT_COLS + c]) for c in range(STAT_COLS)]
            for b in range(STAT_BUCKETS)
        ]
    else:
        rows = [[int(v) for v in r] for r in raw_stats]

    if len(rows) != STAT_BUCKETS or any(len(r) != STAT_COLS for r in rows):
        raise ValueError(f"Expected stats shape ({STAT_BUCKETS}, {STAT_COLS})")

    total = _stats_row_to_dict(rows[0])
    buckets: dict[str, dict[str, Any]] = {}
    for b in range(1, STAT_BUCKETS):
        entry = _stats_row_to_dict(rows[b])
        if include_empty_buckets or entry["calls"] > 0:
            buckets[STAT_BUCKET_LABELS[b]] = entry
    return {"total": total, "buckets": buckets}


def _record_stats_py(
    stats_rows: list[list[int]] | None,
    m: int,
    *,
    active: bool,
    experts_before: int = 0,
    experts_after: int = 0,
    slots_dropped: int = 0,
    rows_rescued: int = 0,
    bps: int = 0,
) -> None:
    if stats_rows is None:
        return
    b = m_bucket_index(m)
    for bucket in (0, b):
        row = stats_rows[bucket]
        row[STAT_CALLS] += 1
        row[STAT_TOKENS] += m
        if active:
            row[STAT_ACTIVE_CALLS] += 1
            row[STAT_EXPERTS_BEFORE] += experts_before
            row[STAT_EXPERTS_AFTER] += experts_after
            row[STAT_SLOTS_DROPPED] += slots_dropped
            row[STAT_ROWS_RESCUED] += rows_rescued
            row[STAT_MASS_KEPT_BPS] += bps


def apply_expert_budget_cpu_ref(
    topk_ids: Any,
    topk_weights: Any,
    num_experts: int,
    ctrl: Any,
    sched: Any = None,
    stats: Any = None,
) -> None:
    """Bit-exact pure-Python CPU reference matching ``csrc/expert_budget_kernel.cu``.

    Accepts either PyTorch CPU tensors (``int32``/``int64`` ``topk_ids``, ``float32``
    ``topk_weights``, ``int32`` ``ctrl``, optional ``int64`` ``sched``/``stats``) or
    plain Python lists (mutated in-place).
    """
    e_num = int(num_experts)
    if e_num <= 0 or e_num > MAX_EXPERTS:
        raise ValueError(f"num_experts={e_num} must be in [1, {MAX_EXPERTS}]")

    ids_is_tensor = _is_torch_tensor(topk_ids)
    w_is_tensor = _is_torch_tensor(topk_weights)
    ctrl_is_tensor = _is_torch_tensor(ctrl)
    sched_is_tensor = sched is not None and _is_torch_tensor(sched)
    stats_is_tensor = stats is not None and _is_torch_tensor(stats)

    if ids_is_tensor != w_is_tensor:
        raise TypeError("topk_ids and topk_weights must both be tensors or both be Python lists")

    if ids_is_tensor:
        if topk_ids.ndim != 2 or topk_weights.ndim != 2:
            raise ValueError("topk_ids and topk_weights must be 2D [M, K]")
        if tuple(topk_ids.shape) != tuple(topk_weights.shape):
            raise ValueError(
                f"shape mismatch: topk_ids={tuple(topk_ids.shape)} vs "
                f"topk_weights={tuple(topk_weights.shape)}"
            )
        m_rows, k_cols = int(topk_ids.shape[0]), int(topk_ids.shape[1])
        ids_rows = topk_ids.tolist()
        w_rows = topk_weights.tolist()
    else:
        m_rows = len(topk_ids)
        if len(topk_weights) != m_rows:
            raise ValueError("topk_ids and topk_weights row counts differ")
        k_cols = len(topk_ids[0]) if m_rows > 0 else 1
        ids_rows = topk_ids
        w_rows = topk_weights

    if k_cols <= 0 or k_cols > MAX_K:
        raise ValueError(f"K={k_cols} must be in [1, {MAX_K}]")
    if m_rows == 0:
        return

    ctrl_buf = ctrl.reshape(-1).tolist() if ctrl_is_tensor else ctrl
    if len(ctrl_buf) < CTRL_WORDS:
        raise ValueError(f"ctrl must have at least {CTRL_WORDS} int32 elements")

    sched_buf = None
    if sched is not None:
        sched_buf = sched.reshape(-1).tolist() if sched_is_tensor else sched
        if len(sched_buf) < SCHED_WORDS:
            raise ValueError(f"sched must have at least {SCHED_WORDS} int64 elements")

    stats_rows: list[list[int]] | None = None
    stats_flat = False
    if stats is not None:
        if stats_is_tensor:
            stats_rows = stats.reshape(STAT_BUCKETS, STAT_COLS).tolist()
        elif len(stats) == STAT_BUCKETS * STAT_COLS and not isinstance(stats[0], list):
            stats_flat = True
            stats_rows = [
                [int(stats[b * STAT_COLS + c]) for c in range(STAT_COLS)]
                for b in range(STAT_BUCKETS)
            ]
        else:
            stats_rows = stats

    def _writeback_meta() -> None:
        if ctrl_is_tensor:
            ctrl.reshape(-1)[:CTRL_WORDS].copy_(ctrl.new_tensor(ctrl_buf[:CTRL_WORDS]))
        if sched_is_tensor and sched_buf is not None:
            sched.reshape(-1)[:SCHED_WORDS].copy_(sched.new_tensor(sched_buf[:SCHED_WORDS]))
        if stats is not None and stats_rows is not None:
            if stats_is_tensor:
                stats.reshape(STAT_BUCKETS, STAT_COLS).copy_(stats.new_tensor(stats_rows))
            elif stats_flat:
                for b in range(STAT_BUCKETS):
                    base = b * STAT_COLS
                    for c in range(STAT_COLS):
                        stats[base + c] = stats_rows[b][c]

    # Phase 0: Synchronized schedule commit + control decode
    if sched_buf is not None:
        sched_buf[SCHED_CALL_COUNT] = int(sched_buf[SCHED_CALL_COUNT]) + 1
        cur_calls = sched_buf[SCHED_CALL_COUNT]
        if int(sched_buf[SCHED_PENDING]) != 0 and cur_calls >= int(sched_buf[SCHED_AT_CALLS]):
            ctrl_buf[CTRL_ARMED] = int(sched_buf[SCHED_NEXT_ARMED])
            # Re-wrap via signed 32-bit int to match C static_cast<int32_t>(uint32_t(...))
            raw_p = int(sched_buf[SCHED_NEXT_P_BITS]) & 0xFFFFFFFF
            ctrl_buf[CTRL_P_BITS] = raw_p - 0x100000000 if raw_p >= 0x80000000 else raw_p
            ctrl_buf[CTRL_KCAP] = int(sched_buf[SCHED_NEXT_KCAP])
            ctrl_buf[CTRL_MAX_M] = int(sched_buf[SCHED_NEXT_MAX_M])
            ctrl_buf[CTRL_MIN_M] = int(sched_buf[SCHED_NEXT_MIN_M])
            ctrl_buf[CTRL_GENERATION] = int(ctrl_buf[CTRL_GENERATION]) + 1
            sched_buf[SCHED_PENDING] = 0

    armed = int(ctrl_buf[CTRL_ARMED])
    p_val = i32_bits_to_float(int(ctrl_buf[CTRL_P_BITS]))
    kcap = int(ctrl_buf[CTRL_KCAP])
    raw_max = int(ctrl_buf[CTRL_MAX_M])
    raw_min = int(ctrl_buf[CTRL_MIN_M])
    flags = int(ctrl_buf[CTRL_FLAGS])

    eff_max_m = raw_max if raw_max > 0 else DEFAULT_MAX_M
    eff_min_m = raw_min if raw_min > 0 else 1
    stats_enabled = (stats_rows is not None) and ((flags & FLAG_DISABLE_STATS) == 0)

    pass_through = (
        (armed == 0)
        or (not math.isfinite(p_val))
        or (p_val >= 1.0 and kcap <= 0)
        or (m_rows < eff_min_m)
        or (m_rows > eff_max_m)
    )
    if pass_through:
        if stats_enabled:
            _record_stats_py(stats_rows, m_rows, active=False)
        _writeback_meta()
        return

    if p_val < 0.0:
        p_val = 0.0
    elif p_val > 1.0:
        p_val = 1.0
    p_val = _f32(p_val)

    # Phase 1: Quantized mass histogram (QSCALE=4096, IEEE round-to-nearest-even)
    mass = [0] * e_num
    for r in range(m_rows):
        row_ids = ids_rows[r]
        row_ws = w_rows[r]
        for k in range(k_cols):
            eid = int(row_ids[k])
            if 0 <= eid < e_num:
                w_f32 = _f32(float(row_ws[k]))
                if math.isfinite(w_f32) and w_f32 > 0.0:
                    clamped = MAX_SLOT_WEIGHT_CLAMP if w_f32 > MAX_SLOT_WEIGHT_CLAMP else w_f32
                    q = int(round(_f32(clamped * QSCALE)))
                    if q == 0:
                        q = 1
                    mass[eid] += q

    # Phase 2: Total mass, max mass, unique active experts before budget
    total_mass = 0
    max_mass = 0
    active_before = 0
    for m_e in mass:
        if m_e > 0:
            total_mass += m_e
            if m_e > max_mass:
                max_mass = m_e
            active_before += 1

    if total_mass == 0:
        if stats_enabled:
            _record_stats_py(stats_rows, m_rows, active=False)
        _writeback_meta()
        return

    raw_target = float(total_mass) * float(p_val)
    target_mass = int(math.ceil(raw_target))
    if target_mass < 1:
        target_mass = 1
    elif target_mass > total_mass:
        target_mass = total_mass

    # Phase 3: Unified monotonic binary search for exact threshold tau*
    lo = 1
    hi = max_mass + 1
    while lo + 1 < hi:
        mid = lo + ((hi - lo) >> 1)
        ge_sum = 0
        ge_cnt = 0
        for m_e in mass:
            if m_e >= mid:
                ge_sum += m_e
                ge_cnt += 1
        if (ge_sum >= target_mass) or (kcap > 0 and ge_cnt >= kcap):
            lo = mid
        else:
            hi = mid
    tau = lo

    # Phase 4: Exact deterministic tie-break at mass[e] == tau (ascending e)
    gt_sum = 0
    gt_cnt = 0
    for m_e in mass:
        if m_e > tau:
            gt_sum += m_e
            gt_cnt += 1

    rem_mass = target_mass - gt_sum if target_mass > gt_sum else 0
    need_p = (rem_mass + tau - 1) // tau if rem_mass > 0 else 0
    ties_take = need_p
    if kcap > 0:
        cap_rem = kcap - gt_cnt if kcap > gt_cnt else 0
        if cap_rem < ties_take:
            ties_take = cap_rem

    keep = [False] * e_num
    rescued = [False] * e_num
    ties_left = ties_take
    first_kept = -1
    for e in range(e_num):
        m_e = mass[e]
        if m_e > tau:
            keep[e] = True
        elif m_e == tau and ties_left > 0:
            keep[e] = True
            ties_left -= 1
        if keep[e] and first_kept < 0:
            first_kept = e

    # Phase 5: Row-wise remap, exact FP32 row-sum rescaling, and argmax rescue
    slots_dropped = 0
    rows_rescued = 0
    for r in range(m_rows):
        row_ids = ids_rows[r]
        row_ws = w_rows[r]
        eids = [int(row_ids[k]) for k in range(k_cols)]
        ws = [float(row_ws[k]) for k in range(k_cols)]
        valid = [0 <= eids[k] < e_num for k in range(k_cols)]
        kept_slot = [False] * k_cols

        n_valid = 0
        n_kept = 0
        row_sum = 0.0
        kept_sum = 0.0
        best_k = -1
        best_w = -1.0
        donor_k = -1
        donor_w = -1.0

        for k in range(k_cols):
            if not valid[k]:
                continue
            n_valid += 1
            w_f32 = _f32(ws[k])
            pos = math.isfinite(w_f32) and w_f32 > 0.0
            w_pos = w_f32 if pos else 0.0
            row_sum = _f32(row_sum + w_pos)
            if best_k < 0 or (pos and w_f32 > best_w):
                best_k = k
                if pos:
                    best_w = w_f32
            if keep[eids[k]]:
                kept_slot[k] = True
                n_kept += 1
                kept_sum = _f32(kept_sum + w_pos)
                if donor_k < 0 or (pos and w_f32 > donor_w):
                    donor_k = k
                    if pos:
                        donor_w = w_f32

        if n_valid == 0 or n_kept == n_valid:
            continue

        if row_sum <= 0.0:
            target_donor = eids[donor_k] if donor_k >= 0 else first_kept
            for k in range(k_cols):
                if valid[k] and not kept_slot[k]:
                    row_ids[k] = target_donor
                    row_ws[k] = 0.0
                    slots_dropped += 1
            continue

        if n_kept == 0 or kept_sum <= 0.0:
            rescue_eid = eids[best_k]
            rescued[rescue_eid] = True
            rows_rescued += 1
            for k in range(k_cols):
                if not valid[k]:
                    continue
                if k == best_k:
                    row_ws[k] = row_sum
                else:
                    row_ids[k] = rescue_eid
                    row_ws[k] = 0.0
                    slots_dropped += 1
            continue

        donor_eid = eids[donor_k]
        scale = _f32(row_sum / kept_sum)
        for k in range(k_cols):
            if not valid[k]:
                continue
            if kept_slot[k]:
                w_f32 = _f32(ws[k])
                row_ws[k] = _f32(w_f32 * scale) if (math.isfinite(w_f32) and w_f32 > 0.0) else 0.0
            else:
                row_ids[k] = donor_eid
                row_ws[k] = 0.0
                slots_dropped += 1

    # Phase 6: Telemetry & write-back
    if stats_enabled:
        after_cnt = 0
        final_mass = 0
        for e in range(e_num):
            if keep[e] or rescued[e]:
                after_cnt += 1
                final_mass += mass[e]
        bps = (
            10000
            if final_mass >= total_mass
            else (final_mass * 10000 + (total_mass >> 1)) // total_mass
        )
        _record_stats_py(
            stats_rows,
            m_rows,
            active=True,
            experts_before=active_before,
            experts_after=after_cnt,
            slots_dropped=slots_dropped,
            rows_rescued=rows_rescued,
            bps=bps,
        )

    if ids_is_tensor:
        topk_ids.copy_(topk_ids.new_tensor(ids_rows))
        topk_weights.copy_(topk_weights.new_tensor(w_rows))
    _writeback_meta()


def apply_expert_budget(
    topk_ids: Any,
    topk_weights: Any,
    num_experts: int,
    ctrl: Any,
    sched: Any = None,
    stats: Any = None,
    *,
    stream: int | None = None,
    lib_path: str | Path | None = None,
    _lib: ctypes.CDLL | None = None,
) -> None:
    """Apply single-CTA batch hot-expert budget in-place on ``(topk_ids, topk_weights)``.

    On CUDA tensors, dispatches directly to ``libexpert_budget.so`` on the current CUDA
    stream with zero host sync and zero dynamic allocation (FULL CUDA Graph safe).
    On CPU tensors or Python lists, runs the bit-exact ``apply_expert_budget_cpu_ref``.
    """
    if not _is_torch_tensor(topk_ids):
        apply_expert_budget_cpu_ref(topk_ids, topk_weights, num_experts, ctrl, sched, stats)
        return

    import torch

    if not topk_ids.is_cuda:
        apply_expert_budget_cpu_ref(topk_ids, topk_weights, num_experts, ctrl, sched, stats)
        return

    if topk_ids.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError(
            f"topk_ids and topk_weights must be 2D [M, K], got {tuple(topk_ids.shape)} and {tuple(topk_weights.shape)}"
        )
    if tuple(topk_ids.shape) != tuple(topk_weights.shape):
        raise ValueError(
            f"shape mismatch: topk_ids={tuple(topk_ids.shape)} vs topk_weights={tuple(topk_weights.shape)}"
        )
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"topk_ids must be int32 or int64, got {topk_ids.dtype}")
    if topk_weights.dtype != torch.float32:
        raise TypeError(f"topk_weights must be float32, got {topk_weights.dtype}")
    if not topk_ids.is_contiguous() or not topk_weights.is_contiguous():
        raise ValueError("topk_ids and topk_weights must be contiguous")
    if topk_weights.device != topk_ids.device:
        raise ValueError("topk_ids and topk_weights must reside on the same CUDA device")

    if not ctrl.is_cuda or ctrl.device != topk_ids.device:
        raise ValueError("ctrl must reside on the same CUDA device as topk_ids")
    if ctrl.dtype != torch.int32 or not ctrl.is_contiguous() or ctrl.numel() < CTRL_WORDS:
        raise ValueError(f"ctrl must be contiguous int32 with >= {CTRL_WORDS} elements")

    sched_ptr = 0
    if sched is not None:
        if (
            not sched.is_cuda
            or sched.device != topk_ids.device
            or sched.dtype != torch.int64
            or not sched.is_contiguous()
            or sched.numel() < SCHED_WORDS
        ):
            raise ValueError(
                f"sched must be contiguous CUDA int64 on {topk_ids.device} with >= {SCHED_WORDS} elements"
            )
        sched_ptr = int(sched.data_ptr())

    stats_ptr = 0
    if stats is not None:
        if (
            not stats.is_cuda
            or stats.device != topk_ids.device
            or stats.dtype != torch.int64
            or not stats.is_contiguous()
            or stats.numel() < STAT_BUCKETS * STAT_COLS
        ):
            raise ValueError(
                f"stats must be contiguous CUDA int64 on {topk_ids.device} "
                f"with >= {STAT_BUCKETS * STAT_COLS} elements"
            )
        stats_ptr = int(stats.data_ptr())

    m_rows, k_cols = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    if m_rows == 0:
        return
    if k_cols <= 0 or k_cols > MAX_K:
        raise ValueError(f"K={k_cols} must be in [1, {MAX_K}]")
    e_num = int(num_experts)
    if e_num <= 0 or e_num > MAX_EXPERTS:
        raise ValueError(f"num_experts={e_num} must be in [1, {MAX_EXPERTS}]")

    lib = _lib if _lib is not None else load_library(lib_path)
    stream_ptr = _resolve_cuda_stream(topk_ids.device, stream)
    fn = (
        lib.ds41_expert_budget_apply_i32
        if topk_ids.dtype == torch.int32
        else lib.ds41_expert_budget_apply_i64
    )
    rc = int(
        fn(
            ctypes.c_void_p(int(topk_ids.data_ptr())),
            ctypes.c_void_p(int(topk_weights.data_ptr())),
            ctypes.c_uint32(m_rows),
            ctypes.c_uint32(k_cols),
            ctypes.c_uint32(e_num),
            ctypes.c_void_p(int(ctrl.data_ptr())),
            ctypes.c_void_p(sched_ptr),
            ctypes.c_void_p(stats_ptr),
            ctypes.c_void_p(stream_ptr),
        )
    )
    if rc != 0:
        raise RuntimeError(f"ds41_expert_budget_apply failed with error code {rc}")


class ExpertBudgetState:
    """Device-resident state container for FULL-CUDA-Graph-safe hot-expert budgeting.

    Allocates static ``ctrl`` (``int32[8]``), ``sched`` (``int64[8]``), and
    ``stats`` (``int64[17, 8]``) buffers once on construction so tensor addresses
    never move across CUDA Graph captures or live config switches.
    """

    def __init__(
        self,
        *,
        device: Any = "cuda",
        armed: bool = False,
        p: float = 0.95,
        kcap: int = 0,
        max_m: int = DEFAULT_MAX_M,
        min_m: int = 1,
        record_stats: bool = True,
        lib_path: str | Path | None = None,
    ) -> None:
        self.lib_path = Path(lib_path) if lib_path is not None else None
        self._python_mode = str(device) == "python"
        self._lib: ctypes.CDLL | None = None

        if self._python_mode:
            self.device = "python"
            self.ctrl: Any = [0] * CTRL_WORDS
            self.sched: Any = [0] * SCHED_WORDS
            self.stats: Any = [[0] * STAT_COLS for _ in range(STAT_BUCKETS)]
            self._ctrl_cpu = None
            self._sched_cpu = None
            self._zero_i64_cpu = None
            self._one_i64_cpu = None
        else:
            import torch

            dev = torch.device(device)
            self.device = dev
            self.ctrl = torch.zeros(CTRL_WORDS, dtype=torch.int32, device=dev)
            self.sched = torch.zeros(SCHED_WORDS, dtype=torch.int64, device=dev)
            self.stats = torch.zeros((STAT_BUCKETS, STAT_COLS), dtype=torch.int64, device=dev)
            use_pin = dev.type == "cuda"

            def _alloc_cpu(vals: Any, dtype: Any) -> Any:
                if isinstance(vals, int):
                    t = torch.zeros(vals, dtype=dtype, device="cpu")
                else:
                    t = torch.tensor(vals, dtype=dtype, device="cpu")
                if use_pin:
                    try:
                        return t.pin_memory()
                    except Exception:
                        return t
                return t

            self._ctrl_cpu = _alloc_cpu(CTRL_WORDS, torch.int32)
            self._sched_cpu = _alloc_cpu(SCHED_WORDS, torch.int64)
            self._zero_i64_cpu = _alloc_cpu([0], torch.int64)
            self._one_i64_cpu = _alloc_cpu([1], torch.int64)
            if dev.type == "cuda":
                self._lib = load_library(self.lib_path)

        self.set_config(
            armed=armed,
            p=p,
            kcap=kcap,
            max_m=max_m,
            min_m=min_m,
            record_stats=record_stats,
            increment_generation=False,
        )

    def apply(
        self,
        topk_ids: Any,
        topk_weights: Any,
        num_experts: int = 384,
        *,
        stream: int | None = None,
    ) -> None:
        """Apply hot-expert budget in-place (zero host sync, FULL CUDA Graph safe)."""
        if self._python_mode:
            apply_expert_budget_cpu_ref(
                topk_ids, topk_weights, num_experts, self.ctrl, self.sched, self.stats
            )
            return
        apply_expert_budget(
            topk_ids,
            topk_weights,
            num_experts,
            self.ctrl,
            self.sched,
            self.stats,
            stream=stream,
            lib_path=self.lib_path,
            _lib=self._lib,
        )

    @staticmethod
    def _decode_config_lists(c: list[int], s: list[int]) -> dict[str, Any]:
        return {
            "armed": bool(c[CTRL_ARMED]),
            "p": round(i32_bits_to_float(c[CTRL_P_BITS]), 6),
            "kcap": int(c[CTRL_KCAP]),
            "max_m": int(c[CTRL_MAX_M]) if int(c[CTRL_MAX_M]) > 0 else DEFAULT_MAX_M,
            "min_m": int(c[CTRL_MIN_M]) if int(c[CTRL_MIN_M]) > 0 else 1,
            "record_stats": (int(c[CTRL_FLAGS]) & FLAG_DISABLE_STATS) == 0,
            "generation": int(c[CTRL_GENERATION]),
            "call_count": int(s[SCHED_CALL_COUNT]),
            "pending_switch": bool(s[SCHED_PENDING]),
            "at_calls": int(s[SCHED_AT_CALLS]),
            "next_armed": bool(s[SCHED_NEXT_ARMED]),
            "next_p": round(i32_bits_to_float(s[SCHED_NEXT_P_BITS]), 6),
            "next_kcap": int(s[SCHED_NEXT_KCAP]),
            "next_max_m": int(s[SCHED_NEXT_MAX_M]) if int(s[SCHED_NEXT_MAX_M]) > 0 else DEFAULT_MAX_M,
            "next_min_m": int(s[SCHED_NEXT_MIN_M]) if int(s[SCHED_NEXT_MIN_M]) > 0 else 1,
        }

    def set_config(
        self,
        *,
        armed: bool | None = None,
        p: float | None = None,
        kcap: int | None = None,
        max_m: int | None = None,
        min_m: int | None = None,
        record_stats: bool | None = None,
        increment_generation: bool = True,
        readback: bool = True,
    ) -> dict[str, Any]:
        """Update live ``ctrl`` buffer in-place.

        Pass ``readback=False`` on a dedicated non-capturing CUDA control stream to
        issue a pure async H2D update with zero D2H host synchronization.
        """
        if self._python_mode:
            buf = self.ctrl
        else:
            if readback:
                self._ctrl_cpu.copy_(self.ctrl)
            buf = self._ctrl_cpu

        if armed is not None:
            buf[CTRL_ARMED] = 1 if armed else 0
        if p is not None:
            buf[CTRL_P_BITS] = float_to_i32_bits(float(p))
        if kcap is not None:
            buf[CTRL_KCAP] = int(kcap)
        if max_m is not None:
            buf[CTRL_MAX_M] = int(max_m)
        if min_m is not None:
            buf[CTRL_MIN_M] = int(min_m)
        if record_stats is not None:
            flags = int(buf[CTRL_FLAGS])
            if record_stats:
                flags &= ~FLAG_DISABLE_STATS
            else:
                flags |= FLAG_DISABLE_STATS
            buf[CTRL_FLAGS] = flags
        if increment_generation:
            buf[CTRL_GENERATION] = int(buf[CTRL_GENERATION]) + 1

        if not self._python_mode:
            self.ctrl.copy_(self._ctrl_cpu, non_blocking=not readback)
            if not readback:
                return self._decode_config_lists(
                    self._ctrl_cpu.tolist(), self._sched_cpu.tolist()
                )
        return self.read_config()

    def set_schedule(
        self,
        *,
        at_calls: int,
        armed: bool,
        p: float = 0.95,
        kcap: int = 0,
        max_m: int = DEFAULT_MAX_M,
        min_m: int = 1,
        readback: bool = True,
    ) -> dict[str, Any]:
        """Stage a lockstep ``at_calls`` transition in ``sched`` (commits inside GPU kernel).

        Pass ``readback=False`` on a dedicated non-capturing CUDA control stream to
        stage the transition asynchronously with zero D2H host synchronization.
        """
        payload = [
            int(at_calls),
            1 if armed else 0,
            int(float_to_i32_bits(float(p))),
            int(kcap),
            int(max_m),
            int(min_m),
        ]
        if self._python_mode:
            self.sched[SCHED_PENDING] = 0
            for idx, val in enumerate(payload, start=SCHED_AT_CALLS):
                self.sched[idx] = val
            self.sched[SCHED_PENDING] = 1
            return self.read_config()

        nb = not readback
        # Clear pending using immutable pinned 0, write payload [2..7], then arm using
        # immutable pinned 1 so async H2D DMAs never race on the pending staging word.
        self.sched[SCHED_PENDING : SCHED_PENDING + 1].copy_(
            self._zero_i64_cpu, non_blocking=nb
        )
        for idx, val in enumerate(payload, start=SCHED_AT_CALLS):
            self._sched_cpu[idx] = val
        self.sched[SCHED_AT_CALLS:SCHED_WORDS].copy_(
            self._sched_cpu[SCHED_AT_CALLS:SCHED_WORDS], non_blocking=nb
        )
        self._sched_cpu[SCHED_PENDING] = 1
        self.sched[SCHED_PENDING : SCHED_PENDING + 1].copy_(
            self._one_i64_cpu, non_blocking=nb
        )
        if not readback:
            return self._decode_config_lists(
                self._ctrl_cpu.tolist(), self._sched_cpu.tolist()
            )
        return self.read_config()

    schedule_switch = set_schedule

    def cancel_schedule(self, *, non_blocking: bool = False) -> None:
        """Disarm any pending scheduled switch without modifying current ``ctrl``."""
        if self._python_mode:
            self.sched[SCHED_PENDING] = 0
        else:
            self._sched_cpu[SCHED_PENDING] = 0
            self.sched[SCHED_PENDING : SCHED_PENDING + 1].copy_(
                self._zero_i64_cpu, non_blocking=non_blocking
            )

    def call_count(self) -> int:
        """Return monotonic kernel launch count (control-plane read)."""
        if self._python_mode:
            return int(self.sched[SCHED_CALL_COUNT])
        return int(self.sched[SCHED_CALL_COUNT].item())

    def reset_stats(self) -> None:
        """Zero all ``17x8`` telemetry counters in-place."""
        if self._python_mode:
            for b in range(STAT_BUCKETS):
                for c in range(STAT_COLS):
                    self.stats[b][c] = 0
        else:
            self.stats.zero_()

    def read_config(self) -> dict[str, Any]:
        """Read current device ``ctrl`` and ``sched`` snapshot as a JSON-safe dict."""
        if self._python_mode:
            c = [int(v) for v in self.ctrl]
            s = [int(v) for v in self.sched]
        else:
            c = self.ctrl.detach().to("cpu").tolist()
            s = self.sched.detach().to("cpu").tolist()
        return self._decode_config_lists(c, s)

    def read_stats(self, *, include_empty_buckets: bool = False) -> dict[str, Any]:
        """Read ``17x8`` telemetry table + current config snapshot (JSON-serializable)."""
        summary = decode_stats_table(
            self.stats, include_empty_buckets=include_empty_buckets
        )
        summary["config"] = self.read_config()
        return summary
