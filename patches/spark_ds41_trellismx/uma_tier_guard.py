# SPDX-License-Identifier: Apache-2.0
"""Strict dual-node GB10 UMA Auto-Tier Guard (v0.7.1 / v0.8.0).

Implements the locked UMA excursion & tier admission contract grounded in the
1,931+-request 6-phase real-production multi-turn replay (`RESULTS-V0.7.0.md:125`):
    - Observed head UMA excursion: 3,921.9 MiB idle -> 1,606.4 MiB min = 2,316 MiB
    - Contingency reserve: +64 MiB (total excursion budget = 2,380 MiB)

Mandatory Tier Table (evaluated independently on BOTH Head and Worker nodes,
with ZERO unconditional ``APISERVER_MODE=offnode`` exemptions and ZERO
speculative memory credits):
    * Baseline (1.20 GiB KV / 64 MiB SLRU):
        increment =   0 MiB | required pre-expansion idle >= 3,916 MiB | floor = 1,536 MiB
    * Tier 1.25/128 (1.25 GiB KV / 128 MiB SLRU):
        increment = 116 MiB | required pre-expansion idle >= 4,544 MiB | floor = 2,048 MiB
    * Tier 1.50/128 (1.50 GiB KV / 128 MiB SLRU):
        increment = 372 MiB | required pre-expansion idle >= 4,800 MiB | floor = 2,048 MiB

Fail-Closed P0-12 Invariants:
    1. Every storage expansion (whether via ``SPARK_V080_EXPANDED_KV != 0`` OR
       manual ``KV_CACHE_GIB > 1.20`` / ``SPARK_ENGRAM_SLRU_BUDGET_MIB > ref``)
       requires measured dual-node loaded-baseline idle ``MemAvailable`` BEFORE
       constructing either Worker or Head launch command.
    2. Unloaded cold-host ``MemAvailable`` readings (``> 32,768 MiB`` on 121 GiB
       GB10 where the ~113 GiB model is not resident) are rejected as invalid
       baseline-loaded idle telemetry so fresh launches never fail open.
    3. ``requested_tier="auto"`` is ONLY valid in ``phase="pre_expansion"``,
       producing an immutable latched concrete tier (``"baseline"``,
       ``"1.25/128"``, or ``"1.50/128"``). ``phase="post_expansion"`` strictly
       requires the concrete latched tier and never re-runs ``auto``.

Pure-stdlib module (zero ``torch`` / ``numpy`` imports).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
import shlex
import sys
from typing import Any

OBSERVED_EXCURSION_MIB: int = 2316
CONTINGENCY_MIB: int = 64
EXCURSION_BUDGET_MIB: int = OBSERVED_EXCURSION_MIB + CONTINGENCY_MIB  # 2380

BASELINE_KV_GIB: float = 1.20
BASELINE_SLRU_MIB: int = 64
BASELINE_TEXT_ONLY_SLRU_MIB: int = 128
BASELINE_FLOOR_MIB: int = 1536
EXPANDED_FLOOR_MIB: int = 2048

# Loaded-engine idle MemAvailable on 121.69 GiB GB10 with ~113 GiB model resident
# is ~3..16 GiB; values > 32 GiB indicate an unloaded host where model weights
# are not yet allocated and MUST NOT be accepted as loaded-engine idle headroom.
MAX_VALID_LOADED_IDLE_MIB: float = 32768.0

BASELINE_IDLE_MIN_MIB: int = BASELINE_FLOOR_MIB + EXCURSION_BUDGET_MIB  # 3916
TIER_125_INCREMENT_MIB: int = 116  # ceil((1.25 - 1.20) * 1024) + (128 - 64) = 52 + 64
TIER_125_IDLE_MIN_MIB: int = (
    EXPANDED_FLOOR_MIB + EXCURSION_BUDGET_MIB + TIER_125_INCREMENT_MIB
)  # 4544
TIER_150_INCREMENT_MIB: int = 372  # ceil((1.50 - 1.20) * 1024) + (128 - 64) = 308 + 64
TIER_150_IDLE_MIN_MIB: int = (
    EXPANDED_FLOOR_MIB + EXCURSION_BUDGET_MIB + TIER_150_INCREMENT_MIB
)  # 4800
POST_EXPANSION_EXPANDED_IDLE_MIN_MIB: int = (
    EXPANDED_FLOOR_MIB + EXCURSION_BUDGET_MIB
)  # 4428

# Measured upper-bound host/UMA allocations for opt-in v0.8.0 slices
KVPEER_V2_SLAB_MIB: int = 24  # 4 stripes x 6 MiB pooled slab
RECALL_SLRU_BANK_MIB: int = 7  # 6.5 MiB bounded recall bank rounded up


@dataclass(frozen=True)
class UMATierSpec:
    """Static definition of one locked UMA storage tier."""

    name: str
    kv_gib: float
    kv_gib_str: str
    slru_mib: int
    increment_mib: int
    projected_floor_mib: int
    required_pre_idle_mib: int


TIER_SPECS: dict[str, UMATierSpec] = {
    "baseline": UMATierSpec(
        name="baseline",
        kv_gib=1.20,
        kv_gib_str="1.20",
        slru_mib=64,
        increment_mib=0,
        projected_floor_mib=BASELINE_FLOOR_MIB,
        required_pre_idle_mib=BASELINE_IDLE_MIN_MIB,
    ),
    "1.25/128": UMATierSpec(
        name="1.25/128",
        kv_gib=1.25,
        kv_gib_str="1.25",
        slru_mib=128,
        increment_mib=TIER_125_INCREMENT_MIB,
        projected_floor_mib=EXPANDED_FLOOR_MIB,
        required_pre_idle_mib=TIER_125_IDLE_MIN_MIB,
    ),
    "1.50/128": UMATierSpec(
        name="1.50/128",
        kv_gib=1.50,
        kv_gib_str="1.50",
        slru_mib=128,
        increment_mib=TIER_150_INCREMENT_MIB,
        projected_floor_mib=EXPANDED_FLOOR_MIB,
        required_pre_idle_mib=TIER_150_IDLE_MIN_MIB,
    ),
}


@dataclass(frozen=True)
class UMATierDecision:
    """Outcome of an independent dual-node UMA tier evaluation."""

    allowed: bool
    requested_tier: str
    selected_tier: str
    phase: str
    required_idle_mib: int
    projected_floor_mib: int
    increment_mib: int
    extra_alloc_mib: int
    head_idle_mib: float
    worker_idle_mib: float
    head_pass: bool
    worker_pass: bool
    target_kv_gib: str
    target_slru_mib: int
    target_admission_floor_mib: int
    apiserver_mode: str
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_expanded_kv_tier(raw: str | int | float | None) -> str:
    """Normalize ``SPARK_V080_EXPANDED_KV`` to a canonical tier key."""
    if raw is None:
        return "baseline"
    s = str(raw).strip().lower()
    if s in ("", "0", "off", "false", "no", "baseline"):
        return "baseline"
    if s in ("1", "1.25", "1.25g", "1.25gib", "1.25/128", "tier1"):
        return "1.25/128"
    if s in ("2", "1.5", "1.50", "1.5g", "1.50g", "1.50gib", "1.50/128", "tier2"):
        return "1.50/128"
    if s == "auto":
        return "auto"
    raise ValueError(
        f"Invalid SPARK_V080_EXPANDED_KV={raw!r}; expected 0|1|2|1.25|1.50|auto"
    )


def has_manual_storage_expansion(
    *,
    configured_kv_gib: float | None,
    configured_slru_mib: int | None,
    enable_vision: bool = True,
) -> bool:
    """Return True if manual KV_CACHE_GIB or SPARK_ENGRAM_SLRU_BUDGET_MIB exceeds baseline."""
    ref_slru = BASELINE_SLRU_MIB if enable_vision else BASELINE_TEXT_ONLY_SLRU_MIB
    if configured_kv_gib is not None and configured_kv_gib > BASELINE_KV_GIB + 1e-9:
        return True
    if configured_slru_mib is not None and int(configured_slru_mib) > ref_slru:
        return True
    return False


def requires_measured_expansion_admission(
    *,
    requested_tier: str | int | float | None,
    configured_kv_gib: float | None = None,
    configured_slru_mib: int | None = None,
    enable_vision: bool = True,
) -> bool:
    """Return True whenever ANY tier or manual override expands storage above baseline."""
    norm = normalize_expanded_kv_tier(requested_tier)
    if norm != "baseline":
        return True
    return has_manual_storage_expansion(
        configured_kv_gib=configured_kv_gib,
        configured_slru_mib=configured_slru_mib,
        enable_vision=enable_vision,
    )


def normalize_running_idle_to_baseline_mib(
    measured_idle_mib: float,
    *,
    active_kv_gib: float = BASELINE_KV_GIB,
    active_slru_mib: int = BASELINE_SLRU_MIB,
    enable_vision: bool = True,
) -> float:
    """Convert a loaded-idle MemAvailable reading from a running container
    back to the 1.20 GiB / ref-SLRU baseline reference using signed deltas.

    Smaller active configurations (e.g. 1.00 GiB KV or 32 MiB SLRU) produce a
    negative delta (subtracting ~205 MiB for 1.00 GiB -> 1.20 GiB) so baseline
    headroom is never overestimated; larger active configurations add back only
    the conservative floor of their expansion above baseline.
    """
    raw = float(measured_idle_mib)
    if not math.isfinite(raw) or raw <= 0.0:
        raise ValueError(f"Invalid running MemAvailable reading: {measured_idle_mib!r}")
    if raw > MAX_VALID_LOADED_IDLE_MIB:
        raise ValueError(
            f"Running MemAvailable={raw:.1f} MiB exceeds loaded-model ceiling "
            f"{MAX_VALID_LOADED_IDLE_MIB:.0f} MiB (unloaded/cold host reading)"
        )
    if not math.isfinite(active_kv_gib) or active_kv_gib <= 0.0:
        raise ValueError(f"Invalid active_kv_gib: {active_kv_gib!r}")
    if int(active_slru_mib) < 0:
        raise ValueError(f"Invalid active_slru_mib: {active_slru_mib!r}")

    ref_slru = BASELINE_SLRU_MIB if enable_vision else BASELINE_TEXT_ONLY_SLRU_MIB
    kv_diff_gib = float(active_kv_gib) - BASELINE_KV_GIB
    if abs(kv_diff_gib) <= 1e-9:
        kv_delta_mib = 0
    else:
        # math.floor is conservative in BOTH directions:
        # +0.30 GiB -> floor(+307.2) = +307 MiB; -0.20 GiB -> floor(-204.8) = -205 MiB.
        kv_delta_mib = int(math.floor(kv_diff_gib * 1024.0 + 1e-9))
    slru_delta_mib = int(active_slru_mib) - ref_slru
    return raw + float(kv_delta_mib + slru_delta_mib)


def parse_memavailable_mib_from_meminfo(text: str) -> float:
    """Parse ``MemAvailable`` from Linux ``/proc/meminfo`` contents in MiB."""
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return float(int(parts[1])) / 1024.0
    raise ValueError("MemAvailable entry not found in meminfo payload")


def compute_measured_extra_alloc_mib(
    *,
    tier_spec: UMATierSpec,
    configured_kv_gib: float | None = None,
    configured_slru_mib: int | None = None,
    enable_vision: bool = True,
    kvpeer_v2_enabled: bool = False,
    recall_slru_enabled: bool = False,
    extra_alloc_mib: int = 0,
) -> int:
    """Compute non-negative additional UMA allocation delta above ``tier_spec``."""
    if extra_alloc_mib < 0:
        raise ValueError(
            f"Speculative negative extra_alloc_mib={extra_alloc_mib} is forbidden"
        )
    total = int(extra_alloc_mib)
    if configured_kv_gib is not None and configured_kv_gib > tier_spec.kv_gib + 1e-9:
        total += int(math.ceil((configured_kv_gib - tier_spec.kv_gib) * 1024.0 - 1e-9))

    ref_slru = (
        tier_spec.slru_mib
        if tier_spec.name != "baseline"
        else (BASELINE_SLRU_MIB if enable_vision else BASELINE_TEXT_ONLY_SLRU_MIB)
    )
    if configured_slru_mib is not None and configured_slru_mib > ref_slru:
        total += int(configured_slru_mib - ref_slru)

    if kvpeer_v2_enabled:
        total += KVPEER_V2_SLAB_MIB
    if recall_slru_enabled:
        total += RECALL_SLRU_BANK_MIB
    return total


def _required_idle_for_spec(
    spec: UMATierSpec,
    *,
    phase: str,
    configured_kv_gib: float | None,
    configured_slru_mib: int | None,
    enable_vision: bool,
    kvpeer_v2_enabled: bool,
    recall_slru_enabled: bool,
    extra_alloc_mib: int,
) -> tuple[int, int, int]:
    """Return ``(required_idle_mib, effective_floor_mib, measured_extra_mib)``."""
    extra = compute_measured_extra_alloc_mib(
        tier_spec=spec,
        configured_kv_gib=configured_kv_gib,
        configured_slru_mib=configured_slru_mib,
        enable_vision=enable_vision,
        kvpeer_v2_enabled=kvpeer_v2_enabled,
        recall_slru_enabled=recall_slru_enabled,
        extra_alloc_mib=extra_alloc_mib,
    )
    manual_storage_expansion = spec.name == "baseline" and has_manual_storage_expansion(
        configured_kv_gib=configured_kv_gib,
        configured_slru_mib=configured_slru_mib,
        enable_vision=enable_vision,
    )
    eff_floor = (
        EXPANDED_FLOOR_MIB
        if (spec.name != "baseline" or manual_storage_expansion)
        else spec.projected_floor_mib
    )
    if phase == "pre_expansion":
        base_req = eff_floor + EXCURSION_BUDGET_MIB + spec.increment_mib
        return base_req + extra, eff_floor, extra
    if phase == "post_expansion":
        non_engine_extra = int(extra_alloc_mib)
        if kvpeer_v2_enabled:
            non_engine_extra += KVPEER_V2_SLAB_MIB
        if recall_slru_enabled:
            non_engine_extra += RECALL_SLRU_BANK_MIB
        base_req = eff_floor + EXCURSION_BUDGET_MIB
        return base_req + non_engine_extra, eff_floor, extra
    raise ValueError(
        f"Invalid phase={phase!r}; expected 'pre_expansion' or 'post_expansion'"
    )


def _validate_loaded_idle_bounds(
    head_val: float,
    worker_val: float,
    *,
    max_loaded_idle_mib: float = MAX_VALID_LOADED_IDLE_MIB,
) -> tuple[bool, bool, list[str]]:
    """Reject unloaded cold-host readings (> 32 GiB) or non-positive values."""
    bad_reasons: list[str] = []
    head_bounds_ok = (
        math.isfinite(head_val) and 0.0 < head_val <= max_loaded_idle_mib
    )
    worker_bounds_ok = (
        math.isfinite(worker_val) and 0.0 < worker_val <= max_loaded_idle_mib
    )
    if not head_bounds_ok:
        bad_reasons.append(
            f"head={head_val:.1f} MiB is outside loaded-engine range (0, {max_loaded_idle_mib:.0f}] MiB "
            "(unloaded cold-host MemAvailable cannot authorize tier expansion)"
        )
    if not worker_bounds_ok:
        bad_reasons.append(
            f"worker={worker_val:.1f} MiB is outside loaded-engine range (0, {max_loaded_idle_mib:.0f}] MiB "
            "(unloaded cold-host MemAvailable cannot authorize tier expansion)"
        )
    return head_bounds_ok, worker_bounds_ok, bad_reasons


def evaluate_uma_tier(
    *,
    requested_tier: str | int | float | None,
    head_idle_mib: float,
    worker_idle_mib: float,
    phase: str = "pre_expansion",
    configured_kv_gib: float | None = None,
    configured_slru_mib: int | None = None,
    configured_admission_floor_mib: int = BASELINE_FLOOR_MIB,
    enable_vision: bool = True,
    apiserver_mode: str = "colocated",
    kvpeer_v2_enabled: bool = False,
    recall_slru_enabled: bool = False,
    extra_alloc_mib: int = 0,
    max_loaded_idle_mib: float = MAX_VALID_LOADED_IDLE_MIB,
) -> UMATierDecision:
    """Evaluate dual-node UMA tier eligibility with zero ``offnode`` exemptions."""
    norm_req = normalize_expanded_kv_tier(requested_tier)
    if norm_req == "auto" and phase != "pre_expansion":
        raise ValueError(
            f"requested_tier='auto' is illegal in phase={phase!r}; "
            "resolve and latch a concrete tier ('baseline', '1.25/128', or '1.50/128') "
            "in pre_expansion before launching containers"
        )

    head_val = float(head_idle_mib)
    worker_val = float(worker_idle_mib)
    api_mode = str(apiserver_mode or "colocated").strip().lower()

    if norm_req == "auto":
        for candidate_key in ("1.50/128", "1.25/128", "baseline"):
            cand_decision = evaluate_uma_tier(
                requested_tier=candidate_key,
                head_idle_mib=head_val,
                worker_idle_mib=worker_val,
                phase="pre_expansion",
                configured_kv_gib=(
                    None if candidate_key != "baseline" else configured_kv_gib
                ),
                configured_slru_mib=(
                    None if candidate_key != "baseline" else configured_slru_mib
                ),
                configured_admission_floor_mib=configured_admission_floor_mib,
                enable_vision=enable_vision,
                apiserver_mode=api_mode,
                kvpeer_v2_enabled=kvpeer_v2_enabled,
                recall_slru_enabled=recall_slru_enabled,
                extra_alloc_mib=extra_alloc_mib,
                max_loaded_idle_mib=max_loaded_idle_mib,
            )
            if cand_decision.allowed:
                return UMATierDecision(
                    **{
                        **cand_decision.as_dict(),
                        "requested_tier": "auto",
                        "reason": (
                            f"auto-latched {candidate_key}: head={head_val:.1f} MiB, "
                            f"worker={worker_val:.1f} MiB >= {cand_decision.required_idle_mib} MiB "
                            f"(pre_expansion, apiserver_mode={api_mode}, no offnode exemption)"
                        ),
                    }
                )
        base_fail = evaluate_uma_tier(
            requested_tier="baseline",
            head_idle_mib=head_val,
            worker_idle_mib=worker_val,
            phase="pre_expansion",
            configured_kv_gib=configured_kv_gib,
            configured_slru_mib=configured_slru_mib,
            configured_admission_floor_mib=configured_admission_floor_mib,
            enable_vision=enable_vision,
            apiserver_mode=api_mode,
            kvpeer_v2_enabled=kvpeer_v2_enabled,
            recall_slru_enabled=recall_slru_enabled,
            extra_alloc_mib=extra_alloc_mib,
            max_loaded_idle_mib=max_loaded_idle_mib,
        )
        return UMATierDecision(
            **{
                **base_fail.as_dict(),
                "requested_tier": "auto",
            }
        )

    spec = TIER_SPECS[norm_req]
    req_mib, eff_floor, extra_mib = _required_idle_for_spec(
        spec,
        phase=phase,
        configured_kv_gib=configured_kv_gib,
        configured_slru_mib=configured_slru_mib,
        enable_vision=enable_vision,
        kvpeer_v2_enabled=kvpeer_v2_enabled,
        recall_slru_enabled=recall_slru_enabled,
        extra_alloc_mib=extra_alloc_mib,
    )
    head_bounds_ok, worker_bounds_ok, bounds_errors = _validate_loaded_idle_bounds(
        head_val, worker_val, max_loaded_idle_mib=max_loaded_idle_mib
    )
    head_ok = bool(head_bounds_ok and (head_val + 1e-6 >= float(req_mib)))
    worker_ok = bool(worker_bounds_ok and (worker_val + 1e-6 >= float(req_mib)))
    allowed = bool(head_ok and worker_ok)

    if spec.name == "baseline":
        eff_kv_str = (
            f"{configured_kv_gib:.2f}"
            if configured_kv_gib is not None
            else spec.kv_gib_str
        )
        eff_slru = (
            int(configured_slru_mib)
            if configured_slru_mib is not None
            else (BASELINE_SLRU_MIB if enable_vision else BASELINE_TEXT_ONLY_SLRU_MIB)
        )
    else:
        eff_kv = (
            max(spec.kv_gib, configured_kv_gib)
            if configured_kv_gib is not None
            else spec.kv_gib
        )
        eff_kv_str = f"{eff_kv:.2f}"
        eff_slru = (
            max(spec.slru_mib, int(configured_slru_mib))
            if configured_slru_mib is not None
            else spec.slru_mib
        )
    target_adm_floor = max(int(configured_admission_floor_mib), eff_floor)

    if allowed:
        reason = (
            f"PASS tier={spec.name} ({phase}): head={head_val:.1f} MiB >= {req_mib} MiB "
            f"and worker={worker_val:.1f} MiB >= {req_mib} MiB "
            f"(projected_floor={eff_floor} MiB, increment={spec.increment_mib} MiB, "
            f"extra_alloc={extra_mib} MiB, apiserver_mode={api_mode})"
        )
    else:
        failing: list[str] = list(bounds_errors)
        if head_bounds_ok and not head_ok:
            failing.append(
                f"head={head_val:.1f} MiB < {req_mib} MiB (deficit {req_mib - head_val:.1f} MiB)"
            )
        if worker_bounds_ok and not worker_ok:
            failing.append(
                f"worker={worker_val:.1f} MiB < {req_mib} MiB (deficit {req_mib - worker_val:.1f} MiB)"
            )
        reason = (
            f"REJECT tier={spec.name} ({phase}): {'; '.join(failing)} "
            f"(projected_floor={eff_floor} MiB, excursion={OBSERVED_EXCURSION_MIB}+{CONTINGENCY_MIB} MiB, "
            f"increment={spec.increment_mib} MiB, extra_alloc={extra_mib} MiB, "
            f"apiserver_mode={api_mode} — both nodes must pass independently)"
        )

    return UMATierDecision(
        allowed=allowed,
        requested_tier=norm_req,
        selected_tier=spec.name,
        phase=phase,
        required_idle_mib=req_mib,
        projected_floor_mib=eff_floor,
        increment_mib=spec.increment_mib,
        extra_alloc_mib=extra_mib,
        head_idle_mib=round(head_val, 2),
        worker_idle_mib=round(worker_val, 2),
        head_pass=head_ok,
        worker_pass=worker_ok,
        target_kv_gib=eff_kv_str,
        target_slru_mib=eff_slru,
        target_admission_floor_mib=target_adm_floor,
        apiserver_mode=api_mode,
        reason=reason,
    )


def verify_deployed_tier_matches_latched(
    *,
    latched_tier: str,
    expected_kv_gib_str: str,
    expected_slru_mib: int,
    inspected_tier: str,
    inspected_kv_bytes: int | None,
    inspected_slru_mib: int | None,
) -> tuple[bool, str]:
    """Verify a running container's inspected args/env match the latched tier."""
    norm_latched = normalize_expanded_kv_tier(latched_tier)
    if norm_latched == "auto":
        return False, "latched_tier cannot be 'auto'"
    if inspected_tier.strip() and normalize_expanded_kv_tier(inspected_tier) != norm_latched:
        return (
            False,
            f"deployed tier mismatch: container has {inspected_tier!r}, expected {norm_latched!r}",
        )
    if expected_kv_gib_str.strip():
        expected_bytes = int(float(expected_kv_gib_str) * (1024**3))
        if inspected_kv_bytes is None or abs(int(inspected_kv_bytes) - expected_bytes) > 4096:
            return (
                False,
                f"deployed --kv-cache-memory-bytes={inspected_kv_bytes!r} != expected {expected_bytes}",
            )
    if inspected_slru_mib is None or int(inspected_slru_mib) != int(expected_slru_mib):
        return (
            False,
            f"deployed SPARK_ENGRAM_SLRU_BUDGET_MIB={inspected_slru_mib!r} != expected {expected_slru_mib}",
        )
    return True, "deployed container configuration matches latched tier"


def _truthy(raw: str | None) -> bool:
    return str(raw or "0").strip().lower() not in ("", "0", "false", "no", "off")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 Dual-Node UMA Auto-Tier Guard (v0.7.1 / v0.8.0)"
    )
    parser.add_argument(
        "--tier",
        default=os.environ.get("SPARK_V080_EXPANDED_KV", "0"),
        help="Requested tier: 0|baseline|1|1.25|2|1.50|auto",
    )
    parser.add_argument("--head-idle-mib", type=float, default=None)
    parser.add_argument("--worker-idle-mib", type=float, default=None)
    parser.add_argument(
        "--phase",
        choices=("pre_expansion", "post_expansion", "check_requires_probe"),
        default="pre_expansion",
    )
    parser.add_argument("--kv-gib", default="")
    parser.add_argument("--slru-mib", type=int, default=64)
    parser.add_argument(
        "--admission-floor-mib", type=int, default=BASELINE_FLOOR_MIB
    )
    parser.add_argument("--enable-vision", type=int, default=1)
    parser.add_argument("--apiserver-mode", default="colocated")
    parser.add_argument("--kvpeer-v2", default="0")
    parser.add_argument("--recall-slru", default="0")
    parser.add_argument("--extra-alloc-mib", type=int, default=0)
    parser.add_argument(
        "--format", choices=("json", "shell"), default="json"
    )
    args = parser.parse_args(argv)

    kv_gib_val = float(args.kv_gib) if str(args.kv_gib).strip() else None

    if args.phase == "check_requires_probe":
        needs = requires_measured_expansion_admission(
            requested_tier=args.tier,
            configured_kv_gib=kv_gib_val,
            configured_slru_mib=args.slru_mib,
            enable_vision=bool(args.enable_vision),
        )
        payload = {
            "normalized_tier": normalize_expanded_kv_tier(args.tier),
            "requires_probe": needs,
        }
        if args.format == "shell":
            print(f"UMA_GUARD_NORMALIZED_TIER={shlex.quote(payload['normalized_tier'])}")
            print(f"UMA_GUARD_REQUIRES_PROBE={'1' if needs else '0'}")
        else:
            print(json.dumps(payload, sort_keys=True))
        return 0

    if args.head_idle_mib is None or args.worker_idle_mib is None:
        print(
            "[UMA-TIER-GUARD] Fail-closed: both --head-idle-mib and --worker-idle-mib "
            "measured from a drained loaded baseline pair are required",
            file=sys.stderr,
        )
        return 2

    try:
        decision = evaluate_uma_tier(
            requested_tier=args.tier,
            head_idle_mib=args.head_idle_mib,
            worker_idle_mib=args.worker_idle_mib,
            phase=args.phase,
            configured_kv_gib=kv_gib_val,
            configured_slru_mib=args.slru_mib,
            configured_admission_floor_mib=args.admission_floor_mib,
            enable_vision=bool(args.enable_vision),
            apiserver_mode=args.apiserver_mode,
            kvpeer_v2_enabled=_truthy(args.kvpeer_v2),
            recall_slru_enabled=_truthy(args.recall_slru),
            extra_alloc_mib=args.extra_alloc_mib,
        )
    except ValueError as exc:
        print(f"[UMA-TIER-GUARD] {exc}", file=sys.stderr)
        return 2

    if args.format == "shell":
        d = decision.as_dict()
        for k, v in d.items():
            val = "1" if v is True else ("0" if v is False else str(v))
            print(f"UMA_GUARD_{k.upper()}={shlex.quote(val)}")
    else:
        print(json.dumps(decision.as_dict(), sort_keys=True))

    if not decision.allowed:
        print(f"[UMA-TIER-GUARD] {decision.reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
