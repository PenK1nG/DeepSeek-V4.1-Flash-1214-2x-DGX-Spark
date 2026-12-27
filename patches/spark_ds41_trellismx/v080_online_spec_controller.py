# SPDX-License-Identifier: Apache-2.0
"""v0.8.0-S1a Rank-0 TP=2-Broadcast Online EWMA Speculation Controller (100% 0-ULP Lossless).

Pure-stdlib CPU CI safe (zero eager ``numpy`` or ``torch`` imports at module load).
Opt-in via ``SPARK_V080_SPEC_EWMA=1`` (default ``0``).

Silicon Contracts (#521 / #524):
  1. **Prompt-Agnostic Online Self-Calibration (``q = 5 <-> 7`` strictly at ``c <= 2``)**:
     - Preallocates DSpark draft depth ``7`` while keeping base draft depth ``5``.
     - Restricts ``q = 7`` strictly to ``c <= 2`` (``1 * 8 = 8 <= 16``, ``2 * 8 = 16 <= 16``
       on pre-existing capture buckets ``8`` and ``16``, never crossing the ``M = 16 -> 24``
       ``RP2`` / ``mHC`` / ``LMHead`` triple cliff).
     - Enforces a strict DSpark verification cap ``k <= 5`` at ``c >= 5`` so pure-decode
       steps never overflow ``MAX_CUDAGRAPH_CAPTURE_SIZE = 60``, while keeping DSpark
       depth capping **100% independent of profitable ``CopyDrafter`` runs**.
  2. **1.015x Hysteresis Auto-Retreat + Bounded Re-Probe**:
     - Rank 0 tracks per-concurrency ``c in {1, 2}`` EWMA decode throughput
       ``ewma_tps[c, q]`` for ``q in {5, 7}``.
     - Whenever both ``q = 5`` and ``q = 7`` have ``>= min_observations`` and
       ``ewma_tps[c, 7] < 1.015 * ewma_tps[c, 5]``, retreats immediately to ``q = 5``
       for ``cooldown_steps`` before allowing a bounded ``probe_steps`` re-probe on
       high-confidence streaks (adapting automatically across workload shifts with
       zero prompt/tool strings).
  3. **Zero-Collective Rank-0 TP=2 Broadcast Unanimity & RNG Invariance**:
     - Rank-0 EWMA ``allow_wide[c]`` decisions piggyback onto the trailing metadata row
       of ``AdaptiveVerificationManager._confidence_buffer`` and are force-broadcast via
       the existing ``tp_group.broadcast(self._confidence_buffer, src=0)`` collective
       and existing 3-slot non-blocking D2H ring (zero extra collectives, zero GPU syncs,
       100% immune to cross-node clock skew).
     - Counter-based ``(seed, position)`` Philox rejection sampling preserves exact RNG
       consumption per token position regardless of ``q = 5`` vs ``q = 7``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import os
from typing import Any, Callable, Sequence

from .attach_ledger import record_hook_status

logger = logging.getLogger(__name__)

HOOK_V080_SPEC_EWMA = "v080_spec_ewma_hook"

V080_BASE_DRAFT_STEPS = 5
V080_WIDE_DRAFT_STEPS = 7
V080_MAX_WIDE_CONCURRENCY = 2
V080_HIGH_CONCURRENCY_CAP_FROM = 5
V080_HYSTERESIS_RATIO_DEFAULT = 1.015
V080_EWMA_ALPHA_DEFAULT = 0.08
V080_MIN_OBSERVATIONS_DEFAULT = 4
V080_COOLDOWN_STEPS_DEFAULT = 64
V080_REPROBE_STEPS_DEFAULT = 4
V080_MIN_SURVIVAL5_DEFAULT = 0.38
V080_MIN_TAIL_PROB_DEFAULT = 0.62
V080_MIN_STREAK_DEFAULT = 2

_PATCHED_DSPARK_CFG_ATTR = "_ds41_1214_v080_dspark_cfg_patched"
_PATCHED_DSPARK_SPEC_ATTR = "_ds41_1214_v080_dspark_spec_patched"
_PATCHED_AV_EWMA_ATTR = "_ds41_1214_v080_av_ewma_patched"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class V080SpecEwmaConfig:
    """Configuration snapshot for ``SPARK_V080_SPEC_EWMA``."""

    enabled: bool = False
    base_draft_steps: int = V080_BASE_DRAFT_STEPS
    wide_draft_steps: int = V080_WIDE_DRAFT_STEPS
    max_wide_concurrency: int = V080_MAX_WIDE_CONCURRENCY
    high_concurrency_cap_from: int = V080_HIGH_CONCURRENCY_CAP_FROM
    hysteresis_ratio: float = V080_HYSTERESIS_RATIO_DEFAULT
    ewma_alpha: float = V080_EWMA_ALPHA_DEFAULT
    min_observations: int = V080_MIN_OBSERVATIONS_DEFAULT
    cooldown_steps: int = V080_COOLDOWN_STEPS_DEFAULT
    reprobe_steps: int = V080_REPROBE_STEPS_DEFAULT
    min_survival5: float = V080_MIN_SURVIVAL5_DEFAULT
    min_tail_prob: float = V080_MIN_TAIL_PROB_DEFAULT
    min_accept_streak: int = V080_MIN_STREAK_DEFAULT

    @classmethod
    def from_env(cls) -> "V080SpecEwmaConfig":
        base_q = max(1, _env_int("SPARK_V080_SPEC_BASE_STEPS", V080_BASE_DRAFT_STEPS))
        wide_q = max(
            base_q, _env_int("SPARK_V080_SPEC_WIDE_STEPS", V080_WIDE_DRAFT_STEPS)
        )
        return cls(
            enabled=_env_bool("SPARK_V080_SPEC_EWMA", False),
            base_draft_steps=base_q,
            wide_draft_steps=wide_q,
            max_wide_concurrency=max(
                1,
                min(
                    2,
                    _env_int(
                        "SPARK_V080_SPEC_MAX_WIDE_REQS", V080_MAX_WIDE_CONCURRENCY
                    ),
                ),
            ),
            high_concurrency_cap_from=max(
                3,
                _env_int(
                    "SPARK_V080_SPEC_HIGH_CONC_CAP_FROM", V080_HIGH_CONCURRENCY_CAP_FROM
                ),
            ),
            hysteresis_ratio=max(
                1.0,
                _env_float(
                    "SPARK_V080_SPEC_HYSTERESIS_RATIO", V080_HYSTERESIS_RATIO_DEFAULT
                ),
            ),
            ewma_alpha=max(
                0.01,
                min(0.50, _env_float("SPARK_V080_SPEC_EWMA_ALPHA", V080_EWMA_ALPHA_DEFAULT)),
            ),
            min_observations=max(
                1, _env_int("SPARK_V080_SPEC_MIN_OBS", V080_MIN_OBSERVATIONS_DEFAULT)
            ),
            cooldown_steps=max(
                1,
                _env_int("SPARK_V080_SPEC_COOLDOWN_STEPS", V080_COOLDOWN_STEPS_DEFAULT),
            ),
            reprobe_steps=max(
                1, _env_int("SPARK_V080_SPEC_REPROBE_STEPS", V080_REPROBE_STEPS_DEFAULT)
            ),
            min_survival5=max(
                0.0,
                min(
                    1.0,
                    _env_float("SPARK_V080_SPEC_MIN_SURVIVAL5", V080_MIN_SURVIVAL5_DEFAULT),
                ),
            ),
            min_tail_prob=max(
                0.0,
                min(
                    1.0,
                    _env_float("SPARK_V080_SPEC_MIN_TAIL_PROB", V080_MIN_TAIL_PROB_DEFAULT),
                ),
            ),
            min_accept_streak=max(
                1, _env_int("SPARK_V080_SPEC_MIN_STREAK", V080_MIN_STREAK_DEFAULT)
            ),
        )


PROPOSAL_SOURCE_NONE = 0
PROPOSAL_SOURCE_DSPARK = 1
PROPOSAL_SOURCE_COPY = 2


def normalize_proposal_source(source: Any) -> int:
    """Normalize a proposal-source tag to ``PROPOSAL_SOURCE_{NONE,DSPARK,COPY}``."""
    if source is None:
        return PROPOSAL_SOURCE_NONE
    if isinstance(source, bool):
        return PROPOSAL_SOURCE_COPY if source else PROPOSAL_SOURCE_DSPARK
    if isinstance(source, int):
        if source == PROPOSAL_SOURCE_COPY:
            return PROPOSAL_SOURCE_COPY
        if source == PROPOSAL_SOURCE_DSPARK:
            return PROPOSAL_SOURCE_DSPARK
        return PROPOSAL_SOURCE_NONE
    if isinstance(source, str):
        norm = source.strip().lower()
        if norm in ("copy", "copy_drafter", "cross_session_copy"):
            return PROPOSAL_SOURCE_COPY
        if norm in ("dspark", "draft"):
            return PROPOSAL_SOURCE_DSPARK
    return PROPOSAL_SOURCE_NONE


def is_copy_drafter_proposal(
    scheduled_draft: int,
    *,
    base_draft_steps: int = V080_BASE_DRAFT_STEPS,
    wide_draft_steps: int = V080_WIDE_DRAFT_STEPS,
    slot_dspark_depth: int = V080_BASE_DRAFT_STEPS,
    proposal_source: Any = None,
    slot_gen: int | None = None,
    proposal_gen: int | None = None,
) -> bool:
    """Return True iff ``scheduled_draft`` originated from a generation-verified ``CopyDrafter`` run.

    Guarantees #521 + #538 P1-8 contract:
      - NEVER infers copy provenance from 1-step-stale ``planned_probs[:, base_q] > 0.0``
        (eliminating false positives on calibrated initial priors ``0.46`` / mid-prefill
        ``1.0`` / slot reuse AND false negatives on fresh 6..7-token copy runs).
      - When explicit ``(slot_gen, proposal_gen)`` are supplied and mismatch, rejects stale
        provenance across slot reuse.
      - Uses explicit generation-qualified ``proposal_source`` when valid, and otherwise
        recognizes proposals strictly exceeding ``wide_draft_steps`` (``8..31``) which
        DSpark physically cannot emit.
    """
    del base_draft_steps, slot_dspark_depth
    sd = int(scheduled_draft)
    if sd <= 0:
        return False
    if slot_gen is not None and proposal_gen is not None and int(slot_gen) != int(proposal_gen):
        return sd > int(wide_draft_steps)
    src_code = normalize_proposal_source(proposal_source)
    if src_code == PROPOSAL_SOURCE_COPY:
        return True
    if src_code == PROPOSAL_SOURCE_DSPARK:
        return False
    return sd > int(wide_draft_steps)


def cap_dspark_drafts_preserving_copy(
    scheduled_drafts: Sequence[int],
    slot_dspark_depths: Sequence[int],
    proposal_sources: Sequence[Any] | None = None,
    *,
    slot_gens: Sequence[int] | None = None,
    proposal_gens: Sequence[int] | None = None,
    num_reqs: int | None = None,
    base_draft_steps: int = V080_BASE_DRAFT_STEPS,
    wide_draft_steps: int = V080_WIDE_DRAFT_STEPS,
    high_concurrency_cap_from: int = V080_HIGH_CONCURRENCY_CAP_FROM,
    broadcast_allow_wide_c1: bool = True,
    broadcast_allow_wide_c2: bool = True,
) -> list[int]:
    """Pure-stdlib DSpark draft depth capper using generation-qualified proposal provenance.

    - At ``c >= high_concurrency_cap_from`` (default ``5``): caps DSpark-only proposals to
      ``<= base_draft_steps`` (``5``) so ``c * (1 + 5) <= 60 = MAX_CG`` never overflows,
      while leaving generation-verified CopyDrafter runs (including 6..7-token initial runs)
      untouched.
    - At ``c in {1, 2}``: honors Rank-0 TP-broadcast ``allow_wide`` decision; if Rank-0
      EWMA retreated to ``q = 5``, caps DSpark-only ``7``-token proposals to ``5``
      unanimously on every TP rank.
    - At ``c in {3, 4}``: caps DSpark-only proposals to ``<= base_draft_steps`` (``5``)
      to avoid crossing the ``M = 16 -> 24`` kernel cliff.
    """
    n = len(scheduled_drafts) if num_reqs is None else int(num_reqs)
    if n <= 0:
        return []
    allow_wide = (
        (broadcast_allow_wide_c1 if n == 1 else broadcast_allow_wide_c2)
        if n <= 2
        else False
    )
    out: list[int] = []
    for i in range(n):
        sd = int(scheduled_drafts[i])
        slot_d = (
            int(slot_dspark_depths[i])
            if i < len(slot_dspark_depths)
            else int(base_draft_steps)
        )
        p_src = (
            proposal_sources[i]
            if (proposal_sources is not None and i < len(proposal_sources))
            else None
        )
        s_gen = (
            int(slot_gens[i])
            if (slot_gens is not None and i < len(slot_gens))
            else None
        )
        p_gen = (
            int(proposal_gens[i])
            if (proposal_gens is not None and i < len(proposal_gens))
            else None
        )
        if is_copy_drafter_proposal(
            sd,
            base_draft_steps=base_draft_steps,
            wide_draft_steps=wide_draft_steps,
            slot_dspark_depth=slot_d,
            proposal_source=p_src,
            slot_gen=s_gen,
            proposal_gen=p_gen,
        ):
            out.append(sd)
            continue
        max_dspark = int(slot_d)
        if n >= int(high_concurrency_cap_from) or not allow_wide:
            max_dspark = min(max_dspark, int(base_draft_steps))
        else:
            max_dspark = min(max_dspark, int(wide_draft_steps))
        out.append(max(0, min(sd, max_dspark)))
    return out


@dataclass
class _ConcurrencyDepthBucket:
    ewma_tps_base: float = 0.0
    ewma_tps_wide: float = 0.0
    obs_base: int = 0
    obs_wide: int = 0
    allow_wide: bool = True
    cooldown_remaining: int = 0
    reprobe_remaining: int = 0
    retreat_count: int = 0
    reprobe_count: int = 0


@dataclass
class OnlineSpecEwmaController:
    """Rank-0 online EWMA throughput controller with TP-broadcast serialization.

    Serializes its TP-agreed control snapshot into a 5-float vector stored in the
    trailing metadata row of ``AdaptiveVerificationManager._confidence_buffer``:
      ``[allow_wide_c1 (0/1), allow_wide_c2 (0/1), ewma_c1_q5, ewma_c1_q7, epoch]``
    so Rank 0 and Rank 1 consume the exact same broadcast decision on every step
    with zero extra collectives and zero host-device syncs.
    """

    config: V080SpecEwmaConfig = field(default_factory=V080SpecEwmaConfig.from_env)
    _buckets: dict[int, _ConcurrencyDepthBucket] = field(
        default_factory=lambda: {
            1: _ConcurrencyDepthBucket(),
            2: _ConcurrencyDepthBucket(),
        }
    )
    _epoch: int = 0
    _last_step_ts: float | None = None
    _last_step_conc: int = 0
    _last_step_depth: int = 0
    _last_step_pure_dspark: bool = False

    def observe_completed_step(
        self,
        *,
        conc: int,
        depth_used: int,
        accepted_tokens_total: int,
        dt_s: float,
        pure_dspark_decode: bool = True,
    ) -> None:
        """Update Rank-0 EWMA ``tok/s`` for ``(conc, depth_used)`` and evaluate 1.015x retreat."""
        c = int(conc)
        q = int(depth_used)
        if (
            not pure_dspark_decode
            or c not in (1, 2)
            or c > int(self.config.max_wide_concurrency)
            or not (0.002 <= float(dt_s) <= 2.0)
            or int(accepted_tokens_total) <= 0
        ):
            return
        b = self._buckets.setdefault(c, _ConcurrencyDepthBucket())
        inst_tps = float(accepted_tokens_total) / float(dt_s)
        alpha = float(self.config.ewma_alpha)

        if q <= int(self.config.base_draft_steps):
            if b.obs_base == 0:
                b.ewma_tps_base = inst_tps
            else:
                b.ewma_tps_base = (1.0 - alpha) * b.ewma_tps_base + alpha * inst_tps
            b.obs_base += 1
            if not b.allow_wide and b.cooldown_remaining > 0:
                b.cooldown_remaining -= 1
                if b.cooldown_remaining == 0:
                    b.reprobe_remaining = int(self.config.reprobe_steps)
                    b.allow_wide = True
                    b.reprobe_count += 1
                    self._epoch += 1
        elif q >= int(self.config.wide_draft_steps):
            if b.reprobe_remaining > 0 and b.obs_wide >= int(
                self.config.min_observations
            ):
                # Re-anchor stale pre-retreat wide EWMA on the first sample of a new re-probe
                # window so workload recovery from prose -> code/JSON is detected promptly.
                if b.reprobe_remaining == int(self.config.reprobe_steps):
                    b.ewma_tps_wide = 0.5 * b.ewma_tps_wide + 0.5 * inst_tps
                else:
                    b.ewma_tps_wide = (1.0 - alpha) * b.ewma_tps_wide + alpha * inst_tps
                b.reprobe_remaining -= 1
            else:
                if b.obs_wide == 0:
                    b.ewma_tps_wide = inst_tps
                else:
                    b.ewma_tps_wide = (1.0 - alpha) * b.ewma_tps_wide + alpha * inst_tps
            b.obs_wide += 1

        min_obs = int(self.config.min_observations)
        if b.obs_base >= min_obs and b.obs_wide >= min_obs and b.reprobe_remaining == 0:
            wins = b.ewma_tps_wide >= (
                float(self.config.hysteresis_ratio) * b.ewma_tps_base
            )
            if b.allow_wide and not wins:
                b.allow_wide = False
                b.cooldown_remaining = int(self.config.cooldown_steps)
                b.retreat_count += 1
                self._epoch += 1
            elif not b.allow_wide and wins:
                b.allow_wide = True
                b.cooldown_remaining = 0
                self._epoch += 1

    def step_boundary_observe_wallclock(
        self,
        *,
        now_s: float,
        next_conc: int,
        next_depth: int,
        prev_accepted_tokens_total: int,
        next_pure_dspark: bool,
    ) -> None:
        """Wall-clock step observer called on Rank 0 once per model step."""
        if (
            self._last_step_ts is not None
            and self._last_step_pure_dspark
            and self._last_step_conc in (1, 2)
            and prev_accepted_tokens_total > 0
        ):
            dt = float(now_s) - float(self._last_step_ts)
            self.observe_completed_step(
                conc=self._last_step_conc,
                depth_used=self._last_step_depth,
                accepted_tokens_total=prev_accepted_tokens_total,
                dt_s=dt,
                pure_dspark_decode=True,
            )
        self._last_step_ts = float(now_s)
        self._last_step_conc = int(next_conc)
        self._last_step_depth = int(next_depth)
        self._last_step_pure_dspark = bool(next_pure_dspark)

    def encode_broadcast_row(self, width: int = 5) -> list[float]:
        """Pack Rank-0 decision snapshot into ``width`` floats for ``_confidence_buffer``."""
        b1 = self._buckets[1]
        b2 = self._buckets[2]
        w = max(5, int(width))
        row = [0.0] * w
        row[0] = 1.0 if b1.allow_wide else 0.0
        row[1] = (
            1.0
            if (b2.allow_wide and int(self.config.max_wide_concurrency) >= 2)
            else 0.0
        )
        row[2] = float(b1.ewma_tps_base)
        row[3] = float(b1.ewma_tps_wide)
        row[4] = float(self._epoch)
        return row

    @staticmethod
    def decode_broadcast_allow_wide(row: Sequence[float]) -> tuple[bool, bool, int]:
        """Decode ``(allow_wide_c1, allow_wide_c2, epoch)`` identically on every TP rank."""
        if len(row) < 2:
            return True, True, 0
        c1_ok = bool(not math.isnan(float(row[0])) and float(row[0]) >= 0.5)
        c2_ok = bool(not math.isnan(float(row[1])) and float(row[1]) >= 0.5)
        ep = int(round(float(row[4]))) if len(row) >= 5 and not math.isnan(float(row[4])) else 0
        return c1_ok, c2_ok, ep

    def should_propose_wide_depth(
        self,
        *,
        num_reqs: int,
        slot_accept_streaks: Sequence[int] = (),
        stale_confidences: Sequence[Sequence[float]] | None = None,
        broadcast_row: Sequence[float] | None = None,
    ) -> bool:
        """Decide ``q = 7`` vs ``q = 5`` using ONLY TP-agreed state (broadcast row + streaks/confs)."""
        if not self.config.enabled:
            return False
        n = int(num_reqs)
        if n <= 0 or n > int(self.config.max_wide_concurrency) or n > 2:
            return False
        if broadcast_row is not None and len(broadcast_row) >= 2:
            c1_ok, c2_ok, _ = self.decode_broadcast_allow_wide(broadcast_row)
            allow = c1_ok if n == 1 else c2_ok
        else:
            allow = self._buckets[n].allow_wide
        if not allow:
            return False

        min_streak = int(self.config.min_accept_streak)
        if any(int(s) >= min_streak for s in slot_accept_streaks):
            return True

        if stale_confidences:
            base_q = int(self.config.base_draft_steps)
            for probs in stale_confidences:
                if len(probs) < base_q:
                    continue
                surv = 1.0
                for j in range(base_q):
                    surv *= max(0.0, min(1.0, float(probs[j])))
                tail_p = max(0.0, min(1.0, float(probs[base_q - 1])))
                if (
                    surv >= float(self.config.min_survival5)
                    and tail_p >= float(self.config.min_tail_prob)
                ):
                    return True
        return False

    def snapshot_stats(self) -> dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "epoch": self._epoch,
            "c1": {
                "allow_wide": self._buckets[1].allow_wide,
                "ewma_tps_q5": round(self._buckets[1].ewma_tps_base, 3),
                "ewma_tps_q7": round(self._buckets[1].ewma_tps_wide, 3),
                "obs_q5": self._buckets[1].obs_base,
                "obs_q7": self._buckets[1].obs_wide,
                "retreats": self._buckets[1].retreat_count,
                "reprobes": self._buckets[1].reprobe_count,
            },
            "c2": {
                "allow_wide": self._buckets[2].allow_wide,
                "ewma_tps_q5": round(self._buckets[2].ewma_tps_base, 3),
                "ewma_tps_q7": round(self._buckets[2].ewma_tps_wide, 3),
                "obs_q5": self._buckets[2].obs_base,
                "obs_q7": self._buckets[2].obs_wide,
                "retreats": self._buckets[2].retreat_count,
                "reprobes": self._buckets[2].reprobe_count,
            },
        }


_GLOBAL_CONTROLLER: OnlineSpecEwmaController | None = None


def get_online_spec_ewma_controller(
    config: V080SpecEwmaConfig | None = None,
) -> OnlineSpecEwmaController:
    global _GLOBAL_CONTROLLER
    if _GLOBAL_CONTROLLER is None or (
        config is not None and _GLOBAL_CONTROLLER.config != config
    ):
        _GLOBAL_CONTROLLER = OnlineSpecEwmaController(
            config=config or V080SpecEwmaConfig.from_env()
        )
    return _GLOBAL_CONTROLLER


def validate_depth7_spec_capability(
    spec: Any,
    cfg: V080SpecEwmaConfig | None = None,
) -> tuple[bool, str]:
    """Require affirmative model, scheduler, and full graph-capacity evidence for depth-7 preallocation."""
    eff_cfg = cfg or V080SpecEwmaConfig.from_env()
    wide_q = int(eff_cfg.wide_draft_steps)
    wide_rows_c1 = 1 + wide_q
    max_wide_c = max(1, int(eff_cfg.max_wide_concurrency))
    wide_rows_max = max_wide_c * wide_rows_c1

    if spec is None:
        return False, "speculative_config is None"
    if bool(getattr(spec, "disable_wide_draft_depth", False)):
        return False, "speculative_config explicitly disabled wide draft depth"

    vllm_cfg = getattr(spec, "vllm_config", None)

    # 1. Affirmative DSpark model & draft-depth capability evidence
    method = getattr(spec, "method", None)
    if not isinstance(method, str) or method.strip().lower() != "dspark":
        return False, f"missing affirmative speculative method='dspark' (got {method!r})"

    if getattr(spec, "enable_adaptive_verification", None) is False:
        return False, "enable_adaptive_verification=False cannot run EWMA depth-7 controller"

    par_cfg = getattr(spec, "parallel_config", None) or getattr(
        vllm_cfg, "parallel_config", None
    )
    if par_cfg is not None and int(getattr(par_cfg, "pipeline_parallel_size", 1) or 1) > 1:
        return False, "SPARK_V080_SPEC_EWMA depth-7 preallocation is disabled for pp_size > 1"

    t_cfg = getattr(spec, "target_model_config", None) or getattr(
        vllm_cfg, "model_config", None
    )
    max_model_len = getattr(spec, "max_model_len", None)
    if max_model_len is None and t_cfg is not None:
        max_model_len = getattr(t_cfg, "max_model_len", None)
    if max_model_len is None:
        return False, "missing affirmative max_model_len / target_model_config.max_model_len"
    if int(max_model_len) < wide_rows_c1:
        return False, f"max_model_len={max_model_len} < {wide_rows_c1}"

    has_depth_witness = False
    supports_fn = getattr(spec, "supports_speculative_tokens", None)
    if callable(supports_fn):
        if not bool(supports_fn(wide_q)):
            return False, f"spec.supports_speculative_tokens({wide_q}) returned False"
        has_depth_witness = True

    spec_sub_cfg = getattr(spec, "speculator_config", None)
    draft_m_cfg = getattr(spec, "draft_model_config", None)
    for holder_name, holder in (
        ("spec", spec),
        ("speculator_config", spec_sub_cfg),
        ("draft_model_config", draft_m_cfg),
    ):
        if holder is None:
            continue
        for cap_attr in (
            "max_speculative_tokens",
            "max_draft_steps",
            "max_supported_draft_steps",
        ):
            cap_val = getattr(holder, cap_attr, None)
            if cap_val is not None:
                if int(cap_val) < wide_q:
                    return (
                        False,
                        f"{holder_name}.{cap_attr}={cap_val} < wide_draft_steps={wide_q}",
                    )
                has_depth_witness = True

    if draft_m_cfg is not None:
        d_max_len = getattr(draft_m_cfg, "max_model_len", None)
        if d_max_len is not None and int(d_max_len) < wide_rows_c1:
            return False, f"draft_model_config.max_model_len={d_max_len} < {wide_rows_c1}"
        # NOTE (#553 P1-6): draft_model_config.max_model_len alone (e.g. 32K context)
        # is NOT a speculative depth-7 capability witness!

    if not has_depth_witness:
        return False, f"missing affirmative DSpark depth-{wide_q} capability witness"

    # 2. Affirmative scheduler token & sequence budget evidence
    sched_cfg = getattr(spec, "scheduler_config", None) or getattr(
        vllm_cfg, "scheduler_config", None
    )
    max_batched = (
        getattr(sched_cfg, "max_num_batched_tokens", None)
        if sched_cfg is not None
        else None
    )
    if max_batched is None:
        max_batched = getattr(spec, "max_num_batched_tokens", None)
    if max_batched is None:
        return False, "missing affirmative scheduler max_num_batched_tokens evidence"
    if int(max_batched) < wide_rows_max:
        return False, f"max_num_batched_tokens={max_batched} < {wide_rows_max}"

    max_seqs = (
        getattr(sched_cfg, "max_num_seqs", None)
        if sched_cfg is not None
        else None
    )
    if max_seqs is None:
        max_seqs = getattr(spec, "max_num_seqs", None)
    if max_seqs is not None and int(max_seqs) < max_wide_c:
        return False, f"max_num_seqs={max_seqs} < max_wide_concurrency={max_wide_c}"

    # 3. Affirmative full CUDA-graph capture capacity evidence covering c=1..max_wide_concurrency
    comp_cfg = getattr(spec, "compilation_config", None) or getattr(
        vllm_cfg, "compilation_config", None
    )
    max_cg = (
        getattr(comp_cfg, "max_cudagraph_capture_size", None)
        if comp_cfg is not None
        else None
    )
    if max_cg is None:
        max_cg = getattr(spec, "max_cudagraph_capture_size", None)
    cg_sizes = (
        getattr(comp_cfg, "cudagraph_capture_sizes", None)
        if comp_cfg is not None
        else None
    )
    if cg_sizes is None:
        cg_sizes = getattr(spec, "cudagraph_capture_sizes", None)

    has_cg_evidence = False
    if max_cg is not None:
        if int(max_cg) < wide_rows_max:
            return (
                False,
                f"max_cudagraph_capture_size={max_cg} < required {wide_rows_max} rows for c<={max_wide_c}",
            )
        has_cg_evidence = True

    if cg_sizes is not None:
        if not isinstance(cg_sizes, (list, tuple, set)) or len(cg_sizes) == 0:
            return False, "cudagraph_capture_sizes is empty or invalid"
        sizes_sorted = sorted(int(s) for s in cg_sizes)
        if sizes_sorted[-1] < wide_rows_max:
            return (
                False,
                f"max(cudagraph_capture_sizes)={sizes_sorted[-1]} < required {wide_rows_max} rows for c<={max_wide_c}",
            )
        for c_req in range(1, max_wide_c + 1):
            needed_rows = c_req * wide_rows_c1
            # Require a captured graph bucket covering `needed_rows` without crossing M > 16
            cliff_cap = max(16, needed_rows)
            if not any(needed_rows <= b <= cliff_cap for b in sizes_sorted):
                return (
                    False,
                    f"cudagraph_capture_sizes missing bucket in [{needed_rows}..{cliff_cap}] for c={c_req}, q={wide_q}",
                )
        has_cg_evidence = True

    if not has_cg_evidence:
        return False, "missing affirmative CUDA-graph capacity evidence (compilation_config)"

    return True, ""


def install_v080_online_spec_controller_hook(
    *,
    dspark_cfg_cls: Any | None = None,
    dspark_spec_cls: Any | None = None,
    av_cls: Any | None = None,
    config: V080SpecEwmaConfig | None = None,
) -> bool:
    """Atomically install ``SPARK_V080_SPEC_EWMA=1`` preallocation + TP-broadcast EWMA hooks.

    Verifies ALL 3 required runtime components (``DSparkConfig`` preallocation hooks,
    ``DSparkSpeculator`` dynamic depth hooks, and ``AdaptiveVerificationManager``
    v0.8.0 EWMA broadcast overlay) BEFORE mutating any class, so partial/missing methods
    never leave half-installed hooks or falsely report ``"on"``.
    """
    cfg = config or V080SpecEwmaConfig.from_env()
    if not cfg.enabled:
        record_hook_status(
            HOOK_V080_SPEC_EWMA,
            "idle",
            reason="SPARK_V080_SPEC_EWMA=0 (opt-in disabled)",
        )
        return False

    cfg_cls = dspark_cfg_cls
    if cfg_cls is None:
        try:
            from vllm.v1.worker.gpu.spec_decode.dspark.config import (
                DSparkConfig as _DCfg,
            )

            cfg_cls = _DCfg
        except Exception:
            cfg_cls = None

    spec_cls = dspark_spec_cls
    if spec_cls is None:
        try:
            from spark_ds41.spec_decode.dspark import DSparkSpeculator as _DSpec

            spec_cls = _DSpec
        except Exception:
            spec_cls = None

    target_av = av_cls
    has_av_overlay = False
    if target_av is None:
        try:
            import spark_ds41.spec_decode.adaptive_verification as _av_mod

            target_av = getattr(_av_mod, "AdaptiveVerificationManager", None)
            has_av_overlay = bool(
                getattr(_av_mod, "_SPARK_V080_SPEC_EWMA_OVERLAY", False)
                and target_av is not None
                and callable(getattr(target_av, "_v080_spec_ewma_enabled", None))
            )
        except Exception:
            target_av = None
            has_av_overlay = False
    else:
        has_av_overlay = bool(
            callable(getattr(target_av, "_v080_spec_ewma_enabled", None))
        )

    missing_reasons: list[str] = []
    if cfg_cls is None:
        missing_reasons.append("DSparkConfig not importable")
    else:
        if not callable(getattr(cfg_cls, "resolve_num_speculative_tokens", None)):
            missing_reasons.append("DSparkConfig.resolve_num_speculative_tokens missing")
        if not callable(getattr(cfg_cls, "apply_options", None)):
            missing_reasons.append("DSparkConfig.apply_options missing")

    if spec_cls is None:
        missing_reasons.append("DSparkSpeculator not importable")
    else:
        if not callable(getattr(spec_cls, "_init_dynamic_draft_depth_state", None)):
            missing_reasons.append(
                "DSparkSpeculator._init_dynamic_draft_depth_state missing"
            )
        if not callable(getattr(spec_cls, "_choose_dynamic_draft_steps", None)):
            missing_reasons.append(
                "DSparkSpeculator._choose_dynamic_draft_steps missing"
            )
        spec_max_supported = getattr(spec_cls, "MAX_SUPPORTED_DRAFT_STEPS", None)
        if spec_max_supported is not None and int(spec_max_supported) < int(
            cfg.wide_draft_steps
        ):
            missing_reasons.append(
                f"DSparkSpeculator.MAX_SUPPORTED_DRAFT_STEPS={spec_max_supported} < {cfg.wide_draft_steps}"
            )

    if target_av is None:
        missing_reasons.append("AdaptiveVerificationManager not importable")
    elif not has_av_overlay:
        missing_reasons.append(
            "AdaptiveVerificationManager missing v0.8.0 EWMA TP-broadcast overlay"
        )

    if missing_reasons:
        record_hook_status(
            HOOK_V080_SPEC_EWMA,
            "off",
            reason="; ".join(missing_reasons),
            fix="Run inside spark-ds41f v0.8.0 container with full DSpark + AdaptiveVerificationManager v0.8.0 overlay",
        )
        return False

    assert cfg_cls is not None and spec_cls is not None and target_av is not None
    ctrl = get_online_spec_ewma_controller(cfg)

    # 1. Preallocate num_speculative_tokens = 7 across Scheduler & Workers via DSparkConfig
    #    ONLY when positive depth-7 capability validation succeeds on `spec`!
    if not getattr(cfg_cls, _PATCHED_DSPARK_CFG_ATTR, False):
        orig_resolve = getattr(cfg_cls, "resolve_num_speculative_tokens")
        orig_apply = getattr(cfg_cls, "apply_options")
        orig_resolve_func = getattr(orig_resolve, "__func__", orig_resolve)
        orig_apply_func = getattr(orig_apply, "__func__", orig_apply)

        import collections
        import weakref

        _MAX_PENDING_SLOTTED_ROLLBACKS = 256
        _auto_widened_weak: "weakref.WeakKeyDictionary[Any, int]" = (
            weakref.WeakKeyDictionary()
        )
        # Bounded side-table for slotted Cython/dataclass config objects lacking __weakref__ (#553/#558 P1-6).
        # Never evicts active pending rollbacks: refuses new slotted widenings at capacity and consumes on apply!
        _auto_widened_slotted: "collections.OrderedDict[int, tuple[Any, int]]" = (
            collections.OrderedDict()
        )

        def _try_mark_spec_auto_widened(spec_obj: Any, base_steps: int) -> bool:
            try:
                _auto_widened_weak[spec_obj] = int(base_steps)
            except TypeError:
                key_id = id(spec_obj)
                existing = _auto_widened_slotted.get(key_id)
                if existing is not None and existing[0] is spec_obj:
                    _auto_widened_slotted[key_id] = (spec_obj, int(base_steps))
                else:
                    if len(_auto_widened_slotted) >= _MAX_PENDING_SLOTTED_ROLLBACKS:
                        return False
                    _auto_widened_slotted[key_id] = (spec_obj, int(base_steps))
            try:
                setattr(spec_obj, "_v080_auto_widened_from_base", True)
            except Exception:
                pass
            return True

        def _get_spec_auto_widened_base(spec_obj: Any) -> int | None:
            try:
                val = _auto_widened_weak.get(spec_obj)
                if val is not None:
                    return int(val)
            except TypeError:
                pass
            entry = _auto_widened_slotted.get(id(spec_obj))
            if entry is not None and entry[0] is spec_obj:
                return int(entry[1])
            if bool(getattr(spec_obj, "_v080_auto_widened_from_base", False)):
                return int(cfg.base_draft_steps)
            return None

        def _consume_spec_auto_widened_slotted(spec_obj: Any, *, clear_all: bool) -> None:
            entry = _auto_widened_slotted.get(id(spec_obj))
            if entry is not None and entry[0] is spec_obj:
                _auto_widened_slotted.pop(id(spec_obj), None)
            if clear_all:
                try:
                    _auto_widened_weak.pop(spec_obj, None)
                except TypeError:
                    pass
                try:
                    setattr(spec_obj, "_v080_auto_widened_from_base", False)
                except Exception:
                    pass

        @classmethod  # type: ignore[misc]
        def _wrapped_resolve_num_spec(cls_inner: Any, spec: Any) -> None:
            orig_resolve_func(cls_inner, spec)
            cur_n = getattr(spec, "num_speculative_tokens", None)
            if cur_n == cfg.base_draft_steps:
                ok_cap, _why = validate_depth7_spec_capability(spec, cfg)
                if ok_cap and _try_mark_spec_auto_widened(spec, int(cur_n)):
                    spec.num_speculative_tokens = cfg.wide_draft_steps

        @classmethod  # type: ignore[misc]
        def _wrapped_apply_options(cls_inner: Any, spec: Any) -> None:
            cur_n = getattr(spec, "num_speculative_tokens", None)
            widened_base = _get_spec_auto_widened_base(spec)
            if cur_n == cfg.base_draft_steps:
                ok_cap, _why = validate_depth7_spec_capability(spec, cfg)
                if ok_cap and _try_mark_spec_auto_widened(spec, int(cur_n)):
                    spec.num_speculative_tokens = cfg.wide_draft_steps
                    try:
                        orig_apply_func(cls_inner, spec)
                    finally:
                        _consume_spec_auto_widened_slotted(spec, clear_all=False)
                    return
            elif cur_n == cfg.wide_draft_steps and widened_base is not None:
                ok_cap, _why = validate_depth7_spec_capability(spec, cfg)
                if not ok_cap:
                    spec.num_speculative_tokens = int(widened_base)
                    _consume_spec_auto_widened_slotted(spec, clear_all=True)
                else:
                    try:
                        orig_apply_func(cls_inner, spec)
                    finally:
                        _consume_spec_auto_widened_slotted(spec, clear_all=False)
                    return
            orig_apply_func(cls_inner, spec)

        setattr(
            cfg_cls,
            "resolve_num_speculative_tokens",
            _wrapped_resolve_num_spec,
        )
        setattr(cfg_cls, "apply_options", _wrapped_apply_options)
        setattr(cfg_cls, _PATCHED_DSPARK_CFG_ATTR, True)

    # 2. Wire DSparkSpeculator._init_dynamic_draft_depth_state (max_wide_reqs=2) &
    #    _choose_dynamic_draft_steps (never exceeding base_choice or requested_steps on retreat!)
    if not getattr(spec_cls, _PATCHED_DSPARK_SPEC_ATTR, False):
        orig_init_dyn = getattr(spec_cls, "_init_dynamic_draft_depth_state")
        orig_choose_dyn = getattr(spec_cls, "_choose_dynamic_draft_steps")

        def _wrapped_init_dyn(self: Any, device: Any) -> None:
            orig_init_dyn(self, device)
            self._dynamic_max_wide_reqs = min(
                int(cfg.max_wide_concurrency), int(self.max_num_reqs)
            )

        def _wrapped_choose_dyn(
            self: Any, input_batch: Any, requested_steps: int | None
        ) -> int:
            base_choice = int(orig_choose_dyn(self, input_batch, requested_steps))
            if requested_steps is not None:
                base_choice = min(base_choice, max(0, int(requested_steps)))
            if base_choice <= 0:
                return base_choice
            base_q = int(getattr(self, "_base_draft_steps", cfg.base_draft_steps))
            retreat_choice = min(base_choice, base_q)
            num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
            if num_reqs <= 0 or num_reqs > int(cfg.max_wide_concurrency):
                return retreat_choice
            bcast_row = getattr(self, "_v080_broadcast_ewma_row", None)
            if bcast_row is not None:
                c1_ok, c2_ok, _ = ctrl.decode_broadcast_allow_wide(bcast_row)
                allow = c1_ok if num_reqs == 1 else c2_ok
                if not allow:
                    return retreat_choice
            return base_choice

        setattr(
            spec_cls,
            "_init_dynamic_draft_depth_state",
            _wrapped_init_dyn,
        )
        setattr(
            spec_cls,
            "_choose_dynamic_draft_steps",
            _wrapped_choose_dyn,
        )
        setattr(spec_cls, _PATCHED_DSPARK_SPEC_ATTR, True)

    # 3. Bind active controller onto AdaptiveVerificationManager overlay
    setattr(target_av, "_v080_spec_ewma_controller", ctrl)
    setattr(target_av, _PATCHED_AV_EWMA_ATTR, True)

    record_hook_status(
        HOOK_V080_SPEC_EWMA,
        "on",
        detail={
            "overlay": has_av_overlay,
            "base_draft_steps": cfg.base_draft_steps,
            "wide_draft_steps": cfg.wide_draft_steps,
            "max_wide_concurrency": cfg.max_wide_concurrency,
            "high_concurrency_cap_from": cfg.high_concurrency_cap_from,
            "hysteresis_ratio": cfg.hysteresis_ratio,
            "tp_confidence_buffer_broadcast": True,
        },
    )
    return True
