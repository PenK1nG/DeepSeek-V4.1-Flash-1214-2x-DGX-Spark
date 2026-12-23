# SPDX-License-Identifier: Apache-2.0
"""Dynamic mixed-load prefill chunking hook for 2x DGX Spark (v0.6.0).

Preserves full idle cold-prefill throughput (``M=8320, LPTT=8192`` -> ``6,700+ tok/s``)
while automatically capping active prefill chunks to ``SPARK_MIXED_PREFILL_CHUNK``
(default ``4096``) whenever one or more runnable decode requests are present in the
scheduler step.

Why this helps on 2x GB10 (``c <= 10``):
    - Idle cold prefill runs at full ``8192`` tokens/chunk (maximum MoE expert
      weight reuse at ``~128`` tokens/expert/layer).
    - Under mixed decode + arriving long prefill (e.g. ``c=4 + 110K``), ``8192``
      chunks double each preemptable 2-layer segment time (``p99 ~263 ms`` vs
      ``~175-185 ms`` at ``4096``), while mixed prefill throughput stays nearly
      identical (``~4,320 tok/s`` vs ``~4,290 tok/s``).
    - Hooking ``SparkSchedulerMixin._spark_context_aware_chunk_threshold``
      strictly narrows ``base_threshold`` via ``min(orig_thr, mixed_cap)`` when
      ``num_runnable_decodes > 0``, so:
        1. Idle cold prefill (``num_runnable_decodes == 0``) is 100% untouched.
        2. Upstream deep/ultra-deep context caps remain strictly respected.
        3. ``prefill_layer_segments`` (``min_tokens=4096``) continues firing
           cleanly on every mixed prefill chunk.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_HOOK_INSTALLED: bool = False
_PATCHED_ATTR = "_ds41_1214_dynamic_mixed_prefill_patched"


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


@dataclass(frozen=True)
class DynamicMixedPrefillConfig:
    """Runtime knobs for dynamic mixed-load prefill chunking."""

    enabled: bool = True
    mixed_chunk_tokens: int = 4096
    high_concurrency_threshold: int = 0
    high_concurrency_chunk_tokens: int = 4096
    min_runnable_decodes: int = 1

    @classmethod
    def from_env(cls) -> "DynamicMixedPrefillConfig":
        enabled = _env_bool("SPARK_DYNAMIC_MIXED_PREFILL", True)
        mixed_chunk = max(0, _env_int("SPARK_MIXED_PREFILL_CHUNK", 4096))
        high_c = max(0, _env_int("SPARK_MIXED_PREFILL_HIGH_C", 0))
        high_chunk = max(0, _env_int("SPARK_MIXED_PREFILL_CHUNK_HIGH_C", mixed_chunk))
        min_dec = max(1, _env_int("SPARK_MIXED_PREFILL_MIN_DECODES", 1))
        return cls(
            enabled=enabled,
            mixed_chunk_tokens=mixed_chunk,
            high_concurrency_threshold=high_c,
            high_concurrency_chunk_tokens=high_chunk,
            min_runnable_decodes=min_dec,
        )


def compute_dynamic_mixed_chunk_threshold(
    orig_threshold: int,
    num_runnable_decodes: int,
    config: DynamicMixedPrefillConfig,
) -> int:
    """Return the effective prefill chunk cap for the current scheduler step."""
    if not config.enabled or orig_threshold <= 0:
        return orig_threshold
    if num_runnable_decodes < config.min_runnable_decodes:
        return orig_threshold
    cap = config.mixed_chunk_tokens
    if (
        config.high_concurrency_threshold > 0
        and num_runnable_decodes >= config.high_concurrency_threshold
        and config.high_concurrency_chunk_tokens > 0
    ):
        cap = config.high_concurrency_chunk_tokens
    if cap <= 0:
        return orig_threshold
    return min(orig_threshold, cap)


def install_dynamic_mixed_prefill_hook(
    scheduler_cls: Any | None = None,
    *,
    config: DynamicMixedPrefillConfig | None = None,
) -> bool:
    """Idempotently wrap ``Scheduler._spark_context_aware_chunk_threshold``."""
    global _HOOK_INSTALLED

    cfg = config or DynamicMixedPrefillConfig.from_env()
    if not cfg.enabled:
        return False

    if scheduler_cls is None:
        if _HOOK_INSTALLED:
            return True
        try:
            from vllm.v1.core.sched.scheduler import Scheduler as _Scheduler
        except ImportError:
            return False
        scheduler_cls = _Scheduler

    orig_fn = getattr(scheduler_cls, "_spark_context_aware_chunk_threshold", None)
    if orig_fn is None:
        return False
    if getattr(orig_fn, _PATCHED_ATTR, False):
        if scheduler_cls.__name__ == "Scheduler":
            _HOOK_INSTALLED = True
        return True

    def _wrapped_context_aware_chunk_threshold(
        self: Any,
        request: Any,
        base_threshold: int,
        num_runnable_decodes: int,
    ) -> int:
        orig_thr = int(orig_fn(self, request, base_threshold, num_runnable_decodes))
        return compute_dynamic_mixed_chunk_threshold(
            orig_thr, int(num_runnable_decodes or 0), cfg
        )

    setattr(_wrapped_context_aware_chunk_threshold, _PATCHED_ATTR, True)
    setattr(_wrapped_context_aware_chunk_threshold, "_orig_fn", orig_fn)
    setattr(
        scheduler_cls,
        "_spark_context_aware_chunk_threshold",
        _wrapped_context_aware_chunk_threshold,
    )

    if scheduler_cls.__name__ == "Scheduler":
        _HOOK_INSTALLED = True

    logger.info(
        "Installed dynamic mixed-load prefill chunking hook "
        "(idle=base_threshold, mixed>=%d decodes -> cap=%d)",
        cfg.min_runnable_decodes,
        cfg.mixed_chunk_tokens,
    )
    return True
