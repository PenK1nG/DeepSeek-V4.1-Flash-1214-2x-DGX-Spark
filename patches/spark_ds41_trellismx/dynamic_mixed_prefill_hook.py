# SPDX-License-Identifier: Apache-2.0
"""Dynamic mixed-load prefill chunking hook for 2x DGX Spark (v0.6.2).

Preserves full idle cold-prefill throughput (``M=8320, LPTT=8192`` -> ``6,700+ tok/s``)
while automatically capping active prefill chunks via a unified 2-tier curve
(``c_dec=0 -> base``, ``c_dec=1..2 -> 4096``, ``c_dec>=3 -> 2048``) across EVERY
scheduler chunk-threshold site:
  - ``_context_aware_chunk_threshold`` (on ``SparkSchedulerMixin`` & ``Scheduler``,
    governing ``_short_prefill_waiting``, ``_prefill_finishes_in_chunk``,
    ``_aligned_prefill_chunk``, and ``WAITING`` request admission ``_wait_thr``), AND
  - ``_spark_context_aware_chunk_threshold`` (governing ``RUNNING`` multi-chunk
    prefill continuation).

Because ``compute_dynamic_mixed_chunk_threshold`` is idempotent and applied
uniformly to both methods, probing, waiting admission, alignment, and running
continuation always agree on the exact same chunk cap (eliminating running-vs-waiting
chunk divergence).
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
        """Build 2-tier dynamic chunk curve from environment.

        Default v0.6.2 curve:
          - ``c_dec == 0`` (idle cold prefill): ``orig_threshold`` (e.g. ``8192``)
          - ``c_dec in 1..2`` (light mixed load): ``SPARK_MIXED_PREFILL_CHUNK`` (``4096``)
          - ``c_dec >= 3`` (active mixed load): ``SPARK_MIXED_PREFILL_CHUNK_HIGH_C`` (``2048``)
        """
        enabled = _env_bool("SPARK_DYNAMIC_MIXED_PREFILL", True)
        mixed_chunk = max(0, _env_int("SPARK_MIXED_PREFILL_CHUNK", 4096))
        high_c = max(0, _env_int("SPARK_MIXED_PREFILL_HIGH_C", 3))
        default_high_chunk = min(mixed_chunk, 2048) if mixed_chunk > 0 else 2048
        high_chunk = max(
            0, _env_int("SPARK_MIXED_PREFILL_CHUNK_HIGH_C", default_high_chunk)
        )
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


def _patch_context_aware_on_target(target_cls: Any, cfg: DynamicMixedPrefillConfig) -> bool:
    """Wrap ``_context_aware_chunk_threshold`` and/or ``_spark_context_aware_chunk_threshold`` on ``target_cls``."""
    patched = False

    if "_spark_context_aware_chunk_threshold" in target_cls.__dict__ or hasattr(
        target_cls, "_spark_context_aware_chunk_threshold"
    ):
        orig_spark_fn = getattr(target_cls, "_spark_context_aware_chunk_threshold", None)
        if callable(orig_spark_fn):
            if getattr(orig_spark_fn, _PATCHED_ATTR, False):
                patched = True
            elif "_spark_context_aware_chunk_threshold" in target_cls.__dict__:

                def _make_spark_wrapper(fn: Any):
                    def _wrapped_spark_chunk_threshold(
                        self: Any,
                        request: Any,
                        base_threshold: int,
                        num_runnable_decodes: int,
                    ) -> int:
                        orig_thr = int(
                            fn(self, request, base_threshold, num_runnable_decodes)
                        )
                        return compute_dynamic_mixed_chunk_threshold(
                            orig_thr, int(num_runnable_decodes or 0), cfg
                        )

                    setattr(_wrapped_spark_chunk_threshold, _PATCHED_ATTR, True)
                    setattr(_wrapped_spark_chunk_threshold, "_orig_fn", fn)
                    return _wrapped_spark_chunk_threshold

                setattr(
                    target_cls,
                    "_spark_context_aware_chunk_threshold",
                    _make_spark_wrapper(orig_spark_fn),
                )
                patched = True

    if "_context_aware_chunk_threshold" in target_cls.__dict__:
        orig_base_fn = getattr(target_cls, "_context_aware_chunk_threshold", None)
        if callable(orig_base_fn):
            if getattr(orig_base_fn, _PATCHED_ATTR, False):
                patched = True
            else:

                def _make_base_wrapper(fn: Any):
                    def _wrapped_base_chunk_threshold(
                        self: Any,
                        num_computed_tokens: int,
                        num_runnable_decodes: int = 0,
                    ) -> int:
                        orig_thr = int(
                            fn(self, num_computed_tokens, num_runnable_decodes)
                        )
                        return compute_dynamic_mixed_chunk_threshold(
                            orig_thr, int(num_runnable_decodes or 0), cfg
                        )

                    setattr(_wrapped_base_chunk_threshold, _PATCHED_ATTR, True)
                    setattr(_wrapped_base_chunk_threshold, "_orig_fn", fn)
                    return _wrapped_base_chunk_threshold

                setattr(
                    target_cls,
                    "_context_aware_chunk_threshold",
                    _make_base_wrapper(orig_base_fn),
                )
                patched = True

    return patched


def install_dynamic_mixed_prefill_hook(
    scheduler_cls: Any | None = None,
    *,
    config: DynamicMixedPrefillConfig | None = None,
) -> bool:
    """Idempotently wrap both ``_context_aware_chunk_threshold`` and ``_spark_context_aware_chunk_threshold``."""
    global _HOOK_INSTALLED

    cfg = config or DynamicMixedPrefillConfig.from_env()
    if not cfg.enabled:
        return False

    is_default = scheduler_cls is None
    if is_default:
        if _HOOK_INSTALLED:
            return True
        try:
            from vllm.v1.core.sched.scheduler import Scheduler as _Scheduler
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False
        scheduler_cls = _Scheduler

    # Patch every class in MRO defining either threshold helper (notably SparkSchedulerMixin,
    # because `_aligned_prefill_chunk` and `_prefill_finishes_in_chunk` invoke
    # `SparkSchedulerMixin._context_aware_chunk_threshold(self, ...)` directly!).
    patched_any = False
    mro = getattr(scheduler_cls, "__mro__", (scheduler_cls,))
    for cls in mro:
        if cls is object:
            continue
        if _patch_context_aware_on_target(cls, cfg):
            patched_any = True

    # Fallback if a stand-in test subclass inherits the method from a custom base not yet patched
    if not patched_any:
        for method_name in (
            "_spark_context_aware_chunk_threshold",
            "_context_aware_chunk_threshold",
        ):
            fn = getattr(scheduler_cls, method_name, None)
            if callable(fn) and getattr(fn, _PATCHED_ATTR, False):
                patched_any = True

    if not patched_any:
        return False

    if is_default or scheduler_cls.__name__ == "Scheduler":
        _HOOK_INSTALLED = True

    logger.info(
        "Installed unified dynamic mixed-load prefill chunking hook "
        "(idle=base, mixed>=%d -> %d, high_c>=%d -> %d)",
        cfg.min_runnable_decodes,
        cfg.mixed_chunk_tokens,
        cfg.high_concurrency_threshold,
        cfg.high_concurrency_chunk_tokens,
    )
    return True
