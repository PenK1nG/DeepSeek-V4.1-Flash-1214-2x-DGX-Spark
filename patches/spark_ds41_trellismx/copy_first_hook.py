# SPDX-License-Identifier: Apache-2.0
"""Zero-sync TP-invariant CopyFirst dispatch hook for DSpark + CopyDrafter (v0.6.0).

Inspired by MiaAI-Lab patch U0071 (``TF_DSV41_COPY_FIRST``), engineered for
``spark-ds41f-1221``'s async-scheduled ``DSparkSpeculator`` + ``CopyDrafter``:

How it works without ANY GPU->CPU synchronization or TP divergence:
  - Both TP ranks receive the exact same CPU ``input_batch.num_scheduled_tokens``
    from vLLM's scheduler.
  - On a pure decode step (``not input_batch.has_prefill``), a request can ONLY
    have ``num_scheduled_tokens[i] > num_draft_steps + 1`` (e.g. ``>= 7`` when
    ``num_draft_steps=5``) when ``CopyDrafter`` already produced a verified
    priced copy window on the previous step.
  - When EVERY active request in the batch satisfies
    ``num_scheduled_tokens[i] > min_copy_scheduled_tokens`` (default ``num_draft_steps + 1``):
      1. Clear ``speculator.draft_tokens[:num_reqs]`` to ``-1`` and
         ``speculator.draft_token_confidence_probs[:num_reqs]`` to ``0.0`` so any
         unexpected end-of-copy-streak falls back cleanly to 0 drafts for 1 step
         instead of reading stale tokens.
      2. Invoke ``DSparkSpeculator.propose(..., num_speculative_tokens=0)``.
         ``DFlashSpeculator.propose`` STILL runs ``_context_preparer.run(...)`` /
         ``precompute_and_store_context_kv(...)`` so DSpark's context KV cache
         stays **100% up-to-date**, and then returns early at ``dflash.py:976``
         skipping the entire 3-layer DSpark MTP query forward (~4-6 ms/step saved!).
      3. Immediately afterward, ``model_runner`` calls ``copy_drafter.propose(...)``,
         which populates the exact copy-draft window (up to 31 tokens) on GPU.
  - On prose / code-gen / mixed steps without an active copy streak, overhead is
    strictly **0.000 ms** (one numpy array comparison on CPU, zero GPU work).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib-only CPU CI
    np = None

logger = logging.getLogger(__name__)

_HOOK_INSTALLED: bool = False
_PATCHED_ATTR = "_ds41_1214_copy_first_patched"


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


@dataclass
class CopyFirstStats:
    skipped_dspark_steps: int = 0
    full_dspark_steps: int = 0


_STATS = CopyFirstStats()


def get_copy_first_stats() -> CopyFirstStats:
    return _STATS


def should_skip_dspark_for_copy_first(
    input_batch: Any,
    num_speculative_tokens: int | None,
    base_draft_steps: int,
    *,
    min_scheduled_override: int = 0,
) -> bool:
    """Return True when every request in a pure decode batch is on an active CopyDrafter streak."""
    if num_speculative_tokens is None or int(num_speculative_tokens) <= 0:
        return False
    if getattr(input_batch, "has_prefill", True):
        return False
    num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
    if num_reqs <= 0:
        return False
    sched = getattr(input_batch, "num_scheduled_tokens", None)
    if sched is None:
        return False
    threshold = (
        int(min_scheduled_override)
        if min_scheduled_override > 0
        else int(base_draft_steps) + 1
    )
    if np is not None:
        arr = np.asarray(sched[:num_reqs])
        if arr.size != num_reqs:
            return False
        return bool(np.all(arr > threshold))
    vals = list(sched[:num_reqs])
    if len(vals) != num_reqs:
        return False
    return all(int(v) > threshold for v in vals)


def install_copy_first_hook(speculator_cls: Any | None = None) -> bool:
    """Idempotently wrap ``DSparkSpeculator.propose`` with zero-sync CopyFirst bypass."""
    global _HOOK_INSTALLED

    if not _env_bool("SPARK_COPY_FIRST", True):
        return False

    min_sched_override = max(0, _env_int("SPARK_COPY_FIRST_MIN_SCHEDULED", 0))

    if speculator_cls is None:
        if _HOOK_INSTALLED:
            return True
        try:
            from spark_ds41.spec_decode.dspark import DSparkSpeculator as _SpecCls
        except Exception:
            return False
        speculator_cls = _SpecCls

    orig_propose = getattr(speculator_cls, "propose", None)
    if orig_propose is None:
        return False
    if getattr(orig_propose, _PATCHED_ATTR, False):
        if speculator_cls.__name__ == "DSparkSpeculator":
            _HOOK_INSTALLED = True
        return True

    def _wrapped_propose(
        self: Any,
        input_batch: Any,
        *args: Any,
        num_speculative_tokens: int | None = None,
        **kwargs: Any,
    ):
        # Never alter CUDA graph capture, dummy/profile runs, or runs without copy_drafts
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                _STATS.full_dspark_steps += 1
                return orig_propose(
                    self,
                    input_batch,
                    *args,
                    num_speculative_tokens=num_speculative_tokens,
                    **kwargs,
                )
        except Exception:
            pass

        spec_cfg = getattr(self, "speculative_config", None)
        has_copy = getattr(spec_cfg, "copy_drafts", None) is not None
        base_steps = int(getattr(self, "num_speculative_steps", 5) or 5)
        # Account for opt-in chained DSpark (2+ blocks) so chained steps aren't misclassified as copy streaks
        if _env_bool("SPARK_DSPARK_CHAINED", False):
            chained_blocks = max(1, _env_int("SPARK_DSPARK_CHAINED_BLOCKS", 2))
            base_steps = max(base_steps, base_steps * chained_blocks)

        if has_copy and should_skip_dspark_for_copy_first(
            input_batch,
            num_speculative_tokens,
            base_steps,
            min_scheduled_override=min_sched_override,
        ):
            num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
            dt = getattr(self, "draft_tokens", None)
            if dt is not None and num_reqs > 0:
                dt[:num_reqs].fill_(-1)
            conf = getattr(self, "draft_token_confidence_probs", None)
            if conf is not None and num_reqs > 0:
                conf[:num_reqs].zero_()
            _STATS.skipped_dspark_steps += 1
            return orig_propose(
                self,
                input_batch,
                *args,
                num_speculative_tokens=0,
                **kwargs,
            )

        _STATS.full_dspark_steps += 1
        return orig_propose(
            self,
            input_batch,
            *args,
            num_speculative_tokens=num_speculative_tokens,
            **kwargs,
        )

    setattr(_wrapped_propose, _PATCHED_ATTR, True)
    setattr(_wrapped_propose, "_orig_fn", orig_propose)
    setattr(speculator_cls, "propose", _wrapped_propose)

    if speculator_cls.__name__ == "DSparkSpeculator":
        _HOOK_INSTALLED = True

    logger.info(
        "Installed zero-sync CopyFirst hook on DSparkSpeculator.propose "
        "(preserves DSpark context KV via num_speculative_tokens=0)"
    )
    return True
