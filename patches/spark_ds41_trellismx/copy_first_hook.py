# SPDX-License-Identifier: Apache-2.0
"""Zero-sync TP-invariant CopyFirst dispatch hook for DSpark + CopyDrafter (v0.6.2).

Inspired by MiaAI-Lab patch U0071 (``TF_DSV41_COPY_FIRST``), engineered for
``spark-ds41f-1221``'s async-scheduled ``DSparkSpeculator`` + ``CopyDrafter``:

How it works without ANY GPU->CPU synchronization or TP divergence:
  - Both TP ranks receive the exact same CPU ``input_batch.num_scheduled_tokens``
    from vLLM's scheduler.
  - On a pure decode step (``not input_batch.has_prefill``), a request can ONLY
    have ``num_scheduled_tokens[i] > num_draft_steps + 1`` (e.g. ``>= 7`` when
    ``num_draft_steps=5``) when ``CopyDrafter`` already produced a verified
    priced copy window on the previous step.
  - Full-Batch Skip (``mode == "full"``):
    When EVERY active request in the batch satisfies
    ``num_scheduled_tokens[i] > min_copy_scheduled_tokens``:
      1. Clear ``speculator.draft_tokens[:num_reqs]`` to ``-1`` and
         ``speculator.draft_token_confidence_probs[:num_reqs]`` to ``0.0``.
      2. Invoke ``DSparkSpeculator.propose(..., num_speculative_tokens=0)``
         (keeps ``_context_preparer`` KV fresh while skipping 3L DSpark query).
  - Opt-in Partial-Batch Masking (``mode == "partial"``, ``SPARK_COPY_FIRST_PARTIAL=1``,
    default ``0`` / ``False`` until ``.198`` arm qualification completes):
      1. Snapshots prior ``_is_padding`` slice values and ``_padding_live`` state,
         masks copy-streak query rows ``[r * step_q : (r + 1) * step_q]``, and
         confirms actual mask execution before recording ``partial_dspark_steps``.
      2. Restores exact pre-mask ``_is_padding`` slices and ``_padding_live`` in
         ``finally:``, and clears affected ``draft_tokens[copy_reqs]`` /
         ``draft_token_confidence_probs[copy_reqs]`` on both normal return and
         exception unwind.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import logging
import os
import sys
import threading
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib-only CPU CI
    np = None

logger = logging.getLogger(__name__)

HOOK_NAME = "copy_first_hook"
_HOOK_INSTALLED: bool = False
_PATCHED_ATTR = "_ds41_1214_copy_first_patched"
_PADDING_HOOK_PATCHED_ATTR = "_ds41_1214_copy_first_padding_patched"
_PARTIAL_TLS = threading.local()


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
    partial_dspark_steps: int = 0
    masked_copy_reqs: int = 0


_STATS = CopyFirstStats()


def get_copy_first_stats() -> CopyFirstStats:
    return _STATS


def reset_copy_first_stats() -> None:
    _STATS.skipped_dspark_steps = 0
    _STATS.full_dspark_steps = 0
    _STATS.partial_dspark_steps = 0
    _STATS.masked_copy_reqs = 0


def classify_copy_first_requests(
    input_batch: Any,
    num_speculative_tokens: int | None,
    base_draft_steps: int,
    *,
    min_scheduled_override: int = 0,
) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """Classify a batch into ``("none" | "partial" | "full", copy_reqs, active_dspark_reqs)``."""
    if num_speculative_tokens is None or int(num_speculative_tokens) <= 0:
        return "none", (), ()
    if getattr(input_batch, "has_prefill", True):
        return "none", (), ()
    num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
    if num_reqs <= 0:
        return "none", (), ()
    sched = getattr(input_batch, "num_scheduled_tokens", None)
    if sched is None:
        return "none", (), ()
    threshold = (
        int(min_scheduled_override)
        if min_scheduled_override > 0
        else int(base_draft_steps) + 1
    )
    if np is not None:
        arr = np.asarray(sched[:num_reqs])
        if arr.size != num_reqs:
            return "none", (), ()
        mask = arr > threshold
        if bool(np.all(mask)):
            return "full", tuple(range(num_reqs)), ()
        if not bool(np.any(mask)):
            return "none", (), tuple(range(num_reqs))
        mask_list = mask.tolist()
        copy_reqs = tuple(int(i) for i, flag in enumerate(mask_list) if flag)
        active_reqs = tuple(int(i) for i, flag in enumerate(mask_list) if not flag)
        return "partial", copy_reqs, active_reqs

    vals = list(sched[:num_reqs])
    if len(vals) != num_reqs:
        return "none", (), ()
    copy_list: list[int] = []
    active_list: list[int] = []
    for idx, val in enumerate(vals):
        if int(val) > threshold:
            copy_list.append(idx)
        else:
            active_list.append(idx)
    if len(copy_list) == num_reqs:
        return "full", tuple(copy_list), ()
    if not copy_list:
        return "none", (), tuple(active_list)
    return "partial", tuple(copy_list), tuple(active_list)


def should_skip_dspark_for_copy_first(
    input_batch: Any,
    num_speculative_tokens: int | None,
    base_draft_steps: int,
    *,
    min_scheduled_override: int = 0,
) -> bool:
    """Return True when every request in a pure decode batch is on an active CopyDrafter streak."""
    mode, _, _ = classify_copy_first_requests(
        input_batch,
        num_speculative_tokens,
        base_draft_steps,
        min_scheduled_override=min_scheduled_override,
    )
    return mode == "full"


def _is_cuda_stream_capturing() -> bool:
    """Check CUDA stream capture state strictly without wrapping caller code or eagerly importing torch."""
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return False
        return bool(
            torch_mod.cuda.is_available() and torch_mod.cuda.is_current_stream_capturing()
        )
    except Exception:
        return False


def _snapshot_query_row_padding(
    is_padding: Any,
    copy_reqs: tuple[int, ...],
    step_q: int,
) -> list[tuple[int, int, Any]]:
    """Capture prior slice values of ``is_padding`` before applying temporary partial masks."""
    saved: list[tuple[int, int, Any]] = []
    if is_padding is None or step_q <= 0 or not copy_reqs:
        return saved
    for req_idx in copy_reqs:
        start = req_idx * step_q
        end = start + step_q
        if isinstance(is_padding, list):
            clamped_end = min(end, len(is_padding))
            if start < clamped_end:
                saved.append((start, clamped_end, list(is_padding[start:clamped_end])))
            continue
        row_slice = is_padding[start:end]
        clone_fn = getattr(row_slice, "clone", None)
        if callable(clone_fn):
            saved.append((start, end, clone_fn()))
        elif hasattr(row_slice, "snapshot"):
            saved.append((start, end, row_slice.snapshot()))
        elif hasattr(is_padding, "data") and isinstance(getattr(is_padding, "data"), list):
            buf = is_padding.data
            clamped_end = min(end, len(buf))
            if start < clamped_end:
                saved.append((start, clamped_end, list(buf[start:clamped_end])))
    return saved


def _restore_query_row_padding(
    is_padding: Any,
    saved_slices: list[tuple[int, int, Any]],
) -> None:
    """Restore exact pre-mask values into ``is_padding``."""
    if is_padding is None or not saved_slices:
        return
    for start, end, snap in saved_slices:
        if isinstance(is_padding, list) and isinstance(snap, list):
            is_padding[start:end] = snap
            continue
        row_slice = is_padding[start:end]
        copy_fn = getattr(row_slice, "copy_", None)
        if callable(copy_fn) and not isinstance(snap, list):
            copy_fn(snap)
        elif (
            isinstance(snap, list)
            and hasattr(is_padding, "data")
            and isinstance(getattr(is_padding, "data"), list)
        ):
            is_padding.data[start:end] = snap
        elif isinstance(snap, list) and hasattr(row_slice, "fill_") and snap:
            if len(set(snap)) == 1:
                row_slice.fill_(snap[0])


def _apply_query_row_padding_mask(
    is_padding: Any,
    copy_reqs: tuple[int, ...],
    step_q: int,
    fill_value: int,
) -> int:
    """Set ``is_padding[r * step_q : (r + 1) * step_q] = fill_value`` for ``r in copy_reqs``."""
    if is_padding is None or step_q <= 0 or not copy_reqs:
        return 0
    applied = 0
    for req_idx in copy_reqs:
        start = req_idx * step_q
        end = start + step_q
        row_slice = is_padding[start:end]
        fill_fn = getattr(row_slice, "fill_", None)
        if callable(fill_fn):
            fill_fn(
                bool(fill_value)
                if getattr(is_padding, "dtype", None) is bool
                else fill_value
            )
            applied += 1
        elif isinstance(is_padding, list):
            clamped_end = min(end, len(is_padding))
            if start < clamped_end:
                for pos in range(start, clamped_end):
                    is_padding[pos] = fill_value
                applied += 1
    return applied


def _clear_request_draft_rows(speculator: Any, req_indices: tuple[int, ...]) -> None:
    """Clear ``draft_tokens`` to ``-1`` and ``draft_token_confidence_probs`` to ``0.0``."""
    dt = getattr(speculator, "draft_tokens", None)
    conf = getattr(speculator, "draft_token_confidence_probs", None)
    for req_idx in req_indices:
        if dt is not None:
            row_dt = dt[req_idx]
            if hasattr(row_dt, "fill_"):
                row_dt.fill_(-1)
            elif isinstance(row_dt, list):
                for j in range(len(row_dt)):
                    row_dt[j] = -1
        if conf is not None:
            row_conf = conf[req_idx]
            if hasattr(row_conf, "zero_"):
                row_conf.zero_()
            elif hasattr(row_conf, "fill_"):
                row_conf.fill_(0.0)
            elif isinstance(row_conf, list):
                for j in range(len(row_conf)):
                    row_conf[j] = 0.0


def _ensure_tilelang_padding_hook(tilelang_inputs_mod: Any | None = None) -> bool:
    """Idempotently wrap ``tilelang_inputs.padding_rows`` to apply partial CopyFirst masks."""
    mod = tilelang_inputs_mod
    if mod is None:
        try:
            from spark_ds41.sampling import tilelang_inputs as _ti_mod

            mod = _ti_mod
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False
    orig_padding_rows = getattr(mod, "padding_rows", None)
    if not callable(orig_padding_rows):
        return False
    if getattr(orig_padding_rows, _PADDING_HOOK_PATCHED_ATTR, False):
        return True

    def _wrapped_padding_rows(
        is_padding: Any, live: int, clear_upto: int, *args: Any, **kwargs: Any
    ) -> Any:
        res = orig_padding_rows(is_padding, live, clear_upto, *args, **kwargs)
        ctx = getattr(_PARTIAL_TLS, "active_ctx", None)
        if ctx is not None and is_padding is ctx["is_padding"] and int(live) > 0:
            num_reqs = ctx["num_reqs"]
            step_q = (
                int(live) // num_reqs
                if (num_reqs > 0 and int(live) % num_reqs == 0)
                else ctx["fallback_step_q"]
            )
            ctx["applied_step_q"] = step_q
            ctx["saved_slices"] = _snapshot_query_row_padding(
                is_padding, ctx["copy_reqs"], step_q
            )
            applied = _apply_query_row_padding_mask(
                is_padding, ctx["copy_reqs"], step_q, 1
            )
            ctx["applied_count"] = applied
            ctx["hook_executed"] = True
        return res

    setattr(_wrapped_padding_rows, _PADDING_HOOK_PATCHED_ATTR, True)
    setattr(_wrapped_padding_rows, "_orig_fn", orig_padding_rows)
    setattr(mod, "padding_rows", _wrapped_padding_rows)
    return True


@contextlib.contextmanager
def _partial_copy_padding_scope(
    speculator: Any,
    *,
    num_reqs: int,
    copy_reqs: tuple[int, ...],
    fallback_step_q: int,
):
    """Temporarily mask copy-streak request query rows in ``speculator._is_padding`` with exact state restore."""
    state = {"confirmed": False, "masked_reqs": 0}
    is_padding = getattr(speculator, "_is_padding", None)
    if is_padding is None or not copy_reqs or num_reqs <= 0 or fallback_step_q <= 0:
        yield state
        return

    has_padding_hook = _ensure_tilelang_padding_hook()
    prev_ctx = getattr(_PARTIAL_TLS, "active_ctx", None)
    had_padding_live = hasattr(speculator, "_padding_live")
    orig_padding_live = getattr(speculator, "_padding_live", None)
    # Snapshot pre-entry slices across all potentially touched rows so even an exception
    # thrown *after* `_wrapped_padding_rows` mutates `_is_padding` restores pre-call state!
    pre_entry_span = max(
        num_reqs,
        (
            (int(orig_padding_live) + fallback_step_q - 1) // fallback_step_q
            if isinstance(orig_padding_live, int) and orig_padding_live > 0
            else num_reqs
        ),
    )
    pre_entry_slices = _snapshot_query_row_padding(
        is_padding, tuple(range(pre_entry_span)), fallback_step_q
    )
    ctx: dict[str, Any] = {
        "is_padding": is_padding,
        "num_reqs": num_reqs,
        "copy_reqs": copy_reqs,
        "fallback_step_q": fallback_step_q,
        "applied_step_q": fallback_step_q,
        "saved_slices": [],
        "applied_count": 0,
        "hook_executed": False,
    }
    _PARTIAL_TLS.active_ctx = ctx
    if has_padding_hook:
        # Force DFlashSpeculator.propose (`if last_live != live:`) to enter `padding_rows`
        with contextlib.suppress(Exception):
            setattr(speculator, "_padding_live", -1)
    else:
        ctx["saved_slices"] = _snapshot_query_row_padding(
            is_padding, copy_reqs, fallback_step_q
        )
        applied = _apply_query_row_padding_mask(
            is_padding, copy_reqs, fallback_step_q, 1
        )
        ctx["applied_count"] = applied
        ctx["hook_executed"] = applied > 0

    normal_exit = False
    try:
        yield state
        normal_exit = True
        if ctx["hook_executed"] and int(ctx["applied_count"]) > 0:
            state["confirmed"] = True
            state["masked_reqs"] = int(ctx["applied_count"])
    finally:
        _PARTIAL_TLS.active_ctx = prev_ctx
        if not normal_exit:
            # Exceptional exit (including after `_wrapped_padding_rows` executed!):
            # restore pre-entry `_is_padding` slices AND original `_padding_live` verbatim!
            with contextlib.suppress(Exception):
                if pre_entry_slices:
                    _restore_query_row_padding(is_padding, pre_entry_slices)
                elif ctx["saved_slices"]:
                    _restore_query_row_padding(is_padding, ctx["saved_slices"])
            with contextlib.suppress(Exception):
                if had_padding_live:
                    setattr(speculator, "_padding_live", orig_padding_live)
                elif hasattr(speculator, "_padding_live"):
                    delattr(speculator, "_padding_live")
        else:
            with contextlib.suppress(Exception):
                if ctx["saved_slices"]:
                    _restore_query_row_padding(is_padding, ctx["saved_slices"])
            if has_padding_hook:
                # Restore original `_padding_live` if callback never ran OR left sentinel `-1`
                if (
                    not ctx["hook_executed"]
                    or getattr(speculator, "_padding_live", None) == -1
                ):
                    with contextlib.suppress(Exception):
                        if had_padding_live:
                            setattr(speculator, "_padding_live", orig_padding_live)
                        elif hasattr(speculator, "_padding_live"):
                            delattr(speculator, "_padding_live")
            elif had_padding_live:
                with contextlib.suppress(Exception):
                    setattr(speculator, "_padding_live", orig_padding_live)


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
        # P0 Fix: keep CUDA stream-capture query strictly separate from orig_propose()
        # so an exception raised inside orig_propose() is NEVER caught and re-invoked!
        if _is_cuda_stream_capturing():
            _STATS.full_dspark_steps += 1
            return orig_propose(
                self,
                input_batch,
                *args,
                num_speculative_tokens=num_speculative_tokens,
                **kwargs,
            )

        if kwargs.get("dummy_run", False) or kwargs.get("is_profile", False):
            _STATS.full_dspark_steps += 1
            return orig_propose(
                self,
                input_batch,
                *args,
                num_speculative_tokens=num_speculative_tokens,
                **kwargs,
            )

        spec_cfg = getattr(self, "speculative_config", None)
        has_copy = getattr(spec_cfg, "copy_drafts", None) is not None
        base_steps = int(getattr(self, "num_speculative_steps", 5) or 5)
        if _env_bool("SPARK_DSPARK_CHAINED", False):
            chained_blocks = max(1, _env_int("SPARK_DSPARK_CHAINED_BLOCKS", 2))
            base_steps = max(base_steps, base_steps * chained_blocks)

        mode = "none"
        copy_reqs: tuple[int, ...] = ()
        if has_copy:
            mode, copy_reqs, _ = classify_copy_first_requests(
                input_batch,
                num_speculative_tokens,
                base_steps,
                min_scheduled_override=min_sched_override,
            )

        if mode == "full":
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

        if mode == "partial" and _env_bool("SPARK_COPY_FIRST_PARTIAL", False):
            num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
            step_q = int(
                getattr(self, "step_query_per_req", 0)
                or getattr(self, "num_query_per_req", 0)
                or (
                    base_steps + 1
                    if getattr(self, "sample_from_anchor", False)
                    else (num_speculative_tokens or base_steps)
                )
            )
            try:
                with _partial_copy_padding_scope(
                    self,
                    num_reqs=num_reqs,
                    copy_reqs=copy_reqs,
                    fallback_step_q=step_q,
                ) as mask_state:
                    result = orig_propose(
                        self,
                        input_batch,
                        *args,
                        num_speculative_tokens=num_speculative_tokens,
                        **kwargs,
                    )
            except Exception:
                if mask_state.get("confirmed") or getattr(self, "_is_padding", None) is not None:
                    with contextlib.suppress(Exception):
                        _clear_request_draft_rows(self, copy_reqs)
                raise

            if mask_state.get("confirmed"):
                _clear_request_draft_rows(self, copy_reqs)
                _STATS.partial_dspark_steps += 1
                _STATS.masked_copy_reqs += int(mask_state["masked_reqs"])
            else:
                _STATS.full_dspark_steps += 1
            return result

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
        "(full skip via num_speculative_tokens=0; opt-in partial row masking)"
    )
    return True
