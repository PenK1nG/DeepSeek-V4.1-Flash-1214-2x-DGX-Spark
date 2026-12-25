# SPDX-License-Identifier: Apache-2.0
"""Typed ``RequestError`` quarantine guard for ``spark_ds41`` attention-sink corruption.

Background:
    ``spark_ds41.scheduler.mixin.SparkSchedulerMixin._quarantine_corrupted_sink_outputs``
    terminates a request whose step rows report ``SinkOutcome.CORRUPTED`` (NaN/Inf
    hidden states or runaway residual overflow) by inserting an entry into
    ``self.grammar_compile_error_reqs[req_id]``.

    In vLLM v0.35.0+, ``Scheduler.grammar_compile_error_reqs`` is typed as
    ``dict[str, RequestError]`` and placed directly into
    ``EngineCoreOutput.error: RequestError | None``. Assigning a bare ``str``
    triggers ``msgspec.ValidationError: Expected object | null, got str`` when an
    off-node ``APIServer`` decodes ``EngineCoreOutputs`` over ZMQ, crashing the
    entire APIServer process and dropping healthy sibling requests.

Fix:
    Idempotently wraps ``SparkSchedulerMixin._quarantine_corrupted_sink_outputs``
    so any quarantined request's error entry is normalized to a typed
    ``RequestError(code="numerical_corruption", message=..., retryable=False)``
    (preserving any already-typed ``RequestError`` instances such as
    ``code="validation_error"``), and clears any partial ``prompt_logprobs_dict``
    entry for quarantined requests before ``update_from_output`` emits
    ``FINISHED_ERROR``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import threading
from typing import Any

logger = logging.getLogger(__name__)

_HOOK_INSTALLED: bool = False
_STATS_LOCK = threading.Lock()


@dataclass
class SinkRequestErrorStats:
    """Runtime counters for Sink numerical-corruption quarantine normalization."""

    quarantined_total: int = 0
    coerced_str_total: int = 0
    prompt_logprobs_cleared_total: int = 0
    last_req_id: str = ""
    last_message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "quarantined_total": int(self.quarantined_total),
            "coerced_str_total": int(self.coerced_str_total),
            "prompt_logprobs_cleared_total": int(self.prompt_logprobs_cleared_total),
            "last_req_id": self.last_req_id,
            "last_message": self.last_message,
        }


_STATS = SinkRequestErrorStats()


def get_sink_request_error_stats() -> dict[str, Any]:
    with _STATS_LOCK:
        return _STATS.as_dict()


def reset_sink_request_error_stats() -> None:
    global _STATS
    with _STATS_LOCK:
        _STATS = SinkRequestErrorStats()


def _resolve_request_error_cls(explicit_cls: Any | None = None) -> Any | None:
    if explicit_cls is not None:
        return explicit_cls
    try:
        from vllm.v1.engine import RequestError as _RequestError

        return _RequestError
    except ImportError:
        return None


def coerce_to_request_error(
    value: Any,
    *,
    request_error_cls: Any | None = None,
    code: str = "numerical_corruption",
    retryable: bool = False,
) -> tuple[Any, bool]:
    """Normalize a ``grammar_compile_error_reqs`` value into a typed ``RequestError``.

    Returns ``(normalized_value, was_coerced)``.
    """
    err_cls = _resolve_request_error_cls(request_error_cls)
    if err_cls is None:
        return value, False
    if isinstance(value, err_cls):
        return value, False
    msg = str(value).strip() if value is not None else ""
    if not msg:
        msg = "Numerical corruption (NaN/Inf or runaway residual) detected during generation."
    try:
        return err_cls(code=code, message=msg, retryable=bool(retryable)), True
    except TypeError:
        # Older/minimal RequestError signatures without retryable kwarg
        return err_cls(code=code, message=msg), True


def install_sink_request_error_hook(
    mixin_cls: Any | None = None,
    *,
    request_error_cls: Any | None = None,
) -> bool:
    """Idempotently patch ``SparkSchedulerMixin._quarantine_corrupted_sink_outputs``."""
    global _HOOK_INSTALLED
    is_default = mixin_cls is None and request_error_cls is None
    if is_default and _HOOK_INSTALLED:
        return True

    if os.environ.get("SPARK_SINK_REQUEST_ERROR_GUARD", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        if is_default:
            try:
                from .attach_ledger import record_hook_status

                record_hook_status(
                    "sink_request_error_hook",
                    "idle",
                    reason="SPARK_SINK_REQUEST_ERROR_GUARD=0",
                )
            except Exception:
                pass
        return False

    if mixin_cls is None:
        try:
            from spark_ds41.scheduler.mixin import (
                SparkSchedulerMixin as _SparkSchedulerMixin,
            )

            mixin_cls = _SparkSchedulerMixin
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False

    orig_fn = getattr(mixin_cls, "_quarantine_corrupted_sink_outputs", None)
    if not callable(orig_fn):
        return False

    if getattr(orig_fn, "_ds41_1214_typed_request_error_patched", False):
        if is_default:
            _HOOK_INSTALLED = True
        return True

    def _wrapped_quarantine_corrupted_sink_outputs(
        self: Any,
        scheduler_output: Any,
        model_runner_output: Any,
    ) -> Any:
        err_map = getattr(self, "grammar_compile_error_reqs", None)
        before_snapshot = dict(err_map) if isinstance(err_map, dict) else {}

        result = orig_fn(self, scheduler_output, model_runner_output)

        after_map = getattr(self, "grammar_compile_error_reqs", None)
        if not isinstance(after_map, dict) or not after_map:
            return result

        err_cls = _resolve_request_error_cls(request_error_cls)
        newly_quarantined: list[tuple[str, str]] = []
        coerced_count = 0

        for req_id, val in list(after_map.items()):
            prev_val = before_snapshot.get(req_id)
            changed = (req_id not in before_snapshot) or (prev_val is not val)
            if not changed:
                # Never relabel pre-existing grammar/regex errors already present
                # in grammar_compile_error_reqs prior to _quarantine_corrupted_sink_outputs.
                continue
            if err_cls is not None and not isinstance(val, err_cls):
                typed_err, did_coerce = coerce_to_request_error(
                    val,
                    request_error_cls=err_cls,
                    code="numerical_corruption",
                    retryable=False,
                )
                after_map[req_id] = typed_err
                if did_coerce:
                    coerced_count += 1
                    newly_quarantined.append((str(req_id), str(getattr(typed_err, "message", val))))
            elif err_cls is not None and isinstance(val, err_cls):
                if getattr(val, "code", "") == "numerical_corruption":
                    newly_quarantined.append((str(req_id), str(getattr(val, "message", ""))))

        # Suppress partial prompt_logprobs for newly quarantined requests so no
        # corrupted logprob chunks leak prior to FINISHED_ERROR.
        cleared_lp = 0
        if newly_quarantined and model_runner_output is not None:
            plp = getattr(model_runner_output, "prompt_logprobs_dict", None)
            if isinstance(plp, dict) and plp:
                plp_copied = False
                for q_req_id, _ in newly_quarantined:
                    if q_req_id in plp:
                        if not plp_copied:
                            plp = dict(plp)
                            model_runner_output.prompt_logprobs_dict = plp
                            plp_copied = True
                        plp.pop(q_req_id, None)
                        cleared_lp += 1

        if newly_quarantined:
            last_req_id, last_msg = newly_quarantined[-1]
            with _STATS_LOCK:
                _STATS.quarantined_total += len(newly_quarantined)
                _STATS.coerced_str_total += coerced_count
                _STATS.prompt_logprobs_cleared_total += cleared_lp
                _STATS.last_req_id = last_req_id
                _STATS.last_message = last_msg[:256]
            if coerced_count > 0:
                logger.warning(
                    "sink_request_error_hook normalized %d raw Sink error(s) to "
                    "typed RequestError(code='numerical_corruption') (last req=%s)",
                    coerced_count,
                    last_req_id,
                )
            try:
                from .attach_ledger import increment_hook_fallback

                increment_hook_fallback(
                    "sink_request_error_hook",
                    delta=len(newly_quarantined),
                    reason=f"quarantined Sink corruption ({last_req_id})",
                    detail=get_sink_request_error_stats(),
                    flush=True,
                )
            except Exception:
                pass

        return result

    _wrapped_quarantine_corrupted_sink_outputs._ds41_1214_typed_request_error_patched = True  # type: ignore[attr-defined]
    mixin_cls._quarantine_corrupted_sink_outputs = (
        _wrapped_quarantine_corrupted_sink_outputs
    )

    if is_default:
        _HOOK_INSTALLED = True
        try:
            from .attach_ledger import record_hook_status

            record_hook_status(
                "sink_request_error_hook",
                "on",
                detail={"target": "SparkSchedulerMixin._quarantine_corrupted_sink_outputs"},
            )
        except Exception:
            pass
    return True
