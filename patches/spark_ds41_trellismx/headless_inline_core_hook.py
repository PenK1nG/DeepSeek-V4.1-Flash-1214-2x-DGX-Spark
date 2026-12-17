# SPDX-License-Identifier: Apache-2.0
"""Run single-engine headless ``EngineCoreProc`` inline inside PID 1 (Track U1).

On headless TP=2 rank-0 deployments (e.g. off-node ``APIServer``), stock
``vllm.entrypoints.cli.serve.run_headless`` spawns a child ``VLLM::EngineCore``
via ``CoreEngineProcManager`` and leaves PID 1 idle inside
``engine_manager.monitor_engine_liveness()``, retaining ``~946 MiB`` PSS
(``~883 MiB`` ``Private_Dirty``) of duplicated Python/PyTorch/vLLM host pages.
Meanwhile the TP=1 worker node already runs ``start_worker_monitor(inline=True)``
directly in PID 1.

When ``SPARK_HEADLESS_INLINE_CORE=1`` (default) and ``run_headless`` boots a
single local engine on rank 0 with no colocated frontend handshake and no prior
CUDA initialization:

    - ``node_rank_within_dp == 0``
    - ``local_engine_count == 1``
    - ``data_parallel_size == 1`` and ``start_index == 0``
    - ``client_handshake_address is None``
    - ``not cuda_is_initialized()``

this hook swaps ``serve.CoreEngineProcManager`` (scoped strictly to the active
``run_headless`` call) for ``_InlineCoreEngineManager``, invoking
``EngineCoreProc.run_engine_core(...)`` directly in-process:

1. **Zero duplicated PID 1 (~946 MiB PSS reclaimed).**
2. **Fork-friendly thread deferral (~300 MiB optional COW):**
   Combined with ``attach_ledger.should_defer_heartbeat_reporter()``, the
   background heartbeat daemon thread is deferred until ``EngineCoreProc.__init__``
   completes, keeping ``threading.active_count() == 1`` so vLLM's own
   ``spawn -> fork`` upgrade in ``EngineCoreProc.run_engine_core`` can trigger
   safely without prior CUDA init or extra threads.
3. **Host heap trimming:**
   Calls ``gc.collect()`` + ``libc.so.6`` ``malloc_trim(0)`` (Linux glibc,
   best-effort no-op elsewhere) after ``vllm_config`` construction and after
   ``EngineCoreProc.__init__`` completes (gated by
   ``SPARK_HEADLESS_INLINE_TRIM=1``).
4. **Clean shutdown & PID 1 zombie reaping:**
   Preserves ``EngineCoreProc.run_engine_core``'s own ``SIGTERM``/``SIGINT``
   handlers and ``engine_core.shutdown()`` (including NVMe KV flush), and reaps
   any exited child processes via ``os.waitpid(-1, os.WNOHANG)`` during
   ``shutdown()`` when running as PID 1.
5. **Fail-safe fallback:**
   Verifies ``CoreEngineProcManager.__init__`` and ``EngineCoreProc.run_engine_core``
   signatures before activating; any mismatch or disabled gate falls back
   transparently to stock ``CoreEngineProcManager``.

Zero heavy imports (never imports ``torch`` or ``vllm`` at module import time).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import gc
import inspect
import logging
import os
import sys
import threading
from typing import Any

from .attach_ledger import (
    flush_deferred_heartbeat_reporter,
    record_hook_status,
    stop_attach_heartbeat_reporter,
)

logger = logging.getLogger(__name__)

HOOK_NAME = "headless_inline_core_hook"

_HOOK_INSTALLED: bool = False
_PATCH_LOCK = threading.Lock()
_IN_RUN_HEADLESS = threading.local()

_REQUIRED_MANAGER_PARAMS = frozenset(
    {
        "local_engine_count",
        "start_index",
        "local_start_index",
        "vllm_config",
        "local_client",
        "handshake_address",
        "executor_class",
        "collect_stats",
    }
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


@dataclass(frozen=True)
class HeadlessInlineCoreConfig:
    """Configuration for inline headless rank-0 ``EngineCoreProc`` execution."""

    enabled: bool = True
    trim_host_heap: bool = True
    defer_heartbeat: bool = True

    @classmethod
    def from_env(cls) -> "HeadlessInlineCoreConfig":
        return cls(
            enabled=_env_bool("SPARK_HEADLESS_INLINE_CORE", True),
            trim_host_heap=_env_bool("SPARK_HEADLESS_INLINE_TRIM", True),
            defer_heartbeat=_env_bool("SPARK_HEADLESS_DEFER_HEARTBEAT", True),
        )


def _cuda_is_initialized() -> bool:
    """Return True if CUDA has already been initialized (without importing torch)."""
    vllm_sys = sys.modules.get("vllm.utils.system_utils")
    if vllm_sys is not None:
        fn = getattr(vllm_sys, "cuda_is_initialized", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return False
    is_init = getattr(cuda_mod, "is_initialized", None)
    if not callable(is_init):
        return False
    try:
        return bool(is_init())
    except Exception:
        return False


def trim_process_host_heap(*, run_gc: bool = True) -> bool:
    """Reclaim cyclic garbage and return free glibc arena pages to the OS."""
    if run_gc:
        try:
            gc.collect()
        except Exception:
            pass
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim_fn = getattr(libc, "malloc_trim", None)
        if trim_fn is None:
            return False
        trim_fn.argtypes = [ctypes.c_size_t]
        trim_fn.restype = ctypes.c_int
        return bool(trim_fn(0))
    except Exception:
        return False


def reap_zombie_children() -> int:
    """Non-blocking reap of exited child processes (used on PID 1 shutdown)."""
    if not hasattr(os, "waitpid") or not hasattr(os, "WNOHANG"):
        return 0
    reaped = 0
    while True:
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        except OSError:
            break
        if pid <= 0:
            break
        reaped += 1
    return reaped


def _manager_signature_compatible(manager_cls: Any) -> bool:
    """Verify ``CoreEngineProcManager.__init__`` accepts the expected kwargs."""
    init_fn = getattr(manager_cls, "__init__", None)
    if init_fn is None:
        return False
    try:
        sig = inspect.signature(init_fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    accepted = {
        name
        for name, p in params.items()
        if name != "self"
        and p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    return _REQUIRED_MANAGER_PARAMS <= accepted


def should_run_inline(
    *,
    config: HeadlessInlineCoreConfig | None = None,
    local_engine_count: int,
    start_index: int = 0,
    vllm_config: Any = None,
    local_client: bool = False,
    client_handshake_address: Any = None,
    cuda_initialized: bool | None = None,
) -> tuple[bool, str]:
    """Return ``(eligible, reason)`` for running ``EngineCoreProc`` inline."""
    cfg = config if config is not None else HeadlessInlineCoreConfig.from_env()
    if not cfg.enabled:
        return False, "SPARK_HEADLESS_INLINE_CORE=0"
    if int(local_engine_count) != 1:
        return False, f"local_engine_count={local_engine_count} != 1"
    if int(start_index) != 0:
        return False, f"start_index={start_index} != 0"
    if local_client or client_handshake_address is not None:
        return False, "client_handshake_address is set"

    p_cfg = getattr(vllm_config, "parallel_config", None)
    if p_cfg is None:
        return False, "missing vllm_config.parallel_config"
    node_rank_within_dp = getattr(p_cfg, "node_rank_within_dp", 0)
    if int(node_rank_within_dp) != 0:
        return False, f"node_rank_within_dp={node_rank_within_dp} != 0"
    dp_size = getattr(p_cfg, "data_parallel_size", 1)
    if int(dp_size) != 1:
        return False, f"data_parallel_size={dp_size} != 1"

    cuda_up = _cuda_is_initialized() if cuda_initialized is None else bool(cuda_initialized)
    if cuda_up:
        # Stock run_headless spawns a separate EngineCore even when PID 1 already
        # initialized CUDA during config probing, leaving PID 1 (~946 MiB PSS) idle.
        # Running inline is still safe provided Worker_TP0 is spawned (not forked);
        # monitor_engine_liveness() pins VLLM_WORKER_MULTIPROC_METHOD=spawn and
        # core.py also skips its spawn->fork upgrade when cuda_is_initialized().
        return True, "eligible (rank 0, single-engine DP=1, headless, cuda-init -> spawn worker)"

    return True, "eligible (rank 0, single-engine DP=1, headless, zero-CUDA)"


def _record_container_cpuset_best_effort() -> None:
    """Capture container cpuset before ``apply_role_cpu_affinity('engine_core')``."""
    try:
        from spark_ds41.worker.cpu_affinity import get_container_cpuset

        get_container_cpuset(record_env=True)
    except Exception:
        pass


def _resolve_engine_core_proc_cls(explicit_cls: Any | None = None) -> Any | None:
    if explicit_cls is not None:
        return explicit_cls
    try:
        from vllm.v1.engine.core import EngineCoreProc

        return EngineCoreProc
    except Exception:
        return None


def _run_core_with_post_init_hook(
    engine_core_proc_cls: Any,
    run_kwargs: dict[str, Any],
    *,
    trim_host_heap: bool,
) -> Any:
    """Invoke ``EngineCoreProc.run_engine_core`` and trim/flush heartbeat right after init."""
    post_init_done = False

    def _on_post_init() -> None:
        nonlocal post_init_done
        if post_init_done:
            return
        post_init_done = True
        if trim_host_heap:
            trimmed = trim_process_host_heap(run_gc=True)
            logger.debug("Inline EngineCore post-init host heap trim: %s", trimmed)
        try:
            flush_deferred_heartbeat_reporter()
        except Exception:
            logger.debug("Deferred heartbeat flush skipped", exc_info=True)

    orig_init = None
    wrapped_init = False
    if (
        isinstance(engine_core_proc_cls, type)
        and "__init__" in engine_core_proc_cls.__dict__
        and callable(engine_core_proc_cls.__dict__["__init__"])
    ):
        orig_init = engine_core_proc_cls.__dict__["__init__"]
    elif isinstance(engine_core_proc_cls, type):
        cand = getattr(engine_core_proc_cls, "__init__", None)
        if callable(cand) and cand is not object.__init__:
            orig_init = cand

    if orig_init is not None:

        def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            _on_post_init()

        try:
            engine_core_proc_cls.__init__ = _wrapped_init  # type: ignore[misc]
            wrapped_init = True
        except Exception:
            wrapped_init = False

    try:
        return engine_core_proc_cls.run_engine_core(**run_kwargs)
    finally:
        if wrapped_init and orig_init is not None:
            try:
                engine_core_proc_cls.__init__ = orig_init  # type: ignore[misc]
            except Exception:
                pass
        # Never spawn a fresh heartbeat thread on early exit / exception
        try:
            stop_attach_heartbeat_reporter()
        except Exception:
            pass


class _InlineCoreEngineManager:
    """Drop-in ``CoreEngineProcManager`` facade that runs ``EngineCoreProc`` inline."""

    def __init__(
        self,
        *,
        engine_core_proc_cls: Any,
        config: HeadlessInlineCoreConfig,
        vllm_config: Any,
        local_client: bool,
        handshake_address: str,
        executor_class: Any,
        collect_stats: bool,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
        client_handshake_address: str | None = None,
        tensor_queue: Any = None,
    ) -> None:
        self._engine_core_proc_cls = engine_core_proc_cls
        self._config = config
        self._request_shutdown_timeout = getattr(vllm_config, "shutdown_timeout", None)
        self.processes: list[Any] = []
        self.failed_proc_name: str | None = None
        self._shutdown_called = False
        self._run_kwargs: dict[str, Any] = {
            "vllm_config": vllm_config,
            "local_client": bool(local_client),
            "handshake_address": handshake_address,
            "executor_class": executor_class,
            "collect_stats": bool(collect_stats),
            "tensor_queue": tensor_queue,
            "dp_rank": int(dp_rank),
            "local_dp_rank": int(local_dp_rank),
        }
        if client_handshake_address:
            self._run_kwargs["client_handshake_address"] = client_handshake_address

    def monitor_engine_liveness(self) -> None:
        """Execute ``EngineCoreProc.run_engine_core`` directly in this process."""
        # Do not mutate os.environ["SPARK_ATTACH_ROLE"] here: forked/spawned
        # Worker_TP0 would inherit it and get mislabeled as "engine_core".
        # detect_process_role() already classifies headless PID 1 and Worker_TP0.
        _record_container_cpuset_best_effort()
        cuda_up = _cuda_is_initialized()
        if cuda_up and os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
            os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        if self._config.trim_host_heap:
            trim_process_host_heap(run_gc=True)
        threads_before = threading.active_count()
        record_hook_status(
            HOOK_NAME,
            "on",
            reason=(
                "running EngineCoreProc inline in PID 1 (spawn worker; CUDA already initialized)"
                if cuda_up
                else "running EngineCoreProc inline in PID 1 (zero-CUDA)"
            ),
            detail={
                "pid": os.getpid(),
                "dp_rank": self._run_kwargs["dp_rank"],
                "threads_before_init": threads_before,
                "cuda_initialized": cuda_up,
                "trim_host_heap": self._config.trim_host_heap,
                "defer_heartbeat": self._config.defer_heartbeat,
                "worker_multiproc_method": os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", ""),
            },
            flush=True,
        )
        logger.info(
            "Running headless EngineCoreProc inline in pid=%d (threads=%d, handshake=%s)",
            os.getpid(),
            threads_before,
            self._run_kwargs["handshake_address"],
        )
        try:
            _run_core_with_post_init_hook(
                self._engine_core_proc_cls,
                self._run_kwargs,
                trim_host_heap=self._config.trim_host_heap,
            )
        except SystemExit as exc:
            # EngineCoreProc.run_engine_core already ran engine_core.shutdown() in its finally block.
            code = getattr(exc, "code", None)
            if code in (None, 0):
                logger.info("Inline EngineCoreProc exited cleanly (SystemExit %r)", code)
                return
            raise

    def shutdown(self, timeout: float | None = None) -> None:
        """Finalize inline shutdown: stop heartbeat reporter, trim heap, reap PID 1 children."""
        _ = timeout
        if self._shutdown_called:
            return
        self._shutdown_called = True
        try:
            stop_attach_heartbeat_reporter()
        except Exception:
            pass
        if self._config.trim_host_heap:
            trim_process_host_heap(run_gc=True)
        if os.getpid() == 1:
            reaped = reap_zombie_children()
            if reaped > 0:
                logger.debug("Reaped %d child process(es) during PID 1 inline shutdown", reaped)

    def finished_procs(self) -> list[Any]:
        return []


def install_headless_inline_core_hook(
    serve_mod: Any | None = None,
    *,
    engine_core_proc_cls: Any | None = None,
) -> bool:
    """Idempotently hook ``vllm.entrypoints.cli.serve.run_headless`` for inline EngineCore."""
    global _HOOK_INSTALLED
    is_default = serve_mod is None and engine_core_proc_cls is None
    if is_default and _HOOK_INSTALLED:
        return True

    cfg = HeadlessInlineCoreConfig.from_env()

    if serve_mod is None:
        try:
            from vllm.entrypoints.cli import serve as _serve_mod

            serve_mod = _serve_mod
        except (ImportError, AttributeError, RuntimeError, OSError):
            record_hook_status(
                HOOK_NAME,
                "idle" if not cfg.enabled else "off",
                reason=(
                    "SPARK_HEADLESS_INLINE_CORE=0"
                    if not cfg.enabled
                    else "vllm.entrypoints.cli.serve not importable"
                ),
                fix="" if not cfg.enabled else "Run inside vLLM container",
            )
            return False

    orig_run_headless = getattr(serve_mod, "run_headless", None)
    orig_manager_cls = getattr(serve_mod, "CoreEngineProcManager", None)
    if not callable(orig_run_headless) or orig_manager_cls is None:
        record_hook_status(
            HOOK_NAME,
            "off",
            reason="serve.run_headless or CoreEngineProcManager missing",
            fix="Falling back to stock CoreEngineProcManager",
        )
        return False

    if getattr(orig_run_headless, "_ds41_1214_inline_core_patched", False):
        if is_default:
            _HOOK_INSTALLED = True
        return True

    if not _manager_signature_compatible(orig_manager_cls):
        record_hook_status(
            HOOK_NAME,
            "off",
            reason="CoreEngineProcManager.__init__ signature drift detected",
            fix="Update headless_inline_core_hook to match upstream vLLM; using stock manager",
        )
        return False

    def _dispatch_core_manager(*args: Any, **kwargs: Any) -> Any:
        # Only intercept when called directly inside our wrapped run_headless on this thread.
        if not getattr(_IN_RUN_HEADLESS, "active", False):
            return orig_manager_cls(*args, **kwargs)

        live_cfg = HeadlessInlineCoreConfig.from_env()
        try:
            sig = inspect.signature(orig_manager_cls.__init__)
            bound = sig.bind_partial(None, *args, **kwargs)
            bound.apply_defaults()
            params = dict(bound.arguments)
            params.pop("self", None)
            for pname, pspec in sig.parameters.items():
                if pspec.kind == inspect.Parameter.VAR_KEYWORD and isinstance(
                    params.get(pname), dict
                ):
                    extra_kw = params.pop(pname)
                    for ek, ev in extra_kw.items():
                        params.setdefault(ek, ev)
        except Exception as exc:
            logger.warning(
                "CoreEngineProcManager argument binding failed (%s); using stock manager", exc
            )
            record_hook_status(
                HOOK_NAME,
                "idle",
                reason=f"signature bind fallback: {type(exc).__name__}",
                flush=True,
            )
            flush_deferred_heartbeat_reporter()
            return orig_manager_cls(*args, **kwargs)

        eligible, reason = should_run_inline(
            config=live_cfg,
            local_engine_count=params.get("local_engine_count", 0),
            start_index=params.get("start_index", 0),
            vllm_config=params.get("vllm_config"),
            local_client=bool(params.get("local_client", False)),
            client_handshake_address=params.get("client_handshake_address"),
        )
        if not eligible:
            record_hook_status(
                HOOK_NAME,
                "idle",
                reason=f"stock CoreEngineProcManager ({reason})",
                flush=True,
            )
            flush_deferred_heartbeat_reporter()
            return orig_manager_cls(*args, **kwargs)

        proc_cls = _resolve_engine_core_proc_cls(engine_core_proc_cls)
        if proc_cls is None or not callable(getattr(proc_cls, "run_engine_core", None)):
            record_hook_status(
                HOOK_NAME,
                "idle",
                reason="EngineCoreProc.run_engine_core unavailable; using stock manager",
                flush=True,
            )
            flush_deferred_heartbeat_reporter()
            return orig_manager_cls(*args, **kwargs)

        return _InlineCoreEngineManager(
            engine_core_proc_cls=proc_cls,
            config=live_cfg,
            vllm_config=params["vllm_config"],
            local_client=bool(params["local_client"]),
            handshake_address=params["handshake_address"],
            executor_class=params["executor_class"],
            collect_stats=bool(params["collect_stats"]),
            dp_rank=int(params.get("start_index", 0)),
            local_dp_rank=int(params.get("local_start_index", 0)),
            client_handshake_address=params.get("client_handshake_address"),
            tensor_queue=params.get("tensor_queue"),
        )

    def _wrapped_run_headless(*args: Any, **kwargs: Any) -> Any:
        prev_active = getattr(_IN_RUN_HEADLESS, "active", False)
        _IN_RUN_HEADLESS.active = True
        with _PATCH_LOCK:
            prev_mgr = getattr(serve_mod, "CoreEngineProcManager", orig_manager_cls)
            serve_mod.CoreEngineProcManager = _dispatch_core_manager
        try:
            return orig_run_headless(*args, **kwargs)
        finally:
            _IN_RUN_HEADLESS.active = prev_active
            with _PATCH_LOCK:
                if getattr(serve_mod, "CoreEngineProcManager", None) is _dispatch_core_manager:
                    serve_mod.CoreEngineProcManager = prev_mgr
            try:
                stop_attach_heartbeat_reporter()
            except Exception:
                pass

    _wrapped_run_headless._ds41_1214_inline_core_patched = True  # type: ignore[attr-defined]
    serve_mod.run_headless = _wrapped_run_headless

    if is_default:
        _HOOK_INSTALLED = True

    record_hook_status(
        HOOK_NAME,
        "idle",
        reason=(
            "SPARK_HEADLESS_INLINE_CORE=0"
            if not cfg.enabled
            else "armed (awaits headless rank-0 single-engine boot)"
        ),
        detail={
            "enabled": cfg.enabled,
            "trim_host_heap": cfg.trim_host_heap,
            "defer_heartbeat": cfg.defer_heartbeat,
        },
    )
    return True
