# SPDX-License-Identifier: Apache-2.0
"""Lightweight zero-overhead runtime status ledger for all spark_ds41_trellismx hooks.

Records per-hook attachment state (``on`` / ``idle`` / ``off``), concrete
diagnostic ``reason`` + actionable ``fix`` strings, runtime ``fallbacks``
counters, and optional ``detail`` telemetry for every process (APIServer,
EngineCore, Worker_TP0/TP1).

Zero heavy imports (never imports ``torch`` or ``vllm`` eagerly), safe to load
under ``spark_ds41_1214_autoload.pth``.

Disk & HTTP Contract (shared with ``GET /v1/spark/status`` and ``./start.sh attach``):
    - Directory env: ``SPARK_ATTACH_DIR`` (default ``/tmp/spark-ds41-attach``;
      set to ``off`` / ``0`` to keep in-memory only).
    - Per-PID atomic file: ``<SPARK_ATTACH_DIR>/<pid>.json`` written via
      temp-file + ``os.replace``.
    - Merged payload: ``build_spark_status_payload()`` combines the current
      process ledger with all live peer ``<pid>.json`` files in
      ``SPARK_ATTACH_DIR`` using ``on > idle > off`` precedence while preserving
      the full ``processes`` array for per-rank debugging.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hmac
import json
import logging
import multiprocessing
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
STACK_VERSION = "v0.5.0"
DEFAULT_ATTACH_DIR = "/tmp/spark-ds41-attach"
VALID_STATUSES = frozenset({"on", "idle", "off"})
VALID_ROLES = frozenset({"engine_core", "worker", "apiserver", "unknown"})
_STATUS_RANK = {"off": 0, "idle": 1, "on": 2}
MAX_HEARTBEAT_BYTES = 64 * 1024
DEFAULT_HEARTBEAT_TTL_S = 60.0
DEFAULT_HEARTBEAT_INTERVAL_S = 15.0
DEFAULT_HEARTBEAT_TIMEOUT_S = 2.0
MAX_REMOTE_HEARTBEATS = 256
MAX_HOOKS_PER_HEARTBEAT = 128


def _sanitize_node_id(raw: Any) -> str:
    """Restrict node IDs strictly to ``[A-Za-z0-9._-]`` (no ``.`` / ``..`` or slashes)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", s).strip("._")[:64]
    if not cleaned or cleaned in (".", ".."):
        return ""
    return cleaned


def detect_node_id() -> str:
    """Return a concise, unique per-node identifier without heavy imports.

    Prevents ``(node_id, pid)`` collisions when Head (``NODE_RANK=0``, PID 1),
    Worker (``NODE_RANK=1``, PID 1), and an off-node APIServer share the same
    ``SPARK_REPLICA_ID`` (e.g. ``pair-a-r0``, ``pair-a-r1``, ``pair-a-api``).
    """
    explicit = _sanitize_node_id(os.environ.get("SPARK_NODE_ID", ""))
    if explicit:
        return explicit
    node_rank = os.environ.get("NODE_RANK", "").strip()
    replica = _sanitize_node_id(os.environ.get("SPARK_REPLICA_ID", ""))
    if replica:
        if node_rank.isdigit():
            suffix = f"-r{node_rank}"
        elif detect_process_role() == "apiserver":
            suffix = "-api"
        else:
            try:
                host_part = _sanitize_node_id(socket.gethostname())
            except Exception:
                host_part = ""
            suffix = f"-{host_part}" if host_part else f"-p{os.getpid()}"
        return _sanitize_node_id(f"{replica[: max(1, 64 - len(suffix))]}{suffix}") or replica
    if node_rank.isdigit():
        return f"node-{node_rank}"
    try:
        host = _sanitize_node_id(socket.gethostname())
        if host:
            return host
    except Exception:
        pass
    return f"node-pid-{os.getpid()}"


def resolve_attach_dir(explicit: str | Path | None = None) -> Path | None:
    """Resolve the active ``SPARK_ATTACH_DIR`` (or ``None`` if disk write disabled)."""
    if explicit is not None:
        raw = str(explicit).strip()
    else:
        raw = os.environ.get("SPARK_ATTACH_DIR", DEFAULT_ATTACH_DIR).strip()
    if not raw or raw.lower() in ("0", "off", "false", "none", "no"):
        return None
    return Path(raw)


def detect_process_role() -> str:
    """Best-effort role classification without importing vLLM or torch."""
    override = os.environ.get("SPARK_ATTACH_ROLE", "").strip().lower()
    if override in ("engine_core", "worker", "apiserver", "unknown"):
        return override
    try:
        pname = multiprocessing.current_process().name.lower()
    except Exception:
        pname = ""
    if "worker" in pname:
        return "worker"
    if "enginecore" in pname or "engine_core" in pname:
        return "engine_core"
    if "apiserver" in pname or "api_server" in pname:
        return "apiserver"
    argv = " ".join(sys.argv).lower()
    if "api_server" in argv or "apiserver" in argv:
        return "apiserver"
    if "vllm" in argv and "serve" in argv:
        if "--headless" in argv:
            return "engine_core"
        if "--data-parallel-size-local" in argv and (
            "--data-parallel-size-local 0" in argv
            or "--data-parallel-size-local=0" in argv
        ):
            return "apiserver"
        return "apiserver"
    if "worker" in argv or os.environ.get("LOCAL_RANK") is not None:
        return "worker"
    return "unknown"


def detect_tp_rank() -> int | None:
    """Detect tensor-parallel rank without triggering eager torch/vLLM imports."""
    if "vllm.distributed" in sys.modules:
        try:
            vdist = sys.modules["vllm.distributed"]
            fn = getattr(vdist, "get_tensor_model_parallel_rank", None)
            if callable(fn):
                return int(fn())
        except Exception:
            pass
    for env_key in ("TP_RANK", "NODE_RANK", "RANK", "LOCAL_RANK"):
        raw = os.environ.get(env_key)
        if raw is not None and raw.strip().isdigit():
            return int(raw.strip())
    return None


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@dataclass
class HookStatusEntry:
    """Status entry for one registered runtime hook."""

    status: str = "off"
    reason: str = ""
    fix: str = ""
    fallbacks: int = 0
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        st = self.status if self.status in VALID_STATUSES else "off"
        return {
            "status": st,
            "reason": str(self.reason or ""),
            "fix": str(self.fix or ""),
            "fallbacks": int(self.fallbacks),
            "detail": dict(self.detail) if self.detail else {},
        }


class AttachLedger:
    """Thread-safe per-process hook status ledger with atomic JSON persistence."""

    def __init__(self, *, attach_dir: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._explicit_dir = attach_dir
        self._pid = os.getpid()
        self._hooks: dict[str, HookStatusEntry] = {}
        self._updated_at: float = time.time()

    @property
    def attach_dir(self) -> Path | None:
        return resolve_attach_dir(self._explicit_dir)

    def reset(self) -> None:
        with self._lock:
            self._pid = os.getpid()
            self._hooks.clear()
            self._updated_at = time.time()

    def record(
        self,
        name: str,
        status: str,
        *,
        reason: str = "",
        fix: str = "",
        detail: dict[str, Any] | None = None,
        fallbacks: int | None = None,
        flush: bool = False,
    ) -> dict[str, Any]:
        st = str(status).strip().lower()
        if st not in VALID_STATUSES:
            raise ValueError(f"Invalid hook status {status!r}; expected one of {sorted(VALID_STATUSES)}")
        with self._lock:
            self._pid = os.getpid()
            existing = self._hooks.get(name)
            prev_fb = existing.fallbacks if existing is not None else 0
            merged_detail: dict[str, Any] = {}
            if existing is not None and existing.detail:
                merged_detail.update(existing.detail)
            if detail:
                merged_detail.update(detail)
            entry = HookStatusEntry(
                status=st,
                reason=reason,
                fix=fix,
                fallbacks=prev_fb if fallbacks is None else int(fallbacks),
                detail=merged_detail,
            )
            self._hooks[name] = entry
            self._updated_at = time.time()
            snap = entry.as_dict()
        if flush:
            self.flush()
        return snap

    def increment_fallback(
        self,
        name: str,
        *,
        reason: str = "",
        delta: int = 1,
        detail: dict[str, Any] | None = None,
        flush: bool = True,
    ) -> int:
        with self._lock:
            self._pid = os.getpid()
            entry = self._hooks.get(name)
            if entry is None:
                entry = HookStatusEntry(status="idle", reason=reason)
                self._hooks[name] = entry
            entry.fallbacks += max(1, int(delta))
            if reason:
                entry.reason = reason
            if detail:
                entry.detail.update(detail)
            self._updated_at = time.time()
            total = entry.fallbacks
        if flush:
            self.flush()
        return total

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            pid = os.getpid()
            self._pid = pid
            hooks_dict = {
                k: v.as_dict() for k, v in sorted(self._hooks.items())
            }
            updated_at = self._updated_at
        return {
            "schema_version": SCHEMA_VERSION,
            "node_id": detect_node_id(),
            "pid": pid,
            "role": detect_process_role(),
            "tp_rank": detect_tp_rank(),
            "updated_at": round(updated_at, 3),
            "hooks": hooks_dict,
        }

    def flush(self, *, attach_dir: str | Path | None = None) -> Path | None:
        """Atomically write ``<attach_dir>/<pid>.json`` (best-effort, never raises)."""
        target_dir = (
            resolve_attach_dir(attach_dir)
            if attach_dir is not None
            else self.attach_dir
        )
        if target_dir is None:
            return None
        payload = self.snapshot()
        pid = payload["pid"]
        target = target_dir / f"{pid}.json"
        tmp = target_dir / f".{pid}.{threading.get_ident()}.json.tmp"
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, target)
            return target
        except OSError as exc:
            logger.debug("attach_ledger flush to %s skipped: %s", target, exc)
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            return None

    def format_summary_line(self) -> str:
        snap = self.snapshot()
        on_list: list[str] = []
        idle_list: list[str] = []
        off_list: list[str] = []
        for name, info in snap["hooks"].items():
            st = info["status"]
            fb = info["fallbacks"]
            tag = f"{name}(fb={fb})" if fb > 0 else name
            if st == "on":
                on_list.append(tag)
            elif st == "idle":
                idle_list.append(tag)
            else:
                reason = info.get("reason")
                off_list.append(f"{tag}[{reason}]" if reason else tag)
        rank_str = f", tp_rank={snap['tp_rank']}" if snap["tp_rank"] is not None else ""
        return (
            f"[spark_ds41_trellismx] attach (pid {snap['pid']}, role={snap['role']}{rank_str}): "
            f"on={len(on_list)} [{', '.join(on_list)}] | "
            f"idle={len(idle_list)} [{', '.join(idle_list)}] | "
            f"off={len(off_list)} [{', '.join(off_list)}]"
        )


_GLOBAL_LEDGER = AttachLedger()


def get_attach_ledger() -> AttachLedger:
    return _GLOBAL_LEDGER


def record_hook_status(
    name: str,
    status: str,
    *,
    reason: str = "",
    fix: str = "",
    detail: dict[str, Any] | None = None,
    fallbacks: int | None = None,
    flush: bool = False,
) -> dict[str, Any]:
    return _GLOBAL_LEDGER.record(
        name,
        status,
        reason=reason,
        fix=fix,
        detail=detail,
        fallbacks=fallbacks,
        flush=flush,
    )


def increment_hook_fallback(
    name: str,
    *,
    reason: str = "",
    delta: int = 1,
    detail: dict[str, Any] | None = None,
    flush: bool = True,
) -> int:
    return _GLOBAL_LEDGER.increment_fallback(
        name,
        reason=reason,
        delta=delta,
        detail=detail,
        flush=flush,
    )


def flush_attach_ledger(attach_dir: str | Path | None = None) -> Path | None:
    return _GLOBAL_LEDGER.flush(attach_dir=attach_dir)


def emit_startup_attach_summary(*, attach_dir: str | Path | None = None) -> str:
    """Flush the per-PID ledger atomically, emit one startup log line, and start heartbeat reporter."""
    global _HEARTBEAT_DEFERRED, _HEARTBEAT_DEFERRED_PID
    _GLOBAL_LEDGER.flush(attach_dir=attach_dir)
    if should_defer_heartbeat_reporter():
        with _REPORTER_LOCK:
            _HEARTBEAT_DEFERRED = True
            _HEARTBEAT_DEFERRED_PID = os.getpid()
    else:
        start_attach_heartbeat_reporter()
    line = _GLOBAL_LEDGER.format_summary_line()
    logger.info("%s", line)
    print(line, flush=True)
    return line


# ---------------------------------------------------------------------------
# Cross-Node Off-Node APIServer Heartbeat Registry & Daemon Reporter (v0.4.1)
# ---------------------------------------------------------------------------

_REMOTE_LOCK = threading.Lock()
# (node_id, pid) -> (received_monotonic_s, normalized_record)
_REMOTE_HEARTBEATS: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}

_REPORTER_LOCK = threading.Lock()
_REPORTER_THREAD: threading.Thread | None = None
_REPORTER_PID: int = -1
_REPORTER_STOP = threading.Event()
_HEARTBEAT_DEFERRED: bool = False
_HEARTBEAT_DEFERRED_PID: int = -1


def should_defer_heartbeat_reporter() -> bool:
    """Return True when heartbeat thread startup should defer until EngineCore spawns workers.

    Deferring on headless rank-0 inline EngineCore boots keeps
    ``threading.active_count() == 1`` while ``EngineCoreProc.run_engine_core``
    checks whether ``VLLM_WORKER_MULTIPROC_METHOD`` can safely upgrade from
    ``spawn`` to ``fork`` (enabling COW host-page sharing with the worker).
    """
    inline_on = os.environ.get("SPARK_HEADLESS_INLINE_CORE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    defer_on = os.environ.get("SPARK_HEADLESS_DEFER_HEARTBEAT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if not (inline_on and defer_on):
        return False
    url = os.environ.get("SPARK_ATTACH_REPORT_URL", "").strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        return False
    argv_list = [str(a) for a in sys.argv]
    if "--headless" not in argv_list:
        return False
    nr_env = os.environ.get("NODE_RANK", "").strip()
    if nr_env.isdigit() and int(nr_env) > 0:
        return False
    for idx, arg in enumerate(argv_list):
        if arg == "--node-rank" and idx + 1 < len(argv_list):
            val = argv_list[idx + 1].strip()
            if val.isdigit() and int(val) > 0:
                return False
        elif arg.startswith("--node-rank="):
            val = arg.split("=", 1)[1].strip()
            if val.isdigit() and int(val) > 0:
                return False
    return detect_process_role() == "engine_core"


def is_heartbeat_deferred() -> bool:
    """Return True if a heartbeat reporter launch is currently deferred in this PID."""
    with _REPORTER_LOCK:
        return bool(_HEARTBEAT_DEFERRED and _HEARTBEAT_DEFERRED_PID == os.getpid())


def flush_deferred_heartbeat_reporter() -> bool:
    """Start the heartbeat reporter if it was previously deferred for this process."""
    global _HEARTBEAT_DEFERRED, _HEARTBEAT_DEFERRED_PID
    cur_pid = os.getpid()
    with _REPORTER_LOCK:
        if not (_HEARTBEAT_DEFERRED and _HEARTBEAT_DEFERRED_PID == cur_pid):
            return False
        _HEARTBEAT_DEFERRED = False
        _HEARTBEAT_DEFERRED_PID = -1
    return start_attach_heartbeat_reporter()


def stop_attach_heartbeat_reporter(*, join_timeout_s: float = 0.0) -> None:
    """Stop any running heartbeat reporter thread in the current process."""
    global _REPORTER_THREAD, _REPORTER_PID, _HEARTBEAT_DEFERRED, _HEARTBEAT_DEFERRED_PID
    cur_pid = os.getpid()
    thread_to_join: threading.Thread | None = None
    with _REPORTER_LOCK:
        if _HEARTBEAT_DEFERRED_PID == cur_pid:
            _HEARTBEAT_DEFERRED = False
            _HEARTBEAT_DEFERRED_PID = -1
        if _REPORTER_PID == cur_pid:
            _REPORTER_STOP.set()
            thread_to_join = _REPORTER_THREAD
            _REPORTER_THREAD = None
            _REPORTER_PID = -1
    if thread_to_join is not None and join_timeout_s > 0.0:
        thread_to_join.join(timeout=float(join_timeout_s))


def _reset_after_fork_in_child() -> None:
    """Reinitialize module locks & reporter handle in forked children (prevents fork deadlocks)."""
    global _REMOTE_LOCK, _REPORTER_LOCK, _REPORTER_THREAD, _REPORTER_PID, _REPORTER_STOP
    global _HEARTBEAT_DEFERRED, _HEARTBEAT_DEFERRED_PID
    _REMOTE_LOCK = threading.Lock()
    _REPORTER_LOCK = threading.Lock()
    _GLOBAL_LEDGER._lock = threading.Lock()
    for _entry in _GLOBAL_LEDGER._hooks.values():
        _entry.fallbacks = 0
    _REPORTER_THREAD = None
    _REPORTER_PID = -1
    _REPORTER_STOP = threading.Event()
    _HEARTBEAT_DEFERRED = False
    _HEARTBEAT_DEFERRED_PID = -1


if hasattr(os, "register_at_fork"):
    try:
        os.register_at_fork(after_in_child=_reset_after_fork_in_child)
    except Exception:
        pass


def _prune_remote_locked(now_m: float, ttl_s: float) -> None:
    if ttl_s <= 0.0:
        _REMOTE_HEARTBEATS.clear()
        return
    expired = [
        key for key, (recv_m, _rec) in _REMOTE_HEARTBEATS.items() if (now_m - recv_m) > ttl_s
    ]
    for key in expired:
        del _REMOTE_HEARTBEATS[key]


def record_remote_heartbeat(
    payload: dict[str, Any],
    *,
    now_mono: float | None = None,
    ttl_s: float = DEFAULT_HEARTBEAT_TTL_S,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate and store a remote node attach ledger keyed by ``(node_id, pid)``."""
    if not isinstance(payload, dict):
        return False, "Heartbeat payload must be a JSON object", None
    node_id = _sanitize_node_id(payload.get("node_id", ""))
    if not node_id:
        return False, "Missing or invalid 'node_id'", None
    raw_pid = payload.get("pid")
    if isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid <= 0:
        return False, "Missing or invalid positive integer 'pid'", None
    role = str(payload.get("role") or "unknown").strip().lower()
    if role not in VALID_ROLES:
        role = "unknown"
    tp_rank_raw = payload.get("tp_rank")
    tp_rank: int | None
    if tp_rank_raw is None:
        tp_rank = None
    elif isinstance(tp_rank_raw, bool) or not isinstance(tp_rank_raw, int) or tp_rank_raw < 0:
        return False, "Invalid 'tp_rank'", None
    else:
        tp_rank = int(tp_rank_raw)
    raw_hooks = payload.get("hooks")
    if not isinstance(raw_hooks, dict):
        return False, "Missing or invalid 'hooks' object", None
    if len(raw_hooks) > MAX_HOOKS_PER_HEARTBEAT:
        return False, f"Too many hooks (max {MAX_HOOKS_PER_HEARTBEAT})", None

    norm_hooks: dict[str, dict[str, Any]] = {}
    for hname, entry in raw_hooks.items():
        if not isinstance(hname, str) or not hname or len(hname) > 128 or not isinstance(entry, dict):
            continue
        st = str(entry.get("status", "off")).strip().lower()
        if st not in VALID_STATUSES:
            st = "off"
        try:
            fb = max(0, int(entry.get("fallbacks") or 0))
        except (TypeError, ValueError):
            fb = 0
        detail = entry.get("detail")
        norm_hooks[hname] = {
            "status": st,
            "reason": str(entry.get("reason") or "")[:512],
            "fix": str(entry.get("fix") or "")[:512],
            "fallbacks": fb,
            "detail": dict(detail) if isinstance(detail, dict) else {},
        }

    try:
        updated_at = float(payload.get("updated_at") or time.time())
    except (TypeError, ValueError):
        updated_at = time.time()

    rec = {
        "schema_version": SCHEMA_VERSION,
        "node_id": node_id,
        "pid": int(raw_pid),
        "role": role,
        "tp_rank": tp_rank,
        "updated_at": round(updated_at, 3),
        "received_at": round(time.time(), 3),
        "remote": True,
        "hooks": norm_hooks,
    }
    now_m = time.monotonic() if now_mono is None else float(now_mono)
    key = (node_id, int(raw_pid))
    with _REMOTE_LOCK:
        _prune_remote_locked(now_m, float(ttl_s))
        if key not in _REMOTE_HEARTBEATS and len(_REMOTE_HEARTBEATS) >= MAX_REMOTE_HEARTBEATS:
            oldest_key = min(_REMOTE_HEARTBEATS.items(), key=lambda kv: kv[1][0])[0]
            del _REMOTE_HEARTBEATS[oldest_key]
        _REMOTE_HEARTBEATS[key] = (now_m, rec)
    return True, "", dict(rec)


def get_remote_heartbeats(
    *,
    now_mono: float | None = None,
    ttl_s: float = DEFAULT_HEARTBEAT_TTL_S,
    include_stale: bool = False,
) -> list[dict[str, Any]]:
    """Return fresh remote heartbeat records (pruning entries older than ``ttl_s``)."""
    now_m = time.monotonic() if now_mono is None else float(now_mono)
    with _REMOTE_LOCK:
        if not include_stale:
            _prune_remote_locked(now_m, float(ttl_s))
        return [dict(rec) for _recv_m, rec in _REMOTE_HEARTBEATS.values()]


def clear_remote_heartbeats() -> None:
    """Clear all stored remote heartbeats (for unit tests)."""
    with _REMOTE_LOCK:
        _REMOTE_HEARTBEATS.clear()


def verify_status_api_key(
    headers: dict[str, str] | Any | None,
    *,
    expected_key: str | None = None,
) -> bool:
    """Constant-time check for optional ``SPARK_STATUS_API_KEY`` header."""
    secret = (
        str(expected_key).strip()
        if expected_key is not None
        else os.environ.get("SPARK_STATUS_API_KEY", "").strip()
    )
    if not secret:
        return True
    if not headers:
        return False
    lower_map = {str(k).lower(): str(v).strip() for k, v in dict(headers).items()}
    x_key = lower_map.get("x-spark-status-key", "")
    if x_key and hmac.compare_digest(x_key, secret):
        return True
    auth = lower_map.get("authorization", "")
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok and hmac.compare_digest(tok, secret):
            return True
    return False


def post_attach_heartbeat_once(
    report_url: str,
    *,
    api_key: str = "",
    timeout_s: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
    ledger: AttachLedger | None = None,
) -> bool:
    """Send one fail-silent attach ledger heartbeat JSON POST to ``report_url``."""
    url = str(report_url or "").strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        return False
    try:
        snap = (ledger or _GLOBAL_LEDGER).snapshot()
        body = json.dumps(snap, separators=(",", ":")).encode("utf-8")
        if len(body) > MAX_HEARTBEAT_BYTES:
            return False
        hdrs = {"Content-Type": "application/json"}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
            hdrs["X-Spark-Status-Key"] = api_key
        req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=max(0.2, float(timeout_s))) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 300
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        return False
    except Exception:
        return False


def start_attach_heartbeat_reporter(
    *,
    report_url: str | None = None,
    interval_s: float | None = None,
    api_key: str | None = None,
    allow_apiserver: bool = False,
) -> bool:
    """Start a lightweight fork-safe daemon thread posting this process's ledger every 15s."""
    global _REPORTER_THREAD, _REPORTER_PID, _REPORTER_STOP
    url = (
        str(report_url).strip()
        if report_url is not None
        else os.environ.get("SPARK_ATTACH_REPORT_URL", "").strip()
    )
    if not (url.startswith("http://") or url.startswith("https://")):
        return False
    if not allow_apiserver and detect_process_role() == "apiserver":
        return False
    if interval_s is None:
        raw_iv = os.environ.get("SPARK_ATTACH_REPORT_INTERVAL_S", "").strip()
        try:
            eff_interval = float(raw_iv) if raw_iv else DEFAULT_HEARTBEAT_INTERVAL_S
        except ValueError:
            eff_interval = DEFAULT_HEARTBEAT_INTERVAL_S
    else:
        eff_interval = float(interval_s)
    eff_interval = max(1.0, min(300.0, eff_interval))
    secret = (
        str(api_key).strip()
        if api_key is not None
        else os.environ.get("SPARK_STATUS_API_KEY", "").strip()
    )
    cur_pid = os.getpid()
    with _REPORTER_LOCK:
        if (
            _REPORTER_PID == cur_pid
            and _REPORTER_THREAD is not None
            and _REPORTER_THREAD.is_alive()
        ):
            return True
        stop_ev = threading.Event()
        if _REPORTER_PID == cur_pid:
            _REPORTER_STOP.set()
        _REPORTER_STOP = stop_ev
        _REPORTER_PID = cur_pid

        def _loop() -> None:
            # Brief initial jitter avoids racing APIServer startup; fail-silent if not ready yet.
            if stop_ev.wait(1.0):
                return
            while True:
                if os.getpid() != cur_pid:
                    return
                post_attach_heartbeat_once(url, api_key=secret, timeout_s=DEFAULT_HEARTBEAT_TIMEOUT_S)
                if stop_ev.wait(eff_interval):
                    return

        t = threading.Thread(
            target=_loop,
            name="spark-attach-heartbeat",
            daemon=True,
        )
        t.start()
        _REPORTER_THREAD = t
    return True


def read_attach_directory(
    attach_dir: str | Path | None = None,
    *,
    include_stale: bool = False,
    prune_stale: bool = False,
) -> list[dict[str, Any]]:
    """Read all valid per-PID ledger JSON files from ``attach_dir``."""
    target_dir = resolve_attach_dir(attach_dir)
    if target_dir is None or not target_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(target_dir.glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict) or not isinstance(raw.get("hooks"), dict):
            continue
        pid = int(raw.get("pid") or 0)
        if not include_stale and pid > 0 and not _is_pid_alive(pid):
            if prune_stale:
                try:
                    path.unlink()
                except OSError:
                    pass
            continue
        records.append(raw)
    return records


def merge_process_ledgers(processes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Merge per-process hook maps using ``on > idle > off`` precedence and summing fallbacks."""
    merged: dict[str, dict[str, Any]] = {}
    for proc in processes:
        hooks = proc.get("hooks")
        if not isinstance(hooks, dict):
            continue
        for name, entry in hooks.items():
            if not isinstance(entry, dict):
                continue
            st = str(entry.get("status", "off")).lower()
            if st not in VALID_STATUSES:
                st = "off"
            fb = int(entry.get("fallbacks") or 0)
            reason = str(entry.get("reason") or "")
            fix = str(entry.get("fix") or "")
            detail = dict(entry.get("detail") or {}) if isinstance(entry.get("detail"), dict) else {}

            cur = merged.get(name)
            if cur is None:
                merged[name] = {
                    "status": st,
                    "reason": reason,
                    "fix": fix,
                    "fallbacks": fb,
                    "detail": detail,
                }
            else:
                cur["fallbacks"] = int(cur["fallbacks"]) + fb
                if _STATUS_RANK[st] > _STATUS_RANK[cur["status"]]:
                    cur["status"] = st
                    cur["reason"] = reason
                    cur["fix"] = fix
                    # Higher-precedence status (e.g. worker `on`) owns overlapping detail keys
                    merged_d = dict(cur["detail"])
                    merged_d.update(detail)
                    cur["detail"] = merged_d
                elif _STATUS_RANK[st] == _STATUS_RANK[cur["status"]]:
                    if not cur["reason"] and reason:
                        cur["reason"] = reason
                    if not cur["fix"] and fix:
                        cur["fix"] = fix
                    if detail:
                        cur["detail"].update(detail)
                else:
                    # Lower-precedence status (e.g. apiserver `idle`) only fills missing keys
                    for dk, dv in detail.items():
                        cur["detail"].setdefault(dk, dv)
    return dict(sorted(merged.items()))


def build_spark_status_payload(
    *,
    attach_dir: str | Path | None = None,
    include_stale: bool = False,
    heartbeat_ttl_s: float = DEFAULT_HEARTBEAT_TTL_S,
    now_mono: float | None = None,
) -> dict[str, Any]:
    """Build the unified ``GET /v1/spark/status`` response payload (local + fresh remote heartbeats)."""
    resolved_dir = resolve_attach_dir(attach_dir)
    local_node = detect_node_id()
    procs = read_attach_directory(resolved_dir, include_stale=include_stale)
    for p in procs:
        if not p.get("node_id"):
            p["node_id"] = local_node
    local_snap = _GLOBAL_LEDGER.snapshot()
    local_pid = local_snap["pid"]
    # Always include fresh in-memory state for the current process, replacing
    # any slightly older disk copy for the same PID.
    procs = [p for p in procs if int(p.get("pid") or -1) != local_pid]
    procs.append(local_snap)
    seen_keys = {(str(p.get("node_id") or local_node), int(p.get("pid") or -1)) for p in procs}

    # Merge fresh remote node heartbeats (<= heartbeat_ttl_s), deduping against local (node_id, pid)
    remote_procs = get_remote_heartbeats(
        now_mono=now_mono, ttl_s=heartbeat_ttl_s, include_stale=include_stale
    )
    remote_count = 0
    for rp in remote_procs:
        rkey = (str(rp.get("node_id") or ""), int(rp.get("pid") or -1))
        if rkey in seen_keys:
            continue
        seen_keys.add(rkey)
        procs.append(rp)
        remote_count += 1

    procs.sort(
        key=lambda p: (
            str(p.get("node_id", "")),
            str(p.get("role", "")),
            int(p.get("pid") or 0),
        )
    )

    merged_hooks = merge_process_ledgers(procs)
    counts = {"on": 0, "idle": 0, "off": 0, "total_fallbacks": 0}
    for info in merged_hooks.values():
        st = info["status"]
        if st in ("on", "idle", "off"):
            counts[st] += 1
        counts["total_fallbacks"] += int(info.get("fallbacks") or 0)

    nodes = sorted({str(p.get("node_id") or local_node) for p in procs})

    # Per-role & per-rank view so an APIServer reporting a hook as `idle`/`on`
    # never conceals an EngineCore or worker `off` failure during qualification.
    by_role: dict[str, dict[str, Any]] = {}
    role_groups: dict[str, list[dict[str, Any]]] = {}
    for p in procs:
        rname = str(p.get("role") or "unknown")
        role_groups.setdefault(rname, []).append(p)
    for rname, rprocs in sorted(role_groups.items()):
        rmerged = merge_process_ledgers(rprocs)
        rcounts = {"on": 0, "idle": 0, "off": 0, "total_fallbacks": 0}
        for info in rmerged.values():
            st = info["status"]
            if st in ("on", "idle", "off"):
                rcounts[st] += 1
            rcounts["total_fallbacks"] += int(info.get("fallbacks") or 0)
        by_role[rname] = {
            "process_count": len(rprocs),
            "tp_ranks": sorted(
                {int(p["tp_rank"]) for p in rprocs if p.get("tp_rank") is not None}
            ),
            "hooks": rmerged,
            "summary": rcounts,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "version": STACK_VERSION,
        "node_id": local_node,
        "pid": local_pid,
        "attach_dir": str(resolved_dir) if resolved_dir is not None else "",
        "nodes": nodes,
        "remote_processes": remote_count,
        "hooks": merged_hooks,
        "by_role": by_role,
        "processes": procs,
        "summary": counts,
    }
