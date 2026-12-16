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
import json
import logging
import multiprocessing
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
STACK_VERSION = "v0.4.0"
DEFAULT_ATTACH_DIR = "/tmp/spark-ds41-attach"
VALID_STATUSES = frozenset({"on", "idle", "off"})
_STATUS_RANK = {"off": 0, "idle": 1, "on": 2}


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
    """Flush the per-PID ledger atomically and emit one concise startup log line."""
    _GLOBAL_LEDGER.flush(attach_dir=attach_dir)
    line = _GLOBAL_LEDGER.format_summary_line()
    logger.info("%s", line)
    print(line, flush=True)
    return line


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
                elif _STATUS_RANK[st] == _STATUS_RANK[cur["status"]]:
                    if not cur["reason"] and reason:
                        cur["reason"] = reason
                    if not cur["fix"] and fix:
                        cur["fix"] = fix
                if detail:
                    cur["detail"].update(detail)
    return dict(sorted(merged.items()))


def build_spark_status_payload(
    *,
    attach_dir: str | Path | None = None,
    include_stale: bool = False,
) -> dict[str, Any]:
    """Build the unified ``GET /v1/spark/status`` response payload."""
    resolved_dir = resolve_attach_dir(attach_dir)
    procs = read_attach_directory(resolved_dir, include_stale=include_stale)
    local_snap = _GLOBAL_LEDGER.snapshot()
    local_pid = local_snap["pid"]
    # Always include fresh in-memory state for the current process, replacing
    # any slightly older disk copy for the same PID.
    procs = [p for p in procs if int(p.get("pid") or -1) != local_pid]
    procs.append(local_snap)
    procs.sort(key=lambda p: (str(p.get("role", "")), int(p.get("pid") or 0)))

    merged_hooks = merge_process_ledgers(procs)
    counts = {"on": 0, "idle": 0, "off": 0, "total_fallbacks": 0}
    for info in merged_hooks.values():
        st = info["status"]
        if st in ("on", "idle", "off"):
            counts[st] += 1
        counts["total_fallbacks"] += int(info.get("fallbacks") or 0)

    return {
        "schema_version": SCHEMA_VERSION,
        "version": STACK_VERSION,
        "pid": local_pid,
        "attach_dir": str(resolved_dir) if resolved_dir is not None else "",
        "hooks": merged_hooks,
        "processes": procs,
        "summary": counts,
    }
