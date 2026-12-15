#!/usr/bin/env python3
"""Multi-node work-stealing zero-disk model downloader for 2-N DGX Sparks.

Packaged from the 200GbE QSFP ring downloader validated for
``deepseek-ai/DeepSeek-V4.1-Flash-1214`` (86 files, 510.31 GB / 475.26 GiB).

Design highlights:
- Supports **ModelScope** and **HuggingFace** (plus custom HTTP/mirror endpoints
  and pre-fetched JSON manifests for offline/air-gapped validation).
- **2-N nodes over 200GbE QSFP or LAN** (plus optional ``--mode relay`` TCP
  forwarder for daisy-chained QSFP rings like Node 2 -> Node 1 -> Node 0).
- **Zero disk writes on helper nodes**: workers stream chunks in RAM (default
  32 MiB per slot, 4 parallel HTTP Range sub-connections) and upload directly
  to the coordinator over 200GbE while concurrently fetching the next chunk.
- **Zero GB10 unified-memory page-cache bloat**: the coordinator streams every
  chunk upload in 1 MiB slices via ``os.pwrite()``, calls ``os.fdatasync()``,
  and immediately evicts dirty/clean pages with
  ``os.posix_fadvise(..., POSIX_FADV_DONTNEED)`` on both chunk writes and
  background full-file SHA256 reads.
- **Crash-safe resumability & end-to-end integrity**: append-only
  ``journal.log``, atomic ``status.json``, per-chunk SHA256 headers, full-file
  SHA256 verification before atomic ``<file>.part -> <file>`` promotion, and
  automatic lease expiry / chunk requeue if a worker disconnects.

Usage examples:
  # 1. Start coordinator on storage node (e.g. spark-worker over 200GbE):
  python3 tools/ring_download.py --mode server \\
      --source modelscope --repo-id deepseek-ai/DeepSeek-V4.1-Flash-1214 \\
      --bind 0.0.0.0 --port 19414 \\
      --target-dir ./models/DeepSeek-V4.1-Flash-1214 \\
      --state-dir ./models/.dl-state-DeepSeek-V4.1-Flash-1214

  # 2. Start zero-disk workers on 2..N nodes (same command on every node):
  python3 tools/ring_download.py --mode worker \\
      --source modelscope --repo-id deepseek-ai/DeepSeek-V4.1-Flash-1214 \\
      --server http://10.10.23.3:19414 --name spark-head --slots 2 --sub-conns 4

  # 3. Optional zero-disk TCP relay on a bridge node (e.g. <bridge-ip> -> 10.10.23.3):
  python3 tools/ring_download.py --mode relay \\
      --bind 0.0.0.0 --port 19414 --upstream 10.10.23.3:19414

  # 4. Query live cluster progress:
  python3 tools/ring_download.py --mode status --server http://10.10.23.3:19414
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import pathlib
import queue
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

DEFAULT_REPO_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
DEFAULT_CHUNK_SIZE_MB = 32
DEFAULT_SUBRANGE_SIZE_MB = 8
DEFAULT_LEASE_TTL = 420.0
DEFAULT_SMALL_FILE_MB = 256

MODELSCOPE_API_BASE = "https://www.modelscope.cn"
HUGGINGFACE_API_BASE = "https://huggingface.co"


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _sync_fd(fd: int) -> None:
    if hasattr(os, "fdatasync"):
        os.fdatasync(fd)
    else:
        os.fsync(fd)


def evict_page_cache(fd: int, offset: int, length: int) -> None:
    """Flush written range and drop it from Linux page cache (GB10 UMA guard)."""
    try:
        _sync_fd(fd)
    except OSError:
        pass
    try:
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def evict_read_cache(fd: int, offset: int, length: int) -> None:
    """Drop read-only pages from Linux page cache during SHA256 verification."""
    try:
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def atomic_write_json(path: pathlib.Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def normalize_manifest_entries(raw: Any) -> list[dict[str, Any]]:
    """Normalize ModelScope, HuggingFace, or generic manifest lists to {path,size,sha256}."""
    if isinstance(raw, dict):
        if "Data" in raw and isinstance(raw["Data"], dict) and "Files" in raw["Data"]:
            items = raw["Data"]["Files"]
        elif "files" in raw and isinstance(raw["files"], list):
            items = raw["files"]
        elif "siblings" in raw and isinstance(raw["siblings"], list):
            items = raw["siblings"]
        else:
            raise ValueError("Unsupported manifest dict schema")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported manifest root type: {type(raw).__name__}")

    normalized: list[dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        # ModelScope entry format: {"Type": "blob", "Path": ..., "Size": ..., "Sha256": ...}
        etype = entry.get("Type") or entry.get("type")
        if etype is not None and str(etype).lower() not in ("blob", "file"):
            continue
        rel_path = (
            entry.get("Path")
            or entry.get("path")
            or entry.get("rfilename")
            or ""
        )
        if not rel_path:
            continue
        lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
        size = entry.get("Size")
        if size is None:
            size = entry.get("size")
        if size is None:
            size = lfs.get("size", 0)
        sha256 = (
            entry.get("Sha256")
            or entry.get("sha256")
            or lfs.get("sha256")
            or lfs.get("oid")
            or ""
        )
        normalized.append(
            {
                "path": str(rel_path).lstrip("/"),
                "size": int(size or 0),
                "sha256": str(sha256 or "").lower(),
            }
        )

    # Deduplicate by path preserving last entry, sort smallest first so metadata &
    # early full-file SHA256 checks validate quickly.
    by_path = {item["path"]: item for item in normalized}
    return sorted(by_path.values(), key=lambda x: (x["size"], x["path"]))


def _auth_headers(source: str, token: str) -> dict[str, str]:
    headers = {"User-Agent": "deepseek-v41-ring-download/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if source == "modelscope":
        headers["User-Agent"] = "modelscope/1.20"
    return headers


def fetch_remote_manifest(
    source: str,
    repo_id: str,
    revision: str = "master",
    endpoint: str = "",
    token: str = "",
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Fetch complete recursive file manifest with sizes and SHA256s."""
    headers = _auth_headers(source, token)
    if source == "modelscope":
        base = (endpoint or MODELSCOPE_API_BASE).rstrip("/")
        rev = revision or "master"
        url = (
            f"{base}/api/v1/models/{repo_id}/repo/files"
            f"?Revision={urllib.parse.quote(rev)}&Recursive=True"
        )
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return normalize_manifest_entries(payload)

    if source == "huggingface":
        base = (endpoint or HUGGINGFACE_API_BASE).rstrip("/")
        rev = "main" if revision in ("", "master") else revision
        # Prefer tree endpoint with recursive=true (includes lfs.sha256 and exact sizes)
        url = f"{base}/api/models/{repo_id}/tree/{urllib.parse.quote(rev)}?recursive=true"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return normalize_manifest_entries(payload)

    raise ValueError(f"Unknown source '{source}'; expected 'modelscope' or 'huggingface'")


# ---------------------------------------------------------------------------
# Coordinator / Server
# ---------------------------------------------------------------------------
class CoordinatorState:
    def __init__(
        self,
        manifest_entries: list[dict[str, Any]],
        target_dir: pathlib.Path,
        state_dir: pathlib.Path,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE_MB * 1024 * 1024,
        lease_ttl: float = DEFAULT_LEASE_TTL,
        local_worker: str = "",
        small_file_threshold: int = DEFAULT_SMALL_FILE_MB * 1024 * 1024,
        start_background_threads: bool = True,
    ) -> None:
        self.target_dir = target_dir.resolve()
        self.state_dir = state_dir.resolve()
        self.chunk_size = max(1, int(chunk_size))
        self.lease_ttl = float(lease_ttl)
        self.local_worker = local_worker
        self.small_file_threshold = int(small_file_threshold)

        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.target_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.state_dir / "journal.log"
        self.status_path = self.state_dir / "status.json"

        self.files = sorted(manifest_entries, key=lambda x: (int(x["size"]), x["path"]))
        self.file_by_path: dict[str, dict[str, Any]] = {}
        for f in self.files:
            # Validate relative paths up front to prevent directory traversal
            _ = self._safe_join(f["path"])
            self.file_by_path[f["path"]] = f
        self.total_bytes = sum(int(f["size"]) for f in self.files)

        self.chunks: list[dict[str, Any]] = []
        self.file_chunk_ids: dict[str, list[int]] = {}
        cid = 0
        for f in self.files:
            rel_path = f["path"]
            size = int(f["size"])
            cids: list[int] = []
            if size == 0:
                self.chunks.append(
                    {"id": cid, "path": rel_path, "offset": 0, "length": 0, "file_size": 0}
                )
                cids.append(cid)
                cid += 1
            else:
                off = 0
                while off < size:
                    ln = min(self.chunk_size, size - off)
                    self.chunks.append(
                        {
                            "id": cid,
                            "path": rel_path,
                            "offset": off,
                            "length": ln,
                            "file_size": size,
                        }
                    )
                    cids.append(cid)
                    cid += 1
                    off += ln
            self.file_chunk_ids[rel_path] = cids

        self.lock = threading.Lock()
        self.done_chunks: set[int] = set()
        self.verified_files: set[str] = set()
        self.verifying_files: set[str] = set()
        self.failed_verifications: dict[str, int] = {}
        self.leases: dict[int, dict[str, Any]] = {}
        self.worker_events: dict[str, list[tuple[float, int]]] = {}
        self.worker_totals: dict[str, dict[str, Any]] = {}
        self.started_at = time.time()
        self.session_bytes = 0
        self.session_events: list[tuple[float, int]] = []
        self.fd_cache: dict[str, int] = {}
        self.fd_lock = threading.Lock()
        self.verify_queue: queue.Queue[Optional[tuple[str, bool]]] = queue.Queue()
        self._stop_evt = threading.Event()

        self._load_existing()

        self.verifier_thread: Optional[threading.Thread] = None
        self.status_thread: Optional[threading.Thread] = None
        if start_background_threads:
            self.verifier_thread = threading.Thread(target=self._verifier_loop, daemon=True)
            self.verifier_thread.start()
            self.status_thread = threading.Thread(target=self._status_loop, daemon=True)
            self.status_thread.start()

    def close(self) -> None:
        self._stop_evt.set()
        self.verify_queue.put(None)
        with self.fd_lock:
            for rel_path, fd in list(self.fd_cache.items()):
                try:
                    _sync_fd(fd)
                    os.close(fd)
                except OSError:
                    pass
                self.fd_cache.pop(rel_path, None)
        try:
            atomic_write_json(self.status_path, self.get_status())
        except OSError:
            pass

    def _safe_join(self, rel_path: str) -> pathlib.Path:
        candidate = (self.target_dir / rel_path).resolve()
        if candidate != self.target_dir and self.target_dir not in candidate.parents:
            raise ValueError(f"Unsafe path escaping target_dir: {rel_path}")
        return candidate

    def _final_path(self, rel_path: str) -> pathlib.Path:
        return self._safe_join(rel_path)

    def _part_path(self, rel_path: str) -> pathlib.Path:
        return self._safe_join(rel_path + ".part")

    def _load_existing(self) -> None:
        verified_from_journal: set[str] = set()
        if self.journal_path.exists():
            for line in self.journal_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = rec.get("t")
                if kind == "chunk":
                    cid = rec.get("id")
                    if isinstance(cid, int) and 0 <= cid < len(self.chunks):
                        self.done_chunks.add(cid)
                        w = str(rec.get("w", "prev"))
                        wt = self.worker_totals.setdefault(
                            w, {"bytes": 0, "chunks": 0, "last_seen": 0.0}
                        )
                        wt["bytes"] += int(rec.get("b", 0))
                        wt["chunks"] += 1
                elif kind == "verified":
                    verified_from_journal.add(str(rec["path"]))
                elif kind == "reset":
                    p = str(rec["path"])
                    for cid in self.file_chunk_ids.get(p, []):
                        self.done_chunks.discard(cid)
                    verified_from_journal.discard(p)

        for f in self.files:
            p = f["path"]
            size = int(f["size"])
            fp = self._final_path(p)
            pp = self._part_path(p)
            if p in verified_from_journal and fp.is_file() and fp.stat().st_size == size:
                self.verified_files.add(p)
                for cid in self.file_chunk_ids[p]:
                    self.done_chunks.add(cid)
            elif fp.is_file() and fp.stat().st_size == size and not pp.exists():
                for cid in self.file_chunk_ids[p]:
                    self.done_chunks.add(cid)
                self.verifying_files.add(p)
                self.verify_queue.put((p, True))
            else:
                if not pp.exists():
                    for cid in self.file_chunk_ids[p]:
                        self.done_chunks.discard(cid)
                else:
                    cids = self.file_chunk_ids[p]
                    if all(cid in self.done_chunks for cid in cids):
                        self.verifying_files.add(p)
                        self.verify_queue.put((p, False))

        log(
            f"Loaded state: {len(self.done_chunks)}/{len(self.chunks)} chunks done, "
            f"{len(self.verified_files)}/{len(self.files)} files verified, "
            f"total {self.total_bytes / 1024**3:.3f} GiB"
        )

    def _append_journal(self, rec: dict[str, Any]) -> None:
        with self.journal_path.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(rec, separators=(",", ":")) + "\n")
            jf.flush()

    def _get_part_fd(self, rel_path: str) -> int:
        with self.fd_lock:
            fd = self.fd_cache.get(rel_path)
            if fd is not None:
                return fd
            pp = self._part_path(rel_path)
            pp.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(pp), os.O_RDWR | os.O_CREAT, 0o644)
            self.fd_cache[rel_path] = fd
            return fd

    def _close_part_fd(self, rel_path: str) -> None:
        with self.fd_lock:
            fd = self.fd_cache.pop(rel_path, None)
            if fd is not None:
                try:
                    _sync_fd(fd)
                    os.close(fd)
                except OSError:
                    pass

    def claim_chunk(self, worker: str) -> Optional[dict[str, Any]]:
        now = time.time()
        with self.lock:
            wt = self.worker_totals.setdefault(
                worker, {"bytes": 0, "chunks": 0, "last_seen": now}
            )
            wt["last_seen"] = now

            expired = [
                cid
                for cid, info in self.leases.items()
                if now - info["claimed_at"] > self.lease_ttl
            ]
            for cid in expired:
                old = self.leases.pop(cid)
                log(f"Re-queued expired chunk {cid} (was {old['worker']})")

            # Pass 1: if a local worker is configured, let it grab small metadata files
            # while remote workers take large tensor chunks first.
            if self.local_worker and worker != self.local_worker:
                for ch in self.chunks:
                    cid = ch["id"]
                    if cid in self.done_chunks or cid in self.leases:
                        continue
                    if ch["path"] in self.verified_files or ch["path"] in self.verifying_files:
                        continue
                    if ch["file_size"] <= self.small_file_threshold:
                        continue
                    self.leases[cid] = {"worker": worker, "claimed_at": now}
                    return ch

            # Pass 2: any remaining pending chunk
            for ch in self.chunks:
                cid = ch["id"]
                if cid in self.done_chunks or cid in self.leases:
                    continue
                if ch["path"] in self.verified_files or ch["path"] in self.verifying_files:
                    continue
                self.leases[cid] = {"worker": worker, "claimed_at": now}
                return ch

            return None

    def release_chunk(self, cid: int, worker: str) -> None:
        with self.lock:
            info = self.leases.get(cid)
            if info and (not worker or info["worker"] == worker):
                self.leases.pop(cid, None)

    def commit_chunk_stream(
        self, cid: int, worker: str, rfile: Any, length: int, expected_sha: str
    ) -> tuple[bool, str]:
        """Stream PUT payload to disk in 1 MiB slices with page-cache eviction."""
        if cid < 0 or cid >= len(self.chunks):
            return False, "invalid chunk id"
        ch = self.chunks[cid]
        if length != ch["length"]:
            return False, f"size mismatch: got {length}, expected {ch['length']}"

        with self.lock:
            already = cid in self.done_chunks or ch["path"] in self.verified_files
        if already:
            rem = length
            while rem > 0:
                piece = rfile.read(min(1048576, rem))
                if not piece:
                    break
                rem -= len(piece)
            with self.lock:
                self.leases.pop(cid, None)
            return True, "already committed"

        fd = self._get_part_fd(ch["path"])
        h = hashlib.sha256()
        got = 0
        offset = int(ch["offset"])
        while got < length:
            piece = rfile.read(min(1048576, length - got))
            if not piece:
                break
            h.update(piece)
            view = memoryview(piece)
            written = 0
            while written < len(piece):
                n = os.pwrite(fd, view[written:], offset + got + written)
                if n <= 0:
                    return False, "short pwrite"
                written += n
            got += len(piece)

        if got != length:
            return False, f"truncated upload {got}/{length}"
        actual_sha = h.hexdigest().lower()
        if expected_sha and actual_sha != expected_sha.lower():
            return False, f"chunk sha256 mismatch: {actual_sha} != {expected_sha.lower()}"

        if length > 0:
            evict_page_cache(fd, offset, length)

        now = time.time()
        trigger_verify = False
        with self.lock:
            if cid in self.done_chunks:
                self.leases.pop(cid, None)
                return True, "already committed"
            self.done_chunks.add(cid)
            self.leases.pop(cid, None)
            self.session_bytes += length
            self.session_events.append((now, length))
            cutoff = now - 600.0
            if len(self.session_events) > 4000:
                self.session_events = [e for e in self.session_events if e[0] >= cutoff]

            we = self.worker_events.setdefault(worker, [])
            we.append((now, length))
            if len(we) > 1000:
                self.worker_events[worker] = [e for e in we if e[0] >= cutoff]

            wt = self.worker_totals.setdefault(
                worker, {"bytes": 0, "chunks": 0, "last_seen": now}
            )
            wt["bytes"] += length
            wt["chunks"] += 1
            wt["last_seen"] = now

            self._append_journal(
                {
                    "t": "chunk",
                    "id": cid,
                    "w": worker,
                    "b": length,
                    "s": actual_sha[:16],
                    "ts": round(now, 2),
                }
            )

            path = ch["path"]
            cids = self.file_chunk_ids[path]
            if path not in self.verified_files and path not in self.verifying_files:
                if all(c in self.done_chunks for c in cids):
                    self.verifying_files.add(path)
                    trigger_verify = True

        if trigger_verify:
            self.verify_queue.put((ch["path"], False))
        return True, "ok"

    def _verifier_loop(self) -> None:
        while not self._stop_evt.is_set():
            item = self.verify_queue.get()
            if item is None:
                self.verify_queue.task_done()
                return
            rel_path, already_final = item
            try:
                self._verify_file(rel_path, already_final)
            except Exception as exc:  # noqa: BLE001
                log(f"ERROR verifying {rel_path}: {exc}")
                with self.lock:
                    self.verifying_files.discard(rel_path)
            finally:
                self.verify_queue.task_done()

    def _verify_file(self, rel_path: str, already_final: bool) -> None:
        meta = self.file_by_path[rel_path]
        expected_size = int(meta["size"])
        expected_sha = str(meta.get("sha256") or "").lower()
        self._close_part_fd(rel_path)
        src = self._final_path(rel_path) if already_final else self._part_path(rel_path)
        dst = self._final_path(rel_path)

        if not src.is_file():
            log(f"VERIFY MISSING {rel_path}, resetting chunks")
            self._reset_file(rel_path, "missing file")
            return

        actual_size = src.stat().st_size
        if actual_size != expected_size:
            log(f"VERIFY SIZE MISMATCH {rel_path}: {actual_size} != {expected_size}, resetting")
            self._reset_file(rel_path, f"size {actual_size} != {expected_size}")
            return

        t0 = time.monotonic()
        actual_sha = sha256_file_evicting(src)
        dt = time.monotonic() - t0
        if expected_sha and actual_sha != expected_sha:
            log(f"VERIFY SHA256 MISMATCH {rel_path}: {actual_sha} != {expected_sha}, resetting")
            try:
                src.unlink()
            except OSError:
                pass
            self._reset_file(rel_path, f"sha mismatch {actual_sha[:12]}")
            return

        if not already_final:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)

        with self.lock:
            self.verifying_files.discard(rel_path)
            self.verified_files.add(rel_path)
            self._append_journal(
                {
                    "t": "verified",
                    "path": rel_path,
                    "size": expected_size,
                    "sha256": actual_sha,
                    "ts": round(time.time(), 2),
                }
            )

        log(
            f"VERIFIED OK: {rel_path} ({expected_size / 1024**3:.3f} GiB) in {dt:.1f}s "
            f"[{len(self.verified_files)}/{len(self.files)} files]"
        )

    def _reset_file(self, rel_path: str, reason: str) -> None:
        with self.lock:
            self.verifying_files.discard(rel_path)
            self.verified_files.discard(rel_path)
            self.failed_verifications[rel_path] = self.failed_verifications.get(rel_path, 0) + 1
            for cid in self.file_chunk_ids[rel_path]:
                self.done_chunks.discard(cid)
                self.leases.pop(cid, None)
            self._append_journal(
                {"t": "reset", "path": rel_path, "reason": reason, "ts": round(time.time(), 2)}
            )

    def get_status(self) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            done_bytes = sum(self.chunks[cid]["length"] for cid in self.done_chunks)
            rem_bytes = max(0, self.total_bytes - done_bytes)
            elapsed = max(1.0, now - self.started_at)

            w120 = [e for e in self.session_events if now - e[0] <= 120.0]
            w300 = [e for e in self.session_events if now - e[0] <= 300.0]
            span120 = min(120.0, elapsed)
            span300 = min(300.0, elapsed)
            mib_s_120 = sum(b for _, b in w120) / 1048576.0 / max(1.0, span120)
            mib_s_300 = sum(b for _, b in w300) / 1048576.0 / max(1.0, span300)
            mib_s_avg = self.session_bytes / 1048576.0 / elapsed

            rate = (
                mib_s_300
                if elapsed > 180 and mib_s_300 > 0.1
                else (mib_s_120 if mib_s_120 > 0.1 else mib_s_avg)
            )
            eta_sec = (rem_bytes / 1048576.0 / rate) if rate > 0.05 else None

            workers_out: dict[str, Any] = {}
            for w, wt in sorted(self.worker_totals.items()):
                we = [e for e in self.worker_events.get(w, []) if now - e[0] <= 180.0]
                span_w = min(180.0, elapsed)
                w_mib_s = sum(b for _, b in we) / 1048576.0 / max(1.0, span_w)
                active_leases = sum(1 for info in self.leases.values() if info["worker"] == w)
                workers_out[w] = {
                    "gib_done": round(wt["bytes"] / 1024**3, 3),
                    "chunks_done": wt["chunks"],
                    "recent_mib_s": round(w_mib_s, 2),
                    "recent_mb_s": round(w_mib_s * 1.048576, 2),
                    "active_chunks": active_leases,
                    "idle_sec": round(now - wt["last_seen"], 1) if wt["last_seen"] else None,
                }

            all_done = len(self.verified_files) == len(self.files)
            return {
                "complete": all_done,
                "target_dir": str(self.target_dir),
                "total_files": len(self.files),
                "verified_files": len(self.verified_files),
                "verifying_files": sorted(self.verifying_files),
                "total_chunks": len(self.chunks),
                "done_chunks": len(self.done_chunks),
                "in_flight_chunks": len(self.leases),
                "total_bytes": self.total_bytes,
                "done_bytes": done_bytes,
                "done_gib": round(done_bytes / 1024**3, 3),
                "total_gib": round(self.total_bytes / 1024**3, 3),
                "pct": round(100.0 * done_bytes / max(1, self.total_bytes), 2),
                "elapsed_sec": round(elapsed, 1),
                "speed_120s_mib_s": round(mib_s_120, 2),
                "speed_120s_mb_s": round(mib_s_120 * 1.048576, 2),
                "speed_300s_mib_s": round(mib_s_300, 2),
                "speed_300s_mb_s": round(mib_s_300 * 1.048576, 2),
                "speed_session_mib_s": round(mib_s_avg, 2),
                "eta_hours": round(eta_sec / 3600.0, 2) if eta_sec is not None else None,
                "failed_verifications": dict(self.failed_verifications),
                "workers": workers_out,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

    def _status_loop(self) -> None:
        while not self._stop_evt.wait(10.0):
            try:
                atomic_write_json(self.status_path, self.get_status())
            except Exception as exc:  # noqa: BLE001
                log(f"status_loop error: {exc}")


def sha256_file_evicting(path: pathlib.Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    """Compute SHA256 of a file while periodically evicting read pages from cache."""
    h = hashlib.sha256()
    fd = os.open(str(path), os.O_RDONLY)
    try:
        pos = 0
        evict_mark = 0
        while True:
            buf = os.read(fd, chunk_bytes)
            if not buf:
                break
            h.update(buf)
            pos += len(buf)
            if pos - evict_mark >= 64 * 1024 * 1024:
                evict_read_cache(fd, evict_mark, pos - evict_mark)
                evict_mark = pos
        if pos > evict_mark:
            evict_read_cache(fd, evict_mark, pos - evict_mark)
    finally:
        os.close(fd)
    return h.hexdigest().lower()


def make_handler(coord: CoordinatorState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/status":
                self._send_json(200, coord.get_status())
                return
            if parsed.path == "/claim":
                worker = qs.get("worker", ["unknown"])[0]
                ch = coord.claim_chunk(worker)
                if ch is None:
                    self._send_json(
                        200,
                        {"done": True, "complete": len(coord.verified_files) == len(coord.files)},
                    )
                else:
                    self._send_json(200, {"done": False, "chunk": ch})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/release":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length else b"{}"
                info = json.loads(body.decode("utf-8"))
                coord.release_chunk(int(info["id"]), str(info.get("worker", "")))
                self._send_json(200, {"ok": True})
                return
            self._send_json(404, {"error": "not found"})

        def do_PUT(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/chunk/"):
                try:
                    cid = int(parsed.path.split("/")[-1])
                except ValueError:
                    self._send_json(400, {"ok": False, "msg": "invalid chunk id"})
                    return
                worker = self.headers.get("X-Worker", "unknown")
                expected_sha = self.headers.get("X-Chunk-Sha256", "")
                length = int(self.headers.get("Content-Length", "0"))
                ok, msg = coord.commit_chunk_stream(cid, worker, self.rfile, length, expected_sha)
                self._send_json(200 if ok else 400, {"ok": ok, "msg": msg})
                return
            self._send_json(404, {"error": "not found"})

    return Handler


def create_coordinator_server(
    coord: CoordinatorState, bind: str = "0.0.0.0", port: int = 19414
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((bind, port), make_handler(coord))
    server.daemon_threads = True
    return server


# ---------------------------------------------------------------------------
# Worker (ModelScope, HuggingFace, or Custom Base URL)
# ---------------------------------------------------------------------------
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def make_url_resolver(
    source: str,
    repo_id: str,
    revision: str,
    endpoint: str = "",
    token: str = "",
) -> Callable[[str], str]:
    headers = _auth_headers(source, token)

    def resolve(rel_path: str) -> str:
        quoted_path = urllib.parse.quote(rel_path, safe="/")
        if source == "modelscope":
            base = (endpoint or MODELSCOPE_API_BASE).rstrip("/")
            rev = revision or "master"
            api_url = (
                f"{base}/api/v1/models/{repo_id}/repo"
                f"?Revision={urllib.parse.quote(rev)}&FilePath={quoted_path}"
            )
            opener = urllib.request.build_opener(_NoRedirect)
            req = urllib.request.Request(api_url, method="HEAD", headers=headers)
            try:
                with opener.open(req, timeout=20) as resp:
                    return resp.geturl()
            except urllib.error.HTTPError as exc:
                loc = exc.headers.get("Location")
                if loc:
                    return loc
                raise

        if source == "huggingface":
            base = (endpoint or HUGGINGFACE_API_BASE).rstrip("/")
            rev = "main" if revision in ("", "master") else revision
            return f"{base}/{repo_id}/resolve/{urllib.parse.quote(rev)}/{quoted_path}"

        if source == "direct-http":
            if not endpoint:
                raise ValueError("direct-http source requires --endpoint")
            return f"{endpoint.rstrip('/')}/{quoted_path}"

        raise ValueError(f"Unsupported source: {source}")

    return resolve


def fetch_subrange(
    rel_path: str,
    url_resolver: Callable[[str], str],
    cdn_box: list[Optional[str]],
    cdn_lock: threading.Lock,
    start: int,
    length: int,
    file_size: int,
    headers_base: dict[str, str],
    max_attempts: int = 12,
) -> bytes:
    end = start + length - 1
    attempt = 0
    while True:
        attempt += 1
        with cdn_lock:
            url = cdn_box[0]
            if not url:
                url = url_resolver(rel_path)
                cdn_box[0] = url
        try:
            headers = dict(headers_base)
            headers["Accept-Encoding"] = "identity"
            if file_size > 0 and not (start == 0 and length == file_size):
                headers["Range"] = f"bytes={start}-{end}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                status = getattr(resp, "status", 200)
                if "Range" in headers and status != 206:
                    raise RuntimeError(f"expected HTTP 206, got {status}")
                buf = bytearray()
                while len(buf) < length:
                    piece = resp.read(min(262144, length - len(buf)))
                    if not piece:
                        break
                    buf.extend(piece)
                if len(buf) != length:
                    raise RuntimeError(f"short read {len(buf)}/{length}")
                return bytes(buf)
        except Exception as exc:  # noqa: BLE001
            with cdn_lock:
                cdn_box[0] = None
            if attempt >= max_attempts:
                raise RuntimeError(
                    f"subrange {start}-{end} failed after {attempt} tries: {exc}"
                ) from exc
            time.sleep(min(30.0, 1.5 * attempt))


def download_chunk(
    ch: dict[str, Any],
    url_resolver: Callable[[str], str],
    headers_base: dict[str, str],
    sub_conns: int,
    subrange_size: int = DEFAULT_SUBRANGE_SIZE_MB * 1024 * 1024,
) -> bytes:
    length = int(ch["length"])
    if length == 0:
        return b""
    rel_path = str(ch["path"])
    offset = int(ch["offset"])
    file_size = int(ch["file_size"])

    cdn_box: list[Optional[str]] = [None]
    cdn_lock = threading.Lock()
    try:
        cdn_box[0] = url_resolver(rel_path)
    except Exception:  # noqa: BLE001
        cdn_box[0] = None

    if length <= subrange_size or sub_conns <= 1:
        return fetch_subrange(
            rel_path, url_resolver, cdn_box, cdn_lock, offset, length, file_size, headers_base
        )

    step = (length + sub_conns - 1) // sub_conns
    ranges: list[tuple[int, int, int]] = []
    pos = 0
    while pos < length:
        ln = min(step, length - pos)
        ranges.append((pos, offset + pos, ln))
        pos += ln

    out = bytearray(length)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futs = {
            pool.submit(
                fetch_subrange,
                rel_path,
                url_resolver,
                cdn_box,
                cdn_lock,
                abs_start,
                ln,
                file_size,
                headers_base,
            ): (rel_pos, ln)
            for rel_pos, abs_start, ln in ranges
        }
        for fut in concurrent.futures.as_completed(futs):
            rel_pos, ln = futs[fut]
            out[rel_pos : rel_pos + ln] = fut.result()
    return bytes(out)


def http_json(
    base_url: str,
    path: str,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload_chunk(
    base_url: str, worker: str, cid: int, data: bytes, sha_hex: str, max_attempts: int = 10
) -> None:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    attempt = 0
    while True:
        attempt += 1
        conn = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=180)
            headers = {
                "Content-Length": str(len(data)),
                "X-Worker": worker,
                "X-Chunk-Sha256": sha_hex,
                "Connection": "close",
            }
            conn.request("PUT", f"/chunk/{cid}", body=data, headers=headers)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status == 200:
                return
            raise RuntimeError(f"HTTP {resp.status}: {body}")
        except Exception as exc:  # noqa: BLE001
            if attempt >= max_attempts:
                raise RuntimeError(f"upload chunk {cid} failed: {exc}") from exc
            log(f"[{worker}] upload retry {attempt} for chunk {cid}: {exc}")
            time.sleep(min(15.0, 2.0 * attempt))
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass


def run_worker_loop(
    *,
    server_url: str,
    worker_name: str,
    url_resolver: Callable[[str], str],
    headers_base: dict[str, str],
    slots: int = 2,
    sub_conns: int = 4,
    subrange_size: int = DEFAULT_SUBRANGE_SIZE_MB * 1024 * 1024,
    idle_poll_s: float = 10.0,
) -> None:
    server_url = server_url.rstrip("/")
    upload_q: queue.Queue[tuple[int, str, bytes, str]] = queue.Queue(maxsize=max(2, slots))
    stop_evt = threading.Event()

    def uploader() -> None:
        while not stop_evt.is_set() or not upload_q.empty():
            try:
                item = upload_q.get(timeout=0.5)
            except queue.Empty:
                continue
            cid, path, data, sha_hex = item
            t0 = time.monotonic()
            try:
                upload_chunk(server_url, worker_name, cid, data, sha_hex)
                dt = time.monotonic() - t0
                mib_s = len(data) / 1048576.0 / max(dt, 0.001)
                log(
                    f"[{worker_name}] COMMIT chunk={cid} ({path}, "
                    f"{len(data)/1048576:.2f} MiB) upload={mib_s:.1f} MiB/s"
                )
            except Exception as exc:  # noqa: BLE001
                log(f"[{worker_name}] UPLOAD FAILED chunk={cid}: {exc}")
                try:
                    http_json(
                        server_url,
                        "/release",
                        method="POST",
                        payload={"id": cid, "worker": worker_name},
                    )
                except Exception:  # noqa: BLE001
                    pass
            finally:
                upload_q.task_done()

    up_threads = [threading.Thread(target=uploader, daemon=True) for _ in range(2)]
    for t in up_threads:
        t.start()

    def slot_loop(slot_id: int) -> None:
        while not stop_evt.is_set():
            try:
                res = http_json(
                    server_url,
                    f"/claim?worker={urllib.parse.quote(worker_name)}",
                    timeout=20.0,
                )
            except Exception as exc:  # noqa: BLE001
                log(f"[{worker_name}:s{slot_id}] claim error: {exc}")
                time.sleep(min(5.0, idle_poll_s))
                continue

            if res.get("done"):
                if res.get("complete"):
                    log(f"[{worker_name}:s{slot_id}] all files verified & complete; exiting slot.")
                    return
                time.sleep(idle_poll_s)
                continue

            ch = res["chunk"]
            cid = int(ch["id"])
            t0 = time.monotonic()
            try:
                data = download_chunk(
                    ch, url_resolver, headers_base, sub_conns, subrange_size=subrange_size
                )
                dt = time.monotonic() - t0
                sha_hex = hashlib.sha256(data).hexdigest()
                mib_s = len(data) / 1048576.0 / max(dt, 0.001)
                log(
                    f"[{worker_name}:s{slot_id}] DL OK chunk={cid} "
                    f"({ch['path']}@{int(ch['offset'])//1048576}M, "
                    f"{len(data)/1048576:.2f} MiB) {mib_s:.2f} MiB/s"
                )
                upload_q.put((cid, str(ch["path"]), data, sha_hex))
            except Exception as exc:  # noqa: BLE001
                log(f"[{worker_name}:s{slot_id}] DL FAIL chunk={cid} ({ch['path']}): {exc}")
                try:
                    http_json(
                        server_url,
                        "/release",
                        method="POST",
                        payload={"id": cid, "worker": worker_name},
                    )
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(min(5.0, idle_poll_s))

    log(
        f"[{worker_name}] starting {slots} zero-disk chunk slots x {sub_conns} sub-conns "
        f"-> {server_url}"
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as ex:
        futs = [ex.submit(slot_loop, i) for i in range(slots)]
        for f in futs:
            f.result()

    upload_q.join()
    stop_evt.set()
    for t in up_threads:
        t.join(timeout=5)
    log(f"[{worker_name}] finished cleanly.")


# ---------------------------------------------------------------------------
# Zero-Disk 200GbE TCP Relay (for daisy-chained QSFP topologies)
# ---------------------------------------------------------------------------
def _relay_pair(src: socket.socket, dst: socket.socket) -> None:
    buf = bytearray(262144)
    view = memoryview(buf)
    try:
        while True:
            n = src.recv_into(view)
            if not n:
                break
            dst.sendall(view[:n])
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass


def run_relay(bind: str, port: int, upstream_host: str, upstream_port: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind, port))
    srv.listen(128)
    log(f"Zero-disk TCP relay listening on {bind}:{port} -> {upstream_host}:{upstream_port}")
    try:
        while True:
            client, _ = srv.accept()
            try:
                up = socket.create_connection((upstream_host, upstream_port), timeout=15)
            except OSError:
                client.close()
                continue
            threading.Thread(target=_relay_pair, args=(client, up), daemon=True).start()
            threading.Thread(target=_relay_pair, args=(up, client), daemon=True).start()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# Standalone Verifier & Status CLI
# ---------------------------------------------------------------------------
def verify_directory(manifest_entries: list[dict[str, Any]], target_dir: pathlib.Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    root = target_dir.resolve()
    for entry in manifest_entries:
        rel_path = entry["path"]
        expected_size = int(entry["size"])
        expected_sha = str(entry.get("sha256") or "").lower()
        p = (root / rel_path).resolve()
        if p != root and root not in p.parents:
            errors.append(f"UNSAFE PATH {rel_path}")
            continue
        if not p.is_file():
            errors.append(f"MISSING {rel_path}")
            continue
        actual_size = p.stat().st_size
        if actual_size != expected_size:
            errors.append(f"SIZE {rel_path}: {actual_size} != {expected_size}")
            continue
        if expected_sha:
            actual_sha = sha256_file_evicting(p)
            if actual_sha != expected_sha:
                errors.append(f"SHA256 {rel_path}: {actual_sha} != {expected_sha}")
    return len(errors) == 0, errors


def _load_or_fetch_manifest(args: argparse.Namespace, token: str) -> list[dict[str, Any]]:
    if args.manifest:
        raw = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
        return normalize_manifest_entries(raw)
    log(f"Fetching {args.source} manifest for {args.repo_id}@{args.revision}...")
    entries = fetch_remote_manifest(
        args.source, args.repo_id, args.revision, endpoint=args.endpoint, token=token
    )
    if args.state_dir:
        state_dir = pathlib.Path(args.state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(state_dir / "manifest.cached.json", {"files": entries})
    return entries


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Multi-node 200GbE work-stealing zero-disk model downloader"
    )
    p.add_argument(
        "--mode",
        choices=["server", "worker", "relay", "status", "verify"],
        required=True,
    )
    p.add_argument(
        "--source",
        choices=["modelscope", "huggingface", "direct-http"],
        default=os.environ.get("DOWNLOAD_SOURCE", "modelscope"),
    )
    p.add_argument("--repo-id", default=os.environ.get("MODEL_ID", DEFAULT_REPO_ID))
    p.add_argument("--revision", default=os.environ.get("DOWNLOAD_REVISION", "master"))
    p.add_argument("--endpoint", default="", help="Optional custom mirror/API base URL")
    p.add_argument("--token", default="", help="Optional Bearer token (or HF_TOKEN / MODELSCOPE_API_TOKEN)")

    # Server / verify options
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--port", type=int, default=19414)
    p.add_argument("--manifest", default="", help="Optional local manifest JSON path")
    p.add_argument("--target-dir", default="./models/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--state-dir", default="./models/.dl-state-DeepSeek-V4.1-Flash-1214")
    p.add_argument("--chunk-size-mb", type=int, default=DEFAULT_CHUNK_SIZE_MB)
    p.add_argument("--lease-ttl", type=float, default=DEFAULT_LEASE_TTL)
    p.add_argument("--local-worker", default="", help="Worker name preferred for small metadata files")

    # Worker / status options
    p.add_argument("--server", default="http://127.0.0.1:19414")
    p.add_argument("--name", default="")
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--sub-conns", type=int, default=4)
    p.add_argument("--subrange-size-mb", type=int, default=DEFAULT_SUBRANGE_SIZE_MB)

    # Relay option
    p.add_argument("--upstream", default="", help="host:port for --mode relay")
    args = p.parse_args(argv)

    token = args.token
    if not token:
        if args.source == "huggingface":
            token = os.environ.get("HF_TOKEN", "")
        elif args.source == "modelscope":
            token = os.environ.get("MODELSCOPE_API_TOKEN", "")

    if args.mode == "server":
        entries = _load_or_fetch_manifest(args, token)
        coord = CoordinatorState(
            entries,
            pathlib.Path(args.target_dir),
            pathlib.Path(args.state_dir),
            chunk_size=args.chunk_size_mb * 1024 * 1024,
            lease_ttl=args.lease_ttl,
            local_worker=args.local_worker,
        )
        server = create_coordinator_server(coord, bind=args.bind, port=args.port)
        log(
            f"Coordinator listening on http://{args.bind}:{args.port} -> {args.target_dir} "
            f"({len(entries)} files, {coord.total_bytes / 1024**3:.3f} GiB)"
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    if args.mode == "worker":
        resolver = make_url_resolver(
            args.source, args.repo_id, args.revision, endpoint=args.endpoint, token=token
        )
        headers_base = _auth_headers(args.source, token)
        run_worker_loop(
            server_url=args.server,
            worker_name=args.name or socket.gethostname(),
            url_resolver=resolver,
            headers_base=headers_base,
            slots=args.slots,
            sub_conns=args.sub_conns,
            subrange_size=args.subrange_size_mb * 1024 * 1024,
        )
        return 0

    if args.mode == "relay":
        if ":" not in args.upstream:
            raise SystemExit("--mode relay requires --upstream host:port")
        up_host, up_port_s = args.upstream.rsplit(":", 1)
        run_relay(args.bind, args.port, up_host, int(up_port_s))
        return 0

    if args.mode == "status":
        st = http_json(args.server, "/status", timeout=10.0)
        print(json.dumps(st, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "verify":
        entries = _load_or_fetch_manifest(args, token)
        ok, errors = verify_directory(entries, pathlib.Path(args.target_dir))
        if ok:
            log(f"VERIFY PASS: all {len(entries)} files match exact size & SHA256")
            return 0
        for e in errors[:20]:
            log(f"VERIFY FAIL: {e}")
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
