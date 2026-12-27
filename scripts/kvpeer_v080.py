#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""v0.8.0 High-Throughput Multi-Stripe L2 KV Peer Sidecar (`kvpeer_v080`, `<25 MiB` RSS).

Upgrades `kvpeer_v070` per locked `#521` `KV2` & `KV3` contracts (all new flags `default=0`):
  - `SPARK_V080_KVPEER_V2=1` (default `0`):
      * 6.00 MiB (`24 x 256 KiB`) pooled 64K-aligned slab (`ds41_kv_ro_index_stream_skvb_v2_to_fd`
        + `_PyBoundedStagingPoolV2` fallback) matching `229,376 B` aligned KV blocks with 0
        internal slab fragmentation and supporting 4 concurrent stripes (`RssAnon < 25 MiB`).
      * Double-buffered `io_uring` `QD=8` wave read-ahead with automatic synchronous `pread`
        fallback, partial-I/O loops, and hard monotonic deadlines.
      * Negotiated ARM64 hardware `__crc32cd` Castagnoli CRC32C wire checksums
        (`X-Spark-Accept-SKVB-CRC: crc32c` -> `X-Spark-SKVB-CRC: crc32c`), eliminating the
        second software IEEE CRC32 pass while preserving 100% legacy IEEE CRC32 fallback.
  - `SPARK_V080_KV_ZEROCOPY=1` (default `0`):
      * `SO_ZEROCOPY` + `MSG_ZEROCOPY` retaining slab slots until kernel `MSG_ERRQUEUE`
        (`SO_EE_ORIGIN_ZEROCOPY`) completion notifications arrive, with `MAP_FIXED` physical
        page detachment on mid-stream abort/timeout so in-flight DMA pages are NEVER mutated.
  - `SPARK_V080_NVME_QOS=1` (default `0`):
      * Registers Tier-1 (`DS41_NVME_QOS_TIER1_PEER_STREAM`) heartbeat lease in shared
        `<ring_path>.qos` so background Tier-2 KV writes pace cleanly without starving peer streams.
  - Preserves strict single-owner socket FD close (`BaseHTTPRequestHandler` owns single close),
    `P0-6` positive upstream relay validation, and `P1-11` native+hybrid storage precedence.
"""

from __future__ import annotations

import argparse
from array import array
import ctypes
import errno
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import mmap
import os
from pathlib import Path
import re
import select
import socket
from socketserver import ThreadingMixIn
import struct
import sys
import tempfile
import threading
import time
import tracemalloc
from typing import Any
from urllib.parse import parse_qs, urlsplit
import zlib

logger = logging.getLogger("kvpeer_v080")

KVPEER_VERSION = "0.8.0"
DS41_IDX_MAGIC = b"DS41KVI1"
DS41_IDX_VERSION = 1
DS41_IDX_HDR_STRUCT = struct.Struct("<8sIIQQQQII8s")
DS41_IDX_REC_STRUCT = struct.Struct("<32sQIIIIQ")
JSON_BIN_REC_STRUCT = struct.Struct("<32sQII")
SKV3_MAGIC = b"SKV3"
SKV3_HEADER_STRUCT = struct.Struct("<4sIII")
SKVB_MAGIC = b"SKVB"
SKVB_HEADER_STRUCT = struct.Struct("<4sI")
SKVB_ITEM_STRUCT = struct.Struct("<32sBII")

DS41_SKVB_V2_FLAG_HTTP_CHUNKED = 1 << 0
DS41_SKVB_V2_FLAG_CRC32C = 1 << 1
DS41_SKVB_V2_FLAG_ZEROCOPY = 1 << 2
DS41_SKVB_V2_FLAG_NVME_QOS = 1 << 3

MAX_HAS_KEYS = 1024
MAX_FETCH_KEYS = 256
MAX_FETCH_BATCH_KEYS = 256
MAX_JSON_BODY_BYTES = 512 * 1024
DEFAULT_MAX_RESPONSE_BYTES = 128 * 1024 * 1024
DEFAULT_STREAM_TIMEOUT_MS = 10_000
ODIRECT_ALIGN = 4096

STREAM_V070_SLAB_CHUNK_BYTES = 512 * 1024
STREAM_V070_SLAB_NUM_CHUNKS = 8
STREAM_V2_SLAB_CHUNK_BYTES = 256 * 1024
STREAM_V2_SLAB_NUM_CHUNKS = 24
STREAM_V2_SLAB_TOTAL_BYTES = STREAM_V2_SLAB_CHUNK_BYTES * STREAM_V2_SLAB_NUM_CHUNKS  # 6.00 MiB
MAX_SINGLE_KV_BLOCK_BYTES = STREAM_V2_SLAB_TOTAL_BYTES  # Hard pre-allocation per-block cap (#538 P1-16)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def is_valid_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_HEX_RE.match(val))


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    s = raw.strip().lower()
    if not s:
        return default
    return s not in ("0", "false", "no", "off")


def is_v070_kvpeer_stream_enabled(override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    return _env_flag("SPARK_V070_KVPEER_STREAM", False)


def is_v080_kvpeer_v2_enabled(override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    return _env_flag("SPARK_V080_KVPEER_V2", False)


def is_v080_kv_zerocopy_enabled(override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    return _env_flag("SPARK_V080_KV_ZEROCOPY", False)


def is_v080_nvme_qos_enabled(override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    return _env_flag("SPARK_V080_NVME_QOS", False)


def is_kvpeer_stream_enabled(
    override_stream: bool | None = None,
    override_v2: bool | None = None,
) -> bool:
    return is_v070_kvpeer_stream_enabled(override_stream) or is_v080_kvpeer_v2_enabled(override_v2)


class _CSkvStreamStats(ctypes.Structure):
    _fields_ = [
        ("requested_keys", ctypes.c_uint32),
        ("emitted_keys", ctypes.c_uint32),
        ("found_blocks", ctypes.c_uint32),
        ("missing_blocks", ctypes.c_uint32),
        ("crc_failures", ctypes.c_uint32),
        ("truncated_by_budget", ctypes.c_uint32),
        ("payload_bytes_sent", ctypes.c_uint64),
        ("wire_bytes_sent", ctypes.c_uint64),
    ]


class _CSkvStreamV2Stats(ctypes.Structure):
    _fields_ = [
        ("requested_keys", ctypes.c_uint32),
        ("emitted_keys", ctypes.c_uint32),
        ("found_blocks", ctypes.c_uint32),
        ("missing_blocks", ctypes.c_uint32),
        ("crc_failures", ctypes.c_uint32),
        ("truncated_by_budget", ctypes.c_uint32),
        ("payload_bytes_sent", ctypes.c_uint64),
        ("wire_bytes_sent", ctypes.c_uint64),
        ("uring_waves", ctypes.c_uint32),
        ("sync_pread_fallbacks", ctypes.c_uint32),
        ("zc_sends", ctypes.c_uint32),
        ("zc_completions", ctypes.c_uint32),
        ("zc_copy_fallbacks", ctypes.c_uint32),
        ("zc_detached_slots", ctypes.c_uint32),
        ("crc32c_wire_active", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


def validate_upstream_relay_block_headers(
    sha_hex: str,
    status: int,
    headers: Any,
    *,
    max_block_bytes: int = MAX_SINGLE_KV_BLOCK_BYTES,
    budget_bytes: int | None = None,
) -> tuple[int, int, bool, bool]:
    """Pre-validate upstream ``GET /v1/kv/blocks/{sha}`` headers BEFORE allocating or reading body (#538 P1-16).

    Returns ``(expected_len, expected_crc, integrity_error, over_budget)``.
    """
    if int(status) != 200:
        return 0, 0, False, False

    def _hdr(name: str) -> str:
        getter = getattr(headers, "get", None)
        if callable(getter):
            val = getter(name)
            if val is not None:
                return str(val).strip()
            for k, v in getattr(headers, "items", lambda: ())():
                if str(k).lower() == name.lower():
                    return str(v).strip()
        return ""

    got_sha = _hdr("X-Spark-KV-SHA256").lower()
    bytes_hdr = _hdr("X-Spark-KV-Bytes")
    cl_hdr = _hdr("Content-Length")
    crc_hdr = _hdr("X-Spark-KV-CRC32").lower()

    if not got_sha or got_sha != sha_hex.lower():
        return 0, 0, True, False
    if not bytes_hdr or not bytes_hdr.isdigit():
        return 0, 0, True, False
    expected_len = int(bytes_hdr, 10)
    if expected_len <= 0:
        return 0, 0, True, False
    if cl_hdr:
        if not cl_hdr.isdigit() or int(cl_hdr, 10) != expected_len:
            return 0, 0, True, False
    if len(crc_hdr) != 8 or any(c not in "0123456789abcdef" for c in crc_hdr):
        return 0, 0, True, False
    expected_crc = int(crc_hdr, 16)
    # P1-16 (#546): An otherwise well-formed block exceeding `max_block_bytes` or
    # `budget_bytes` is a nondestructive oversize miss (`over_budget=True`, NOT `integrity_error`)!
    if expected_len > int(max_block_bytes):
        return expected_len, expected_crc, False, True
    if budget_bytes is not None and expected_len > int(budget_bytes):
        return expected_len, expected_crc, False, True
    return expected_len, expected_crc, False, False


def validate_upstream_relay_block_response(
    sha_hex: str,
    status: int,
    headers: Any,
    raw_body: bytes,
    *,
    max_bytes: int,
) -> tuple[bytes | None, bool]:
    """Positively validate an upstream ``GET /v1/kv/blocks/{sha}`` relay response (#433 P0-6 & #538 P1-16)."""
    eff_cap = min(int(max_bytes), MAX_SINGLE_KV_BLOCK_BYTES)
    expected_len, expected_crc, integrity_err, over_budget = validate_upstream_relay_block_headers(
        sha_hex,
        status,
        headers,
        max_block_bytes=eff_cap,
        budget_bytes=int(max_bytes),
    )
    if int(status) != 200 or over_budget:
        return None, False
    if integrity_err or len(raw_body) != expected_len:
        return None, True
    actual_crc = zlib.crc32(raw_body) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        return None, True
    return raw_body, False


def _build_crc32c_table() -> tuple[int, ...]:
    out: list[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (0x82F63B78 ^ (c >> 1)) if (c & 1) else (c >> 1)
        out.append(c)
    return tuple(out)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()


def crc32c_update(crc: int, data: bytes | bytearray | memoryview) -> int:
    tbl = _CRC32C_TABLE
    mv = data if isinstance(data, memoryview) else memoryview(data)
    for b in mv.cast("B"):
        crc = (crc >> 8) ^ tbl[(crc ^ b) & 0xFF]
    return crc


def crc32c_bytes(data: bytes | bytearray | memoryview, *, c_lib: Any = None) -> int:
    if c_lib is not None:
        if isinstance(data, bytes):
            n = len(data)
            if n == 0:
                return 0
            return int(c_lib.ds41_kv_crc32c(ctypes.c_char_p(data), ctypes.c_size_t(n)))
        if isinstance(data, bytearray):
            n = len(data)
            if n == 0:
                return 0
            c_arr = (ctypes.c_uint8 * n).from_buffer(data)
            return int(c_lib.ds41_kv_crc32c(ctypes.addressof(c_arr), ctypes.c_size_t(n)))
        if isinstance(data, memoryview) and not data.readonly and data.c_contiguous:
            n = data.nbytes
            if n == 0:
                return 0
            c_arr = (ctypes.c_uint8 * n).from_buffer(data)
            return int(c_lib.ds41_kv_crc32c(ctypes.addressof(c_arr), ctypes.c_size_t(n)))
    return (~crc32c_update(0xFFFFFFFF, data)) & 0xFFFFFFFF


def _try_load_native_lib() -> Any:
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        os.environ.get("DS41_KV_NVME_LIB", "").strip(),
        str(repo_root / "csrc" / "build" / "libkv_nvme_store.so"),
        str(repo_root / "csrc" / "libkv_nvme_store.so"),
        "/opt/deepseek-v41-1214/csrc/build/libkv_nvme_store.so",
        "/opt/deepseek-v41-1214/csrc/libkv_nvme_store.so",
        "/usr/local/lib/libkv_nvme_store.so",
    ]
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            lib.ds41_kv_crc32c.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.ds41_kv_crc32c.restype = ctypes.c_uint32
            if not hasattr(lib, "ds41_kv_ro_index_open"):
                continue
            lib.ds41_kv_ro_index_open.argtypes = [ctypes.c_char_p]
            lib.ds41_kv_ro_index_open.restype = ctypes.c_void_p
            lib.ds41_kv_ro_index_close.argtypes = [ctypes.c_void_p]
            lib.ds41_kv_ro_index_close.restype = None
            lib.ds41_kv_ro_index_refresh.argtypes = [ctypes.c_void_p]
            lib.ds41_kv_ro_index_refresh.restype = ctypes.c_int
            lib.ds41_kv_ro_index_count.argtypes = [ctypes.c_void_p]
            lib.ds41_kv_ro_index_count.restype = ctypes.c_uint64
            lib.ds41_kv_ro_index_has_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            lib.ds41_kv_ro_index_has_batch.restype = ctypes.c_uint32
            lib.ds41_kv_ro_index_read_block.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.ds41_kv_ro_index_read_block.restype = ctypes.c_int64
            if hasattr(lib, "ds41_kv_ro_index_stream_skvb_to_fd"):
                lib.ds41_kv_ro_index_stream_skvb_to_fd.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.POINTER(_CSkvStreamStats),
                ]
                lib.ds41_kv_ro_index_stream_skvb_to_fd.restype = ctypes.c_int
            if hasattr(lib, "ds41_kv_ro_index_stream_skvb_v2_to_fd"):
                lib.ds41_kv_ro_index_stream_skvb_v2_to_fd.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.POINTER(_CSkvStreamV2Stats),
                ]
                lib.ds41_kv_ro_index_stream_skvb_v2_to_fd.restype = ctypes.c_int
            if hasattr(lib, "ds41_kv_stream_v2_busy_mask"):
                lib.ds41_kv_stream_v2_busy_mask.argtypes = []
                lib.ds41_kv_stream_v2_busy_mask.restype = ctypes.c_uint32
            if hasattr(lib, "ds41_kv_stream_v2_set_zerocopy_sim_for_test"):
                lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test.argtypes = [ctypes.c_int]
                lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test.restype = None
            return lib
        except OSError:
            continue
    return None


def _current_rss_anon_mib() -> float:
    """Return Linux ``RssAnon`` in MiB (`< 25 MiB` gate), falling back to anonymous/heap estimate."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("RssAnon:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except Exception:
        pass
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            parts = fh.read().split()
            if len(parts) >= 3:
                anon_pages = max(0, int(parts[1]) - int(parts[2]))
                page_sz = int(os.sysconf("SC_PAGE_SIZE"))
                return round((anon_pages * page_sz) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    if tracemalloc.is_tracing():
        cur_b, _ = tracemalloc.get_traced_memory()
        return round(cur_b / (1024.0 * 1024.0), 2)
    return 0.0


def _current_rss_mib() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            parts = fh.read().split()
            if len(parts) >= 2:
                rss_pages = int(parts[1])
                page_sz = int(os.sysconf("SC_PAGE_SIZE"))
                return round((rss_pages * page_sz) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return round(float(ru) / (1024.0 * 1024.0), 2)
        return round(float(ru) / 1024.0, 2)
    except Exception:
        return 0.0


class _PyBoundedStagingPoolV2:
    """Globally bounded ``6.00 MiB`` (``24 x 256 KiB``) Python fallback staging slab."""

    def __init__(
        self,
        *,
        chunk_bytes: int = STREAM_V2_SLAB_CHUNK_BYTES,
        num_chunks: int = STREAM_V2_SLAB_NUM_CHUNKS,
    ) -> None:
        self.chunk_bytes = int(chunk_bytes)
        self.num_chunks = int(num_chunks)
        self.total_bytes = self.chunk_bytes * self.num_chunks
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._slab: bytearray | None = None
        self._busy_mask: int = 0

    def acquire(
        self, nbytes: int, deadline_mono: float
    ) -> tuple[memoryview, int] | None:
        if nbytes <= 0 or nbytes > self.total_bytes:
            return None
        needed = (nbytes + self.chunk_bytes - 1) // self.chunk_bytes
        run_bits = (1 << needed) - 1
        with self._cv:
            if self._slab is None:
                self._slab = bytearray(self.total_bytes)
            while True:
                for start in range(0, self.num_chunks - needed + 1):
                    cand = run_bits << start
                    if (self._busy_mask & cand) == 0:
                        self._busy_mask |= cand
                        off = start * self.chunk_bytes
                        mv = memoryview(self._slab)[off : off + nbytes]
                        return mv, cand
                rem = deadline_mono - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError("Timed out acquiring 6 MiB server staging slot")
                self._cv.wait(timeout=rem)

    def release(self, mv: memoryview | None, mask: int) -> None:
        if mv is not None:
            try:
                mv.release()
            except Exception:
                pass
        if mask:
            with self._cv:
                self._busy_mask &= ~mask
                self._cv.notify_all()


_PY_STAGING_POOL_V2 = _PyBoundedStagingPoolV2()


def _wait_fd_writable_deadline(fd: int, deadline_mono: float) -> None:
    while True:
        rem = deadline_mono - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("Stream write deadline exceeded")
        try:
            _, wlist, xlist = select.select([], [fd], [fd], min(rem, 1.0))
        except InterruptedError:
            continue
        if xlist:
            raise BrokenPipeError("Socket error while waiting for writability")
        if wlist:
            return


def _send_views_deadline(
    sock: socket.socket,
    views: list[bytes | bytearray | memoryview],
    deadline_mono: float,
) -> int:
    """Single-owner FD send loop: NEVER closes ``sock`` on any success or error path."""
    sent_total = 0
    fd = sock.fileno()
    msg_nosignal = getattr(socket, "MSG_NOSIGNAL", 0)
    for buf in views:
        mv = buf if isinstance(buf, memoryview) else memoryview(buf)
        try:
            pos = 0
            total = len(mv)
            while pos < total:
                if time.monotonic() >= deadline_mono:
                    raise TimeoutError("Stream write deadline exceeded")
                try:
                    n = sock.send(mv[pos:], msg_nosignal)
                except InterruptedError:
                    continue
                except BlockingIOError:
                    _wait_fd_writable_deadline(fd, deadline_mono)
                    continue
                except OSError as exc:
                    if exc.errno == errno.EINTR:
                        continue
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        _wait_fd_writable_deadline(fd, deadline_mono)
                        continue
                    raise
                if n <= 0:
                    raise BrokenPipeError("Peer closed socket during SKVB stream")
                pos += n
                sent_total += n
        finally:
            if not isinstance(buf, memoryview):
                mv.release()
    return sent_total


def _emit_http_chunk_views_deadline(
    sock: socket.socket,
    parts: list[bytes | bytearray | memoryview],
    deadline_mono: float,
) -> int:
    total = sum(len(p) for p in parts)
    if total == 0:
        return 0
    hdr = f"{total:x}\r\n".encode("ascii")
    return _send_views_deadline(sock, [hdr, *parts, b"\r\n"], deadline_mono)


def _pread_into_view_aligned(
    ring_path: str,
    dst_mv: memoryview,
    offset: int,
    payload_len: int,
    aligned_len: int,
    block_align: int,
) -> bool:
    if payload_len <= 0 or offset < 0 or len(dst_mv) < payload_len:
        return False
    align = max(ODIRECT_ALIGN, int(block_align or ODIRECT_ALIGN))
    fd = -1
    try:
        fd = os.open(ring_path, os.O_RDONLY)
        pos = 0
        while pos < payload_len:
            try:
                if hasattr(os, "preadv"):
                    got = os.preadv(fd, [dst_mv[pos:payload_len]], offset + pos)
                else:
                    chunk = os.pread(fd, min(65536, payload_len - pos), offset + pos)
                    got = len(chunk)
                    if got > 0:
                        dst_mv[pos : pos + got] = chunk
            except InterruptedError:
                continue
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                return False
            if got <= 0:
                return False
            pos += got
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            adv_off = (offset // align) * align
            adv_len = ((max(aligned_len, payload_len) + align - 1) // align) * align
            try:
                os.posix_fadvise(fd, adv_off, adv_len, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return True
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _pread_aligned_ring(
    ring_path: str, offset: int, payload_len: int, aligned_len: int, block_align: int
) -> bytes | None:
    if payload_len <= 0 or offset < 0:
        return None
    align = max(ODIRECT_ALIGN, int(block_align or ODIRECT_ALIGN))
    o_direct = getattr(os, "O_DIRECT", 0)
    if (
        o_direct
        and aligned_len >= payload_len
        and (offset % align) == 0
        and (aligned_len % align) == 0
    ):
        dfd = -1
        scratch_mm: mmap.mmap | None = None
        try:
            dfd = os.open(ring_path, os.O_RDONLY | o_direct)
            scratch_mm = mmap.mmap(-1, aligned_len, access=mmap.ACCESS_WRITE)
            if hasattr(os, "preadv"):
                got = os.preadv(dfd, [scratch_mm], offset)
                if got == aligned_len:
                    return bytes(memoryview(scratch_mm)[:payload_len])
        except OSError:
            pass
        finally:
            if scratch_mm is not None:
                try:
                    scratch_mm.close()
                except Exception:
                    pass
            if dfd >= 0:
                try:
                    os.close(dfd)
                except OSError:
                    pass

    fd = -1
    try:
        fd = os.open(ring_path, os.O_RDONLY)
        blob = os.pread(fd, payload_len, offset)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            adv_off = (offset // align) * align
            adv_len = ((max(aligned_len, payload_len) + align - 1) // align) * align
            try:
                os.posix_fadvise(fd, adv_off, adv_len, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return blob if len(blob) == payload_len else None
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


class _PyMmapSnapshot:
    """Immutable zero-dict ``mmap`` snapshot over ``DS41KVI1`` ``.idx``."""

    def __init__(
        self,
        buf: mmap.mmap | bytes,
        *,
        num_entries: int,
        hdr_size: int,
        rec_size: int,
        block_align: int,
        capacity_bytes: int,
        sorted_direct: bool,
        perm: array | None,
        prefix_dir: array,
        is_json_compact: bool = False,
    ) -> None:
        self.buf = buf
        self.num_entries = int(num_entries)
        self.hdr_size = int(hdr_size)
        self.rec_size = int(rec_size)
        self.block_align = int(block_align)
        self.capacity_bytes = int(capacity_bytes)
        self.sorted_direct = bool(sorted_direct)
        self.perm = perm
        self.prefix_dir = prefix_dir
        self.is_json_compact = bool(is_json_compact)
        self._refs = 1
        self._retired = False
        self._ref_lock = threading.Lock()

    def acquire(self) -> "_PyMmapSnapshot | None":
        with self._ref_lock:
            if self._retired and self._refs <= 0:
                return None
            self._refs += 1
            return self

    def release(self) -> None:
        should_close = False
        with self._ref_lock:
            self._refs -= 1
            if self._retired and self._refs <= 0:
                should_close = True
        if should_close:
            self._close_mmap()

    def retire(self) -> None:
        should_close = False
        with self._ref_lock:
            if self._retired:
                return
            self._retired = True
            self._refs -= 1
            if self._refs <= 0:
                should_close = True
        if should_close:
            self._close_mmap()

    def _close_mmap(self) -> None:
        if isinstance(self.buf, mmap.mmap):
            try:
                self.buf.close()
            except Exception:
                pass

    def _pos(self, rank: int) -> int:
        idx = rank if self.sorted_direct or self.perm is None else self.perm[rank]
        return self.hdr_size + idx * self.rec_size

    def find_record(self, sha_raw: bytes) -> tuple[int, int, int, int, str] | None:
        if len(sha_raw) != 32 or self.num_entries <= 0:
            return None
        b0 = sha_raw[0]
        lo = self.prefix_dir[b0]
        hi = self.prefix_dir[b0 + 1]
        buf = self.buf
        while lo < hi:
            mid = (lo + hi) >> 1
            pos = self._pos(mid)
            cand = buf[pos : pos + 32]
            if cand < sha_raw:
                lo = mid + 1
            elif cand > sha_raw:
                hi = mid
            else:
                if self.is_json_compact:
                    _k, off, plen, crc = JSON_BIN_REC_STRUCT.unpack_from(buf, pos)
                    alen = ((int(plen) + self.block_align - 1) // self.block_align) * self.block_align
                    return (int(off), int(plen), alen, int(crc), "crc32")
                _k, off, plen, alen, crc, _fl, _lru = DS41_IDX_REC_STRUCT.unpack_from(buf, pos)
                return (int(off), int(plen), int(alen), int(crc), "crc32c")
        return None


def negotiate_skvb_wire_crc(
    accept_header: str | None,
    *,
    v2_active: bool,
) -> str:
    """Negotiate ``'crc32c'`` (ARM64 ``__crc32cd``) vs legacy ``'ieee'`` wire CRC."""
    if not v2_active or not accept_header:
        return "ieee"
    tokens = {t.strip().lower() for t in str(accept_header).split(",") if t.strip()}
    if "crc32c" in tokens:
        return "crc32c"
    return "ieee"


class ZeroDictKVPeerStoreV080:
    """Zero-dict ``mmap`` + C ``libkv_nvme_store.so`` v0.8.0 6 MiB multi-stripe reader."""

    def __init__(
        self,
        *,
        ring_path: str = "",
        shared_dir: str = "",
        prefer_c_lib: bool = True,
        refresh_min_interval_s: float = 0.25,
    ) -> None:
        self.ring_path = str(ring_path or "").strip()
        self.shared_dir = Path(shared_dir) if str(shared_dir or "").strip() else None
        self.refresh_min_interval_s = max(0.0, float(refresh_min_interval_s))
        self._c_lib = _try_load_native_lib() if prefer_c_lib else None
        self._c_ro: Any = None
        if self._c_lib is not None and self.ring_path:
            self._c_ro = self._c_lib.ds41_kv_ro_index_open(self.ring_path.encode("utf-8"))

        self._lock = threading.Lock()
        self._ops_cv = threading.Condition(self._lock)
        self._active_c_ops: int = 0
        self._closing: bool = False
        self._c_ro_retired: bool = False
        self._c_ro_closed: bool = False
        self._c_ro_pending_close: Any = None
        self._last_check_mono: float = 0.0
        self._snap_sig: tuple[str, int, int] = ("", 0, 0)
        self._snap: _PyMmapSnapshot | None = None

        self._stats_lock = threading.Lock()
        self.has_requests = 0
        self.has_keys_probed = 0
        self.has_keys_found = 0
        self.fetch_requests = 0
        self.fetch_batch_requests = 0
        self.fetch_blocks_found = 0
        self.fetch_blocks_missing = 0
        self.fetch_bytes_sent = 0
        self.crc_failures = 0
        self.stream_errors = 0
        self.index_reloads = 0
        self.v2_crc32c_streams = 0
        self.v2_ieee_streams = 0
        self.v2_uring_waves = 0
        self.v2_sync_pread_fallbacks = 0
        self.v2_zc_sends = 0
        self.v2_zc_completions = 0
        self.v2_zc_copy_fallbacks = 0
        self.v2_zc_detached_slots = 0
        self.peak_rss_anon_mib = _current_rss_anon_mib()

        self.refresh(force=True)
        self._sample_peak_rss_anon()

    def _sample_peak_rss_anon(self) -> float:
        cur = _current_rss_anon_mib()
        with self._stats_lock:
            if cur > self.peak_rss_anon_mib:
                self.peak_rss_anon_mib = cur
            return self.peak_rss_anon_mib

    def _acquire_c_ro(self) -> Any:
        with self._ops_cv:
            if (
                self._closing
                or self._c_ro_retired
                or not self._c_ro
                or self._c_lib is None
            ):
                return None
            self._active_c_ops += 1
            return self._c_ro

    def _release_c_ro(self) -> None:
        handle_to_close = None
        c_lib = None
        with self._ops_cv:
            if self._active_c_ops > 0:
                self._active_c_ops -= 1
            if self._active_c_ops == 0:
                self._ops_cv.notify_all()
                if (
                    self._c_ro_retired
                    and not self._c_ro_closed
                    and self._c_ro_pending_close
                ):
                    self._c_ro_closed = True
                    handle_to_close = self._c_ro_pending_close
                    self._c_ro_pending_close = None
                    c_lib = self._c_lib
        if handle_to_close and c_lib is not None:
            c_lib.ds41_kv_ro_index_close(ctypes.c_void_p(handle_to_close))

    @property
    def backend_name(self) -> str:
        if self._c_ro:
            if hasattr(self._c_lib, "ds41_kv_ro_index_stream_skvb_v2_to_fd"):
                return "c_libkv_nvme_store_mmap_stream_v080"
            if hasattr(self._c_lib, "ds41_kv_ro_index_stream_skvb_to_fd"):
                return "c_libkv_nvme_store_mmap_stream_v070"
            return "c_libkv_nvme_store_mmap"
        return "py_mmap_binary_search_v080"

    def close(self, *, wait_timeout_s: float = 0.0) -> None:
        handle_to_close = None
        c_lib = None
        with self._ops_cv:
            self._closing = True
            self._c_ro_retired = True
            old = self._snap
            self._snap = None
            if self._c_ro:
                self._c_ro_pending_close = self._c_ro
                self._c_ro = None
            if wait_timeout_s > 0.0 and self._active_c_ops > 0:
                deadline = time.monotonic() + float(wait_timeout_s)
                while self._active_c_ops > 0:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._ops_cv.wait(timeout=rem)
            if (
                self._active_c_ops == 0
                and not self._c_ro_closed
                and self._c_ro_pending_close
            ):
                self._c_ro_closed = True
                handle_to_close = self._c_ro_pending_close
                self._c_ro_pending_close = None
                c_lib = self._c_lib
        if old is not None:
            old.retire()
        if handle_to_close and c_lib is not None:
            c_lib.ds41_kv_ro_index_close(ctypes.c_void_p(handle_to_close))

    def _load_py_binary_idx(self, idx_path: Path) -> _PyMmapSnapshot | None:
        fd = -1
        mm_obj: mmap.mmap | bytes | None = None
        try:
            fd = os.open(str(idx_path), os.O_RDONLY)
            fsize = int(os.fstat(fd).st_size)
            if fsize < DS41_IDX_HDR_STRUCT.size:
                return None
            if fsize == DS41_IDX_HDR_STRUCT.size:
                mm_obj = os.pread(fd, fsize, 0)
            else:
                mm_obj = mmap.mmap(fd, fsize, access=mmap.ACCESS_READ)
        except OSError:
            return None
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

        try:
            (
                magic,
                version,
                block_align,
                capacity_bytes,
                _write_cursor,
                _generation,
                num_entries,
                table_crc,
                header_crc,
                reserved,
            ) = DS41_IDX_HDR_STRUCT.unpack_from(mm_obj, 0)
            if magic != DS41_IDX_MAGIC or version != DS41_IDX_VERSION:
                if isinstance(mm_obj, mmap.mmap):
                    mm_obj.close()
                return None
            hdr_copy = bytearray(mm_obj[: DS41_IDX_HDR_STRUCT.size])
            struct.pack_into("<I", hdr_copy, 52, 0)
            if crc32c_bytes(bytes(hdr_copy), c_lib=self._c_lib) != header_crc:
                if isinstance(mm_obj, mmap.mmap):
                    mm_obj.close()
                return None
            expected = DS41_IDX_HDR_STRUCT.size + int(num_entries) * DS41_IDX_REC_STRUCT.size
            if len(mm_obj) != expected:
                if isinstance(mm_obj, mmap.mmap):
                    mm_obj.close()
                return None
            if num_entries > 0:
                mv = memoryview(mm_obj)[DS41_IDX_HDR_STRUCT.size : expected]
                try:
                    ok_crc = crc32c_bytes(mv, c_lib=self._c_lib) == table_crc
                finally:
                    mv.release()
                if not ok_crc:
                    if isinstance(mm_obj, mmap.mmap):
                        mm_obj.close()
                    return None
            elif table_crc != 0:
                if isinstance(mm_obj, mmap.mmap):
                    mm_obj.close()
                return None

            n = int(num_entries)
            hdr_sz = DS41_IDX_HDR_STRUCT.size
            rec_sz = DS41_IDX_REC_STRUCT.size
            sorted_direct = bool(reserved[0] & 1) or n <= 1
            if not sorted_direct:
                is_sorted = True
                prev_k = mm_obj[hdr_sz : hdr_sz + 32]
                for i in range(1, n):
                    pos = hdr_sz + i * rec_sz
                    cur_k = mm_obj[pos : pos + 32]
                    if prev_k > cur_k:
                        is_sorted = False
                        break
                    prev_k = cur_k
                sorted_direct = is_sorted

            perm: array | None = None
            if not sorted_direct:
                order = list(range(n))
                order.sort(key=lambda idx: mm_obj[hdr_sz + idx * rec_sz : hdr_sz + idx * rec_sz + 32])
                perm = array("I", order)
                del order

            prefix_dir = array("I", [0] * 257)
            cur = 0
            if sorted_direct:
                for b in range(256):
                    prefix_dir[b] = cur
                    while cur < n and mm_obj[hdr_sz + cur * rec_sz] == b:
                        cur += 1
            else:
                assert perm is not None
                for b in range(256):
                    prefix_dir[b] = cur
                    while cur < n and mm_obj[hdr_sz + perm[cur] * rec_sz] == b:
                        cur += 1
            prefix_dir[256] = n
            if isinstance(mm_obj, mmap.mmap) and hasattr(mm_obj, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                try:
                    mm_obj.madvise(mmap.MADV_DONTNEED)
                except OSError:
                    pass

            return _PyMmapSnapshot(
                mm_obj,
                num_entries=n,
                hdr_size=hdr_sz,
                rec_size=rec_sz,
                block_align=int(block_align),
                capacity_bytes=int(capacity_bytes),
                sorted_direct=sorted_direct,
                perm=perm,
                prefix_dir=prefix_dir,
            )
        except Exception:
            if isinstance(mm_obj, mmap.mmap):
                try:
                    mm_obj.close()
                except Exception:
                    pass
            return None

    def _load_py_json_idx(self, idx_path: Path) -> _PyMmapSnapshot | None:
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
            return None
        block_align = max(512, int(data.get("block_align", ODIRECT_ALIGN)))
        cap_bytes = max(block_align, int(data.get("capacity_bytes", 1 << 40)))
        packed_rows: list[bytes] = []
        for item in data["entries"]:
            if not isinstance(item, list) or len(item) != 2:
                continue
            k_hex, rec = item
            if not isinstance(k_hex, str) or not is_valid_sha256_hex(k_hex.lower()):
                continue
            if not isinstance(rec, list) or len(rec) < 4:
                continue
            packed_rows.append(
                JSON_BIN_REC_STRUCT.pack(
                    bytes.fromhex(k_hex.lower()),
                    int(rec[0]),
                    int(rec[1]),
                    int(rec[3]) & 0xFFFFFFFF,
                )
            )
        packed_rows.sort()
        flat = b"".join(packed_rows)
        n = len(packed_rows)
        del packed_rows
        rec_sz = JSON_BIN_REC_STRUCT.size
        prefix_dir = array("I", [0] * 257)
        cur = 0
        for b in range(256):
            prefix_dir[b] = cur
            while cur < n and flat[cur * rec_sz] == b:
                cur += 1
        prefix_dir[256] = n
        return _PyMmapSnapshot(
            flat,
            num_entries=n,
            hdr_size=0,
            rec_size=rec_sz,
            block_align=block_align,
            capacity_bytes=cap_bytes,
            sorted_direct=True,
            perm=None,
            prefix_dir=prefix_dir,
            is_json_compact=True,
        )

    def refresh(self, *, force: bool = False) -> None:
        if not self.ring_path:
            return
        now = time.monotonic()
        if not force and (now - self._last_check_mono) < self.refresh_min_interval_s:
            return
        self._last_check_mono = now

        bin_idx = Path(f"{self.ring_path}.idx")
        c_ro = self._acquire_c_ro()
        if c_ro is not None:
            try:
                if bin_idx.is_file():
                    rc = int(self._c_lib.ds41_kv_ro_index_refresh(ctypes.c_void_p(c_ro)))
                    if rc == 0:
                        return
            finally:
                self._release_c_ro()

        for suffix, is_bin in ((".idx", True), (".idx.json", False)):
            p = Path(f"{self.ring_path}{suffix}")
            try:
                st = p.stat()
            except OSError:
                continue
            sig = (suffix, int(st.st_mtime_ns), int(st.st_size))
            with self._lock:
                if self._snap is not None and self._snap_sig == sig:
                    return
            loaded = self._load_py_binary_idx(p) if is_bin else self._load_py_json_idx(p)
            if loaded is not None:
                old: _PyMmapSnapshot | None = None
                with self._lock:
                    old = self._snap
                    self._snap = loaded
                    self._snap_sig = sig
                if old is not None:
                    old.retire()
                with self._stats_lock:
                    self.index_reloads += 1
                return

    def entry_count(self) -> int:
        self.refresh(force=False)
        c_ro = self._acquire_c_ro()
        if c_ro is not None:
            try:
                if Path(f"{self.ring_path}.idx").is_file():
                    cnt = int(self._c_lib.ds41_kv_ro_index_count(ctypes.c_void_p(c_ro)))
                    if cnt > 0 or self._snap is None:
                        return cnt
            finally:
                self._release_c_ro()
        with self._lock:
            return self._snap.num_entries if self._snap is not None else 0

    def _l3_path(self, sha_hex: str) -> Path | None:
        if self.shared_dir is None:
            return None
        return self.shared_dir / "blocks" / sha_hex[:2] / f"{sha_hex}.kv"

    def _read_l3_into_lease(
        self,
        sha_hex: str,
        *,
        max_payload_bytes: int,
        deadline_mono: float,
    ) -> tuple[memoryview | None, int, int]:
        """Validate 16-byte ``SKV3`` header & size budget BEFORE leasing or reading L3 payload (#538 P1-16).

        Returns ``(leased_mv, slot_mask, payload_len)``; caller owns releasing ``(leased_mv, slot_mask)``
        to ``_PY_STAGING_POOL_V2``.
        """
        p = self._l3_path(sha_hex)
        if p is None or not p.is_file():
            return None, 0, 0
        fd = -1
        should_unlink = False
        try:
            fd = os.open(str(p), os.O_RDONLY)
            fsize = int(os.fstat(fd).st_size)
            if fsize < SKV3_HEADER_STRUCT.size:
                should_unlink = True
                return None, 0, 0
            hdr = os.pread(fd, SKV3_HEADER_STRUCT.size, 0)
            if len(hdr) != SKV3_HEADER_STRUCT.size:
                should_unlink = True
                return None, 0, 0
            magic, ver, plen, exp_crc = SKV3_HEADER_STRUCT.unpack_from(hdr, 0)
            if (
                magic != SKV3_MAGIC
                or ver != 1
                or plen <= 0
                or fsize != SKV3_HEADER_STRUCT.size + plen
            ):
                with self._stats_lock:
                    self.crc_failures += 1
                should_unlink = True
                return None, 0, 0
            # P1-16 (#546): A valid SKV3 block whose `plen` exceeds the 6 MiB single-block
            # streaming slab or remaining response budget is a NONDESTRUCTIVE miss (NEVER unlinked
            # and NEVER counted as a CRC corruption failure!).
            if plen > MAX_SINGLE_KV_BLOCK_BYTES or plen > int(max_payload_bytes):
                return None, 0, 0

            leased = _PY_STAGING_POOL_V2.acquire(plen, deadline_mono)
            if leased is None:
                return None, 0, 0
            slot_mv, slot_mask = leased
            read_ok = False
            try:
                pos = 0
                while pos < plen:
                    if hasattr(os, "preadv"):
                        got = os.preadv(
                            fd,
                            [slot_mv[pos:plen]],
                            SKV3_HEADER_STRUCT.size + pos,
                        )
                    else:
                        chunk = os.pread(
                            fd,
                            min(65536, plen - pos),
                            SKV3_HEADER_STRUCT.size + pos,
                        )
                        got = len(chunk)
                        if got > 0:
                            slot_mv[pos : pos + got] = chunk
                    if got <= 0:
                        break
                    pos += got
                if pos == plen and (zlib.crc32(slot_mv) & 0xFFFFFFFF) == exp_crc:
                    read_ok = True
                    return slot_mv, slot_mask, plen
                with self._stats_lock:
                    self.crc_failures += 1
                should_unlink = True
                return None, 0, 0
            finally:
                if not read_ok:
                    _PY_STAGING_POOL_V2.release(slot_mv, slot_mask)
        except (OSError, TimeoutError):
            return None, 0, 0
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if should_unlink:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _read_l3_block(
        self,
        sha_hex: str,
        *,
        max_payload_bytes: int = MAX_SINGLE_KV_BLOCK_BYTES,
    ) -> bytes | None:
        slot_mv, slot_mask, plen = self._read_l3_into_lease(
            sha_hex,
            max_payload_bytes=min(int(max_payload_bytes), MAX_SINGLE_KV_BLOCK_BYTES),
            deadline_mono=time.monotonic() + 5.0,
        )
        if slot_mv is None or plen <= 0:
            return None
        try:
            return bytes(slot_mv)
        finally:
            _PY_STAGING_POOL_V2.release(slot_mv, slot_mask)

    def has_keys(self, hex_keys: list[str]) -> list[str]:
        self.refresh(force=False)
        valid = list(
            dict.fromkeys(k for k in hex_keys[:MAX_HAS_KEYS] if is_valid_sha256_hex(k))
        )
        if not valid:
            with self._stats_lock:
                self.has_requests += 1
            return []

        raw_keys = [bytes.fromhex(k) for k in valid]
        present_mask = [False] * len(valid)

        c_ro = self._acquire_c_ro()
        if c_ro is not None:
            try:
                if Path(f"{self.ring_path}.idx").is_file():
                    n = len(raw_keys)
                    flat = b"".join(raw_keys)
                    out_arr = (ctypes.c_uint8 * n)()
                    self._c_lib.ds41_kv_ro_index_has_batch(
                        ctypes.c_void_p(c_ro),
                        ctypes.c_char_p(flat),
                        ctypes.c_uint32(n),
                        out_arr,
                    )
                    for i in range(n):
                        if out_arr[i]:
                            present_mask[i] = True
            finally:
                self._release_c_ro()

        if not all(present_mask):
            snap: _PyMmapSnapshot | None = None
            with self._lock:
                if self._snap is not None:
                    snap = self._snap.acquire()
            if snap is not None:
                try:
                    for i, rk in enumerate(raw_keys):
                        if not present_mask[i] and snap.find_record(rk) is not None:
                            present_mask[i] = True
                finally:
                    snap.release()

        if self.shared_dir is not None and not all(present_mask):
            for i, hk in enumerate(valid):
                if not present_mask[i]:
                    p = self._l3_path(hk)
                    if p is not None and p.is_file():
                        present_mask[i] = True

        found = [hk for hk, hit in zip(valid, present_mask) if hit]
        with self._stats_lock:
            self.has_requests += 1
            self.has_keys_probed += len(valid)
            self.has_keys_found += len(found)
        return found

    def read_one_block_into_lease(
        self,
        sha_hex: str,
        *,
        max_payload_bytes: int = MAX_SINGLE_KV_BLOCK_BYTES,
        deadline_mono: float | None = None,
    ) -> tuple[memoryview | None, int, int]:
        """Read one verified block directly into a leased ``_PY_STAGING_POOL_V2`` slot (#546 P1-16).

        Retains the slab lease on return so HTTP handlers transmit straight from the
        6 MiB slab without copying payloads onto the Python heap! Caller MUST release
        ``(slot_mv, slot_mask)`` to ``_PY_STAGING_POOL_V2``.
        """
        if not is_valid_sha256_hex(sha_hex):
            return None, 0, 0
        eff_max = min(int(max_payload_bytes), MAX_SINGLE_KV_BLOCK_BYTES)
        if eff_max <= 0:
            return None, 0, 0
        eff_deadline = (
            float(deadline_mono)
            if deadline_mono is not None
            else (time.monotonic() + 5.0)
        )
        self.refresh(force=False)
        sha_raw = bytes.fromhex(sha_hex)

        c_ro = self._acquire_c_ro()
        if c_ro is not None:
            try:
                if Path(f"{self.ring_path}.idx").is_file():
                    plen = int(
                        self._c_lib.ds41_kv_ro_index_read_block(
                            ctypes.c_void_p(c_ro),
                            ctypes.c_char_p(sha_raw),
                            None,
                            ctypes.c_size_t(0),
                        )
                    )
                    if 0 < plen <= eff_max:
                        leased = _PY_STAGING_POOL_V2.acquire(plen, eff_deadline)
                        if leased is None:
                            return None, 0, 0
                        slot_mv, slot_mask = leased
                        keep_lease = False
                        try:
                            c_dst = (ctypes.c_uint8 * plen).from_buffer(slot_mv)
                            rc = int(
                                self._c_lib.ds41_kv_ro_index_read_block(
                                    ctypes.c_void_p(c_ro),
                                    ctypes.c_char_p(sha_raw),
                                    c_dst,
                                    ctypes.c_size_t(plen),
                                )
                            )
                            del c_dst
                            if rc == plen:
                                keep_lease = True
                                return slot_mv, slot_mask, plen
                            if rc == -74:
                                with self._stats_lock:
                                    self.crc_failures += 1
                        finally:
                            if not keep_lease:
                                _PY_STAGING_POOL_V2.release(slot_mv, slot_mask)
            finally:
                self._release_c_ro()

        snap: _PyMmapSnapshot | None = None
        with self._lock:
            if self._snap is not None:
                snap = self._snap.acquire()
        if snap is not None:
            try:
                rec = snap.find_record(sha_raw)
                if rec is not None:
                    off, plen, alen, exp_crc, kind = rec
                    if (
                        0 < plen <= eff_max
                        and plen <= alen <= STREAM_V2_SLAB_TOTAL_BYTES
                        and off >= 0
                        and off + alen <= snap.capacity_bytes
                    ):
                        leased = _PY_STAGING_POOL_V2.acquire(plen, eff_deadline)
                        if leased is None:
                            return None, 0, 0
                        slot_mv, slot_mask = leased
                        keep_lease = False
                        try:
                            if _pread_into_view_aligned(
                                self.ring_path,
                                slot_mv,
                                off,
                                plen,
                                alen,
                                snap.block_align,
                            ):
                                got_crc = (
                                    crc32c_bytes(slot_mv, c_lib=self._c_lib)
                                    if kind == "crc32c"
                                    else (zlib.crc32(slot_mv) & 0xFFFFFFFF)
                                )
                                if got_crc == exp_crc:
                                    keep_lease = True
                                    return slot_mv, slot_mask, plen
                                with self._stats_lock:
                                    self.crc_failures += 1
                        finally:
                            if not keep_lease:
                                _PY_STAGING_POOL_V2.release(slot_mv, slot_mask)
            finally:
                snap.release()

        if self.shared_dir is not None:
            return self._read_l3_into_lease(
                sha_hex,
                max_payload_bytes=eff_max,
                deadline_mono=eff_deadline,
            )
        return None, 0, 0

    def read_one_block(
        self,
        sha_hex: str,
        *,
        max_payload_bytes: int = MAX_SINGLE_KV_BLOCK_BYTES,
    ) -> bytes | None:
        slot_mv, slot_mask, plen = self.read_one_block_into_lease(
            sha_hex,
            max_payload_bytes=max_payload_bytes,
            deadline_mono=time.monotonic() + 5.0,
        )
        if slot_mv is None or plen <= 0:
            return None
        try:
            return bytes(slot_mv)
        finally:
            _PY_STAGING_POOL_V2.release(slot_mv, slot_mask)

    def _compute_wire_crc(self, data: bytes | bytearray | memoryview, wire_crc_kind: str) -> int:
        if wire_crc_kind == "crc32c":
            return crc32c_bytes(data, c_lib=self._c_lib)
        return zlib.crc32(data) & 0xFFFFFFFF

    def stream_skvb_batch_to_socket(
        self,
        sock: socket.socket,
        unique_hex_keys: list[str],
        *,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        timeout_ms: int = DEFAULT_STREAM_TIMEOUT_MS,
        http_chunked: bool = True,
        relay_fetcher: Any = None,
        use_v2: bool = False,
        wire_crc_kind: str = "ieee",
        use_zerocopy: bool = False,
        use_nvme_qos: bool = False,
    ) -> tuple[int, dict[str, int]]:
        """Stream up to 256 ``SKVB`` records directly to ``sock`` (`<= 6 MiB` v2 / `<= 4 MiB` v0.7.0).

        Single-owner FD invariant: borrows ``sock``/``sock.fileno()`` for writes ONLY and
        NEVER closes ``sock`` on any success or error path.
        """
        if len(unique_hex_keys) > MAX_FETCH_BATCH_KEYS:
            raise ValueError(f"Batch exceeds {MAX_FETCH_BATCH_KEYS} keys")
        self.refresh(force=False)
        raw_keys = [bytes.fromhex(k) for k in unique_hex_keys]
        eff_timeout_ms = max(50, int(timeout_ms))
        byte_budget = max(SKVB_HEADER_STRUCT.size, int(max_response_bytes))
        eff_crc_kind = "crc32c" if (use_v2 and wire_crc_kind == "crc32c") else "ieee"

        c_ro = self._acquire_c_ro()
        if c_ro is not None:
            try:
                can_direct_c = (
                    Path(f"{self.ring_path}.idx").is_file()
                    and self.shared_dir is None
                    and relay_fetcher is None
                )
                if use_v2 and can_direct_c and hasattr(
                    self._c_lib, "ds41_kv_ro_index_stream_skvb_v2_to_fd"
                ):
                    flat = b"".join(raw_keys)
                    v2_flags = 0
                    if http_chunked:
                        v2_flags |= DS41_SKVB_V2_FLAG_HTTP_CHUNKED
                    if eff_crc_kind == "crc32c":
                        v2_flags |= DS41_SKVB_V2_FLAG_CRC32C
                    if use_zerocopy:
                        v2_flags |= DS41_SKVB_V2_FLAG_ZEROCOPY
                    if use_nvme_qos:
                        v2_flags |= DS41_SKVB_V2_FLAG_NVME_QOS
                    v2_stats = _CSkvStreamV2Stats()
                    rc = int(
                        self._c_lib.ds41_kv_ro_index_stream_skvb_v2_to_fd(
                            ctypes.c_void_p(c_ro),
                            ctypes.c_int(sock.fileno()),
                            ctypes.c_char_p(flat),
                            ctypes.c_uint32(len(raw_keys)),
                            ctypes.c_uint32(min(byte_budget, 0x7FFFFFFF)),
                            ctypes.c_uint32(eff_timeout_ms),
                            ctypes.c_uint32(v2_flags),
                            ctypes.byref(v2_stats),
                        )
                    )
                    summary = {
                        "found": int(v2_stats.found_blocks),
                        "missing": int(v2_stats.missing_blocks),
                        "crc_failures": int(v2_stats.crc_failures),
                        "payload_bytes": int(v2_stats.payload_bytes_sent),
                        "wire_bytes": int(v2_stats.wire_bytes_sent),
                        "uring_waves": int(v2_stats.uring_waves),
                        "sync_pread_fallbacks": int(v2_stats.sync_pread_fallbacks),
                        "zc_sends": int(v2_stats.zc_sends),
                        "zc_completions": int(v2_stats.zc_completions),
                        "zc_copy_fallbacks": int(v2_stats.zc_copy_fallbacks),
                        "zc_detached_slots": int(v2_stats.zc_detached_slots),
                        "crc_kind": eff_crc_kind,
                    }
                    with self._stats_lock:
                        self.fetch_requests += 1
                        self.fetch_batch_requests += 1
                        self.fetch_blocks_found += summary["found"]
                        self.fetch_blocks_missing += summary["missing"]
                        self.fetch_bytes_sent += summary["payload_bytes"]
                        self.crc_failures += summary["crc_failures"]
                        self.v2_uring_waves += summary["uring_waves"]
                        self.v2_sync_pread_fallbacks += summary["sync_pread_fallbacks"]
                        self.v2_zc_sends += summary["zc_sends"]
                        self.v2_zc_completions += summary["zc_completions"]
                        self.v2_zc_copy_fallbacks += summary["zc_copy_fallbacks"]
                        self.v2_zc_detached_slots += summary["zc_detached_slots"]
                        if eff_crc_kind == "crc32c":
                            self.v2_crc32c_streams += 1
                        else:
                            self.v2_ieee_streams += 1
                        if rc != 0:
                            self.stream_errors += 1
                    self._sample_peak_rss_anon()
                    return rc, summary

                if (not use_v2) and can_direct_c and hasattr(
                    self._c_lib, "ds41_kv_ro_index_stream_skvb_to_fd"
                ):
                    flat = b"".join(raw_keys)
                    c_stats = _CSkvStreamStats()
                    rc = int(
                        self._c_lib.ds41_kv_ro_index_stream_skvb_to_fd(
                            ctypes.c_void_p(c_ro),
                            ctypes.c_int(sock.fileno()),
                            ctypes.c_char_p(flat),
                            ctypes.c_uint32(len(raw_keys)),
                            ctypes.c_uint32(min(byte_budget, 0x7FFFFFFF)),
                            ctypes.c_uint32(eff_timeout_ms),
                            ctypes.c_uint32(1 if http_chunked else 0),
                            ctypes.byref(c_stats),
                        )
                    )
                    summary = {
                        "found": int(c_stats.found_blocks),
                        "missing": int(c_stats.missing_blocks),
                        "crc_failures": int(c_stats.crc_failures),
                        "payload_bytes": int(c_stats.payload_bytes_sent),
                        "wire_bytes": int(c_stats.wire_bytes_sent),
                        "crc_kind": "ieee",
                    }
                    with self._stats_lock:
                        self.fetch_requests += 1
                        self.fetch_batch_requests += 1
                        self.fetch_blocks_found += summary["found"]
                        self.fetch_blocks_missing += summary["missing"]
                        self.fetch_bytes_sent += summary["payload_bytes"]
                        self.crc_failures += summary["crc_failures"]
                        self.v2_ieee_streams += 1
                        if rc != 0:
                            self.stream_errors += 1
                    self._sample_peak_rss_anon()
                    return rc, summary
            finally:
                self._release_c_ro()

        # Hybrid / Pure-Python 6 MiB bounded-slab fallback
        deadline_mono = time.monotonic() + (eff_timeout_ms / 1000.0)
        max_items_by_hdr = max(
            0, (byte_budget - SKVB_HEADER_STRUCT.size) // SKVB_ITEM_STRUCT.size
        )
        emit_count = min(len(raw_keys), max_items_by_hdr)
        sent_found = 0
        sent_missing = len(raw_keys) - emit_count
        crc_fails = 0
        payload_sent = 0
        wire_sent = 0

        c_ro_hybrid = self._acquire_c_ro()
        has_bin_idx = bool(c_ro_hybrid is not None and Path(f"{self.ring_path}.idx").is_file())
        snap: _PyMmapSnapshot | None = None
        with self._lock:
            if self._snap is not None:
                snap = self._snap.acquire()
        try:
            hdr_bytes = SKVB_HEADER_STRUCT.pack(SKVB_MAGIC, emit_count)
            if http_chunked:
                wire_sent += _emit_http_chunk_views_deadline(
                    sock, [hdr_bytes], deadline_mono
                )
            else:
                wire_sent += _send_views_deadline(sock, [hdr_bytes], deadline_mono)

            used_budget = SKVB_HEADER_STRUCT.size
            for idx in range(emit_count):
                sha_raw = raw_keys[idx]
                sha_hex = unique_hex_keys[idx]
                reserved_tail = (emit_count - 1 - idx) * SKVB_ITEM_STRUCT.size
                emitted_hit = False

                if has_bin_idx and c_ro_hybrid is not None:
                    c_plen = int(
                        self._c_lib.ds41_kv_ro_index_read_block(
                            ctypes.c_void_p(c_ro_hybrid),
                            ctypes.c_char_p(sha_raw),
                            None,
                            ctypes.c_size_t(0),
                        )
                    )
                    if c_plen == -74:
                        crc_fails += 1
                    elif (
                        0 < c_plen <= STREAM_V2_SLAB_TOTAL_BYTES
                        and used_budget + SKVB_ITEM_STRUCT.size + c_plen + reserved_tail
                        <= byte_budget
                    ):
                        c_slot_mv: memoryview | None = None
                        c_slot_mask = 0
                        c_leased = _PY_STAGING_POOL_V2.acquire(c_plen, deadline_mono)
                        if c_leased is not None:
                            c_slot_mv, c_slot_mask = c_leased
                        try:
                            if c_slot_mv is not None:
                                c_dst = (ctypes.c_uint8 * c_plen).from_buffer(c_slot_mv)
                                read_rc = int(
                                    self._c_lib.ds41_kv_ro_index_read_block(
                                        ctypes.c_void_p(c_ro_hybrid),
                                        ctypes.c_char_p(sha_raw),
                                        c_dst,
                                        ctypes.c_size_t(c_plen),
                                    )
                                )
                                del c_dst
                                if read_rc == c_plen:
                                    wire_crc = self._compute_wire_crc(c_slot_mv, eff_crc_kind)
                                    item_hdr = SKVB_ITEM_STRUCT.pack(
                                        sha_raw, 1, wire_crc, c_plen
                                    )
                                    if http_chunked:
                                        wire_sent += _emit_http_chunk_views_deadline(
                                            sock, [item_hdr, c_slot_mv], deadline_mono
                                        )
                                    else:
                                        wire_sent += _send_views_deadline(
                                            sock, [item_hdr, c_slot_mv], deadline_mono
                                        )
                                    used_budget += SKVB_ITEM_STRUCT.size + c_plen
                                    sent_found += 1
                                    payload_sent += c_plen
                                    emitted_hit = True
                                elif read_rc == -74:
                                    crc_fails += 1
                        finally:
                            _PY_STAGING_POOL_V2.release(c_slot_mv, c_slot_mask)

                rec = (
                    snap.find_record(sha_raw)
                    if (not emitted_hit and snap is not None)
                    else None
                )
                if rec is not None:
                    off, plen, alen, exp_crc, kind = rec
                    needed = SKVB_ITEM_STRUCT.size + plen
                    if (
                        0 < plen <= STREAM_V2_SLAB_TOTAL_BYTES
                        and plen <= alen <= STREAM_V2_SLAB_TOTAL_BYTES
                        and off >= 0
                        and snap is not None
                        and off + alen <= snap.capacity_bytes
                        and used_budget + needed + reserved_tail <= byte_budget
                    ):
                        slot_mv: memoryview | None = None
                        slot_mask = 0
                        leased = _PY_STAGING_POOL_V2.acquire(plen, deadline_mono)
                        if leased is not None:
                            slot_mv, slot_mask = leased
                        try:
                            if slot_mv is not None and _pread_into_view_aligned(
                                self.ring_path,
                                slot_mv,
                                off,
                                plen,
                                alen,
                                snap.block_align,
                            ):
                                got_crc = (
                                    crc32c_bytes(slot_mv, c_lib=self._c_lib)
                                    if kind == "crc32c"
                                    else (zlib.crc32(slot_mv) & 0xFFFFFFFF)
                                )
                                if got_crc == exp_crc:
                                    wire_crc = (
                                        got_crc
                                        if (eff_crc_kind == "crc32c" and kind == "crc32c")
                                        else self._compute_wire_crc(slot_mv, eff_crc_kind)
                                    )
                                    item_hdr = SKVB_ITEM_STRUCT.pack(
                                        sha_raw, 1, wire_crc, plen
                                    )
                                    if http_chunked:
                                        wire_sent += _emit_http_chunk_views_deadline(
                                            sock, [item_hdr, slot_mv], deadline_mono
                                        )
                                    else:
                                        wire_sent += _send_views_deadline(
                                            sock, [item_hdr, slot_mv], deadline_mono
                                        )
                                    used_budget += needed
                                    sent_found += 1
                                    payload_sent += plen
                                    emitted_hit = True
                                else:
                                    crc_fails += 1
                        finally:
                            _PY_STAGING_POOL_V2.release(slot_mv, slot_mask)

                if not emitted_hit and (self.shared_dir is not None or relay_fetcher is not None):
                    rem_payload_budget = min(
                        MAX_SINGLE_KV_BLOCK_BYTES,
                        byte_budget - used_budget - SKVB_ITEM_STRUCT.size - reserved_tail,
                    )
                    if rem_payload_budget > 0:
                        ext_mv: memoryview | None = None
                        ext_mask = 0
                        ext_len = 0
                        try:
                            if self.shared_dir is not None:
                                ext_mv, ext_mask, ext_len = self._read_l3_into_lease(
                                    sha_hex,
                                    max_payload_bytes=rem_payload_budget,
                                    deadline_mono=deadline_mono,
                                )
                            if ext_mv is None and callable(relay_fetcher):
                                relay_res = relay_fetcher(
                                    sha_hex, rem_payload_budget, deadline_mono
                                )
                                if isinstance(relay_res, tuple) and len(relay_res) == 3:
                                    ext_mv, ext_mask, ext_len = relay_res
                                elif isinstance(relay_res, (bytes, bytearray)) and 0 < len(relay_res) <= rem_payload_budget:
                                    leased_r = _PY_STAGING_POOL_V2.acquire(len(relay_res), deadline_mono)
                                    if leased_r is not None:
                                        ext_mv, ext_mask = leased_r
                                        ext_mv[:] = relay_res
                                        ext_len = len(relay_res)
                            if ext_mv is not None and 0 < ext_len <= rem_payload_budget:
                                wire_crc = self._compute_wire_crc(ext_mv, eff_crc_kind)
                                item_hdr = SKVB_ITEM_STRUCT.pack(
                                    sha_raw, 1, wire_crc, ext_len
                                )
                                if http_chunked:
                                    wire_sent += _emit_http_chunk_views_deadline(
                                        sock, [item_hdr, ext_mv], deadline_mono
                                    )
                                else:
                                    wire_sent += _send_views_deadline(
                                        sock, [item_hdr, ext_mv], deadline_mono
                                    )
                                used_budget += SKVB_ITEM_STRUCT.size + ext_len
                                sent_found += 1
                                payload_sent += ext_len
                                emitted_hit = True
                        finally:
                            _PY_STAGING_POOL_V2.release(ext_mv, ext_mask)

                if not emitted_hit:
                    miss_hdr = SKVB_ITEM_STRUCT.pack(sha_raw, 0, 0, 0)
                    if http_chunked:
                        wire_sent += _emit_http_chunk_views_deadline(
                            sock, [miss_hdr], deadline_mono
                        )
                    else:
                        wire_sent += _send_views_deadline(
                            sock, [miss_hdr], deadline_mono
                        )
                    used_budget += SKVB_ITEM_STRUCT.size
                    sent_missing += 1

            if http_chunked:
                wire_sent += _send_views_deadline(sock, [b"0\r\n\r\n"], deadline_mono)
            rc = 0
        except TimeoutError:
            rc = -errno.ETIMEDOUT
        except (BrokenPipeError, ConnectionResetError):
            rc = -errno.EPIPE
        except OSError as exc:
            rc = -int(exc.errno or errno.EIO)
        finally:
            if snap is not None:
                snap.release()
            if c_ro_hybrid is not None:
                self._release_c_ro()

        summary = {
            "found": sent_found,
            "missing": sent_missing,
            "crc_failures": crc_fails,
            "payload_bytes": payload_sent,
            "wire_bytes": wire_sent,
            "crc_kind": eff_crc_kind,
        }
        with self._stats_lock:
            self.fetch_requests += 1
            self.fetch_batch_requests += 1
            self.fetch_blocks_found += sent_found
            self.fetch_blocks_missing += sent_missing
            self.fetch_bytes_sent += payload_sent
            self.crc_failures += crc_fails
            if eff_crc_kind == "crc32c":
                self.v2_crc32c_streams += 1
            else:
                self.v2_ieee_streams += 1
            if rc != 0:
                self.stream_errors += 1
        self._sample_peak_rss_anon()
        return rc, summary

    def stats_dict(self) -> dict[str, Any]:
        entries = self.entry_count()
        cur_anon = _current_rss_anon_mib()
        with self._stats_lock:
            if cur_anon > self.peak_rss_anon_mib:
                self.peak_rss_anon_mib = cur_anon
            return {
                "status": "ok",
                "version": KVPEER_VERSION,
                "backend": self.backend_name,
                "ring_path": self.ring_path,
                "shared_dir_configured": self.shared_dir is not None,
                "ring_entries": entries,
                "rss_mib": _current_rss_mib(),
                "rss_anon_mib": cur_anon,
                "peak_rss_anon_mib": self.peak_rss_anon_mib,
                "slab_bytes": STREAM_V2_SLAB_TOTAL_BYTES,
                "index_reloads": self.index_reloads,
                "has_requests": self.has_requests,
                "has_keys_probed": self.has_keys_probed,
                "has_keys_found": self.has_keys_found,
                "fetch_requests": self.fetch_requests,
                "fetch_batch_requests": self.fetch_batch_requests,
                "fetch_blocks_found": self.fetch_blocks_found,
                "fetch_blocks_missing": self.fetch_blocks_missing,
                "fetch_bytes_sent": self.fetch_bytes_sent,
                "crc_failures": self.crc_failures,
                "stream_errors": self.stream_errors,
                "v2_crc32c_streams": self.v2_crc32c_streams,
                "v2_ieee_streams": self.v2_ieee_streams,
                "v2_uring_waves": self.v2_uring_waves,
                "v2_sync_pread_fallbacks": self.v2_sync_pread_fallbacks,
                "v2_zc_sends": self.v2_zc_sends,
                "v2_zc_completions": self.v2_zc_completions,
                "v2_zc_copy_fallbacks": self.v2_zc_copy_fallbacks,
                "v2_zc_detached_slots": self.v2_zc_detached_slots,
            }


ZeroDictKVPeerStore = ZeroDictKVPeerStoreV080


class _ThreadedKVPeerServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 256

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        store: ZeroDictKVPeerStoreV080,
        api_key: str = "",
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_concurrency: int = 16,
        relay_url: str = "",
        enable_stream_batch: bool | None = None,
        enable_v2: bool | None = None,
        enable_zerocopy: bool | None = None,
        enable_nvme_qos: bool | None = None,
        stream_timeout_ms: int = DEFAULT_STREAM_TIMEOUT_MS,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.kv_store = store
        self.api_key = str(api_key or "").strip()
        self.max_response_bytes = max(
            SKVB_HEADER_STRUCT.size, int(max_response_bytes)
        )
        self.io_sem = threading.BoundedSemaphore(max(2, int(max_concurrency)))
        self.relay_url = str(relay_url or "").strip().rstrip("/")
        self.enable_stream_batch = enable_stream_batch
        self.enable_v2 = enable_v2
        self.enable_zerocopy = enable_zerocopy
        self.enable_nvme_qos = enable_nvme_qos
        self.stream_timeout_ms = max(50, int(stream_timeout_ms))
        self._handler_lock = threading.Lock()
        self._handler_cv = threading.Condition(self._handler_lock)
        self._active_handlers: int = 0
        self._retire_store_on_drain: bool = False

    def is_v2_active(self) -> bool:
        return is_v080_kvpeer_v2_enabled(self.enable_v2)

    def is_zerocopy_active(self) -> bool:
        return is_v080_kv_zerocopy_enabled(self.enable_zerocopy)

    def is_nvme_qos_active(self) -> bool:
        return is_v080_nvme_qos_enabled(self.enable_nvme_qos)

    def is_stream_batch_active(self) -> bool:
        return is_kvpeer_stream_enabled(self.enable_stream_batch, self.enable_v2)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        with self._handler_cv:
            self._active_handlers += 1
        try:
            super().process_request_thread(request, client_address)
        finally:
            retire_now = False
            with self._handler_cv:
                self._active_handlers = max(0, self._active_handlers - 1)
                if self._active_handlers == 0:
                    retire_now = self._retire_store_on_drain
                    self._retire_store_on_drain = False
                    self._handler_cv.notify_all()
            if retire_now:
                self.kv_store.close()

    def drain_handlers(
        self, timeout_s: float | None = 5.0, *, retire_store_when_drained: bool = False
    ) -> bool:
        retire_now = False
        deadline = (
            None
            if timeout_s is None
            else (time.monotonic() + max(0.05, float(timeout_s)))
        )
        with self._handler_cv:
            while self._active_handlers > 0:
                if deadline is None:
                    self._handler_cv.wait()
                else:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        if retire_store_when_drained:
                            self._retire_store_on_drain = True
                        return False
                    self._handler_cv.wait(timeout=rem)
            if retire_store_when_drained:
                retire_now = True
        if retire_now:
            self.kv_store.close()
        return True

    def server_close(self) -> None:
        super().server_close()
        self.drain_handlers(timeout_s=3.0)


class _KVPeerRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(fmt, *args)

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
            self.connection.settimeout(15.0)
        except OSError:
            pass

    @property
    def _srv(self) -> _ThreadedKVPeerServer:
        return self.server  # type: ignore[return-value]

    def _check_auth(self) -> bool:
        expected = self._srv.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            if hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
                return True
        alt = self.headers.get("X-Spark-Status-Key", "").strip()
        if alt and hmac.compare_digest(alt.encode("utf-8"), expected.encode("utf-8")):
            return True
        return False

    def _send_json(self, code: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(
        self, code: int, payload: bytes, *, content_type: str, extra_headers: dict[str, str] | None = None
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        for hk, hv in (extra_headers or {}).items():
            self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(payload)

    def _send_leased_view(
        self,
        code: int,
        payload_mv: memoryview,
        payload_len: int,
        *,
        deadline_mono: float,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        """Stream a leased ``_PY_STAGING_POOL_V2`` memoryview directly to socket without copying (#546 P1-16)."""
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(payload_len))
        for hk, hv in (extra_headers or {}).items():
            self.send_header(hk, hv)
        self.end_headers()
        self.wfile.flush()
        if isinstance(self.connection, socket.socket):
            _send_views_deadline(self.connection, [payload_mv], deadline_mono)
        else:
            self.wfile.write(payload_mv)
            self.wfile.flush()

    def _read_json_body(self) -> tuple[dict[str, Any] | None, int, str]:
        cl_raw = self.headers.get("Content-Length", "").strip()
        if not cl_raw or not cl_raw.isdigit():
            return None, 400, "Valid Content-Length header required"
        nbytes = int(cl_raw)
        if nbytes > MAX_JSON_BODY_BYTES:
            return None, 413, f"Request body exceeds {MAX_JSON_BODY_BYTES} bytes"
        body = self.rfile.read(nbytes) if nbytes > 0 else b""
        if len(body) != nbytes:
            return None, 400, "Truncated request body"
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception as exc:
            return None, 400, f"Invalid JSON: {exc}"
        if not isinstance(parsed, dict):
            return None, 400, "JSON object body required"
        return parsed, 200, ""

    def _relay_has_batch(self, missing_hex: list[str]) -> tuple[set[str], bool]:
        relay = self._srv.relay_url
        if not relay or not missing_hex:
            return set(), True
        u = urlsplit(relay)
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if u.scheme == "https" else 80)
        conn_cls = (
            http.client.HTTPSConnection
            if u.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = conn_cls(host, port, timeout=1.5)
        try:
            body = json.dumps({"keys": missing_hex}, separators=(",", ":")).encode("utf-8")
            hdrs = {
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            }
            if self._srv.api_key:
                hdrs["Authorization"] = f"Bearer {self._srv.api_key}"
            conn.request("POST", f"{u.path.rstrip('/')}/v1/kv/blocks/has", body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read(MAX_JSON_BODY_BYTES + 1)
            if not (200 <= int(resp.status) < 300) or len(raw) > MAX_JSON_BODY_BYTES:
                return set(), False
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                return set(), False
            present = data.get("present")
            unconfirmed = bool(data.get("unconfirmed"))
            if isinstance(present, list):
                return {str(k).strip().lower() for k in present if is_valid_sha256_hex(str(k).strip().lower())}, (not unconfirmed)
            return set(), (not unconfirmed)
        except Exception:
            return set(), False
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _relay_fetch_into_lease(
        self,
        sha_hex: str,
        max_payload_bytes: int,
        deadline_mono: float | None = None,
    ) -> tuple[memoryview | None, int, int]:
        """Validate upstream relay headers & budget BEFORE leasing 6 MiB slab slot or reading body (#538 P1-16)."""
        relay = self._srv.relay_url
        if not relay or int(max_payload_bytes) <= 0:
            return None, 0, 0
        eff_deadline = (
            float(deadline_mono)
            if deadline_mono is not None
            else (time.monotonic() + 2.0)
        )
        u = urlsplit(relay)
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if u.scheme == "https" else 80)
        conn_cls = (
            http.client.HTTPSConnection
            if u.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = conn_cls(host, port, timeout=max(0.1, min(2.0, eff_deadline - time.monotonic())))
        try:
            hdrs = {}
            if self._srv.api_key:
                hdrs["Authorization"] = f"Bearer {self._srv.api_key}"
            conn.request("GET", f"{u.path.rstrip('/')}/v1/kv/blocks/{sha_hex}", headers=hdrs)
            resp = conn.getresponse()
            if int(resp.status) != 200:
                _ = resp.read(4096)
                return None, 0, 0
            eff_cap = min(int(self._srv.max_response_bytes), MAX_SINGLE_KV_BLOCK_BYTES)
            expected_len, expected_crc, integrity_err, over_budget = (
                validate_upstream_relay_block_headers(
                    sha_hex,
                    int(resp.status),
                    resp.headers,
                    max_block_bytes=eff_cap,
                    budget_bytes=int(max_payload_bytes),
                )
            )
            if integrity_err:
                with self._srv.kv_store._stats_lock:
                    self._srv.kv_store.crc_failures += 1
                return None, 0, 0
            if over_budget or expected_len <= 0:
                return None, 0, 0

            leased = _PY_STAGING_POOL_V2.acquire(expected_len, eff_deadline)
            if leased is None:
                return None, 0, 0
            slot_mv, slot_mask = leased
            stream_ok = False
            try:
                pos = 0
                while pos < expected_len:
                    if time.monotonic() >= eff_deadline:
                        return None, 0, 0
                    got = resp.readinto(slot_mv[pos:expected_len])
                    if not got or got <= 0:
                        break
                    pos += int(got)
                extra = resp.read(1)
                if pos != expected_len or extra != b"":
                    with self._srv.kv_store._stats_lock:
                        self._srv.kv_store.crc_failures += 1
                    return None, 0, 0
                if (zlib.crc32(slot_mv) & 0xFFFFFFFF) != expected_crc:
                    with self._srv.kv_store._stats_lock:
                        self._srv.kv_store.crc_failures += 1
                    return None, 0, 0
                stream_ok = True
                return slot_mv, slot_mask, expected_len
            finally:
                if not stream_ok:
                    _PY_STAGING_POOL_V2.release(slot_mv, slot_mask)
        except Exception:
            return None, 0, 0
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _relay_fetch_one(
        self,
        sha_hex: str,
        *,
        max_payload_bytes: int | None = None,
    ) -> bytes | None:
        eff_budget = (
            min(int(self._srv.max_response_bytes), MAX_SINGLE_KV_BLOCK_BYTES)
            if max_payload_bytes is None
            else min(int(max_payload_bytes), int(self._srv.max_response_bytes), MAX_SINGLE_KV_BLOCK_BYTES)
        )
        slot_mv, slot_mask, plen = self._relay_fetch_into_lease(
            sha_hex, eff_budget, time.monotonic() + 2.0
        )
        if slot_mv is None or plen <= 0:
            return None
        try:
            return bytes(slot_mv)
        finally:
            _PY_STAGING_POOL_V2.release(slot_mv, slot_mask)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"
        if path == "/health":
            st = self._srv.kv_store.stats_dict()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "version": KVPEER_VERSION,
                    "backend": st["backend"],
                    "ring_entries": st["ring_entries"],
                    "rss_mib": st["rss_mib"],
                    "rss_anon_mib": st["rss_anon_mib"],
                    "peak_rss_anon_mib": st["peak_rss_anon_mib"],
                    "stream_batch_enabled": self._srv.is_stream_batch_active(),
                    "v2_enabled": self._srv.is_v2_active(),
                    "zerocopy_enabled": self._srv.is_zerocopy_active(),
                },
            )
            return

        if not self._check_auth():
            self._send_json(401, {"status": "error", "error": "Unauthorized"})
            return

        if path in ("/v1/kv/peer/stats", "/v1/kv/stats"):
            st = self._srv.kv_store.stats_dict()
            st["stream_batch_enabled"] = self._srv.is_stream_batch_active()
            st["v2_enabled"] = self._srv.is_v2_active()
            st["zerocopy_enabled"] = self._srv.is_zerocopy_active()
            st["nvme_qos_enabled"] = self._srv.is_nvme_qos_active()
            self._send_json(200, st)
            return

        prefix = "/v1/kv/blocks/"
        if path.startswith(prefix):
            sha_hex = path[len(prefix) :].strip().lower()
            if not is_valid_sha256_hex(sha_hex):
                self._send_json(
                    400,
                    {"status": "error", "error": "sha256 must be 64 lowercase hex characters"},
                )
                return
            single_cap = min(self._srv.max_response_bytes, MAX_SINGLE_KV_BLOCK_BYTES)
            deadline_mono = time.monotonic() + max(1.0, self._srv.stream_timeout_ms / 1000.0)
            slot_mv: memoryview | None = None
            slot_mask = 0
            plen = 0
            # P1-16 (#546): Retain `_PY_STAGING_POOL_V2` slab lease through complete socket
            # transmission so N concurrent slow GETs NEVER copy 24+ MiB outside the 6 MiB slab!
            with self._srv.io_sem:
                try:
                    slot_mv, slot_mask, plen = self._srv.kv_store.read_one_block_into_lease(
                        sha_hex,
                        max_payload_bytes=single_cap,
                        deadline_mono=deadline_mono,
                    )
                    if slot_mv is None and self._srv.relay_url:
                        slot_mv, slot_mask, plen = self._relay_fetch_into_lease(
                            sha_hex, single_cap, deadline_mono
                        )
                    if slot_mv is None or plen <= 0:
                        self._send_json(404, {"status": "not_found", "sha256": sha_hex})
                        return
                    crc = zlib.crc32(slot_mv) & 0xFFFFFFFF
                    with self._srv.kv_store._stats_lock:
                        self._srv.kv_store.fetch_requests += 1
                        self._srv.kv_store.fetch_blocks_found += 1
                        self._srv.kv_store.fetch_bytes_sent += plen
                    self._send_leased_view(
                        200,
                        slot_mv,
                        plen,
                        deadline_mono=deadline_mono,
                        content_type="application/octet-stream",
                        extra_headers={
                            "X-Spark-KV-SHA256": sha_hex,
                            "X-Spark-KV-CRC32": f"{crc:08x}",
                            "X-Spark-KV-Bytes": str(plen),
                        },
                    )
                    self._srv.kv_store._sample_peak_rss_anon()
                except (TimeoutError, BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True
                finally:
                    _PY_STAGING_POOL_V2.release(slot_mv, slot_mask)
            return

        self._send_json(404, {"status": "error", "error": f"Unknown route {path}"})

    def _write_http_chunk(self, data: bytes) -> None:
        if not data:
            return
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        path = parsed.path.rstrip("/")
        if not self._check_auth():
            cl_hdr = self.headers.get("Content-Length", "0").strip()
            if cl_hdr.isdigit() and int(cl_hdr) <= MAX_JSON_BODY_BYTES:
                _ = self.rfile.read(int(cl_hdr))
            self._send_json(401, {"status": "error", "error": "Unauthorized"})
            return

        payload, code, err = self._read_json_body()
        if payload is None:
            self._send_json(code, {"status": "error", "error": err})
            return

        if path == "/v1/kv/blocks/has":
            keys_raw = payload.get("keys")
            if not isinstance(keys_raw, list):
                self._send_json(
                    400, {"status": "error", "error": "JSON object with 'keys' list required"}
                )
                return
            norm_keys = [str(k).strip().lower() for k in keys_raw[:MAX_HAS_KEYS]]
            local_present = self._srv.kv_store.has_keys(norm_keys)
            if not self._srv.relay_url:
                self._send_json(
                    200,
                    {
                        "present": local_present,
                        "requested": len(norm_keys),
                        "found": len(local_present),
                    },
                )
                return

            local_set = set(local_present)
            valid_unique = list(
                dict.fromkeys(k for k in norm_keys if is_valid_sha256_hex(k))
            )
            unresolved = [k for k in valid_unique if k not in local_set]
            relay_ok = True
            if unresolved:
                relay_hits, relay_ok = self._relay_has_batch(unresolved)
                local_set.update(relay_hits)
            merged_present = [k for k in valid_unique if k in local_set]
            if not relay_ok and not merged_present:
                self._send_json(
                    502,
                    {
                        "status": "error",
                        "error": "Upstream relay /has probe failed",
                        "relay_error": True,
                        "unconfirmed": True,
                    },
                )
                return
            resp_obj: dict[str, Any] = {
                "present": merged_present,
                "requested": len(norm_keys),
                "found": len(merged_present),
            }
            if not relay_ok:
                resp_obj["relay_error"] = True
                resp_obj["unconfirmed"] = True
            self._send_json(200, resp_obj)
            return

        if path == "/v1/kv/blocks/fetch-batch":
            if not self._srv.is_stream_batch_active():
                self._send_json(
                    404,
                    {
                        "status": "disabled",
                        "error": "POST /v1/kv/blocks/fetch-batch requires SPARK_V080_KVPEER_V2=1 or SPARK_V070_KVPEER_STREAM=1",
                    },
                )
                return
            keys_raw = payload.get("keys")
            if not isinstance(keys_raw, list):
                self._send_json(
                    400, {"status": "error", "error": "JSON object with 'keys' list required"}
                )
                return
            if len(keys_raw) > MAX_FETCH_BATCH_KEYS:
                self._send_json(
                    400,
                    {
                        "status": "error",
                        "error": f"Batch size {len(keys_raw)} exceeds maximum {MAX_FETCH_BATCH_KEYS} keys",
                    },
                )
                return
            norm_keys = [str(k).strip().lower() for k in keys_raw]
            if any(not is_valid_sha256_hex(k) for k in norm_keys):
                self._send_json(
                    400,
                    {"status": "error", "error": "All keys must be 64 lowercase hex characters"},
                )
                return
            unique_keys = list(dict.fromkeys(norm_keys))

            req_timeout_ms = self._srv.stream_timeout_ms
            hdr_dl = self.headers.get("X-Spark-Deadline-Ms", "").strip()
            if hdr_dl.isdigit():
                req_timeout_ms = max(50, min(self._srv.stream_timeout_ms, int(hdr_dl)))

            v2_on = self._srv.is_v2_active()
            wire_crc = negotiate_skvb_wire_crc(
                self.headers.get("X-Spark-Accept-SKVB-CRC"),
                v2_active=v2_on,
            )

            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Spark-KVPeer-Stream", "v0.8.0" if v2_on else "v0.7.0")
            self.send_header("X-Spark-SKVB-CRC", wire_crc)
            self.end_headers()
            self.wfile.flush()

            relay_cb = self._relay_fetch_into_lease if self._srv.relay_url else None
            with self._srv.io_sem:
                rc, _summary = self._srv.kv_store.stream_skvb_batch_to_socket(
                    self.connection,
                    unique_keys,
                    max_response_bytes=self._srv.max_response_bytes,
                    timeout_ms=req_timeout_ms,
                    http_chunked=True,
                    relay_fetcher=relay_cb,
                    use_v2=v2_on,
                    wire_crc_kind=wire_crc,
                    use_zerocopy=(v2_on and self._srv.is_zerocopy_active()),
                    use_nvme_qos=(v2_on and self._srv.is_nvme_qos_active()),
                )
            if rc != 0:
                self.close_connection = True
            return

        if path == "/v1/kv/blocks/fetch":
            keys_raw = payload.get("keys")
            if not isinstance(keys_raw, list):
                self._send_json(
                    400, {"status": "error", "error": "JSON object with 'keys' list required"}
                )
                return
            norm_keys = [str(k).strip().lower() for k in keys_raw[:MAX_FETCH_KEYS]]
            if any(not is_valid_sha256_hex(k) for k in norm_keys):
                self._send_json(
                    400,
                    {"status": "error", "error": "All keys must be 64 lowercase hex characters"},
                )
                return
            unique_keys = list(dict.fromkeys(norm_keys))
            qs = parse_qs(parsed.query)
            as_json = str((qs.get("format") or [""])[0]).lower() == "json"
            byte_budget = self._srv.max_response_bytes

            if as_json:
                found_keys: list[str] = []
                missing_keys: list[str] = []
                total_bytes = 0
                encoded_bytes = SKVB_HEADER_STRUCT.size
                truncated = False
                deadline_j = time.monotonic() + max(1.0, self._srv.stream_timeout_ms / 1000.0)
                with self._srv.io_sem:
                    for idx, hk in enumerate(unique_keys):
                        if encoded_bytes + SKVB_ITEM_STRUCT.size > byte_budget:
                            truncated = True
                            missing_keys.extend(unique_keys[idx:])
                            break
                        rem_b = min(
                            MAX_SINGLE_KV_BLOCK_BYTES,
                            byte_budget - encoded_bytes - SKVB_ITEM_STRUCT.size,
                        )
                        j_mv: memoryview | None = None
                        j_mask = 0
                        j_len = 0
                        try:
                            j_mv, j_mask, j_len = self._srv.kv_store.read_one_block_into_lease(
                                hk, max_payload_bytes=rem_b, deadline_mono=deadline_j
                            )
                            if j_mv is None and self._srv.relay_url:
                                j_mv, j_mask, j_len = self._relay_fetch_into_lease(
                                    hk, rem_b, deadline_j
                                )
                        finally:
                            _PY_STAGING_POOL_V2.release(j_mv, j_mask)
                        if j_len > 0:
                            needed = SKVB_ITEM_STRUCT.size + j_len
                            if encoded_bytes + needed > byte_budget:
                                truncated = True
                                missing_keys.extend(unique_keys[idx:])
                                break
                            encoded_bytes += needed
                            found_keys.append(hk)
                            total_bytes += j_len
                        else:
                            encoded_bytes += SKVB_ITEM_STRUCT.size
                            missing_keys.append(hk)
                self._send_json(
                    200,
                    {
                        "found": found_keys,
                        "missing": missing_keys,
                        "total_bytes": total_bytes,
                        "truncated_by_budget": truncated,
                    },
                )
                return

            max_items_by_hdr = max(
                0, (byte_budget - SKVB_HEADER_STRUCT.size) // SKVB_ITEM_STRUCT.size
            )
            emit_keys = unique_keys[:max_items_by_hdr]

            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Spark-SKVB-CRC", "ieee")
            self.end_headers()
            self.wfile.flush()

            deadline_f = time.monotonic() + max(1.0, self._srv.stream_timeout_ms / 1000.0)
            self._write_http_chunk(SKVB_HEADER_STRUCT.pack(SKVB_MAGIC, len(emit_keys)))
            self.wfile.flush()
            sent_found = 0
            sent_missing = 0
            sent_bytes = 0
            used_budget = SKVB_HEADER_STRUCT.size
            remaining_slots = len(emit_keys)

            with self._srv.io_sem:
                for hk in emit_keys:
                    remaining_slots -= 1
                    sha_raw = bytes.fromhex(hk)
                    reserved_tail = remaining_slots * SKVB_ITEM_STRUCT.size
                    f_mv: memoryview | None = None
                    f_mask = 0
                    f_len = 0
                    try:
                        if used_budget + SKVB_ITEM_STRUCT.size + reserved_tail <= byte_budget:
                            rem_b = min(
                                MAX_SINGLE_KV_BLOCK_BYTES,
                                byte_budget - used_budget - SKVB_ITEM_STRUCT.size - reserved_tail,
                            )
                            f_mv, f_mask, f_len = self._srv.kv_store.read_one_block_into_lease(
                                hk, max_payload_bytes=rem_b, deadline_mono=deadline_f
                            )
                            if f_mv is None and self._srv.relay_url:
                                f_mv, f_mask, f_len = self._relay_fetch_into_lease(
                                    hk, rem_b, deadline_f
                                )
                        if (
                            f_mv is not None
                            and f_len > 0
                            and used_budget + SKVB_ITEM_STRUCT.size + f_len + reserved_tail
                            <= byte_budget
                        ):
                            crc = zlib.crc32(f_mv) & 0xFFFFFFFF
                            item_hdr = SKVB_ITEM_STRUCT.pack(sha_raw, 1, crc, f_len)
                            if isinstance(self.connection, socket.socket):
                                _emit_http_chunk_views_deadline(
                                    self.connection, [item_hdr, f_mv], deadline_f
                                )
                            else:
                                self._write_http_chunk(item_hdr)
                                self._write_http_chunk(bytes(f_mv))
                                self.wfile.flush()
                            used_budget += SKVB_ITEM_STRUCT.size + f_len
                            sent_found += 1
                            sent_bytes += f_len
                        else:
                            self._write_http_chunk(SKVB_ITEM_STRUCT.pack(sha_raw, 0, 0, 0))
                            self.wfile.flush()
                            used_budget += SKVB_ITEM_STRUCT.size
                            sent_missing += 1
                    finally:
                        _PY_STAGING_POOL_V2.release(f_mv, f_mask)

            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            with self._srv.kv_store._stats_lock:
                self._srv.kv_store.fetch_requests += 1
                self._srv.kv_store.fetch_blocks_found += sent_found
                self._srv.kv_store.fetch_blocks_missing += sent_missing + (
                    len(unique_keys) - len(emit_keys)
                )
                self._srv.kv_store.fetch_bytes_sent += sent_bytes
            return

        self._send_json(404, {"status": "error", "error": f"Unknown route {path}"})


def build_synthetic_ds41_idx(
    ring_path: Path,
    *,
    num_entries: int,
    live_blocks: dict[int, bytes] | None = None,
    sorted_flag: bool = True,
) -> list[bytes]:
    """Write a valid ``DS41KVI1`` ``.idx`` + sample ``ring_path`` for offline qualification."""
    block_align = ODIRECT_ALIGN
    max_payload = max((len(v) for v in (live_blocks or {}).values()), default=ODIRECT_ALIGN)
    slot_len = ((max(ODIRECT_ALIGN, max_payload) + block_align - 1) // block_align) * block_align
    cap_bytes = max(slot_len * max(16, num_entries), 64 * 1024 * 1024)
    live = live_blocks or {}

    ring_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ring_path, "wb") as rfh:
        max_live_idx = max(live.keys(), default=0)
        rfh.truncate(max(slot_len * (max_live_idx + 2), slot_len * 4))
        for idx, payload in live.items():
            padded = payload + (b"\x00" * (slot_len - len(payload)))
            rfh.seek(idx * slot_len)
            rfh.write(padded)

    rec_sz = DS41_IDX_REC_STRUCT.size
    sampled_keys: list[bytes] = []

    def _make_rec_bytes(i: int) -> tuple[bytes, bytes]:
        b0 = (i * 256) // max(1, num_entries)
        key32 = struct.pack(">B3xI24s", b0 & 0xFF, i, b"\x5a" * 24)
        payload = live.get(i)
        if payload is not None:
            plen = len(payload)
            crc = crc32c_bytes(payload)
            off = i * slot_len
        else:
            plen = slot_len
            crc = 0
            off = (i * slot_len) % (cap_bytes - slot_len)
        return key32, DS41_IDX_REC_STRUCT.pack(
            key32, off, plen, slot_len, crc, 0, i + 1
        )

    idx_path = Path(f"{ring_path}.idx")
    chunk_n = 1024
    crc_state = 0xFFFFFFFF
    with open(idx_path, "wb") as ifh:
        ifh.write(b"\x00" * DS41_IDX_HDR_STRUCT.size)
        chunk_buf = bytearray()
        for i in range(num_entries):
            eff_i = i
            if not sorted_flag and num_entries >= 4:
                if i == 0:
                    eff_i = num_entries - 1
                elif i == num_entries - 1:
                    eff_i = 0
            key32, rec_b = _make_rec_bytes(eff_i)
            chunk_buf.extend(rec_b)
            if eff_i in live or eff_i in (0, num_entries // 2, num_entries - 1):
                sampled_keys.append(key32)
            if len(chunk_buf) >= chunk_n * rec_sz:
                crc_state = crc32c_update(crc_state, chunk_buf)
                ifh.write(chunk_buf)
                chunk_buf.clear()
        if chunk_buf:
            crc_state = crc32c_update(crc_state, chunk_buf)
            ifh.write(chunk_buf)
            chunk_buf.clear()

        table_crc = ((~crc_state) & 0xFFFFFFFF) if num_entries > 0 else 0
        reserved = b"\x01" + (b"\x00" * 7) if sorted_flag else (b"\x00" * 8)
        hdr_zero = DS41_IDX_HDR_STRUCT.pack(
            DS41_IDX_MAGIC,
            DS41_IDX_VERSION,
            block_align,
            cap_bytes,
            0,
            1,
            num_entries,
            table_crc,
            0,
            reserved,
        )
        hdr_crc = crc32c_bytes(hdr_zero)
        hdr_final = DS41_IDX_HDR_STRUCT.pack(
            DS41_IDX_MAGIC,
            DS41_IDX_VERSION,
            block_align,
            cap_bytes,
            0,
            1,
            num_entries,
            table_crc,
            hdr_crc,
            reserved,
        )
        ifh.seek(0)
        ifh.write(hdr_final)
    return sampled_keys


def run_offline_self_test(*, num_entries: int = 260_000) -> dict[str, Any]:
    """Offline 260K-entry ``mmap`` + 4-stripe negotiated CRC32C & legacy IEEE check."""
    with tempfile.TemporaryDirectory(prefix="kvpeer_v080_selftest_") as tmp:
        ring_path = Path(tmp) / "kv_ring.bin"
        live_blocks = {
            i: f"KV080_BLK_{i:02d}_".encode("ascii") + (bytes([(i + 33) & 0xFF]) * 4083)
            for i in range(16)
        }
        sampled = build_synthetic_ds41_idx(
            ring_path,
            num_entries=num_entries,
            live_blocks=live_blocks,
            sorted_flag=True,
        )

        tracemalloc.start()
        store = ZeroDictKVPeerStoreV080(ring_path=str(ring_path), prefer_c_lib=True)
        srv = _ThreadedKVPeerServer(
            ("127.0.0.1", 0),
            _KVPeerRequestHandler,
            store=store,
            api_key="selftest-v080",
            enable_stream_batch=True,
            enable_v2=True,
            enable_zerocopy=False,
        )
        port = int(srv.server_address[1])
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # 1. Negotiated CRC32C 4-stripe parallel fetch-batch
            live_sample = sampled[:16]
            stripe_errs: list[str] = []

            def _run_stripe(s_idx: int, want_crc32c: bool) -> None:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                try:
                    sub = [k.hex() for k in live_sample[s_idx * 4 : (s_idx + 1) * 4]] + ["f" * 64]
                    hdrs = {
                        "Content-Type": "application/json",
                        "Authorization": "Bearer selftest-v080",
                    }
                    if want_crc32c:
                        hdrs["X-Spark-Accept-SKVB-CRC"] = "crc32c,ieee"
                    c.request("POST", "/v1/kv/blocks/fetch-batch", body=json.dumps({"keys": sub}), headers=hdrs)
                    resp = c.getresponse()
                    raw = resp.read()
                    got_kind = (resp.getheader("X-Spark-SKVB-CRC") or "").lower()
                    exp_kind = "crc32c" if want_crc32c else "ieee"
                    if resp.status != 200 or got_kind != exp_kind:
                        stripe_errs.append(f"status={resp.status} crc_hdr={got_kind} != {exp_kind}")
                        return
                    magic, cnt = SKVB_HEADER_STRUCT.unpack_from(raw, 0)
                    if magic != SKVB_MAGIC or cnt != 5:
                        stripe_errs.append(f"bad header {magic!r} {cnt}")
                        return
                    pos = SKVB_HEADER_STRUCT.size
                    found_n = 0
                    for _ in range(cnt):
                        _s, fnd, crc, plen = SKVB_ITEM_STRUCT.unpack_from(raw, pos)
                        pos += SKVB_ITEM_STRUCT.size
                        if fnd:
                            blob = raw[pos : pos + plen]
                            pos += plen
                            calc = crc32c_bytes(blob, c_lib=store._c_lib) if want_crc32c else (zlib.crc32(blob) & 0xFFFFFFFF)
                            if calc != crc:
                                stripe_errs.append(f"CRC mismatch kind={exp_kind}")
                                return
                            found_n += 1
                    if found_n != 4:
                        stripe_errs.append(f"expected 4 hits, got {found_n}")
                finally:
                    c.close()

            threads = [
                threading.Thread(target=_run_stripe, args=(si, si % 2 == 0))
                for si in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            if stripe_errs:
                raise AssertionError(f"4-stripe self-test errors: {stripe_errs}")

            cur_mem, peak_mem = tracemalloc.get_traced_memory()
            py_heap_mib = round(cur_mem / (1024.0 * 1024.0), 3)
            py_peak_mib = round(peak_mem / (1024.0 * 1024.0), 3)
            if py_heap_mib > 10.0:
                raise AssertionError(f"Zero-dict Python heap delta {py_heap_mib} MiB > 10 MiB")
            st = store.stats_dict()
            if st["v2_crc32c_streams"] < 2 or st["v2_ieee_streams"] < 2:
                raise AssertionError(f"Expected both crc32c & ieee streams in stats: {st}")
            return {
                "status": "ok",
                "version": KVPEER_VERSION,
                "backend": store.backend_name,
                "entries": num_entries,
                "py_heap_mib": py_heap_mib,
                "py_peak_mib": py_peak_mib,
                "rss_mib": st["rss_mib"],
                "v2_crc32c_streams": st["v2_crc32c_streams"],
                "v2_ieee_streams": st["v2_ieee_streams"],
            }
        finally:
            tracemalloc.stop()
            srv.shutdown()
            srv.server_close()
            store.close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="v0.8.0 High-Throughput 6 MiB Multi-Stripe L2 KV Peer Server (<25 MiB RSS)"
    )
    p.add_argument(
        "--ring",
        "--ring-path",
        dest="ring_path",
        default=(
            os.environ.get("SPARK_KV_NVME_RING_PATH", "").strip()
            or os.environ.get("SPARK_NVME_KV_RING_PATH", "").strip()
            or "/var/cache/deepseek-kv/kv_ring.bin"
        ),
        help="Path to local NVMe KV ring file (<ring>.idx is mmap-indexed read-only)",
    )
    p.add_argument(
        "--port-file",
        default="",
        help="Optional path to write bound listening TCP port once server socket is ready",
    )
    p.add_argument(
        "--shared-dir",
        default=os.environ.get("SPARK_KV_SHARED_DIR", ""),
        help="Optional L3 SKV3 shared blocks directory",
    )
    p.add_argument(
        "--host",
        default=os.environ.get("SPARK_KV_PEER_HOST", "0.0.0.0"),
        help="Bind host / high-speed fabric interface IP (default: 0.0.0.0)",
    )
    p.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SPARK_KV_PEER_PORT", "8009")),
        help="Bind TCP port (default: 8009)",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("SPARK_KV_PEER_API_KEY", ""),
        help="Optional Bearer token required on /v1/kv/* routes",
    )
    p.add_argument(
        "--max-response-mib",
        type=int,
        default=128,
        help="Maximum response payload per /fetch or /fetch-batch in MiB (default: 128)",
    )
    p.add_argument(
        "--max-concurrency",
        type=int,
        default=int(os.environ.get("SPARK_KV_PEER_MAX_CONCURRENCY", "16")),
        help="Maximum concurrent ring disk/stream tasks (default: 16)",
    )
    p.add_argument(
        "--stream-timeout-ms",
        type=int,
        default=int(os.environ.get("SPARK_KV_PEER_STREAM_TIMEOUT_MS", str(DEFAULT_STREAM_TIMEOUT_MS))),
        help="Hard socket deadline per /fetch-batch stream in ms (default: 10000)",
    )
    p.add_argument(
        "--enable-stream-batch",
        action="store_true",
        default=None,
        help="Explicitly enable POST /v1/kv/blocks/fetch-batch",
    )
    p.add_argument(
        "--enable-v2",
        action="store_true",
        default=None,
        help="Explicitly enable v0.8.0 6 MiB io_uring QD8 + CRC32C streamer",
    )
    p.add_argument(
        "--enable-zerocopy",
        action="store_true",
        default=None,
        help="Explicitly enable MSG_ZEROCOPY completion-fenced sends",
    )
    p.add_argument(
        "--relay-url",
        default=os.environ.get("SPARK_KV_PEER_RELAY_URL", ""),
        help="Optional upstream peer URL for unresolved /has or /fetch keys",
    )
    p.add_argument(
        "--no-c-lib",
        action="store_true",
        help="Force pure-Python 6 MiB mmap reader even if libkv_nvme_store.so is built",
    )
    p.add_argument(
        "--offline-self-test",
        action="store_true",
        help="Run offline 260K-entry zero-dict mmap + 4-stripe CRC32C self-test and exit",
    )
    p.add_argument(
        "--serve",
        action="store_true",
        default=True,
        help="Start HTTP/1.1 keep-alive peer server (default)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    if args.offline_self_test:
        res = run_offline_self_test()
        print(json.dumps(res, indent=2))
        return 0

    store = ZeroDictKVPeerStoreV080(
        ring_path=args.ring_path,
        shared_dir=args.shared_dir,
        prefer_c_lib=not args.no_c_lib,
    )
    srv = _ThreadedKVPeerServer(
        (args.host, int(args.port)),
        _KVPeerRequestHandler,
        store=store,
        api_key=args.api_key,
        max_response_bytes=max(1, int(args.max_response_mib)) * 1024 * 1024,
        max_concurrency=args.max_concurrency,
        relay_url=args.relay_url,
        enable_stream_batch=args.enable_stream_batch,
        enable_v2=args.enable_v2,
        enable_zerocopy=args.enable_zerocopy,
        stream_timeout_ms=args.stream_timeout_ms,
    )
    bound_port = int(srv.server_address[1])
    if args.port_file:
        pf = Path(args.port_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(f"{bound_port}\n", encoding="utf-8")
    logger.info(
        "kvpeer_v080 listening on %s:%d (backend=%s, entries=%d, v2=%s, zerocopy=%s, rss=%.2f MiB)",
        args.host,
        bound_port,
        store.backend_name,
        store.entry_count(),
        srv.is_v2_active(),
        srv.is_zerocopy_active(),
        _current_rss_mib(),
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
