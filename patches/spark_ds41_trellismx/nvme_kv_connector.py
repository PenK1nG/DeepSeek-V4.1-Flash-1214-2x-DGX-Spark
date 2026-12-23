# SPDX-License-Identifier: Apache-2.0
"""Persistent PCIe Gen5 NVMe 500K KV Cache Connector for DeepSeek-V4.1-Flash-1214.

Architecture:
    Bridges vLLM v0.35.0's HMA-aware ``OffloadingConnector`` (``SupportsHMA``)
    directly to ``csrc/kv_nvme_store`` (``libkv_nvme_store.so``, raw Linux
    ``io_uring`` + ``O_DIRECT`` + GB10 UMA zero-copy / pinned-bounce ring store)
    via two clean registration points:
      1. ``SparkNVMeOffloadingSpec`` registered in ``OffloadingSpecFactory`` as
         ``spec_name="SparkNVMeOffloadingSpec"`` (recommended: zero ext4 file
         churn, in-memory SHA-256 ring index persisted across restarts, and
         multi-segment coalesced ``submit_write_vbatch`` / ``submit_read_vbatch``
         packing each 8-segment 256-token DSA block into ONE 56x4K ``O_DIRECT`` I/O!).
      2. ``SparkIOUringFSWorker`` registered in ``FSWorkerFactory`` as
         ``fs_backend="spark_io_uring"`` for drop-in compatibility with stock
         ``FSOffloadingSpec``.

Verified DeepSeek-V4.1-Flash-1214 Packed DSA KV Geometry (block_size=256, TP-replicated):
    - Group A — MLA Compressed KV (L02, L08, L14; ratio=2, 288 B/state):
        3 layers * 128 * 288 B = 110,592 B/block  (27 * 4 KiB, exact 4K aligned)
    - Group B — MLA Full KV (L20; ratio=1, 288 B/state):
        1 layer  * 256 * 288 B =  73,728 B/block  (18 * 4 KiB, exact 4K aligned)
    - Group C — Indexer K ratio=2 (L02, L08, L14; 68 B/state):
        3 layers * 128 *  68 B =  26,112 B/block  (8,704 B/layer)
    - Group D — Indexer K ratio=1 (L20; 68 B/state):
        1 layer  * 256 *  68 B =  17,408 B/block
    - Group E — SWA Tail (L00..L39 + mtp.0..2 = 43 layers; window=128, 528 B/state):
        43 layers * 256 * 528 B = 5,812,224 B/block (only trailing 1 block live)

    Total full-attention KV per 256-token block = 227,840 B (890.0 B/token).
    One complete 524,288-token (2,048-block) workspace = 445.0 MiB (+5.54 MiB SWA
    tail = 450.5 MiB total) -> ~45 ms NVMe restore at 10 GiB/s PCIe Gen5!

Multi-Process Safety Invariant (Head TP0 + Scheduler on Same Node):
    On the head node, vLLM's Scheduler (EngineCore) and Worker_TP0 execute in
    separate processes.  Only the Worker opens the ``KVNVMeStore`` ring file
    read-write; the Scheduler's ``SparkNVMeOffloadingManager`` reads the
    persisted key manifest on startup (read-only) and tracks newly stored keys
    in memory via ``prepare_store`` / ``complete_store``, eliminating any ring
    write-cursor race while keeping lookup latency < 1 us.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import hashlib
import http.client
import json
import logging
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import struct
import threading
import time
from typing import Any
from urllib.parse import urlsplit
import zlib

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exact verified DeepSeek-V4.1-Flash-1214 DSA KV Cache Block Geometry
# ---------------------------------------------------------------------------
DS41_KV_BLOCK_SIZE: int = 256
DS41_KV_ODIRECT_ALIGN: int = 4096

DS41_KV_BLOCK_SCHEMA: dict[str, dict[str, Any]] = {
    "mla_compressed_ratio2": {
        "layer_ids": (2, 8, 14),
        "num_layers": 3,
        "tokens_per_state": 2,
        "state_content_bytes": 288,
        "bytes_per_block_per_layer": 36_864,  # 128 * 288 (9 * 4096)
        "total_bytes_per_block": 110_592,
        "prefix_cacheable": True,
        "tp_replicated": True,
    },
    "mla_full_ratio1": {
        "layer_ids": (20,),
        "num_layers": 1,
        "tokens_per_state": 1,
        "state_content_bytes": 288,
        "bytes_per_block_per_layer": 73_728,  # 256 * 288 (18 * 4096)
        "total_bytes_per_block": 73_728,
        "prefix_cacheable": True,
        "tp_replicated": True,
    },
    "indexer_compressed_ratio2": {
        "layer_ids": (2, 8, 14),
        "num_layers": 3,
        "tokens_per_state": 2,
        "state_content_bytes": 68,
        "bytes_per_block_per_layer": 8_704,  # 128 * 68
        "total_bytes_per_block": 26_112,
        "prefix_cacheable": True,
        "tp_replicated": True,
    },
    "indexer_full_ratio1": {
        "layer_ids": (20,),
        "num_layers": 1,
        "tokens_per_state": 1,
        "state_content_bytes": 68,
        "bytes_per_block_per_layer": 17_408,  # 256 * 68
        "total_bytes_per_block": 17_408,
        "prefix_cacheable": True,
        "tp_replicated": True,
    },
    "swa_tail_window128": {
        "layer_ids": tuple(range(43)),  # 40 backbone + 3 MTP draft
        "num_layers": 43,
        "tokens_per_state": 1,
        "state_content_bytes": 528,
        "bytes_per_block_per_layer": 135_168,  # 256 * 528 (33 * 4096)
        "total_bytes_per_block": 5_812_224,
        "sliding_window": 128,
        "prefix_cacheable": True,
        "tp_replicated": True,
    },
}

DS41_FULL_ATTN_BYTES_PER_BLOCK: int = (
    DS41_KV_BLOCK_SCHEMA["mla_compressed_ratio2"]["total_bytes_per_block"]
    + DS41_KV_BLOCK_SCHEMA["mla_full_ratio1"]["total_bytes_per_block"]
    + DS41_KV_BLOCK_SCHEMA["indexer_compressed_ratio2"]["total_bytes_per_block"]
    + DS41_KV_BLOCK_SCHEMA["indexer_full_ratio1"]["total_bytes_per_block"]
)  # 227,840 B (890.0 B/token)

DS41_FULL_ATTN_ALIGNED_BLOCK_BYTES: int = (
    (DS41_FULL_ATTN_BYTES_PER_BLOCK + DS41_KV_ODIRECT_ALIGN - 1)
    // DS41_KV_ODIRECT_ALIGN
) * DS41_KV_ODIRECT_ALIGN  # 229,376 B (56 * 4096)

DS41_512K_FULL_ATTN_BYTES: int = (524_288 // DS41_KV_BLOCK_SIZE) * DS41_FULL_ATTN_BYTES_PER_BLOCK
DS41_512K_TOTAL_WITH_SWA_BYTES: int = (
    DS41_512K_FULL_ATTN_BYTES
    + DS41_KV_BLOCK_SCHEMA["swa_tail_window128"]["total_bytes_per_block"]
)

_HOOK_INSTALLED: bool = False

# Prometheus metric names exposed through vLLM's OffloadingConnector stats bridge
SPARK_NVME_METRIC_HITS: str = "vllm:spark_nvme_kv_hits"
SPARK_NVME_METRIC_MISSES: str = "vllm:spark_nvme_kv_misses"
SPARK_NVME_METRIC_STORES: str = "vllm:spark_nvme_kv_stores"
SPARK_NVME_METRIC_EVICTIONS: str = "vllm:spark_nvme_kv_evictions"
SPARK_NVME_METRIC_RESIDENT_BLOCKS: str = "vllm:spark_nvme_kv_resident_blocks"

_ACTIVE_MANAGERS: list[Any] = []
_ACTIVE_WORKERS: list[Any] = []
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
SKV3_MAGIC: bytes = b"SKV3"
SKV3_HEADER_STRUCT = struct.Struct("<4sIII")  # magic, version, payload_len, crc32
SKVB_MAGIC: bytes = b"SKVB"
SKVB_HEADER_STRUCT = struct.Struct("<4sI")  # magic, item_count
SKVB_ITEM_STRUCT = struct.Struct("<32sBII")  # sha_raw, found(0/1), crc32, payload_len
MAX_KV_PEER_FETCH_KEYS: int = 256
MAX_KV_PEER_HAS_KEYS: int = 256
MAX_KV_PEER_HAS_SERVER_KEYS: int = 1024
DEFAULT_KV_PEER_FETCH_BATCH_KEYS: int = 64
DEFAULT_KV_PEER_FETCH_TARGET_BYTES: int = 16 * 1024 * 1024
MAX_KV_PEER_RESPONSE_BYTES: int = 128 * 1024 * 1024
_DS41_IDX_MAGIC: bytes = b"DS41KVI1"
_DS41_IDX_VERSION: int = 1
_DS41_IDX_HDR_STRUCT = struct.Struct("<8sIIQQQQII8s")
_DS41_IDX_REC_STRUCT = struct.Struct("<32sQIIIIQ")


def _crc32c_pure_py(data: bytes | memoryview) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return (~crc) & 0xFFFFFFFF


def _crc32c_verify_bytes(data: bytes | memoryview) -> int:
    """Compute Castagnoli CRC32C via ``csrc.kv_nvme_store._crc32c_fast`` or pure Python."""
    for mod_name in ("csrc.kv_nvme_store", "kv_nvme_store"):
        try:
            mod = __import__(mod_name, fromlist=["_crc32c_fast"])
            fn = getattr(mod, "_crc32c_fast", None)
            if callable(fn):
                return int(fn(data))
        except Exception:
            continue
    return _crc32c_pure_py(data)


class _ReadOnlyRingIndexCache:
    """Cross-process, lock-free cached reader for local ``DS41KVI1`` ``.idx`` & ``.idx.json`` rings.

    Enables Topology A (``SPARK_KV_PEER_URLS`` without ``SPARK_KV_SHARED_DIR``) inside vLLM v1's
    separate ``APIServer`` OS process AND with native ``libkv_nvme_store.so`` workers. Every
    block read performs post-``pread`` CRC32C/CRC32 verification so concurrent ring wraps return
    ``None`` cleanly and never serve torn bytes.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # idx_path_str -> (mtime_ns, size, {sha_hex: (offset, payload_len, crc, crc_kind)})
        self._cache: dict[str, tuple[int, int, dict[str, tuple[int, int, int, str]]]] = {}

    def _load_binary_idx(
        self, idx_path: Path
    ) -> dict[str, tuple[int, int, int, str]] | None:
        try:
            raw = idx_path.read_bytes()
        except OSError:
            return None
        if len(raw) < _DS41_IDX_HDR_STRUCT.size:
            return None
        (
            magic,
            version,
            _block_align,
            _capacity_bytes,
            _write_cursor,
            _generation,
            num_entries,
            table_crc,
            header_crc,
            _reserved,
        ) = _DS41_IDX_HDR_STRUCT.unpack_from(raw, 0)
        if magic != _DS41_IDX_MAGIC or version != _DS41_IDX_VERSION:
            return None
        hdr_zeroed = bytearray(raw[: _DS41_IDX_HDR_STRUCT.size])
        struct.pack_into("<I", hdr_zeroed, 52, 0)
        if _crc32c_verify_bytes(hdr_zeroed) != header_crc:
            return None
        table = memoryview(raw)[_DS41_IDX_HDR_STRUCT.size :]
        if len(table) != num_entries * _DS41_IDX_REC_STRUCT.size:
            return None
        if num_entries > 0 and _crc32c_verify_bytes(table) != table_crc:
            return None
        entries: dict[str, tuple[int, int, int, str]] = {}
        rec_sz = _DS41_IDX_REC_STRUCT.size
        for i in range(num_entries):
            key_raw, offset, payload_bytes, _aligned_bytes, rec_crc, _flags, _lru_seq = (
                _DS41_IDX_REC_STRUCT.unpack_from(table, i * rec_sz)
            )
            entries[bytes(key_raw).hex()] = (
                int(offset),
                int(payload_bytes),
                int(rec_crc),
                "crc32c",
            )
        return entries

    def _load_json_idx(
        self, idx_path: Path
    ) -> dict[str, tuple[int, int, int, str]] | None:
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        raw_entries = data.get("entries") if isinstance(data, dict) else None
        if not isinstance(raw_entries, list):
            return None
        entries: dict[str, tuple[int, int, int, str]] = {}
        for item in raw_entries:
            if not isinstance(item, list) or len(item) != 2:
                continue
            k_hex, rec = item
            if not isinstance(k_hex, str) or not isinstance(rec, list) or len(rec) < 4:
                continue
            entries[k_hex.lower()] = (int(rec[0]), int(rec[1]), int(rec[3]), "crc32")
        return entries

    def get_entries(self, ring_path: str) -> dict[str, tuple[int, int, int, str]]:
        if not ring_path:
            return {}
        for suffix, is_bin in ((".idx", True), (".idx.json", False)):
            idx_path = Path(f"{ring_path}{suffix}")
            try:
                st = idx_path.stat()
            except OSError:
                continue
            sig = (int(st.st_mtime_ns), int(st.st_size))
            key_s = str(idx_path)
            with self._lock:
                cached = self._cache.get(key_s)
                if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
                    return cached[2]
            parsed = self._load_binary_idx(idx_path) if is_bin else self._load_json_idx(idx_path)
            if parsed is not None:
                with self._lock:
                    if len(self._cache) > 16:
                        self._cache.clear()
                    self._cache[key_s] = (sig[0], sig[1], parsed)
                return parsed
        return {}

    def read_block(self, ring_path: str, sha_hex: str) -> bytes | None:
        if not ring_path or not is_valid_sha256_hex(sha_hex):
            return None
        entries = self.get_entries(ring_path)
        rec = entries.get(sha_hex)
        if rec is None:
            return None
        offset, payload_len, expected_crc, crc_kind = rec
        if payload_len <= 0 or offset < 0:
            return None
        fd = -1
        try:
            fd = os.open(str(ring_path), os.O_RDONLY)
            blob = os.pread(fd, payload_len, offset)
        except OSError:
            return None
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if len(blob) != payload_len:
            return None
        actual_crc = (
            _crc32c_verify_bytes(blob)
            if crc_kind == "crc32c"
            else (zlib.crc32(blob) & 0xFFFFFFFF)
        )
        if actual_crc != expected_crc:
            # Concurrent ring wrap or corruption -> fail closed cleanly!
            return None
        return blob


_RO_RING_CACHE = _ReadOnlyRingIndexCache()


def _resolve_local_ring_path(ring_path: str | None = None) -> str:
    if ring_path is not None:
        return str(ring_path).strip()
    return os.environ.get("SPARK_NVME_KV_RING_PATH", "/var/cache/deepseek-kv/kv_ring.bin").strip()


def is_valid_sha256_hex(value: Any) -> bool:
    """Return True strictly for lowercase 64-hex-char SHA-256 keys (path-traversal proof)."""
    return isinstance(value, str) and bool(_SHA256_HEX_RE.match(value))


def encode_skv3_block(payload: bytes) -> bytes:
    """Wrap raw KV block bytes in the verified ``SKV3`` L3 disk envelope."""
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return SKV3_HEADER_STRUCT.pack(SKV3_MAGIC, 1, len(payload), crc) + payload


def decode_skv3_block(raw: bytes, *, verify_crc: bool = True) -> bytes | None:
    """Validate and unwrap an ``SKV3`` L3 disk block, returning ``None`` on corruption."""
    if len(raw) < SKV3_HEADER_STRUCT.size:
        return None
    magic, version, plen, expected_crc = SKV3_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != SKV3_MAGIC or version != 1:
        return None
    payload = raw[SKV3_HEADER_STRUCT.size :]
    if len(payload) != plen:
        return None
    if verify_crc and (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
        return None
    return payload


def encode_skvb_batch(items: list[tuple[bytes, bytes | None]]) -> bytes:
    """Encode a binary ``SKVB`` peer-fetch response for zero-base64 200GbE transfer."""
    parts: list[bytes] = [SKVB_HEADER_STRUCT.pack(SKVB_MAGIC, len(items))]
    for sha_raw, payload in items:
        if len(sha_raw) != 32:
            raise ValueError("sha_raw must be 32 bytes")
        if payload is None:
            parts.append(SKVB_ITEM_STRUCT.pack(sha_raw, 0, 0, 0))
        else:
            crc = zlib.crc32(payload) & 0xFFFFFFFF
            parts.append(SKVB_ITEM_STRUCT.pack(sha_raw, 1, crc, len(payload)))
            parts.append(payload)
    return b"".join(parts)


def decode_skvb_batch(
    raw: bytes, *, verify_crc: bool = True
) -> tuple[dict[bytes, bytes], int]:
    """Decode an ``SKVB`` binary response -> ``({sha_raw: payload}, crc_errors)``."""
    if len(raw) < SKVB_HEADER_STRUCT.size:
        return {}, 0
    magic, count = SKVB_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != SKVB_MAGIC or count > MAX_KV_PEER_FETCH_KEYS * 2:
        return {}, 0
    pos = SKVB_HEADER_STRUCT.size
    out: dict[bytes, bytes] = {}
    crc_errors = 0
    for _ in range(count):
        if pos + SKVB_ITEM_STRUCT.size > len(raw):
            break
        sha_raw, found, expected_crc, plen = SKVB_ITEM_STRUCT.unpack_from(raw, pos)
        pos += SKVB_ITEM_STRUCT.size
        if found == 0:
            continue
        if pos + plen > len(raw):
            crc_errors += 1
            break
        payload = raw[pos : pos + plen]
        pos += plen
        if verify_crc and (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
            crc_errors += 1
            continue
        out[sha_raw] = payload
    return out, crc_errors


_CUDART_LIB: Any = None
_CUDART_CHECKED: bool = False
_CUDART_LOCK = threading.Lock()
_CUDA_MEMCPY_DEFAULT: int = 4


def _get_cudart() -> Any:
    """Thread-safe double-checked loader for ``libcudart`` (never exposes partial init).

    Returns ``None`` on CPU-only hosts/containers where ``cudaGetDeviceCount``
    reports no CUDA driver/device (so host-pointer tests & CPU-only tools work
    cleanly), and returns the loaded ``libcudart`` handle whenever a GPU device
    is present (in which case ``cudaMemcpy`` errors always fail closed).
    """
    global _CUDART_LIB, _CUDART_CHECKED
    if _CUDART_CHECKED:
        return _CUDART_LIB
    with _CUDART_LOCK:
        if _CUDART_CHECKED:
            return _CUDART_LIB
        loaded = None
        for lib_name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
            try:
                lib = ctypes.CDLL(lib_name)
                lib.cudaMemcpy.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                ]
                lib.cudaMemcpy.restype = ctypes.c_int
                get_dev_cnt = getattr(lib, "cudaGetDeviceCount", None)
                if get_dev_cnt is not None:
                    try:
                        get_dev_cnt.argtypes = [ctypes.POINTER(ctypes.c_int)]
                        get_dev_cnt.restype = ctypes.c_int
                        dev_count = ctypes.c_int(0)
                        rc = int(get_dev_cnt(ctypes.byref(dev_count)))
                        if rc != 0 or dev_count.value <= 0:
                            loaded = None
                            break
                    except (TypeError, ValueError):
                        # Mocked CDLL in unit tests without real ctypes funcptr
                        pass
                loaded = lib
                break
            except OSError:
                continue
        _CUDART_LIB = loaded
        _CUDART_CHECKED = True
        return loaded


def _copy_segments_to_bytes(
    segments: list[tuple[int, int]], *, allow_host_fallback: bool = True
) -> bytes | None:
    """Copy multi-segment KV block (host or CUDA UMA/device ptrs) into contiguous bytes.

    Fail-closed safety invariant: once ``libcudart`` is available, a non-zero
    ``cudaMemcpy`` error MUST return ``None`` rather than falling back to CPU
    ``ctypes.string_at`` (which would dereference CUDA device pointers and crash).
    """
    total = sum(int(sz) for _, sz in segments)
    if total <= 0:
        return b""
    cudart = _get_cudart()
    if cudart is not None:
        buf = (ctypes.c_ubyte * total)()
        base_dst = ctypes.addressof(buf)
        pos = 0
        for ptr, sz in segments:
            sz_i = int(sz)
            if sz_i <= 0:
                continue
            rc = cudart.cudaMemcpy(
                ctypes.c_void_p(base_dst + pos),
                ctypes.c_void_p(int(ptr)),
                ctypes.c_size_t(sz_i),
                ctypes.c_int(_CUDA_MEMCPY_DEFAULT),
            )
            if rc != 0:
                logger.error(
                    "cudaMemcpy D2H/default failed (rc=%d, ptr=0x%x, bytes=%d); refusing host deref fallback",
                    int(rc),
                    int(ptr),
                    sz_i,
                )
                return None
            pos += sz_i
        return bytes(buf)
    if not allow_host_fallback:
        return None
    return b"".join(ctypes.string_at(int(ptr), int(sz)) for ptr, sz in segments if int(sz) > 0)


def _copy_bytes_to_segments(
    blob: bytes, segments: list[tuple[int, int]], *, allow_host_fallback: bool = True
) -> bool:
    """Scatter contiguous bytes back into multi-segment KV pointers (host or CUDA).

    Fail-closed safety invariant: once ``libcudart`` is available, a non-zero
    ``cudaMemcpy`` error MUST return ``False`` rather than falling back to CPU
    ``ctypes.memmove`` (which would dereference CUDA device pointers and crash).
    """
    total = sum(int(sz) for _, sz in segments)
    if len(blob) != total:
        return False
    if total == 0:
        return True
    cudart = _get_cudart()
    if cudart is not None:
        src_buf = (ctypes.c_ubyte * total).from_buffer_copy(blob)
        base_src = ctypes.addressof(src_buf)
        pos = 0
        for ptr, sz in segments:
            sz_i = int(sz)
            if sz_i <= 0:
                continue
            rc = cudart.cudaMemcpy(
                ctypes.c_void_p(int(ptr)),
                ctypes.c_void_p(base_src + pos),
                ctypes.c_size_t(sz_i),
                ctypes.c_int(_CUDA_MEMCPY_DEFAULT),
            )
            if rc != 0:
                logger.error(
                    "cudaMemcpy H2D/default failed (rc=%d, ptr=0x%x, bytes=%d); refusing host memmove fallback",
                    int(rc),
                    int(ptr),
                    sz_i,
                )
                return False
            pos += sz_i
        return True
    if not allow_host_fallback:
        return False
    pos = 0
    for ptr, sz in segments:
        sz_i = int(sz)
        if sz_i > 0:
            ctypes.memmove(int(ptr), blob[pos : pos + sz_i], sz_i)
            pos += sz_i
    return True


def _parse_peer_urls(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",")]
    elif isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for url in items:
        if not url:
            continue
        if not (url.startswith("http://") or url.startswith("https://")):
            continue
        clean = url.rstrip("/")
        if clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


class _PeerHttpPool:
    """Thread-safe HTTP/1.1 keep-alive connection pool for one peer base URL.

    Automatically reuses TCP connections with ``TCP_NODELAY`` when the peer
    speaks HTTP/1.1 keep-alive, and gracefully closes/reopens when talking to
    legacy HTTP/1.0 peers or after an idle peer closes a socket.
    """

    def __init__(self, base_url: str, *, timeout_s: float = 2.0, max_conns: int = 4) -> None:
        parsed = urlsplit(base_url)
        self.scheme = parsed.scheme.lower()
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout_s = max(0.2, float(timeout_s))
        self._pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(
            maxsize=max(1, int(max_conns))
        )

    def _new_conn(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout_s
            )
        else:
            conn = http.client.HTTPConnection(
                self.host, self.port, timeout=self.timeout_s
            )
        return conn

    def _enable_nodelay(self, conn: http.client.HTTPConnection) -> None:
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

    def _acquire(self) -> tuple[http.client.HTTPConnection, bool]:
        try:
            return self._pool.get_nowait(), True
        except queue.Empty:
            return self._new_conn(), False

    def _release(self, conn: http.client.HTTPConnection, reusable: bool) -> None:
        if reusable:
            try:
                self._pool.put_nowait(conn)
                return
            except queue.Full:
                pass
        try:
            conn.close()
        except Exception:
            pass

    def post(
        self,
        path: str,
        body: bytes,
        headers: dict[str, str],
        *,
        max_response_bytes: int,
    ) -> tuple[int, bytes]:
        full_path = f"{self.base_path}{path}"
        req_headers = dict(headers)
        req_headers["Content-Length"] = str(len(body))
        req_headers.setdefault("Connection", "keep-alive")

        for attempt in range(2):
            conn, from_pool = self._acquire()
            reusable = False
            try:
                if conn.sock is None:
                    conn.connect()
                    self._enable_nodelay(conn)
                conn.request("POST", full_path, body=body, headers=req_headers)
                resp = conn.getresponse()
                status = int(resp.status)
                data = resp.read(max_response_bytes + 1)
                truncated = len(data) > max_response_bytes
                if truncated:
                    data = data[:max_response_bytes]
                # Only reuse connection when HTTP/1.1 keep-alive AND full response was drained
                conn_hdr = (resp.getheader("Connection") or "").lower()
                has_len_or_chunked = (
                    resp.getheader("Content-Length") is not None
                    or "chunked" in (resp.getheader("Transfer-Encoding") or "").lower()
                )
                reusable = (
                    not truncated
                    and not getattr(resp, "will_close", True)
                    and resp.version == 11
                    and "close" not in conn_hdr
                    and has_len_or_chunked
                )
                self._release(conn, reusable)
                if not (200 <= status < 300):
                    raise OSError(f"HTTP {status} from {self.host}:{self.port}{full_path}")
                return status, data
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.CannotSendRequest,
                BrokenPipeError,
                ConnectionResetError,
            ):
                self._release(conn, False)
                if from_pool and attempt == 0:
                    continue
                raise
            except Exception:
                self._release(conn, False)
                raise
        raise OSError(f"Failed POST {full_path} to {self.host}:{self.port}")

    def close(self) -> None:
        while True:
            try:
                conn = self._pool.get_nowait()
            except queue.Empty:
                break
            try:
                conn.close()
            except Exception:
                pass


class SharedTierKVClient:
    """Layer 2 Cross-Pair L3 Shared Disk (`SPARK_KV_SHARED_DIR`) + Peer HTTP Fetch (`SPARK_KV_PEER_URLS`).

    Zero overhead when both ``shared_dir`` and ``peer_urls`` are unset.
    Uses persistent HTTP/1.1 keep-alive connection pools, parallel batched
    ``/has`` probes, owner-aware cross-process ``/fetch`` routing, and
    byte-budgeted fetch chunking so large SWA blocks never overflow response caps.
    """

    def __init__(
        self,
        *,
        shared_dir: str = "",
        peer_urls: list[str] | tuple[str, ...] | str = (),
        peer_api_key: str = "",
        peer_timeout_s: float = 2.0,
        replica_id: str = "",
        verify_crc: bool = True,
        peer_hit_ttl_s: float | None = None,
        peer_miss_ttl_s: float | None = None,
        fetch_batch_keys: int | None = None,
        fetch_target_bytes: int | None = None,
    ) -> None:
        self.shared_dir: Path | None = Path(shared_dir) if str(shared_dir).strip() else None
        self.peer_urls: list[str] = _parse_peer_urls(peer_urls)
        self.peer_api_key: str = str(peer_api_key or "").strip()
        self.peer_timeout_s: float = max(0.2, min(30.0, float(peer_timeout_s)))
        self.replica_id: str = str(replica_id or "").strip()
        self.verify_crc: bool = bool(verify_crc)

        def _env_float(name: str, default: float, lo: float, hi: float) -> float:
            raw = os.environ.get(name, "").strip()
            if not raw:
                return default
            try:
                return max(lo, min(hi, float(raw)))
            except ValueError:
                return default

        def _env_int(name: str, default: int, lo: int, hi: int) -> int:
            raw = os.environ.get(name, "").strip()
            if not raw:
                return default
            try:
                return max(lo, min(hi, int(raw)))
            except ValueError:
                return default

        self.peer_hit_ttl_s: float = (
            max(0.5, float(peer_hit_ttl_s))
            if peer_hit_ttl_s is not None
            else _env_float("SPARK_KV_PEER_HIT_TTL_S", 10.0, 0.5, 300.0)
        )
        self.peer_miss_ttl_s: float = (
            max(0.1, float(peer_miss_ttl_s))
            if peer_miss_ttl_s is not None
            else _env_float("SPARK_KV_PEER_MISS_TTL_S", 2.0, 0.1, 60.0)
        )
        self.fetch_batch_keys: int = (
            max(1, min(MAX_KV_PEER_FETCH_KEYS, int(fetch_batch_keys)))
            if fetch_batch_keys is not None
            else _env_int(
                "SPARK_KV_PEER_FETCH_BATCH_KEYS",
                DEFAULT_KV_PEER_FETCH_BATCH_KEYS,
                1,
                MAX_KV_PEER_FETCH_KEYS,
            )
        )
        self.fetch_target_bytes: int = (
            max(1024 * 1024, min(MAX_KV_PEER_RESPONSE_BYTES // 2, int(fetch_target_bytes)))
            if fetch_target_bytes is not None
            else _env_int(
                "SPARK_KV_PEER_FETCH_TARGET_BYTES",
                DEFAULT_KV_PEER_FETCH_TARGET_BYTES,
                1024 * 1024,
                MAX_KV_PEER_RESPONSE_BYTES // 2,
            )
        )

        self._lock = threading.Lock()
        self._peer_failures: dict[str, int] = {u: 0 for u in self.peer_urls}
        self._peer_backoff_until: dict[str, float] = {u: 0.0 for u in self.peer_urls}
        # sha_hex -> (owner_peer_indices, expires_at, confirmed_miss)
        self._peer_has_cache: dict[str, tuple[tuple[int, ...], float, bool]] = {}
        self._http_pools: dict[str, _PeerHttpPool] = {
            u: _PeerHttpPool(u, timeout_s=self.peer_timeout_s, max_conns=4)
            for u in self.peer_urls
        }
        self._probe_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(
                max_workers=min(8, max(2, len(self.peer_urls) * 2)),
                thread_name_prefix="spark-kv-peer-io",
            )
            if self.peer_urls
            else None
        )

        # Telemetry counters
        self.l3_hits = 0
        self.l3_writes = 0
        self.peer_hits = 0
        self.peer_bytes_fetched = 0
        self.peer_errors = 0
        self.peer_has_batches = 0
        self.peer_has_keys = 0
        self.peer_fetch_batches = 0
        self.peer_fetch_routed_hits = 0
        self.peer_fetch_fallback_hits = 0
        self.peer_fetch_missing = 0
        self.crc_errors = 0
        self.promoted_to_local_nvme = 0

    @classmethod
    def from_env(
        cls,
        *,
        extra: Mapping[str, Any] | None = None,
        verify_crc: bool = True,
    ) -> "SharedTierKVClient":
        cfg = dict(extra or {})
        shared_dir = str(
            cfg.get("shared_dir", os.environ.get("SPARK_KV_SHARED_DIR", ""))
        ).strip()
        peer_urls = cfg.get("peer_urls", os.environ.get("SPARK_KV_PEER_URLS", ""))
        peer_api_key = str(
            cfg.get("peer_api_key", os.environ.get("SPARK_KV_PEER_API_KEY", ""))
        ).strip()
        timeout_raw = cfg.get(
            "peer_timeout_s", os.environ.get("SPARK_KV_PEER_TIMEOUT_S", "2.0")
        )
        try:
            timeout_s = float(timeout_raw)
        except (TypeError, ValueError):
            timeout_s = 2.0
        replica_id = str(
            cfg.get("replica_id", os.environ.get("SPARK_REPLICA_ID", ""))
        ).strip()
        return cls(
            shared_dir=shared_dir,
            peer_urls=peer_urls,
            peer_api_key=peer_api_key,
            peer_timeout_s=timeout_s,
            replica_id=replica_id,
            verify_crc=verify_crc,
        )

    @property
    def enabled(self) -> bool:
        return self.shared_dir is not None or bool(self.peer_urls)

    def clear_peer_cache(self) -> None:
        with self._lock:
            self._peer_has_cache.clear()

    def close(self) -> None:
        pool = self._probe_pool
        self._probe_pool = None
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        for hp in self._http_pools.values():
            hp.close()

    def _block_path(self, sha_hex: str) -> Path | None:
        if self.shared_dir is None or not is_valid_sha256_hex(sha_hex):
            return None
        return self.shared_dir / "blocks" / sha_hex[:2] / f"{sha_hex}.kv"

    def has_block_l3(self, sha_bytes: bytes) -> bool:
        if self.shared_dir is None or len(sha_bytes) != 32:
            return False
        p = self._block_path(sha_bytes.hex())
        return p is not None and p.is_file()

    def write_block_l3(self, sha_bytes: bytes, payload: bytes) -> bool:
        """Atomic write-once L3 block persistence (zero file locks across pairs)."""
        if self.shared_dir is None or len(sha_bytes) != 32 or not payload:
            return False
        target = self._block_path(sha_bytes.hex())
        if target is None:
            return False
        if target.is_file():
            return True
        node_tag = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            self.replica_id or socket.gethostname() or "node",
        )[:32] or "node"
        tmp = (
            target.parent
            / f".{target.name}.{node_tag}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp"
        )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(encode_skv3_block(payload))
            os.replace(tmp, target)
            with self._lock:
                self.l3_writes += 1
            return True
        except OSError:
            logger.debug("L3 shared KV write skipped for %s", target, exc_info=True)
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            return False

    def read_block_l3(self, sha_bytes: bytes) -> bytes | None:
        if self.shared_dir is None or len(sha_bytes) != 32:
            return None
        target = self._block_path(sha_bytes.hex())
        if target is None or not target.is_file():
            return None
        try:
            raw = target.read_bytes()
        except OSError:
            return None
        payload = decode_skv3_block(raw, verify_crc=self.verify_crc)
        if payload is None:
            with self._lock:
                self.crc_errors += 1
            return None
        with self._lock:
            self.l3_hits += 1
        return payload

    def _active_peer_entries(self) -> list[tuple[int, str]]:
        now = time.monotonic()
        with self._lock:
            return [
                (idx, u)
                for idx, u in enumerate(self.peer_urls)
                if now >= self._peer_backoff_until.get(u, 0.0)
            ]

    def _active_peers(self) -> list[str]:
        return [u for _idx, u in self._active_peer_entries()]

    def _record_peer_ok(self, url: str) -> None:
        with self._lock:
            self._peer_failures[url] = 0
            self._peer_backoff_until[url] = 0.0

    def _record_peer_err(self, url: str) -> None:
        with self._lock:
            self.peer_errors += 1
            fails = self._peer_failures.get(url, 0) + 1
            self._peer_failures[url] = fails
            if fails >= 3:
                self._peer_backoff_until[url] = time.monotonic() + 15.0

    def _headers(self, *, content_type: str = "application/json") -> dict[str, str]:
        hdrs = {"Content-Type": content_type}
        if self.peer_api_key:
            hdrs["Authorization"] = f"Bearer {self.peer_api_key}"
        return hdrs

    def _probe_one_peer_has(
        self, peer_idx: int, peer_url: str, chunk_hex: list[str]
    ) -> tuple[int, set[str], bool]:
        body = json.dumps({"keys": chunk_hex}, separators=(",", ":")).encode("utf-8")
        pool = self._http_pools[peer_url]
        try:
            _status, raw = pool.post(
                "/v1/kv/blocks/has",
                body,
                self._headers(),
                max_response_bytes=1024 * 1024,
            )
            data = json.loads(raw.decode("utf-8"))
            self._record_peer_ok(peer_url)
            present = data.get("present") if isinstance(data, dict) else None
            if isinstance(present, list):
                return peer_idx, {str(x).lower() for x in present}, True
            return peer_idx, set(), True
        except Exception:
            self._record_peer_err(peer_url)
            return peer_idx, set(), False

    def has_blocks_peer_batch(
        self, sha_keys: list[bytes]
    ) -> dict[bytes, tuple[tuple[int, ...], bool]]:
        """Batch-probe all active peers in parallel -> ``{sha: (owner_peer_indices, confirmed)}``.

        ``confirmed`` is True if either at least one peer owns the key OR every
        active peer answered cleanly without error (so misses are trustworthy).
        """
        results: dict[bytes, tuple[tuple[int, ...], bool]] = {}
        if not self.peer_urls or not sha_keys:
            return results

        now = time.monotonic()
        to_query: list[tuple[bytes, str]] = []
        seen_hex: set[str] = set()
        with self._lock:
            for sha in sha_keys:
                if len(sha) != 32:
                    continue
                sha_hex = sha.hex()
                if sha_hex in seen_hex:
                    continue
                seen_hex.add(sha_hex)
                cached = self._peer_has_cache.get(sha_hex)
                if cached is not None and now < cached[1]:
                    results[sha] = (cached[0], bool(cached[0]) or cached[2])
                else:
                    to_query.append((sha, sha_hex))

        if not to_query:
            return results

        active = self._active_peer_entries()
        if not active:
            for sha, _ in to_query:
                results[sha] = ((), False)
            return results

        for start in range(0, len(to_query), MAX_KV_PEER_HAS_KEYS):
            chunk = to_query[start : start + MAX_KV_PEER_HAS_KEYS]
            chunk_hex = [h for _s, h in chunk]
            with self._lock:
                self.peer_has_batches += 1
                self.peer_has_keys += len(chunk_hex)

            peer_hits: dict[str, list[int]] = {h: [] for h in chunk_hex}
            all_ok = True

            if len(active) == 1 or self._probe_pool is None:
                for p_idx, p_url in active:
                    idx_out, present_set, ok = self._probe_one_peer_has(p_idx, p_url, chunk_hex)
                    all_ok = all_ok and ok
                    for h in present_set:
                        if h in peer_hits:
                            peer_hits[h].append(idx_out)
            else:
                futs = [
                    self._probe_pool.submit(self._probe_one_peer_has, p_idx, p_url, chunk_hex)
                    for p_idx, p_url in active
                ]
                for fut in futs:
                    idx_out, present_set, ok = fut.result()
                    all_ok = all_ok and ok
                    for h in present_set:
                        if h in peer_hits:
                            peer_hits[h].append(idx_out)

            done_at = time.monotonic()
            with self._lock:
                if len(self._peer_has_cache) > 32_768:
                    self._peer_has_cache.clear()
                for sha, sha_hex in chunk:
                    owners = tuple(sorted(peer_hits[sha_hex]))
                    if owners:
                        self._peer_has_cache[sha_hex] = (
                            owners,
                            done_at + self.peer_hit_ttl_s,
                            False,
                        )
                        results[sha] = (owners, True)
                    else:
                        ttl = self.peer_miss_ttl_s if all_ok else 0.25
                        self._peer_has_cache[sha_hex] = ((), done_at + ttl, all_ok)
                        results[sha] = ((), all_ok)
        return results

    def has_block_peer(self, sha_bytes: bytes) -> bool:
        """Probe configured peers via ``POST /v1/kv/blocks/has`` with circuit breaker & TTL cache."""
        if not self.peer_urls or len(sha_bytes) != 32:
            return False
        res = self.has_blocks_peer_batch([sha_bytes])
        entry = res.get(sha_bytes)
        return bool(entry and entry[0])

    def _chunk_fetch_keys(
        self, keys: list[bytes], expected_sizes: Mapping[bytes, int] | None
    ) -> list[list[bytes]]:
        """Partition fetch keys by BOTH count (<=64) AND estimated byte budget (<=16 MiB)."""
        chunks: list[list[bytes]] = []
        cur: list[bytes] = []
        cur_bytes = 0
        max_k = self.fetch_batch_keys
        max_b = self.fetch_target_bytes
        for k in keys:
            est = int(expected_sizes.get(k, DS41_FULL_ATTN_BYTES_PER_BLOCK)) if expected_sizes else DS41_FULL_ATTN_BYTES_PER_BLOCK
            if cur and (len(cur) >= max_k or (cur_bytes + est > max_b)):
                chunks.append(cur)
                cur = []
                cur_bytes = 0
            cur.append(k)
            cur_bytes += max(1, est)
        if cur:
            chunks.append(cur)
        return chunks

    def _fetch_chunk_from_peer(
        self, peer_idx: int, peer_url: str, chunk: list[bytes]
    ) -> tuple[int, dict[bytes, bytes], bool]:
        payload_json = json.dumps(
            {"keys": [k.hex() for k in chunk]}, separators=(",", ":")
        ).encode("utf-8")
        pool = self._http_pools[peer_url]
        with self._lock:
            self.peer_fetch_batches += 1
        try:
            _status, raw = pool.post(
                "/v1/kv/blocks/fetch",
                payload_json,
                self._headers(),
                max_response_bytes=MAX_KV_PEER_RESPONSE_BYTES,
            )
            decoded, n_crc_err = decode_skvb_batch(raw, verify_crc=self.verify_crc)
            self._record_peer_ok(peer_url)
            if n_crc_err:
                with self._lock:
                    self.crc_errors += n_crc_err
            return peer_idx, decoded, True
        except Exception:
            self._record_peer_err(peer_url)
            return peer_idx, {}, False

    def fetch_blocks(
        self,
        sha_keys: list[bytes],
        *,
        peer_routes: Mapping[bytes, tuple[int, ...]] | None = None,
        expected_sizes: Mapping[bytes, int] | None = None,
    ) -> dict[bytes, bytes]:
        """Fetch missing KV blocks from L3 shared dir first, then owner-routed HTTP peers.

        When ``peer_routes`` carries Scheduler-discovered owner indices (propagated
        through ``SparkNVMeLoadStoreSpec``), each key is routed directly to its
        owning peer in byte-budgeted chunks (<=64 keys / <=16 MiB) — eliminating
        blind wrong-peer fanout and oversized SWA response truncation. On primary
        eviction or CRC error, tries remaining hinted owners plus at most 1
        untried active fallback peer.
        """
        found: dict[bytes, bytes] = {}
        remaining: list[bytes] = []
        seen: set[bytes] = set()
        for sha in sha_keys:
            if sha in seen:
                continue
            seen.add(sha)
            blob = self.read_block_l3(sha)
            if blob is not None:
                found[sha] = blob
            else:
                remaining.append(sha)

        if not remaining or not self.peer_urls:
            return found

        active_list = self._active_peer_entries()
        if not active_list:
            return found
        active_by_idx = dict(active_list)
        active_indices = [idx for idx, _ in active_list]

        # Track per-key tried peer indices so we never hit the same peer twice
        tried: dict[bytes, set[int]] = {k: set() for k in remaining}
        routed_by_peer: dict[int, list[bytes]] = {}
        unhinted: list[bytes] = []

        for k in remaining:
            hints = peer_routes.get(k) if peer_routes else None
            chosen: int | None = None
            if hints:
                for p_idx in hints:
                    if p_idx in active_by_idx:
                        chosen = p_idx
                        break
            if chosen is not None:
                routed_by_peer.setdefault(chosen, []).append(k)
            else:
                unhinted.append(k)

        def _apply_decoded(
            req_keys: list[bytes],
            decoded: dict[bytes, bytes],
            p_idx: int,
            *,
            is_routed: bool,
        ) -> list[bytes]:
            missing_here: list[bytes] = []
            for k in req_keys:
                tried[k].add(p_idx)
                blob = decoded.get(k)
                if blob is not None:
                    found[k] = blob
                    with self._lock:
                        self.peer_hits += 1
                        self.peer_bytes_fetched += len(blob)
                        if is_routed:
                            self.peer_fetch_routed_hits += 1
                        else:
                            self.peer_fetch_fallback_hits += 1
                    if self.shared_dir is not None:
                        self.write_block_l3(k, blob)
                else:
                    missing_here.append(k)
            return missing_here

        # Phase 1: Parallel owner-routed fetch directly from each hinted primary peer
        retry_routed: list[bytes] = []
        if routed_by_peer:
            tasks: list[tuple[int, str, list[bytes]]] = []
            for p_idx, p_keys in routed_by_peer.items():
                p_url = active_by_idx[p_idx]
                for chunk in self._chunk_fetch_keys(p_keys, expected_sizes):
                    tasks.append((p_idx, p_url, chunk))

            if len(tasks) == 1 or self._probe_pool is None:
                for p_idx, p_url, chunk in tasks:
                    _, decoded, _ = self._fetch_chunk_from_peer(p_idx, p_url, chunk)
                    retry_routed.extend(_apply_decoded(chunk, decoded, p_idx, is_routed=True))
            else:
                futs = [
                    (chunk, self._probe_pool.submit(self._fetch_chunk_from_peer, p_idx, p_url, chunk))
                    for p_idx, p_url, chunk in tasks
                ]
                for chunk, fut in futs:
                    p_idx, decoded, _ = fut.result()
                    retry_routed.extend(_apply_decoded(chunk, decoded, p_idx, is_routed=True))

        # Phase 2: Fallback for routed keys that missed on primary (evicted/CRC) -> try
        # remaining hinted owners first, then at most 1 untried active alternate peer.
        if retry_routed:
            fallback_by_peer: dict[int, list[bytes]] = {}
            for k in retry_routed:
                if k in found:
                    continue
                hints = peer_routes.get(k) if peer_routes else ()
                alt_idx: int | None = None
                for p_idx in hints or ():
                    if p_idx in active_by_idx and p_idx not in tried[k]:
                        alt_idx = p_idx
                        break
                if alt_idx is None:
                    for p_idx in active_indices:
                        if p_idx not in tried[k]:
                            alt_idx = p_idx
                            break
                if alt_idx is not None:
                    fallback_by_peer.setdefault(alt_idx, []).append(k)
            for p_idx, p_keys in fallback_by_peer.items():
                p_url = active_by_idx[p_idx]
                for chunk in self._chunk_fetch_keys(p_keys, expected_sizes):
                    _, decoded, _ = self._fetch_chunk_from_peer(p_idx, p_url, chunk)
                    _apply_decoded(chunk, decoded, p_idx, is_routed=False)

        # Phase 3: Unhinted keys (legacy callers / local-read fallback) scan active peers
        if unhinted:
            rem = [k for k in unhinted if k not in found]
            for p_idx, p_url in active_list:
                if not rem:
                    break
                still_missing: list[bytes] = []
                for chunk in self._chunk_fetch_keys(rem, expected_sizes):
                    _, decoded, _ = self._fetch_chunk_from_peer(p_idx, p_url, chunk)
                    still_missing.extend(_apply_decoded(chunk, decoded, p_idx, is_routed=False))
                rem = still_missing

        missed_final = sum(1 for k in remaining if k not in found)
        if missed_final:
            with self._lock:
                self.peer_fetch_missing += missed_final
        return found

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "shared_dir_configured": self.shared_dir is not None,
                "peer_count": len(self.peer_urls),
                "replica_id": self.replica_id,
                "l3_hits": self.l3_hits,
                "l3_writes": self.l3_writes,
                "peer_hits": self.peer_hits,
                "peer_bytes_fetched": self.peer_bytes_fetched,
                "peer_errors": self.peer_errors,
                "peer_has_batches": self.peer_has_batches,
                "peer_has_keys": self.peer_has_keys,
                "peer_fetch_batches": self.peer_fetch_batches,
                "peer_fetch_routed_hits": self.peer_fetch_routed_hits,
                "peer_fetch_fallback_hits": self.peer_fetch_fallback_hits,
                "peer_fetch_missing": self.peer_fetch_missing,
                "crc_errors": self.crc_errors,
                "promoted_to_local_nvme": self.promoted_to_local_nvme,
            }


def read_local_or_shared_block(
    sha_hex: str, *, shared_dir: str | None = None, ring_path: str | None = None
) -> bytes | None:
    """Read a verified KV block by 64-hex SHA-256 from workers, local persisted ring, or L3 shared dir."""
    if not is_valid_sha256_hex(sha_hex):
        return None
    sha_raw = bytes.fromhex(sha_hex)
    # 1. Check active local NVMe workers (co-located head/worker)
    for worker in list(_ACTIVE_WORKERS):
        try:
            blob = worker.read_local_block_bytes(sha_raw)
            if blob is not None:
                return blob
        except Exception:
            continue
    # 2. Cross-process read-only local NVMe ring reader (Topology A inside APIServer + native DS41KVI1!)
    local_ring = _resolve_local_ring_path(ring_path)
    if local_ring:
        blob = _RO_RING_CACHE.read_block(local_ring, sha_hex)
        if blob is not None:
            return blob
    # 3. Check L3 shared dir (works on BOTH off-node APIServer and co-located nodes!)
    sdir = shared_dir if shared_dir is not None else os.environ.get("SPARK_KV_SHARED_DIR", "").strip()
    if sdir:
        client = SharedTierKVClient(shared_dir=sdir)
        blob = client.read_block_l3(sha_raw)
        if blob is not None:
            return blob
    return None


def has_local_or_shared_blocks(
    sha_hex_list: list[str], *, shared_dir: str | None = None, ring_path: str | None = None
) -> list[str]:
    """Return subset of valid 64-hex SHA-256 keys present locally, in local ring, or in L3 shared dir."""
    valid_hex = list(
        dict.fromkeys(
            k for k in sha_hex_list[:MAX_KV_PEER_HAS_SERVER_KEYS] if is_valid_sha256_hex(k)
        )
    )
    if not valid_hex:
        return []
    present: set[str] = set()
    sha_raws = [bytes.fromhex(k) for k in valid_hex]
    for worker in list(_ACTIVE_WORKERS):
        try:
            hits = worker.store.contains_batch(sha_raws)
            for k_hex, is_hit in zip(valid_hex, hits):
                if is_hit:
                    present.add(k_hex)
        except Exception:
            continue
    local_ring = _resolve_local_ring_path(ring_path)
    if local_ring and len(present) < len(valid_hex):
        entries = _RO_RING_CACHE.get_entries(local_ring)
        if entries:
            for k_hex in valid_hex:
                if k_hex in entries:
                    present.add(k_hex)
    sdir = shared_dir if shared_dir is not None else os.environ.get("SPARK_KV_SHARED_DIR", "").strip()
    if sdir and len(present) < len(valid_hex):
        client = SharedTierKVClient(shared_dir=sdir)
        for k_hex, k_raw in zip(valid_hex, sha_raws):
            if k_hex not in present and client.has_block_l3(k_raw):
                present.add(k_hex)
    return [k for k in valid_hex if k in present]


def get_active_nvme_kv_stats() -> list[dict[str, Any]]:
    """Return live stats snapshots from all active ``SparkNVMeOffloadingManager`` instances."""
    out: list[dict[str, Any]] = []
    for mgr in list(_ACTIVE_MANAGERS):
        try:
            out.append(mgr.snapshot_stats())
        except Exception:
            continue
    return out


def get_active_nvme_worker_stats() -> list[dict[str, Any]]:
    """Return live stage-timing & promotion stats from active ``SparkNVMeOffloadingWorker`` instances."""
    out: list[dict[str, Any]] = []
    for wk in list(_ACTIVE_WORKERS):
        try:
            out.append(wk.snapshot_worker_stats())
        except Exception:
            continue
    return out


def offload_key_to_sha256(key: Any, *, namespace: str = "ds41v2") -> bytes:
    """Derive a collision-free 32-byte SHA-256 key from a vLLM ``OffloadKey`` or string.

    Encodes ``namespace``, ``group_id`` (or ``kv_cache_group_id``), and the raw
    block hash bytes so blocks from different HMA groups (MLA vs Indexer vs SWA)
    never alias in the content-addressed NVMe ring store.
    """
    h = hashlib.sha256()
    h.update(namespace.encode("utf-8"))
    h.update(b"\x00")
    if isinstance(key, bytes):
        if len(key) == 32:
            h.update(b"raw32:")
            h.update(key)
            return h.digest()
        h.update(b"bytes:")
        h.update(key)
        return h.digest()
    if isinstance(key, str):
        h.update(b"str:")
        h.update(key.encode("utf-8"))
        return h.digest()

    # vLLM OffloadKey carries (block_hash, group_id/tier metadata)
    for attr in ("group_id", "kv_cache_group_id", "layer_group_id", "medium"):
        val = getattr(key, attr, None)
        if val is not None:
            h.update(f"{attr}={val};".encode("utf-8"))

    raw_hash = getattr(key, "block_hash", None)
    if raw_hash is None:
        raw_hash = getattr(key, "hash_bytes", None)
    if isinstance(raw_hash, (bytes, bytearray, memoryview)):
        h.update(bytes(raw_hash))
    elif raw_hash is not None:
        h.update(repr(raw_hash).encode("utf-8"))
    else:
        h.update(repr(key).encode("utf-8"))
    return h.digest()


def build_nvme_kv_transfer_config(
    *,
    ring_path: str = "/var/cache/deepseek-kv/kv_ring.bin",
    capacity_gib: int = 256,
    blocks_per_chunk: int = 1,
    queue_depth: int = 32,
    direct: bool = True,
    verify_crc: bool = True,
    register_cuda: bool = True,
    use_native_spec: bool = True,
) -> dict[str, Any]:
    """Build the vLLM ``--kv-transfer-config`` JSON dictionary for NVMe 500K KV.

    Note: vLLM's ``build_offloading_config`` requires specifying at most ONE of
    ``blocks_per_chunk`` or ``block_size`` in ``kv_connector_extra_config``.
    """
    if use_native_spec:
        extra = {
            "spec_name": "SparkNVMeOffloadingSpec",
            "spec_module_path": "spark_ds41_trellismx.nvme_kv_connector",
            "ring_path": str(ring_path),
            "capacity_bytes": int(capacity_gib) * (1024**3),
            "blocks_per_chunk": int(blocks_per_chunk),
            "queue_depth": int(queue_depth),
            "direct": bool(direct),
            "verify_crc": bool(verify_crc),
            "register_cuda": bool(register_cuda),
        }
    else:
        extra = {
            "spec_name": "FSOffloadingSpec",
            "fs_backend": "spark_io_uring",
            "fs_backend_module_path": "spark_ds41_trellismx.nvme_kv_connector",
            "root_dir": str(Path(ring_path).parent),
            "ring_path": str(ring_path),
            "capacity_bytes": int(capacity_gib) * (1024**3),
            "blocks_per_chunk": int(blocks_per_chunk),
            "queue_depth": int(queue_depth),
            "direct": bool(direct),
            "verify_crc": bool(verify_crc),
        }
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": extra,
    }


def load_native_kv_nvme_store_cls() -> type[Any] | None:
    """Attempt to import ``KVNVMeStore`` from Track A's ``csrc/kv_nvme_store.py``."""
    for mod_name in (
        "csrc.kv_nvme_store",
        "kv_nvme_store",
    ):
        try:
            mod = __import__(mod_name, fromlist=["KVNVMeStore"])
            cls = getattr(mod, "KVNVMeStore", None)
            if cls is not None:
                return cls
        except ImportError:
            continue
    return None


# ---------------------------------------------------------------------------
# Pure-Python POSIX Ring Store Fallback (exact Track A #206 API contract)
# ---------------------------------------------------------------------------
class _PosixFallbackKVStore:
    """Portable pure-Python fallback implementing Track A's exact ``KVNVMeStore`` API.

    Used automatically on CPU-only CI / macOS or whenever ``libkv_nvme_store.so``
    is not yet compiled.  Stores CRC32-verified multi-segment payloads inside a
    ring file + persisted JSON index so persistence across restarts and
    byte-exact round-trips are 100% verifiable without Linux ``io_uring``/CUDA.
    """

    def __init__(
        self,
        ring_path: str,
        capacity_bytes: int,
        *,
        queue_depth: int = 32,
        block_align: int = DS41_KV_ODIRECT_ALIGN,
        direct: bool = False,
        verify_crc: bool = True,
        register_cuda: bool = False,
        cpuset: str | None = None,
    ) -> None:
        self.ring_path = Path(ring_path)
        self.index_path = Path(f"{ring_path}.idx.json")
        self.capacity_bytes = max(int(block_align) * 4, int(capacity_bytes))
        self.queue_depth = int(queue_depth)
        self.block_align = max(512, int(block_align))
        self.direct = bool(direct)
        self.verify_crc = bool(verify_crc)
        self.register_cuda = bool(register_cuda)
        self.cpuset = cpuset

        self.ring_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.ring_path.exists():
            with open(self.ring_path, "wb") as fh:
                fh.truncate(0)
        self._fd = os.open(str(self.ring_path), os.O_RDWR | os.O_CREAT, 0o600)
        self._lock = threading.Lock()
        self._next_job_id = 1
        self._write_cursor = 0
        # key_hex -> (offset, payload_len, slot_len, crc32)
        self._entries: OrderedDict[str, tuple[int, int, int, int]] = OrderedDict()
        self._completed: dict[int, tuple[bool, int]] = {}
        self._bytes_written = 0
        self._bytes_read = 0
        self._evictions = 0
        self._crc_errors = 0
        self._load_index()

    def _align_up(self, n: int) -> int:
        a = self.block_align
        return ((n + a - 1) // a) * a

    def _load_index(self) -> None:
        if not self.index_path.exists():
            return
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self._write_cursor = int(data.get("write_cursor", 0))
            for k_hex, rec in data.get("entries", []):
                self._entries[str(k_hex)] = (
                    int(rec[0]),
                    int(rec[1]),
                    int(rec[2]),
                    int(rec[3]),
                )
        except Exception:
            logger.debug("Ignoring corrupt fallback KV index %s", self.index_path, exc_info=True)

    def sync_index(self) -> None:
        with self._lock:
            payload = {
                "version": 1,
                "capacity_bytes": self.capacity_bytes,
                "block_align": self.block_align,
                "write_cursor": self._write_cursor,
                "entries": [[k, list(v)] for k, v in self._entries.items()],
            }
            tmp = Path(f"{self.index_path}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self.index_path)

    def _evict_overlapping(self, start: int, end: int) -> None:
        to_drop = [
            k
            for k, (off, _plen, slen, _crc) in self._entries.items()
            if not (off + slen <= start or off >= end)
        ]
        for k in to_drop:
            del self._entries[k]
            self._evictions += 1

    @staticmethod
    def _read_ptr(ptr: int, size: int) -> bytes:
        if size <= 0:
            return b""
        return ctypes.string_at(int(ptr), int(size))

    @staticmethod
    def _write_ptr(ptr: int, data: bytes) -> None:
        if not data:
            return
        ctypes.memmove(int(ptr), data, len(data))

    def _store_segments_locked(self, key: bytes, segments: list[tuple[int, int]]) -> int:
        chunks = [self._read_ptr(ptr, sz) for ptr, sz in segments]
        blob = b"".join(chunks)
        payload_len = len(blob)
        slot_len = self._align_up(max(1, payload_len))
        if slot_len > self.capacity_bytes:
            raise ValueError(
                f"KV block payload {slot_len} exceeds ring capacity {self.capacity_bytes}"
            )
        if self._write_cursor + slot_len > self.capacity_bytes:
            self._write_cursor = 0
        offset = self._write_cursor
        self._evict_overlapping(offset, offset + slot_len)

        padded = blob + (b"\x00" * (slot_len - payload_len))
        os.pwrite(self._fd, padded, offset)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(self._fd, offset, slot_len, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

        crc = zlib.crc32(blob) & 0xFFFFFFFF
        k_hex = key.hex()
        self._entries[k_hex] = (offset, payload_len, slot_len, crc)
        self._entries.move_to_end(k_hex)
        self._write_cursor = offset + slot_len
        self._bytes_written += payload_len
        return payload_len

    def _load_segments_locked(self, key: bytes, segments: list[tuple[int, int]]) -> tuple[bool, int]:
        k_hex = key.hex()
        rec = self._entries.get(k_hex)
        if rec is None:
            return False, 0
        offset, payload_len, _slot_len, expected_crc = rec
        total_req = sum(int(sz) for _, sz in segments)
        if total_req != payload_len:
            return False, 0
        blob = os.pread(self._fd, payload_len, offset)
        if len(blob) != payload_len:
            return False, 0
        if self.verify_crc and (zlib.crc32(blob) & 0xFFFFFFFF) != expected_crc:
            self._crc_errors += 1
            return False, 0
        pos = 0
        for ptr, sz in segments:
            sz_i = int(sz)
            self._write_ptr(ptr, blob[pos : pos + sz_i])
            pos += sz_i
        self._entries.move_to_end(k_hex)
        self._bytes_read += payload_len
        return True, payload_len

    def submit_write_vbatch(
        self, keys_u8_32: list[bytes], segs_list: list[list[tuple[int, int]]]
    ) -> int:
        with self._lock:
            job_id = self._next_job_id
            self._next_job_id += 1
            ok = True
            total = 0
            try:
                for key, segs in zip(keys_u8_32, segs_list):
                    total += self._store_segments_locked(key, segs)
            except Exception:
                logger.exception("Fallback NVMe KV write batch failed")
                ok = False
            self._completed[job_id] = (ok, total)
            return job_id

    def submit_read_vbatch(
        self, keys_u8_32: list[bytes], segs_list: list[list[tuple[int, int]]]
    ) -> int:
        with self._lock:
            job_id = self._next_job_id
            self._next_job_id += 1
            ok = True
            total = 0
            try:
                for key, segs in zip(keys_u8_32, segs_list):
                    item_ok, nbytes = self._load_segments_locked(key, segs)
                    if not item_ok:
                        ok = False
                    total += nbytes
            except Exception:
                logger.exception("Fallback NVMe KV read batch failed")
                ok = False
            self._completed[job_id] = (ok, total)
            return job_id

    def submit_write_batch(
        self, keys_u8_32: list[bytes], ops: list[tuple[int, int]]
    ) -> int:
        return self.submit_write_vbatch(keys_u8_32, [[op] for op in ops])

    def submit_read_batch(
        self, keys_u8_32: list[bytes], ops: list[tuple[int, int]]
    ) -> int:
        return self.submit_read_vbatch(keys_u8_32, [[op] for op in ops])

    def poll_completions(self) -> list[tuple[int, bool, int]]:
        with self._lock:
            out = [(jid, ok, nbytes) for jid, (ok, nbytes) in self._completed.items()]
            self._completed.clear()
            return out

    def wait(self, job_id: int) -> tuple[bool, int]:
        with self._lock:
            res = self._completed.pop(int(job_id), None)
            if res is None:
                return True, 0
            return res

    def contains(self, key: bytes) -> bool:
        with self._lock:
            return key.hex() in self._entries

    def contains_batch(self, keys: list[bytes]) -> list[bool]:
        with self._lock:
            return [k.hex() in self._entries for k in keys]

    def read_block_bytes(self, key: bytes) -> bytes | None:
        """Read and CRC-verify a stored block directly into a Python ``bytes`` buffer."""
        with self._lock:
            rec = self._entries.get(key.hex())
            if rec is None:
                return None
            offset, payload_len, _slot_len, expected_crc = rec
            blob = os.pread(self._fd, payload_len, offset)
            if len(blob) != payload_len:
                return None
            if self.verify_crc and (zlib.crc32(blob) & 0xFFFFFFFF) != expected_crc:
                self._crc_errors += 1
                return None
            self._entries.move_to_end(key.hex())
            self._bytes_read += payload_len
            return blob

    def list_keys(self) -> list[bytes]:
        with self._lock:
            return [bytes.fromhex(k) for k in self._entries]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "posix_fallback",
                "ring_path": str(self.ring_path),
                "capacity_bytes": self.capacity_bytes,
                "entries": len(self._entries),
                "bytes_written": self._bytes_written,
                "bytes_read": self._bytes_read,
                "evictions": self._evictions,
                "crc_errors": self._crc_errors,
            }

    def close(self) -> None:
        try:
            self.sync_index()
        finally:
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1


def open_kv_nvme_store(
    ring_path: str,
    capacity_bytes: int,
    *,
    queue_depth: int = 32,
    block_align: int = DS41_KV_ODIRECT_ALIGN,
    direct: bool = True,
    verify_crc: bool = True,
    register_cuda: bool = True,
    cpuset: str | None = None,
    prefer_native: bool = True,
) -> Any:
    """Open Track A's native ``io_uring`` ``KVNVMeStore`` or fall back cleanly."""
    if prefer_native:
        native_cls = load_native_kv_nvme_store_cls()
        if native_cls is not None:
            try:
                return native_cls(
                    ring_path=str(ring_path),
                    capacity_bytes=int(capacity_bytes),
                    queue_depth=int(queue_depth),
                    block_align=int(block_align),
                    direct=bool(direct),
                    verify_crc=bool(verify_crc),
                    register_cuda=bool(register_cuda),
                    cpuset=cpuset,
                )
            except Exception:
                logger.warning(
                    "Native KVNVMeStore failed to initialize for %s; falling back to POSIX ring",
                    ring_path,
                    exc_info=True,
                )
    return _PosixFallbackKVStore(
        ring_path=str(ring_path),
        capacity_bytes=int(capacity_bytes),
        queue_depth=int(queue_depth),
        block_align=int(block_align),
        direct=bool(direct),
        verify_crc=bool(verify_crc),
        register_cuda=bool(register_cuda),
        cpuset=cpuset,
    )


def load_persisted_ring_keys(ring_path: str) -> set[bytes]:
    """Read persisted 32-byte SHA-256 keys from a ring index (read-only, zero lock race).

    Matches ``_ReadOnlyRingIndexCache`` precedence: prefers native binary
    ``DS41KVI1`` ``.idx`` first, falling back to POSIX ``.idx.json`` only if
    the binary index is absent or invalid.
    """
    keys: set[bytes] = set()
    # 1. Prefer native binary DS41KVI1 `.idx` (via native loader or built-in parser)
    bin_idx = Path(f"{ring_path}.idx")
    if bin_idx.is_file():
        for mod_name in ("csrc.kv_nvme_store", "kv_nvme_store"):
            try:
                mod = __import__(mod_name, fromlist=["load_index_keys"])
                fn = getattr(mod, "load_index_keys", None)
                if callable(fn):
                    loaded = set(fn(str(ring_path)))
                    if loaded:
                        return loaded
            except Exception:
                continue
        entries = _RO_RING_CACHE._load_binary_idx(bin_idx)
        if entries:
            return {bytes.fromhex(k_hex) for k_hex in entries}
    # 2. Fallback to POSIX JSON index
    json_idx = Path(f"{ring_path}.idx.json")
    if json_idx.is_file():
        try:
            data = json.loads(json_idx.read_text(encoding="utf-8"))
            for k_hex, _rec in data.get("entries", []):
                keys.add(bytes.fromhex(str(k_hex)))
            return keys
        except Exception:
            pass
    return keys


# ---------------------------------------------------------------------------
# vLLM v0.35.0 Integration Layer (guarded imports so macOS/CPU CI passes!)
# ---------------------------------------------------------------------------
try:
    from vllm.v1.kv_offload.base import (
        CanonicalKVCaches as _CanonicalKVCaches,
        DevicePointers as _DevicePointers,
        IOCompletion as _IOCompletion,
        LoadStoreSpec as _LoadStoreSpec,
        LookupResult as _LookupResult,
        Medium as _Medium,
        OffloadKey as _OffloadKey,
        OffloadingCounterMetadata as _OffloadingCounterMetadata,
        OffloadingGaugeMetadata as _OffloadingGaugeMetadata,
        OffloadingManager as _OffloadingManager,
        OffloadingSpec as _OffloadingSpec,
        OffloadingWorker as _OffloadingWorker,
        PrepareStoreOutput as _PrepareStoreOutput,
        ReqContext as _ReqContext,
        RequestOffloadingContext as _RequestOffloadingContext,
        StoreTrigger as _StoreTrigger,
        TransferResult as _TransferResult,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
        OffloadingConnectorStats as _OffloadingConnectorStats,
    )
    from vllm.v1.kv_offload.fs.worker import (
        FileOp as _FileOp,
        FSOffloadingWorker as _FSOffloadingWorker,
    )
    from vllm.v1.kv_offload.pointer_utils import (
        iter_pointer_groups as _iter_pointer_groups,
    )
    from vllm.v1.metrics.cache_hit_source import CacheHitSource as _CacheHitSource
    try:
        from vllm.v1.kv_offload.base import StepResult as _StepResult
    except ImportError:
        _StepResult = None  # type: ignore[misc,assignment]

    _HAS_VLLM_OFFLOAD = True
except ImportError:
    _HAS_VLLM_OFFLOAD = False
    _OffloadingSpec = object  # type: ignore[misc,assignment]
    _OffloadingManager = object  # type: ignore[misc,assignment]
    _OffloadingWorker = object  # type: ignore[misc,assignment]
    _FSOffloadingWorker = object  # type: ignore[misc,assignment]
    _LoadStoreSpec = object  # type: ignore[misc,assignment]
    _iter_pointer_groups = None
    _StepResult = None  # type: ignore[misc,assignment]


class SparkNVMeLoadStoreSpec(_LoadStoreSpec):  # type: ignore[misc]
    """Load/store descriptor carrying content-addressed vLLM ``OffloadKey`` items
    plus optional cross-process ``peer_routes`` (``{sha256_bytes: (peer_idx, ...)}``)
    populated by ``SparkNVMeOffloadingManager.prepare_load()`` in EngineCore and
    consumed by ``SparkNVMeOffloadingWorker.submit_load()`` in Worker_TP0/TP1.
    """

    def __init__(
        self,
        keys: list[Any],
        peer_routes: dict[bytes, tuple[int, ...]] | None = None,
    ):
        self.keys = list(keys)
        self.peer_routes: dict[bytes, tuple[int, ...]] | None = (
            dict(peer_routes) if peer_routes else None
        )


@dataclass(frozen=True)
class _PeerLocationEntry:
    owners: tuple[int, ...]
    expires_at: float
    generation: int
    confirmed_miss: bool = False


def _req_key_from_context(req_context: Any) -> Any:
    if req_context is None:
        return None
    for attr in ("req_id", "request_id"):
        val = getattr(req_context, attr, None)
        if val is not None:
            return val
    return id(req_context)


@dataclass
class _PendingNVMeJob:
    job_id: int
    future: Future[tuple[bool, int, float]]
    start_time: float


class SparkNVMeOffloadingManager(_OffloadingManager):  # type: ignore[misc]
    """Scheduler-side in-memory LRU manager for the persistent NVMe KV ring.

    Reads persisted SHA-256 keys at startup (read-only — never opens the ring
    file for writes so there is zero lock contention with Worker_TP0) and tracks
    in-flight/completed stores with O(1) lookup latency.

    When cross-set HTTP peers (``SPARK_KV_PEER_URLS``) are configured, uses
    vLLM's native non-blocking ``LookupResult.RETRY`` + ``on_schedule_end()``
    contract to batch unknown block probes onto a dedicated background thread
    pool with bounded per-request deadlines, eliminating scheduler stalls and
    propagating discovered peer owner hints via ``SparkNVMeLoadStoreSpec``.
    """

    def __init__(
        self,
        *,
        ring_path: str,
        max_entries: int = 1_048_576,
        namespace: str = "ds41v2",
        capacity_bytes: int = 256 * (1024**3),
        direct: bool = True,
        blocks_per_chunk: int = 1,
        shared_tier: SharedTierKVClient | None = None,
        async_peer_lookup: bool | None = None,
        peer_probe_deadline_ms: float | None = None,
        max_pending_probes_per_step: int = 1024,
    ) -> None:
        self.ring_path = str(ring_path)
        self.max_entries = max(1024, int(max_entries))
        self.namespace = namespace
        self.capacity_bytes = int(capacity_bytes)
        self.direct = bool(direct)
        self.blocks_per_chunk = max(1, int(blocks_per_chunk))
        self.shared_tier: SharedTierKVClient = (
            shared_tier if shared_tier is not None else SharedTierKVClient.from_env()
        )
        if async_peer_lookup is None:
            async_peer_lookup = os.environ.get(
                "SPARK_KV_PEER_ASYNC_LOOKUP", "1"
            ).strip().lower() not in ("0", "false", "no", "off")
        self._async_peer_lookup: bool = bool(async_peer_lookup)
        if peer_probe_deadline_ms is None:
            try:
                peer_probe_deadline_ms = float(
                    os.environ.get("SPARK_KV_PEER_PROBE_DEADLINE_MS", "30.0")
                )
            except ValueError:
                peer_probe_deadline_ms = 30.0
        self._peer_probe_deadline_s: float = max(0.002, min(5.0, float(peer_probe_deadline_ms) / 1000.0))
        self._max_pending_probes_per_step: int = max(32, int(max_pending_probes_per_step))

        if _HAS_VLLM_OFFLOAD:
            self.medium = _Medium.STORAGE
        # Fast non-blocking state guard (never held across network or disk I/O)
        self._lock = threading.Lock()
        # Map 32-byte sha256 -> None (LRU order)
        self._present: OrderedDict[bytes, None] = OrderedDict()
        self._storing: set[bytes] = set()
        # Async peer lookup state (guarded by _lock; probe I/O runs on _probe_executor)
        self._cache_generation: int = 0
        self._peer_cache: dict[bytes, _PeerLocationEntry] = {}
        self._pending_probe_shas: OrderedDict[bytes, None] = OrderedDict()
        self._inflight_probe_shas: set[bytes] = set()
        self._req_probe_deadlines: dict[Any, float] = {}
        self._probe_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="spark-kv-sched-probe")
            if self.shared_tier.peer_urls
            else None
        )
        # Telemetry counters (total + delta since last get_stats() scrape)
        self._total_hits = 0
        self._total_misses = 0
        self._total_stores = 0
        self._total_evictions = 0
        self._delta_hits = 0
        self._delta_misses = 0
        self._delta_stores = 0
        self._delta_evictions = 0
        self._peer_retries = 0
        self._peer_probe_batches_submitted = 0
        self._peer_probe_timeouts = 0
        self._config_info_emitted = False
        for k in load_persisted_ring_keys(self.ring_path):
            self._remember_sha(k)
        _ACTIVE_MANAGERS.append(self)
        logger.info(
            "SparkNVMeOffloadingManager initialized from %s (%d persisted blocks, shared_tier=%s, async_peer=%s)",
            self.ring_path,
            len(self._present),
            self.shared_tier.enabled,
            self._async_peer_lookup and bool(self.shared_tier.peer_urls),
        )

    def _remember_sha(self, sha_key: bytes) -> None:
        with self._lock:
            self._present[sha_key] = None
            self._present.move_to_end(sha_key)
            while len(self._present) > self.max_entries:
                self._present.popitem(last=False)
                self._total_evictions += 1
                self._delta_evictions += 1

    def on_new_request(self, req_context: Any) -> Any:
        return _RequestOffloadingContext() if _HAS_VLLM_OFFLOAD else {}

    def on_request_finished(self, req_context: Any) -> None:
        rk = _req_key_from_context(req_context)
        if rk is not None:
            with self._lock:
                self._req_probe_deadlines.pop(rk, None)

    def _record_peer_probe_results(
        self,
        batch: list[bytes],
        gen: int,
        res: dict[bytes, tuple[tuple[int, ...], bool]],
    ) -> None:
        now = time.monotonic()
        with self._lock:
            for sha in batch:
                self._inflight_probe_shas.discard(sha)
            if gen != self._cache_generation:
                return
            if len(self._peer_cache) > 65_536:
                self._peer_cache.clear()
            for sha in batch:
                owners, confirmed = res.get(sha, ((), False))
                if owners:
                    ttl = self.shared_tier.peer_hit_ttl_s
                    self._peer_cache[sha] = _PeerLocationEntry(
                        owners=owners,
                        expires_at=now + ttl,
                        generation=gen,
                        confirmed_miss=False,
                    )
                else:
                    ttl = self.shared_tier.peer_miss_ttl_s if confirmed else 0.25
                    self._peer_cache[sha] = _PeerLocationEntry(
                        owners=(),
                        expires_at=now + ttl,
                        generation=gen,
                        confirmed_miss=confirmed,
                    )

    def lookup(self, key: Any, req_context: Any) -> Any:
        sha = offload_key_to_sha256(key, namespace=self.namespace)
        with self._lock:
            if sha in self._present:
                self._present.move_to_end(sha)
                self._total_hits += 1
                self._delta_hits += 1
                return _LookupResult.HIT if _HAS_VLLM_OFFLOAD else "HIT"
            if sha in self._storing:
                self._total_hits += 1
                self._delta_hits += 1
                return _LookupResult.HIT_PENDING if _HAS_VLLM_OFFLOAD else "HIT_PENDING"

        # Layer 2 Multi-Pair Fallback outside lock
        if self.shared_tier.enabled:
            if self.shared_tier.shared_dir is not None and self.shared_tier.has_block_l3(sha):
                with self._lock:
                    self._total_hits += 1
                    self._delta_hits += 1
                return _LookupResult.HIT if _HAS_VLLM_OFFLOAD else "HIT"

            if self.shared_tier.peer_urls:
                now = time.monotonic()
                with self._lock:
                    entry = self._peer_cache.get(sha)
                    if (
                        entry is not None
                        and entry.generation == self._cache_generation
                        and now < entry.expires_at
                    ):
                        if entry.owners:
                            self._total_hits += 1
                            self._delta_hits += 1
                            return _LookupResult.HIT if _HAS_VLLM_OFFLOAD else "HIT"
                        self._total_misses += 1
                        self._delta_misses += 1
                        return _LookupResult.MISS if _HAS_VLLM_OFFLOAD else "MISS"

                # Fast exit if all peers are currently in circuit-breaker backoff
                if not self.shared_tier._active_peers():
                    with self._lock:
                        self._total_misses += 1
                        self._delta_misses += 1
                    return _LookupResult.MISS if _HAS_VLLM_OFFLOAD else "MISS"

                # Non-blocking async batched RETRY when invoked from vLLM scheduler
                # (req_context is not None). Direct/legacy calls with req_context=None
                # or SPARK_KV_PEER_ASYNC_LOOKUP=0 perform a single immediate probe.
                if (
                    self._async_peer_lookup
                    and req_context is not None
                    and self._probe_executor is not None
                ):
                    rk = _req_key_from_context(req_context)
                    with self._lock:
                        if len(self._req_probe_deadlines) > 4096:
                            # Evict expired deadlines lazily
                            self._req_probe_deadlines = {
                                k: dl
                                for k, dl in self._req_probe_deadlines.items()
                                if dl > now
                            }
                        deadline = self._req_probe_deadlines.get(rk)
                        if deadline is None:
                            deadline = now + self._peer_probe_deadline_s
                            self._req_probe_deadlines[rk] = deadline
                        if now >= deadline:
                            self._peer_probe_timeouts += 1
                            self._total_misses += 1
                            self._delta_misses += 1
                            return _LookupResult.MISS if _HAS_VLLM_OFFLOAD else "MISS"
                        if (
                            sha not in self._inflight_probe_shas
                            and sha not in self._pending_probe_shas
                            and len(self._pending_probe_shas) < self._max_pending_probes_per_step
                        ):
                            self._pending_probe_shas[sha] = None
                        self._peer_retries += 1
                    return _LookupResult.RETRY if _HAS_VLLM_OFFLOAD else "RETRY"

                # Synchronous fallback (only when req_context is None or async disabled)
                with self._lock:
                    gen = self._cache_generation
                res = self.shared_tier.has_blocks_peer_batch([sha])
                self._record_peer_probe_results([sha], gen, res)
                owners, _confirmed = res.get(sha, ((), False))
                if owners:
                    with self._lock:
                        self._total_hits += 1
                        self._delta_hits += 1
                    return _LookupResult.HIT if _HAS_VLLM_OFFLOAD else "HIT"

        with self._lock:
            self._total_misses += 1
            self._delta_misses += 1
        return _LookupResult.MISS if _HAS_VLLM_OFFLOAD else "MISS"

    def on_schedule_end(self, context: Any = None) -> bool:
        """Flush accumulated async peer lookup probes onto the background probe pool.

        Strictly non-blocking: never waits on network I/O on the scheduler thread.
        Returns True when async peer probes remain pending (vLLM 1221 contract).
        """
        if self._probe_executor is None:
            return False
        batch: list[bytes] = []
        with self._lock:
            if not self._pending_probe_shas:
                return bool(self._inflight_probe_shas)
            now = time.monotonic()
            gen = self._cache_generation
            for sha in list(self._pending_probe_shas.keys()):
                if sha in self._inflight_probe_shas:
                    continue
                entry = self._peer_cache.get(sha)
                if (
                    entry is not None
                    and entry.generation == gen
                    and now < entry.expires_at
                ):
                    continue
                self._inflight_probe_shas.add(sha)
                batch.append(sha)
            self._pending_probe_shas.clear()
            if batch:
                self._peer_probe_batches_submitted += 1

        if not batch:
            return self.has_pending_work()

        def _run_probe(keys_batch: list[bytes] = batch, batch_gen: int = gen) -> None:
            try:
                res = self.shared_tier.has_blocks_peer_batch(keys_batch)
            except Exception:
                logger.debug("Async peer KV probe batch failed", exc_info=True)
                res = {}
            self._record_peer_probe_results(keys_batch, batch_gen, res)

        try:
            self._probe_executor.submit(_run_probe)
        except RuntimeError:
            # Executor shut down
            self._record_peer_probe_results(batch, gen, {})
        return self.has_pending_work()

    def has_pending_work(self) -> bool:
        with self._lock:
            return bool(self._pending_probe_shas or self._inflight_probe_shas)

    def commit_hits(
        self,
        keys: Collection[Any],
        req_context: Any,
    ) -> dict[Any, Any] | None:
        """Commit to reading ``keys`` after a converged lookup (vLLM 1221 contract)."""
        if not keys:
            return None
        unique_keys = list(dict.fromkeys(keys))
        now = time.monotonic()
        with self._lock:
            gen = self._cache_generation
            for key in unique_keys:
                sha = offload_key_to_sha256(key, namespace=self.namespace)
                if sha in self._present:
                    self._present.move_to_end(sha)
                    continue
                if self.shared_tier.enabled:
                    if self.shared_tier.shared_dir is not None and self.shared_tier.has_block_l3(sha):
                        continue
                    entry = self._peer_cache.get(sha)
                    if (
                        entry is not None
                        and entry.generation == gen
                        and entry.owners
                        and now < entry.expires_at + 5.0
                    ):
                        continue
                return None
        src = _CacheHitSource.DISK if _HAS_VLLM_OFFLOAD else "DISK"
        return dict.fromkeys(unique_keys, src)

    def on_step_end(self, context: Any) -> Any:
        """Complete finished worker loads/stores and return StepResult (vLLM 1221 contract)."""
        transfers = getattr(context, "transfers", ()) or ()
        for transfer in transfers:
            if getattr(transfer, "trigger", None) is not None:
                self.complete_store(
                    transfer.keys,
                    transfer.req_context,
                    trigger=transfer.trigger,
                    success=bool(getattr(transfer, "success", True)),
                )
            else:
                self.complete_load(transfer.keys, transfer.req_context)
        pending = self.has_pending_work()
        stats = self.get_stats() if _HAS_VLLM_OFFLOAD else None
        if _StepResult is not None:
            return _StepResult(pending=pending, events=[], stats=stats)
        return {"pending": pending, "events": [], "stats": stats}

    def get_load_source(self, key: Any, req_context: Any) -> Any:
        return _CacheHitSource.DISK if _HAS_VLLM_OFFLOAD else "DISK"

    def prepare_load(self, keys: Collection[Any], req_context: Any) -> SparkNVMeLoadStoreSpec:
        key_list = list(keys)
        peer_routes: dict[bytes, tuple[int, ...]] = {}
        if self.shared_tier.peer_urls:
            now = time.monotonic()
            with self._lock:
                gen = self._cache_generation
                for k in key_list:
                    sha = offload_key_to_sha256(k, namespace=self.namespace)
                    if sha in self._present:
                        continue
                    entry = self._peer_cache.get(sha)
                    if (
                        entry is not None
                        and entry.generation == gen
                        and entry.owners
                        and now < entry.expires_at + 5.0
                    ):
                        peer_routes[sha] = entry.owners
        return SparkNVMeLoadStoreSpec(key_list, peer_routes=peer_routes or None)

    def complete_load(self, keys: Collection[Any], req_context: Any) -> None:
        rk = _req_key_from_context(req_context)
        with self._lock:
            if rk is not None:
                self._req_probe_deadlines.pop(rk, None)
            for key in keys:
                sha = offload_key_to_sha256(key, namespace=self.namespace)
                if sha in self._present:
                    self._present.move_to_end(sha)

    def prepare_store(
        self,
        keys: Collection[Any],
        req_context: Any,
        *,
        trigger: Any = None,
    ) -> Any:
        keys_to_store: list[Any] = []
        with self._lock:
            for k in keys:
                sha = offload_key_to_sha256(k, namespace=self.namespace)
                if sha not in self._present and sha not in self._storing:
                    self._storing.add(sha)
                    keys_to_store.append(k)
        spec = SparkNVMeLoadStoreSpec(keys_to_store)
        if _HAS_VLLM_OFFLOAD:
            return _PrepareStoreOutput(
                keys_to_store=keys_to_store,
                store_spec=spec,
                evicted_keys=[],
            )
        return {"keys_to_store": keys_to_store, "store_spec": spec, "evicted_keys": []}

    def complete_store(
        self,
        keys: Collection[Any],
        req_context: Any,
        *,
        trigger: Any = None,
        success: bool = True,
    ) -> None:
        with self._lock:
            for k in keys:
                sha = offload_key_to_sha256(k, namespace=self.namespace)
                self._storing.discard(sha)
                if success:
                    self._present[sha] = None
                    self._present.move_to_end(sha)
                    while len(self._present) > self.max_entries:
                        self._present.popitem(last=False)
                        self._total_evictions += 1
                        self._delta_evictions += 1
                    self._total_stores += 1
                    self._delta_stores += 1

    def config_info(self) -> list[dict[str, str]]:
        """Report static NVMe KV offload facts for ``vllm:kv_offload_config_info``."""
        return [
            {
                "backend": "spark_nvme_io_uring",
                "capacity_gib": str(max(1, self.capacity_bytes // (1024**3))),
                "io_mode": "o_direct" if self.direct else "buffered",
                "blocks_per_chunk": str(self.blocks_per_chunk),
            }
        ]

    def snapshot_stats(self) -> dict[str, Any]:
        """Return cumulative NVMe manager telemetry for ``GET /v1/kv/stats`` and tests."""
        with self._lock:
            total_lookups = self._total_hits + self._total_misses
            out = {
                "backend": "spark_nvme_io_uring",
                "ring_path": self.ring_path,
                "capacity_gib": round(self.capacity_bytes / (1024**3), 2),
                "io_mode": "o_direct" if self.direct else "buffered",
                "resident_blocks": len(self._present),
                "in_flight_stores": len(self._storing),
                "hits_total": self._total_hits,
                "misses_total": self._total_misses,
                "hit_rate": round(self._total_hits / total_lookups, 4) if total_lookups else 0.0,
                "stores_total": self._total_stores,
                "evictions_total": self._total_evictions,
                "peer_async_lookup": self._async_peer_lookup and bool(self.shared_tier.peer_urls),
                "peer_retries_total": self._peer_retries,
                "peer_probe_batches_submitted": self._peer_probe_batches_submitted,
                "peer_probe_timeouts": self._peer_probe_timeouts,
                "peer_cache_entries": len(self._peer_cache),
            }
        out["shared_tier"] = self.shared_tier.snapshot_stats()
        return out

    def get_stats(self) -> Any:
        """Emit NVMe KV metrics into vLLM's ``OffloadingConnectorStats`` -> ``/metrics``."""
        if not _HAS_VLLM_OFFLOAD:
            return self.snapshot_stats()
        stats = _OffloadingConnectorStats()
        with self._lock:
            if not self._config_info_emitted:
                stats.set_info(self.config_info())
                self._config_info_emitted = True
            stats.set_gauge(SPARK_NVME_METRIC_RESIDENT_BLOCKS, len(self._present))
            if self._delta_hits:
                stats.increase_counter(SPARK_NVME_METRIC_HITS, self._delta_hits)
                self._delta_hits = 0
            if self._delta_misses:
                stats.increase_counter(SPARK_NVME_METRIC_MISSES, self._delta_misses)
                self._delta_misses = 0
            if self._delta_stores:
                stats.increase_counter(SPARK_NVME_METRIC_STORES, self._delta_stores)
                self._delta_stores = 0
            if self._delta_evictions:
                stats.increase_counter(SPARK_NVME_METRIC_EVICTIONS, self._delta_evictions)
                self._delta_evictions = 0
        return stats

    def reset_cache(self) -> None:
        with self._lock:
            self._cache_generation += 1
            self._present.clear()
            self._storing.clear()
            self._peer_cache.clear()
            self._pending_probe_shas.clear()
            self._req_probe_deadlines.clear()
        self.shared_tier.clear_peer_cache()

    def shutdown(self) -> None:
        try:
            _ACTIVE_MANAGERS.remove(self)
        except ValueError:
            pass
        pool = self._probe_executor
        self._probe_executor = None
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        self.shared_tier.close()
        return None


def _extract_vbatch_from_device_pointers(
    device_ptrs: Any,
    keys: list[Any],
    blocks_per_chunk: int,
    *,
    namespace: str = "ds41v2",
) -> tuple[list[bytes], list[list[tuple[int, int]]]]:
    """Group vLLM ``DevicePointers`` into ``(sha256_keys, segment_lists)`` for vbatch I/O."""
    sha_keys: list[bytes] = []
    segs_list: list[list[tuple[int, int]]] = []
    key_idx = 0

    if _iter_pointer_groups is not None and hasattr(device_ptrs, "group_block_counts"):
        groups = _iter_pointer_groups(device_ptrs, blocks_per_chunk)
        for g in groups:
            dev_blk = 0
            for i in range(g.n_chunks):
                key = keys[key_idx]
                key_idx += 1
                file_blk_start = g.skip if i == 0 else 0
                capacity = blocks_per_chunk - file_blk_start
                n_blks = min(capacity, g.group_size - dev_blk)
                segs: list[tuple[int, int]] = []
                for d in range(g.n_data_refs):
                    base = g.dev_ptr_offset + d * g.group_size + dev_blk
                    for b in range(n_blks):
                        idx = base + b
                        segs.append(
                            (int(device_ptrs.ptrs[idx]), int(device_ptrs.sizes[idx]))
                        )
                sha_keys.append(offload_key_to_sha256(key, namespace=namespace))
                segs_list.append(segs)
                dev_blk += n_blks
    else:
        # Simplified mock DevicePointers path for offline unit testing
        for key, segs in zip(keys, device_ptrs):
            sha_keys.append(offload_key_to_sha256(key, namespace=namespace))
            segs_list.append([(int(p), int(s)) for p, s in segs])
            key_idx += 1

    if key_idx != len(keys):
        raise AssertionError(
            f"DevicePointers chunk count mismatch: consumed {key_idx} vs {len(keys)} keys"
        )
    return sha_keys, segs_list


class SparkNVMeOffloadingWorker(_OffloadingWorker):  # type: ignore[misc]
    """Worker-side async ``io_uring`` + ``O_DIRECT`` KV ring transfer engine.

    Dispatches batched multi-segment writes/reads via ``KVNVMeStore.submit_*_vbatch``
    on a dedicated background I/O thread pool after waiting on the GPU's
    ``ready_event`` (zero main-thread stalls, zero ``fsync()`` on active serving
    critical paths — index persistence uses an idle-debounced flusher + shutdown
    hook).
    """

    def __init__(
        self,
        *,
        store: Any,
        blocks_per_chunk: int = 1,
        namespace: str = "ds41v2",
        sync_every_n_stores: int = 0,
        sync_debounce_s: float = 1.5,
        sync_max_interval_s: float | None = None,
        shared_tier: SharedTierKVClient | None = None,
        max_pending_promotions: int = 32,
    ) -> None:
        self.store = store
        self.blocks_per_chunk = max(1, int(blocks_per_chunk))
        self.namespace = namespace
        self.shared_tier: SharedTierKVClient = (
            shared_tier if shared_tier is not None else SharedTierKVClient.from_env()
        )
        # sync_every_n_stores=0 disables inline fsync() on the hot serving path
        # (relying on the bounded idle-debounced background flusher + shutdown sync).
        self.sync_every_n_stores = max(0, int(sync_every_n_stores))
        self.sync_debounce_s = max(0.05, float(sync_debounce_s))
        if sync_max_interval_s is None:
            try:
                sync_max_interval_s = float(
                    os.environ.get("SPARK_NVME_KV_INDEX_MAX_INTERVAL_S", "5.0")
                )
            except ValueError:
                sync_max_interval_s = 5.0
        self.sync_max_interval_s = max(self.sync_debounce_s, float(sync_max_interval_s))
        self._store_count = 0
        self._sync_lock = threading.Lock()
        self._flush_exec_lock = threading.Lock()
        self._sync_timer: threading.Timer | None = None
        self._dirty_index = False
        self._dirty_since: float = 0.0
        self._closed = False
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="spark-nvme-kv")
        self._l3_pool = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="spark-kv-l3")
            if self.shared_tier.enabled
            else None
        )
        self._promote_pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="spark-kv-promote")
            if self.shared_tier.enabled
            else None
        )
        self._promote_sem = threading.Semaphore(max(1, int(max_pending_promotions)))
        self._promote_lock = threading.Lock()
        self._promote_futs: set[Future[Any]] = set()
        # Stage-level timing & promotion telemetry
        self._metrics_lock = threading.Lock()
        self._store_jobs_total = 0
        self._load_jobs_total = 0
        self._store_ready_wait_s = 0.0
        self._store_queue_wait_s = 0.0
        self._store_native_io_s = 0.0
        self._load_ready_wait_s = 0.0
        self._load_native_io_s = 0.0
        self._load_peer_fetch_s = 0.0
        self._load_scatter_s = 0.0
        self._load_local_fallback_hits = 0
        self._promote_queued_total = 0
        self._promote_dropped_total = 0
        self._index_syncs_total = 0

        self._jobs: dict[int, _PendingNVMeJob] = {}
        _ACTIVE_WORKERS.append(self)
        try:
            import atexit

            atexit.register(self._flush_index_safe)
        except Exception:
            pass

    def read_local_block_bytes(self, sha_raw: bytes) -> bytes | None:
        """Read a verified block from the local L2 NVMe ring store (for peer HTTP serving)."""
        if self._closed or len(sha_raw) != 32:
            return None
        fn = getattr(self.store, "read_block_bytes", None)
        if callable(fn):
            return fn(sha_raw)
        # Fallback to read-only ring reader (handles native libkv_nvme_store DS41KVI1 `.idx`!)
        rpath = str(getattr(self.store, "ring_path", "") or "").strip()
        if rpath:
            return _RO_RING_CACHE.read_block(rpath, sha_raw.hex())
        return None

    def _flush_index_safe(self) -> None:
        with self._sync_lock:
            timer = self._sync_timer
            self._sync_timer = None
            if timer is not None:
                timer.cancel()
            if not self._dirty_index or self._closed:
                return
            self._dirty_index = False
            self._dirty_since = 0.0
        with self._flush_exec_lock:
            try:
                self.store.sync_index()
                with self._metrics_lock:
                    self._index_syncs_total += 1
            except Exception:
                logger.debug("Debounced NVMe KV index sync skipped", exc_info=True)

    def _schedule_debounced_index_sync(self) -> None:
        """Schedule debounced ``sync_index()`` with a bounded max publication interval.

        Prevents continuous store traffic from starving ``.idx`` publication
        indefinitely so cross-set ``kvpeer`` readers see fresh blocks within
        ``sync_max_interval_s`` (default 5.0 s).
        """
        now = time.monotonic()
        with self._sync_lock:
            if self._closed:
                return
            if not self._dirty_index:
                self._dirty_index = True
                self._dirty_since = now
            elapsed_dirty = now - self._dirty_since
            remaining_max = self.sync_max_interval_s - elapsed_dirty
            if remaining_max <= 0.0:
                # Hit max interval: keep any armed soon-firing timer or fire immediately
                if self._sync_timer is not None and self._sync_timer.is_alive():
                    return
                delay = 0.05
            else:
                delay = min(self.sync_debounce_s, max(0.05, remaining_max))
                if self._sync_timer is not None:
                    self._sync_timer.cancel()
            t = threading.Timer(delay, self._flush_index_safe)
            t.daemon = True
            t.name = "spark-nvme-idx-sync"
            self._sync_timer = t
            t.start()

    def _wait_store_job(self, native_id: int) -> tuple[bool, int, float | None]:
        """Wait on a native/fallback store job and return ``(ok, nbytes, native_io_s)``."""
        fn = getattr(self.store, "wait_detailed", None)
        if callable(fn):
            comp = fn(native_id)
            native_s = max(0.0, float(comp.get("elapsed_us", 0.0)) / 1e6)
            return bool(comp.get("ok", False)), int(comp.get("bytes_transferred", 0)), native_s
        ok, nbytes = self.store.wait(native_id)
        return bool(ok), int(nbytes), None

    def _submit_async_host_promotion(self, items: list[tuple[bytes, bytes]]) -> None:
        """Promote fetched peer/L3 blocks to local NVMe asynchronously from immutable host bytes.

        Never blocks load completion / TTFT and never touches GPU KV pages after
        load completes (zero GPU-block reuse race). Bounded via semaphore so
        burst traffic cannot grow host memory unboundedly.
        """
        if not items or self._closed or self._promote_pool is None:
            return
        if not self._promote_sem.acquire(blocking=False):
            with self._metrics_lock:
                self._promote_dropped_total += len(items)
            return
        with self._metrics_lock:
            self._promote_queued_total += len(items)

        def _promote(batch: list[tuple[bytes, bytes]] = items) -> None:
            try:
                if self._closed:
                    return
                # Keep ctypes byte buffers alive for the duration of submit + wait!
                p_keys: list[bytes] = []
                p_bufs: list[Any] = []
                p_ops: list[tuple[int, int]] = []
                for sha, blob in batch:
                    if not blob:
                        continue
                    cbuf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
                    p_bufs.append(cbuf)
                    p_keys.append(sha)
                    p_ops.append((ctypes.addressof(cbuf), len(blob)))
                if not p_keys:
                    return
                p_id = self.store.submit_write_batch(p_keys, p_ops)
                p_ok, _p_bytes, _ = self._wait_store_job(p_id)
                if p_ok:
                    self._schedule_debounced_index_sync()
                    with self.shared_tier._lock:
                        self.shared_tier.promoted_to_local_nvme += len(p_keys)
                    for mgr in list(_ACTIVE_MANAGERS):
                        for pk in p_keys:
                            mgr._remember_sha(pk)
                del p_bufs
            except Exception:
                logger.debug("Async host-buffer peer -> local NVMe promotion skipped", exc_info=True)
            finally:
                self._promote_sem.release()

        try:
            fut = self._promote_pool.submit(_promote)
        except RuntimeError:
            self._promote_sem.release()
            return
        with self._promote_lock:
            self._promote_futs.add(fut)
        fut.add_done_callback(lambda f: self._discard_promote_fut(f))

    def _discard_promote_fut(self, fut: Future[Any]) -> None:
        with self._promote_lock:
            self._promote_futs.discard(fut)

    def flush_promotions(self, timeout_s: float = 10.0) -> None:
        """Wait for all currently queued background peer promotions to finish."""
        with self._promote_lock:
            pending = list(self._promote_futs)
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        for fut in pending:
            rem = max(0.01, deadline - time.monotonic())
            try:
                fut.result(timeout=rem)
            except Exception:
                pass

    def snapshot_worker_stats(self) -> dict[str, Any]:
        with self._metrics_lock:
            return {
                "store_jobs_total": self._store_jobs_total,
                "load_jobs_total": self._load_jobs_total,
                "store_ready_wait_s": round(self._store_ready_wait_s, 6),
                "store_queue_wait_s": round(self._store_queue_wait_s, 6),
                "store_native_io_s": round(self._store_native_io_s, 6),
                "load_ready_wait_s": round(self._load_ready_wait_s, 6),
                "load_native_io_s": round(self._load_native_io_s, 6),
                "load_peer_fetch_s": round(self._load_peer_fetch_s, 6),
                "load_scatter_s": round(self._load_scatter_s, 6),
                "load_local_fallback_hits": self._load_local_fallback_hits,
                "promote_queued_total": self._promote_queued_total,
                "promote_dropped_total": self._promote_dropped_total,
                "index_syncs_total": self._index_syncs_total,
            }

    def _record_ready_event(self) -> Any:
        try:
            import torch

            if torch.cuda.is_available():
                ev = torch.Event()
                ev.record()
                return ev
        except Exception:
            pass
        return None

    def _dispatch(
        self,
        job_id: int,
        device_ptrs: Any,
        keys: list[Any],
        *,
        is_store: bool,
        peer_routes: Mapping[bytes, tuple[int, ...]] | None = None,
    ) -> bool:
        sha_keys, segs_list = _extract_vbatch_from_device_pointers(
            device_ptrs, keys, self.blocks_per_chunk, namespace=self.namespace
        )
        ready_ev = self._record_ready_event()
        t0 = time.perf_counter()

        def _run() -> tuple[bool, int, float]:
            ev_t0 = time.perf_counter()
            if ready_ev is not None:
                # Fast-path skip synchronize when the previous step already retired.
                if not hasattr(ready_ev, "query") or not ready_ev.query():
                    ready_ev.synchronize()
            ready_wait = max(0.0, time.perf_counter() - ev_t0)
            if not sha_keys:
                return True, 0, 1e-6
            io_t0 = time.perf_counter()
            if is_store:
                native_id = self.store.submit_write_vbatch(sha_keys, segs_list)
                ok, nbytes, native_s = self._wait_store_job(native_id)
                io_elapsed = max(1e-6, time.perf_counter() - io_t0)
                q_wait = max(0.0, io_elapsed - native_s) if native_s is not None else 0.0
                with self._metrics_lock:
                    self._store_jobs_total += 1
                    self._store_ready_wait_s += ready_wait
                    self._store_queue_wait_s += q_wait
                    self._store_native_io_s += native_s if native_s is not None else io_elapsed
                if ok:
                    if self.sync_every_n_stores > 0:
                        with self._sync_lock:
                            self._store_count += 1
                            should_sync = (self._store_count % self.sync_every_n_stores) == 0
                        if should_sync:
                            with self._flush_exec_lock:
                                self.store.sync_index()
                            with self._metrics_lock:
                                self._index_syncs_total += 1
                    else:
                        self._schedule_debounced_index_sync()
                    # Non-blocking L3 shared-storage mirror (atomic write-once, zero locks)
                    if self.shared_tier.shared_dir is not None and self._l3_pool is not None:
                        blobs: list[tuple[bytes, bytes]] = []
                        for sha, segs in zip(sha_keys, segs_list):
                            if not self.shared_tier.has_block_l3(sha):
                                blob = _copy_segments_to_bytes(segs)
                                if blob:
                                    blobs.append((sha, blob))
                        if blobs:
                            def _mirror(items: list[tuple[bytes, bytes]] = blobs) -> None:
                                for s_k, b_val in items:
                                    self.shared_tier.write_block_l3(s_k, b_val)

                            self._l3_pool.submit(_mirror)
                return bool(ok), int(nbytes), io_elapsed

            # Load path: fast-path local NVMe when shared_tier is disabled
            if not self.shared_tier.enabled:
                native_id = self.store.submit_read_vbatch(sha_keys, segs_list)
                ok, nbytes, native_s = self._wait_store_job(native_id)
                io_elapsed = max(1e-6, time.perf_counter() - io_t0)
                with self._metrics_lock:
                    self._load_jobs_total += 1
                    self._load_ready_wait_s += ready_wait
                    self._load_native_io_s += native_s if native_s is not None else io_elapsed
                return bool(ok), int(nbytes), io_elapsed

            # Multi-pair load: serve local L2 NVMe hits directly, fetch misses from L3/peers
            local_mask = self.store.contains_batch(sha_keys)
            local_keys: list[bytes] = []
            local_segs: list[list[tuple[int, int]]] = []
            remote_items: list[tuple[bytes, list[tuple[int, int]]]] = []
            for sha, segs, is_local in zip(sha_keys, segs_list, local_mask):
                if is_local:
                    local_keys.append(sha)
                    local_segs.append(segs)
                else:
                    remote_items.append((sha, segs))

            ok = True
            total_bytes = 0
            local_io_s = 0.0
            if local_keys:
                native_id = self.store.submit_read_vbatch(local_keys, local_segs)
                loc_ok, loc_bytes, native_s = self._wait_store_job(native_id)
                local_io_s = native_s if native_s is not None else max(0.0, time.perf_counter() - io_t0)
                if loc_ok:
                    total_bytes += int(loc_bytes)
                else:
                    # Local read failed (e.g., ring eviction or CRC error between contains & read):
                    # recover via shared tier / peers before failing the load job!
                    for sha, segs in zip(local_keys, local_segs):
                        remote_items.append((sha, segs))
                    with self._metrics_lock:
                        self._load_local_fallback_hits += len(local_keys)

            peer_fetch_s = 0.0
            scatter_s = 0.0
            if remote_items:
                expected_sizes = {
                    sha: sum(int(sz) for _, sz in segs) for sha, segs in remote_items
                }
                pf_t0 = time.perf_counter()
                fetched = self.shared_tier.fetch_blocks(
                    [sha for sha, _ in remote_items],
                    peer_routes=peer_routes,
                    expected_sizes=expected_sizes,
                )
                peer_fetch_s = max(0.0, time.perf_counter() - pf_t0)

                sc_t0 = time.perf_counter()
                promote_items: list[tuple[bytes, bytes]] = []
                for sha, segs in remote_items:
                    blob = fetched.get(sha)
                    if blob is None or not _copy_bytes_to_segments(blob, segs):
                        ok = False
                    else:
                        total_bytes += len(blob)
                        promote_items.append((sha, blob))
                scatter_s = max(0.0, time.perf_counter() - sc_t0)

                # Async host-buffer promotion into local L2 NVMe ring (zero TTFT stall!)
                if promote_items:
                    self._submit_async_host_promotion(promote_items)

            io_elapsed = max(1e-6, time.perf_counter() - io_t0)
            with self._metrics_lock:
                self._load_jobs_total += 1
                self._load_ready_wait_s += ready_wait
                self._load_native_io_s += local_io_s
                self._load_peer_fetch_s += peer_fetch_s
                self._load_scatter_s += scatter_s
            return bool(ok), int(total_bytes), io_elapsed

        fut = self._pool.submit(_run)
        self._jobs[int(job_id)] = _PendingNVMeJob(
            job_id=int(job_id), future=fut, start_time=t0
        )
        return True

    def submit_store(
        self, job_id: int, device_ptrs: Any, dst_spec: Any
    ) -> bool:
        keys = getattr(dst_spec, "keys", dst_spec)
        return self._dispatch(job_id, device_ptrs, list(keys), is_store=True)

    def submit_load(
        self,
        job_id: int,
        src_spec: Any,
        device_ptrs: Any,
        expedited: bool = False,
    ) -> bool:
        keys = getattr(src_spec, "keys", src_spec)
        peer_routes = getattr(src_spec, "peer_routes", None)
        return self._dispatch(
            job_id,
            device_ptrs,
            list(keys),
            is_store=False,
            peer_routes=peer_routes,
        )

    def get_finished(self) -> list[Any]:
        results: list[Any] = []
        done_ids: list[int] = []
        for jid, pending in self._jobs.items():
            if not pending.future.done():
                continue
            elapsed = max(1e-9, time.perf_counter() - pending.start_time)
            try:
                ok, nbytes, io_elapsed = pending.future.result()
                elapsed = max(1e-9, float(io_elapsed))
            except Exception:
                logger.exception("NVMe KV transfer job %d raised", jid)
                ok, nbytes = False, 0
                elapsed = max(1e-9, time.perf_counter() - pending.start_time)
            if _HAS_VLLM_OFFLOAD:
                results.append(
                    _TransferResult(
                        job_id=jid,
                        success=ok,
                        transfer_size=nbytes,
                        transfer_time=elapsed,
                    )
                )
            else:
                results.append(
                    {
                        "job_id": jid,
                        "success": ok,
                        "transfer_size": nbytes,
                        "transfer_time": elapsed,
                    }
                )
            done_ids.append(jid)
        for jid in done_ids:
            del self._jobs[jid]
        return results

    def wait(self, job_ids: set[int]) -> None:
        for jid in job_ids:
            pending = self._jobs.get(int(jid))
            if pending is not None:
                pending.future.result()

    def is_ready(self) -> bool:
        return True

    def shutdown(self) -> None:
        with self._sync_lock:
            self._closed = True
            timer = self._sync_timer
            self._sync_timer = None
            if timer is not None:
                timer.cancel()
        try:
            _ACTIVE_WORKERS.remove(self)
        except ValueError:
            pass
        try:
            for pending in list(self._jobs.values()):
                try:
                    pending.future.result()
                except Exception:
                    pass
            self._jobs.clear()
            self._pool.shutdown(wait=True)
            if self._promote_pool is not None:
                self._promote_pool.shutdown(wait=True)
            if self._l3_pool is not None:
                self._l3_pool.shutdown(wait=True)
        finally:
            self.shared_tier.close()
            self.store.close()


class SparkNVMeOffloadingSpec(_OffloadingSpec):  # type: ignore[misc]
    """vLLM ``OffloadingSpec`` using Track A's persistent NVMe ``io_uring`` ring."""

    @classmethod
    def config_info_keys(cls, extra_config: dict[str, Any]) -> tuple[str, ...]:
        return ("backend", "capacity_gib", "io_mode", "blocks_per_chunk")

    @classmethod
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, Any]:
        if not _HAS_VLLM_OFFLOAD:
            return {
                SPARK_NVME_METRIC_HITS: "counter",
                SPARK_NVME_METRIC_MISSES: "counter",
                SPARK_NVME_METRIC_STORES: "counter",
                SPARK_NVME_METRIC_EVICTIONS: "counter",
                SPARK_NVME_METRIC_RESIDENT_BLOCKS: "gauge",
            }
        return {
            SPARK_NVME_METRIC_HITS: _OffloadingCounterMetadata(
                documentation="Total NVMe KV ring lookup hits (including pending stores).",
            ),
            SPARK_NVME_METRIC_MISSES: _OffloadingCounterMetadata(
                documentation="Total NVMe KV ring lookup misses.",
            ),
            SPARK_NVME_METRIC_STORES: _OffloadingCounterMetadata(
                documentation="Total KV blocks persisted to the NVMe ring store.",
            ),
            SPARK_NVME_METRIC_EVICTIONS: _OffloadingCounterMetadata(
                documentation="Total KV blocks evicted from the NVMe ring manager index.",
            ),
            SPARK_NVME_METRIC_RESIDENT_BLOCKS: _OffloadingGaugeMetadata(
                documentation="Number of 256-token KV blocks currently indexed in the NVMe ring.",
            ),
        }

    def __init__(self, config: Any):
        if _HAS_VLLM_OFFLOAD:
            super().__init__(config)
            extra = dict(self.extra_config)
            blocks_per_chunk = int(self.blocks_per_chunk)
        else:
            extra = dict(getattr(config, "extra_config", config))
            blocks_per_chunk = int(extra.get("blocks_per_chunk", 1))
        self._blocks_per_chunk = blocks_per_chunk
        self.ring_path = str(
            extra.get(
                "ring_path",
                os.environ.get("SPARK_NVME_KV_RING_PATH", "/var/cache/deepseek-kv/kv_ring.bin"),
            )
        )
        self.capacity_bytes = int(
            extra.get("capacity_bytes", 256 * (1024**3))
        )
        self.queue_depth = int(extra.get("queue_depth", 32))
        self.direct = bool(extra.get("direct", True))
        self.verify_crc = bool(extra.get("verify_crc", True))
        self.register_cuda = bool(extra.get("register_cuda", True))
        self.cpuset = extra.get("cpuset")
        base_ns = str(extra.get("namespace", "ds41v2"))
        tpb = getattr(self, "tokens_per_block", None)
        _LEGACY_DS41_TPB = (
            128, 128, 128, 128, 128, 128, 128, 256,
            64, 64, 64,
            128, 128, 128, 128, 128, 128, 128, 128,
        )
        if (
            "namespace" not in extra
            and isinstance(tpb, tuple)
            and len(tpb) > 0
            and tpb != _LEGACY_DS41_TPB
        ):
            layout_tag = hashlib.sha256(
                ",".join(str(x) for x in tpb).encode("utf-8")
            ).hexdigest()[:8]
            self.namespace = f"{base_ns}:g{layout_tag}"
        else:
            self.namespace = base_ns
        self._shared_tier = SharedTierKVClient.from_env(
            extra=extra, verify_crc=self.verify_crc
        )
        self._manager: SparkNVMeOffloadingManager | None = None
        self._worker: SparkNVMeOffloadingWorker | None = None

    def get_manager(self) -> SparkNVMeOffloadingManager:
        if self._manager is None:
            self._manager = SparkNVMeOffloadingManager(
                ring_path=self.ring_path,
                namespace=self.namespace,
                capacity_bytes=self.capacity_bytes,
                direct=self.direct,
                blocks_per_chunk=self._blocks_per_chunk,
                shared_tier=self._shared_tier,
            )
        return self._manager

    def get_worker(self, kv_caches: Any = None) -> SparkNVMeOffloadingWorker:
        if self._worker is None:
            store = open_kv_nvme_store(
                ring_path=self.ring_path,
                capacity_bytes=self.capacity_bytes,
                queue_depth=self.queue_depth,
                block_align=DS41_KV_ODIRECT_ALIGN,
                direct=self.direct,
                verify_crc=self.verify_crc,
                register_cuda=self.register_cuda,
                cpuset=self.cpuset,
            )
            self._worker = SparkNVMeOffloadingWorker(
                store=store,
                blocks_per_chunk=self._blocks_per_chunk,
                namespace=self.namespace,
                shared_tier=self._shared_tier,
            )
        return self._worker


class SparkIOUringFSWorker(_FSOffloadingWorker):  # type: ignore[misc]
    """Drop-in ``FSOffloadingWorker`` backend (``fs_backend="spark_io_uring"``)."""

    def __init__(
        self,
        *,
        file_mapper: Any,
        blocks_per_file: int,
        device: Any = None,
        kv_caches: Any = None,
        root_dir: str = "/var/cache/deepseek-kv",
        extra_config: Mapping[str, Any] | None = None,
    ) -> None:
        if _HAS_VLLM_OFFLOAD:
            super().__init__(file_mapper=file_mapper, blocks_per_file=blocks_per_file)
        extra = dict(extra_config or {})
        self.root_dir = str(root_dir)
        ring_path = str(
            extra.get("ring_path", str(Path(root_dir) / "kv_ring.bin"))
        )
        capacity_bytes = int(extra.get("capacity_bytes", 256 * (1024**3)))
        self.store = open_kv_nvme_store(
            ring_path=ring_path,
            capacity_bytes=capacity_bytes,
            queue_depth=int(extra.get("queue_depth", 32)),
            block_align=DS41_KV_ODIRECT_ALIGN,
            direct=bool(extra.get("direct", True)),
            verify_crc=bool(extra.get("verify_crc", True)),
            register_cuda=bool(extra.get("register_cuda", True)),
            cpuset=extra.get("cpuset"),
        )
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="spark-fs-kv")

    def submit_io(
        self,
        file_ops: list[tuple[str, list[Any]]],
        is_store: bool,
        ready_event: Any,
    ) -> list[Future[Any]]:
        def _execute() -> None:
            if ready_event is not None:
                ready_event.synchronize()
            keys: list[bytes] = []
            segs_list: list[list[tuple[int, int]]] = []
            for file_path, ops in file_ops:
                keys.append(offload_key_to_sha256(file_path, namespace="ds41fs"))
                segs_list.append(
                    [(int(op.device_ptr), int(op.size_bytes)) for op in ops]
                )
            if not keys:
                return
            if is_store:
                jid = self.store.submit_write_vbatch(keys, segs_list)
            else:
                jid = self.store.submit_read_vbatch(keys, segs_list)
            ok, _nbytes = self.store.wait(jid)
            if not ok:
                raise IOError(
                    f"SparkIOUringFSWorker {'store' if is_store else 'load'} failed "
                    f"for {len(keys)} key(s)"
                )

        return [self._pool.submit(_execute)]

    def shutdown_dispatch(self) -> None:
        self._pool.shutdown(wait=True)

    def shutdown_backend(self) -> None:
        self.store.close()


def install_nvme_kv_connector_hook(
    *,
    offloading_spec_factory_cls: Any | None = None,
    fs_worker_factory_cls: Any | None = None,
) -> bool:
    """Idempotently register ``SparkNVMeOffloadingSpec`` and ``spark_io_uring``."""
    global _HOOK_INSTALLED
    is_default = offloading_spec_factory_cls is None and fs_worker_factory_cls is None
    if is_default and _HOOK_INSTALLED:
        return True

    if offloading_spec_factory_cls is None and is_default:
        try:
            from vllm.v1.kv_offload.factory import (
                OffloadingSpecFactory as _OffloadingSpecFactory,
            )

            offloading_spec_factory_cls = _OffloadingSpecFactory
        except ImportError:
            offloading_spec_factory_cls = None

    if fs_worker_factory_cls is None and is_default:
        try:
            from vllm.v1.kv_offload.fs.factory import (
                FSWorkerFactory as _FSWorkerFactory,
            )

            fs_worker_factory_cls = _FSWorkerFactory
        except ImportError:
            fs_worker_factory_cls = None

    registered = False
    if offloading_spec_factory_cls is not None:
        reg = getattr(offloading_spec_factory_cls, "_registry", {})
        # Always register collision-free TrellisMXNVMeOffloadingSpec (for spark-ds41f-1221
        # where upstream spark_ds41 registers its own SparkNVMeOffloadingSpec), and keep
        # SparkNVMeOffloadingSpec registered on 1209/legacy builds when unclaimed.
        if "TrellisMXNVMeOffloadingSpec" not in reg:
            offloading_spec_factory_cls.register_spec(
                "TrellisMXNVMeOffloadingSpec",
                "spark_ds41_trellismx.nvme_kv_connector",
                "SparkNVMeOffloadingSpec",
            )
        if "SparkNVMeOffloadingSpec" not in reg:
            offloading_spec_factory_cls.register_spec(
                "SparkNVMeOffloadingSpec",
                "spark_ds41_trellismx.nvme_kv_connector",
                "SparkNVMeOffloadingSpec",
            )
        registered = True

    if fs_worker_factory_cls is not None:
        reg = getattr(fs_worker_factory_cls, "_registry", {})
        if "spark_io_uring" not in reg:
            fs_worker_factory_cls.register_backend(
                "spark_io_uring",
                "spark_ds41_trellismx.nvme_kv_connector",
                "SparkIOUringFSWorker",
            )
        registered = True

    # Allow local committed-block OffloadingConnector alongside spark_ds41's
    # attention-sink rejection (sink.py never exposes provisional draft-0 slots
    # to the prefix cache; only full committed 256-token blocks are offloaded).
    if is_default:
        try:
            from spark_ds41.runner import mixin as _runner_mixin

            for attr_name in dir(_runner_mixin):
                obj = getattr(_runner_mixin, attr_name)
                if isinstance(obj, type) and hasattr(obj, "_init_sink"):
                    orig_init_sink = obj._init_sink
                    if not getattr(orig_init_sink, "_ds41_1214_offload_sink_ok", False):

                        def _patched_init_sink(
                            self_runner: Any, *args: Any, _orig=orig_init_sink, **kwargs: Any
                        ) -> Any:
                            vcfg = getattr(self_runner, "vllm_config", None)
                            ktc = getattr(vcfg, "kv_transfer_config", None)
                            is_local_offload = (
                                ktc is not None
                                and getattr(ktc, "kv_connector", None)
                                == "OffloadingConnector"
                            )
                            if not is_local_offload:
                                return _orig(self_runner, *args, **kwargs)
                            vcfg.kv_transfer_config = None
                            try:
                                return _orig(self_runner, *args, **kwargs)
                            finally:
                                vcfg.kv_transfer_config = ktc

                        _patched_init_sink._ds41_1214_offload_sink_ok = True  # type: ignore[attr-defined]
                        obj._init_sink = _patched_init_sink
                    break
        except Exception:
            logger.debug("Optional _init_sink OffloadingConnector compat skipped", exc_info=True)

    if is_default and registered:
        _HOOK_INSTALLED = True
    return registered
