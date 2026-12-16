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
import json
import logging
import os
from pathlib import Path
import re
import secrets
import socket
import struct
import threading
import time
from typing import Any
import urllib.error
import urllib.request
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
_CUDA_MEMCPY_DEFAULT: int = 4


def _get_cudart() -> Any:
    global _CUDART_LIB, _CUDART_CHECKED
    if _CUDART_CHECKED:
        return _CUDART_LIB
    _CUDART_CHECKED = True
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
            _CUDART_LIB = lib
            return lib
        except OSError:
            continue
    return None


def _copy_segments_to_bytes(segments: list[tuple[int, int]]) -> bytes:
    """Copy multi-segment KV block (host or CUDA UMA/device ptrs) into contiguous bytes."""
    total = sum(int(sz) for _, sz in segments)
    if total <= 0:
        return b""
    cudart = _get_cudart()
    if cudart is not None:
        buf = (ctypes.c_ubyte * total)()
        base_dst = ctypes.addressof(buf)
        pos = 0
        ok = True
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
                ok = False
                break
            pos += sz_i
        if ok:
            return bytes(buf)
    return b"".join(ctypes.string_at(int(ptr), int(sz)) for ptr, sz in segments if int(sz) > 0)


def _copy_bytes_to_segments(blob: bytes, segments: list[tuple[int, int]]) -> bool:
    """Scatter contiguous bytes back into multi-segment KV pointers (host or CUDA)."""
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
        ok = True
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
                ok = False
                break
            pos += sz_i
        if ok:
            return True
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


class SharedTierKVClient:
    """Layer 2 Cross-Pair L3 Shared Disk (`SPARK_KV_SHARED_DIR`) + Peer HTTP Fetch (`SPARK_KV_PEER_URLS`).

    Zero overhead when both ``shared_dir`` and ``peer_urls`` are unset.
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
    ) -> None:
        self.shared_dir: Path | None = Path(shared_dir) if str(shared_dir).strip() else None
        self.peer_urls: list[str] = _parse_peer_urls(peer_urls)
        self.peer_api_key: str = str(peer_api_key or "").strip()
        self.peer_timeout_s: float = max(0.2, min(30.0, float(peer_timeout_s)))
        self.replica_id: str = str(replica_id or "").strip()
        self.verify_crc: bool = bool(verify_crc)

        self._lock = threading.Lock()
        self._peer_failures: dict[str, int] = {u: 0 for u in self.peer_urls}
        self._peer_backoff_until: dict[str, float] = {u: 0.0 for u in self.peer_urls}
        # Short-TTL cache for peer presence probes so repeated scheduler lookups stay O(1)
        self._peer_has_cache: dict[str, tuple[bool, float]] = {}

        # Telemetry counters
        self.l3_hits = 0
        self.l3_writes = 0
        self.peer_hits = 0
        self.peer_bytes_fetched = 0
        self.peer_errors = 0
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

    def _active_peers(self) -> list[str]:
        now = time.monotonic()
        with self._lock:
            return [u for u in self.peer_urls if now >= self._peer_backoff_until.get(u, 0.0)]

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

    def has_block_peer(self, sha_bytes: bytes) -> bool:
        """Probe configured peers via ``POST /v1/kv/blocks/has`` with circuit breaker & TTL cache."""
        if not self.peer_urls or len(sha_bytes) != 32:
            return False
        sha_hex = sha_bytes.hex()
        now = time.monotonic()
        with self._lock:
            cached = self._peer_has_cache.get(sha_hex)
            if cached is not None and now < cached[1]:
                return cached[0]
        body = json.dumps({"keys": [sha_hex]}).encode("utf-8")
        found = False
        for peer in self._active_peers():
            try:
                req = urllib.request.Request(
                    f"{peer}/v1/kv/blocks/has",
                    data=body,
                    headers=self._headers(),
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.peer_timeout_s) as resp:
                    data = json.loads(resp.read(65_536).decode("utf-8"))
                self._record_peer_ok(peer)
                present = data.get("present") if isinstance(data, dict) else None
                if isinstance(present, list) and sha_hex in present:
                    found = True
                    break
            except Exception:
                self._record_peer_err(peer)
        with self._lock:
            if len(self._peer_has_cache) > 8192:
                self._peer_has_cache.clear()
            self._peer_has_cache[sha_hex] = (found, now + (5.0 if found else 1.0))
        return found

    def fetch_blocks(self, sha_keys: list[bytes]) -> dict[bytes, bytes]:
        """Fetch missing KV blocks from L3 shared dir first, then HTTP peers (binary ``SKVB``)."""
        found: dict[bytes, bytes] = {}
        remaining: list[bytes] = []
        for sha in sha_keys:
            if sha in found:
                continue
            blob = self.read_block_l3(sha)
            if blob is not None:
                found[sha] = blob
            else:
                remaining.append(sha)

        if not remaining or not self.peer_urls:
            return found

        for peer in self._active_peers():
            if not remaining:
                break
            # Fetch in bounded chunks of MAX_KV_PEER_FETCH_KEYS
            still_missing: list[bytes] = []
            for start in range(0, len(remaining), MAX_KV_PEER_FETCH_KEYS):
                chunk = remaining[start : start + MAX_KV_PEER_FETCH_KEYS]
                payload_json = json.dumps({"keys": [k.hex() for k in chunk]}).encode("utf-8")
                try:
                    req = urllib.request.Request(
                        f"{peer}/v1/kv/blocks/fetch",
                        data=payload_json,
                        headers=self._headers(),
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=self.peer_timeout_s) as resp:
                        raw = resp.read(MAX_KV_PEER_RESPONSE_BYTES)
                    decoded, n_crc_err = decode_skvb_batch(raw, verify_crc=self.verify_crc)
                    self._record_peer_ok(peer)
                    if n_crc_err:
                        with self._lock:
                            self.crc_errors += n_crc_err
                    for k in chunk:
                        blob = decoded.get(k)
                        if blob is not None:
                            found[k] = blob
                            with self._lock:
                                self.peer_hits += 1
                                self.peer_bytes_fetched += len(blob)
                            # Mirror peer-fetched block into L3 if shared_dir is also mounted
                            if self.shared_dir is not None:
                                self.write_block_l3(k, blob)
                        else:
                            still_missing.append(k)
                except Exception:
                    self._record_peer_err(peer)
                    still_missing.extend(chunk)
            remaining = still_missing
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
            k for k in sha_hex_list[:MAX_KV_PEER_FETCH_KEYS] if is_valid_sha256_hex(k)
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
    """Read persisted 32-byte SHA-256 keys from a ring index (read-only, zero lock race)."""
    keys: set[bytes] = set()
    # 1. Check POSIX JSON index
    json_idx = Path(f"{ring_path}.idx.json")
    if json_idx.exists():
        try:
            data = json.loads(json_idx.read_text(encoding="utf-8"))
            for k_hex, _rec in data.get("entries", []):
                keys.add(bytes.fromhex(str(k_hex)))
            return keys
        except Exception:
            pass
    # 2. Check optional native helper `load_index_keys(ring_path)` if Track A exports it
    for mod_name in ("csrc.kv_nvme_store", "kv_nvme_store"):
        try:
            mod = __import__(mod_name, fromlist=["load_index_keys"])
            fn = getattr(mod, "load_index_keys", None)
            if callable(fn):
                return set(fn(str(ring_path)))
        except Exception:
            continue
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

    _HAS_VLLM_OFFLOAD = True
except ImportError:
    _HAS_VLLM_OFFLOAD = False
    _OffloadingSpec = object  # type: ignore[misc,assignment]
    _OffloadingManager = object  # type: ignore[misc,assignment]
    _OffloadingWorker = object  # type: ignore[misc,assignment]
    _FSOffloadingWorker = object  # type: ignore[misc,assignment]
    _LoadStoreSpec = object  # type: ignore[misc,assignment]
    _iter_pointer_groups = None


class SparkNVMeLoadStoreSpec(_LoadStoreSpec):  # type: ignore[misc]
    """Load/store descriptor carrying content-addressed vLLM ``OffloadKey`` items."""

    def __init__(self, keys: list[Any]):
        self.keys = list(keys)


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
        if _HAS_VLLM_OFFLOAD:
            self.medium = _Medium.STORAGE
        # Thread-safe LRU guard (Worker background promotions call _remember_sha)
        self._lock = threading.Lock()
        # Map 32-byte sha256 -> None (LRU order)
        self._present: OrderedDict[bytes, None] = OrderedDict()
        self._storing: set[bytes] = set()
        # Telemetry counters (total + delta since last get_stats() scrape)
        self._total_hits = 0
        self._total_misses = 0
        self._total_stores = 0
        self._total_evictions = 0
        self._delta_hits = 0
        self._delta_misses = 0
        self._delta_stores = 0
        self._delta_evictions = 0
        self._config_info_emitted = False
        for k in load_persisted_ring_keys(self.ring_path):
            self._remember_sha(k)
        _ACTIVE_MANAGERS.append(self)
        logger.info(
            "SparkNVMeOffloadingManager initialized from %s (%d persisted blocks, shared_tier=%s)",
            self.ring_path,
            len(self._present),
            self.shared_tier.enabled,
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
        # Layer 2 Multi-Pair Fallback outside lock: L3 shared disk -> Peer HTTP check
        if self.shared_tier.enabled:
            if self.shared_tier.has_block_l3(sha) or self.shared_tier.has_block_peer(sha):
                with self._lock:
                    self._total_hits += 1
                    self._delta_hits += 1
                return _LookupResult.HIT if _HAS_VLLM_OFFLOAD else "HIT"
        with self._lock:
            self._total_misses += 1
            self._delta_misses += 1
        return _LookupResult.MISS if _HAS_VLLM_OFFLOAD else "MISS"

    def get_load_source(self, key: Any, req_context: Any) -> Any:
        return _CacheHitSource.DISK if _HAS_VLLM_OFFLOAD else "DISK"

    def prepare_load(self, keys: Collection[Any], req_context: Any) -> SparkNVMeLoadStoreSpec:
        return SparkNVMeLoadStoreSpec(list(keys))

    def complete_load(self, keys: Collection[Any], req_context: Any) -> None:
        with self._lock:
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
            self._present.clear()
            self._storing.clear()

    def shutdown(self) -> None:
        try:
            _ACTIVE_MANAGERS.remove(self)
        except ValueError:
            pass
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
        shared_tier: SharedTierKVClient | None = None,
    ) -> None:
        self.store = store
        self.blocks_per_chunk = max(1, int(blocks_per_chunk))
        self.namespace = namespace
        self.shared_tier: SharedTierKVClient = (
            shared_tier if shared_tier is not None else SharedTierKVClient.from_env()
        )
        # sync_every_n_stores=0 disables inline fsync() on the hot serving path
        # (relying on the idle-debounced background flusher + shutdown sync).
        self.sync_every_n_stores = max(0, int(sync_every_n_stores))
        self.sync_debounce_s = max(0.05, float(sync_debounce_s))
        self._store_count = 0
        self._sync_lock = threading.Lock()
        self._sync_timer: threading.Timer | None = None
        self._dirty_index = False
        self._closed = False
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="spark-nvme-kv")
        self._l3_pool = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="spark-kv-l3")
            if self.shared_tier.enabled
            else None
        )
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
        try:
            self.store.sync_index()
        except Exception:
            logger.debug("Debounced NVMe KV index sync skipped", exc_info=True)

    def _schedule_debounced_index_sync(self) -> None:
        with self._sync_lock:
            if self._closed:
                return
            self._dirty_index = True
            if self._sync_timer is not None:
                self._sync_timer.cancel()
            t = threading.Timer(self.sync_debounce_s, self._flush_index_safe)
            t.daemon = True
            t.name = "spark-nvme-idx-sync"
            self._sync_timer = t
            t.start()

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
    ) -> bool:
        sha_keys, segs_list = _extract_vbatch_from_device_pointers(
            device_ptrs, keys, self.blocks_per_chunk, namespace=self.namespace
        )
        ready_ev = self._record_ready_event()
        t0 = time.perf_counter()

        def _run() -> tuple[bool, int, float]:
            if ready_ev is not None:
                # Fast-path skip synchronize when the previous step already retired.
                if not hasattr(ready_ev, "query") or not ready_ev.query():
                    ready_ev.synchronize()
            if not sha_keys:
                return True, 0, 1e-6
            io_t0 = time.perf_counter()
            if is_store:
                native_id = self.store.submit_write_vbatch(sha_keys, segs_list)
                ok, nbytes = self.store.wait(native_id)
                io_elapsed = max(1e-6, time.perf_counter() - io_t0)
                if ok:
                    if self.sync_every_n_stores > 0:
                        with self._sync_lock:
                            self._store_count += 1
                            should_sync = (self._store_count % self.sync_every_n_stores) == 0
                        if should_sync:
                            self.store.sync_index()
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
                ok, nbytes = self.store.wait(native_id)
                io_elapsed = max(1e-6, time.perf_counter() - io_t0)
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
            if local_keys:
                native_id = self.store.submit_read_vbatch(local_keys, local_segs)
                loc_ok, loc_bytes = self.store.wait(native_id)
                ok = ok and bool(loc_ok)
                total_bytes += int(loc_bytes)

            if remote_items:
                fetched = self.shared_tier.fetch_blocks([sha for sha, _ in remote_items])
                promote_keys: list[bytes] = []
                promote_segs: list[list[tuple[int, int]]] = []
                for sha, segs in remote_items:
                    blob = fetched.get(sha)
                    if blob is None or not _copy_bytes_to_segments(blob, segs):
                        ok = False
                    else:
                        total_bytes += len(blob)
                        promote_keys.append(sha)
                        promote_segs.append(segs)
                # Auto-promote fetched blocks into local L2 NVMe ring!
                if promote_keys:
                    try:
                        p_id = self.store.submit_write_vbatch(promote_keys, promote_segs)
                        p_ok, _ = self.store.wait(p_id)
                        if p_ok:
                            self._schedule_debounced_index_sync()
                            with self.shared_tier._lock:
                                self.shared_tier.promoted_to_local_nvme += len(promote_keys)
                            for mgr in list(_ACTIVE_MANAGERS):
                                for pk in promote_keys:
                                    mgr._remember_sha(pk)
                    except Exception:
                        logger.debug("L3/peer -> local NVMe promotion skipped", exc_info=True)

            io_elapsed = max(1e-6, time.perf_counter() - io_t0)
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
        return self._dispatch(job_id, device_ptrs, list(keys), is_store=False)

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
            if self._l3_pool is not None:
                self._l3_pool.shutdown(wait=True)
        finally:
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
        self.namespace = str(extra.get("namespace", "ds41v2"))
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
