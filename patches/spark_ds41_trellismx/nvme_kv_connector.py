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

from array import array
import atexit
from collections import OrderedDict, deque
from collections.abc import Collection, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import hashlib
import http.client
import json
import logging
import mmap
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import struct
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit
import weakref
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
DEFAULT_V070_KV_PEER_STREAM_BATCH_KEYS: int = 256
DEFAULT_V070_KV_PEER_RING_MIB: int = 32
DEFAULT_V070_KV_PEER_RING_SLOT_BYTES: int = 256 * 1024
DEFAULT_KV_PEER_FETCH_TARGET_BYTES: int = 16 * 1024 * 1024
DEFAULT_V070_KV_PEER_STREAM_TARGET_BYTES: int = 64 * 1024 * 1024
DEFAULT_V080_KV_PEER_STRIPES: int = 4
MAX_V080_KV_PEER_STRIPES: int = 8
MAX_KV_PEER_RESPONSE_BYTES: int = 128 * 1024 * 1024


def is_v070_kvpeer_stream_enabled() -> bool:
    """Return True iff Wave-2 ``SPARK_V070_KVPEER_STREAM=1`` is enabled (default ``0``)."""
    raw = os.environ.get("SPARK_V070_KVPEER_STREAM", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def is_v080_kvpeer_v2_enabled() -> bool:
    """Return True iff ``SPARK_V080_KVPEER_V2=1`` is enabled (default ``0``)."""
    raw = os.environ.get("SPARK_V080_KVPEER_V2", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def is_v080_kv_zerocopy_enabled() -> bool:
    """Return True iff ``SPARK_V080_KV_ZEROCOPY=1`` is enabled (default ``0``)."""
    raw = os.environ.get("SPARK_V080_KV_ZEROCOPY", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def is_v080_nvme_qos_enabled() -> bool:
    """Return True iff ``SPARK_V080_NVME_QOS=1`` is enabled (default ``0``)."""
    raw = os.environ.get("SPARK_V080_NVME_QOS", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def get_v080_kvpeer_stripes() -> int:
    """Return parallel fetch stripe count (`[1, 8]`, default ``4`` when `KVPEER_V2=1` else ``1``)."""
    if not is_v080_kvpeer_v2_enabled():
        return 1
    raw = os.environ.get("SPARK_V080_KVPEER_STRIPES", str(DEFAULT_V080_KV_PEER_STRIPES)).strip()
    try:
        val = int(raw, 10)
    except ValueError:
        val = DEFAULT_V080_KV_PEER_STRIPES
    return max(1, min(MAX_V080_KV_PEER_STRIPES, val))


_RING_EPOCH_MAGIC: bytes = b"DSEP"
_RING_EPOCH_LEGACY_STRUCT = struct.Struct("<4sIQ")
_RING_EPOCH_STRUCT = struct.Struct("<4sIQI")


def _write_ring_reset_epoch(ring_path: str, generation: int) -> None:
    """Atomically publish cross-process ``reset_cache()`` epoch ``<ring_path>.epoch``.

    Maintains monotonic epochs across restarts and propagates any ``OSError`` to
    the caller so ``reset_cache()`` never acknowledges an unpersisted epoch (#441 P1-10).
    """
    rp = str(ring_path or "").strip()
    if not rp:
        return
    target = Path(f"{rp}.epoch")
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    gen_u64 = max(0, int(generation))
    prefix = _RING_EPOCH_LEGACY_STRUCT.pack(_RING_EPOCH_MAGIC, 1, gen_u64)
    crc = zlib.crc32(prefix) & 0xFFFFFFFF
    payload = _RING_EPOCH_STRUCT.pack(_RING_EPOCH_MAGIC, 1, gen_u64, crc)
    tmp = parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, target)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_ring_reset_epoch(ring_path: str) -> int:
    """Read authoritative persistent ``reset_cache()`` epoch from ``<ring_path>.epoch``.

    Returns ``0`` only when ``<ring_path>.epoch`` does not exist yet; raises
    ``OSError`` if an existing ``.epoch`` file is unreadable or corrupt (#441 P1-10).
    """
    rp = str(ring_path or "").strip()
    if not rp:
        return 0
    target = Path(f"{rp}.epoch")
    try:
        raw = target.read_bytes()
    except FileNotFoundError:
        return 0
    if len(raw) >= _RING_EPOCH_STRUCT.size:
        magic, ver, gen, exp_crc = _RING_EPOCH_STRUCT.unpack_from(raw, 0)
        if magic != _RING_EPOCH_MAGIC or ver != 1:
            raise OSError(f"Corrupt NVMe KV reset epoch header in {target}")
        got_crc = zlib.crc32(raw[: _RING_EPOCH_LEGACY_STRUCT.size]) & 0xFFFFFFFF
        if got_crc != exp_crc:
            raise OSError(f"Corrupt NVMe KV reset epoch CRC32 in {target}")
        return int(gen)
    if len(raw) == _RING_EPOCH_LEGACY_STRUCT.size:
        magic, ver, gen = _RING_EPOCH_LEGACY_STRUCT.unpack_from(raw, 0)
        if magic != _RING_EPOCH_MAGIC or ver != 1:
            raise OSError(f"Corrupt legacy NVMe KV reset epoch header in {target}")
        return int(gen)
    raise OSError(f"Truncated NVMe KV reset epoch file {target} ({len(raw)} B)")
_DS41_IDX_MAGIC: bytes = b"DS41KVI1"
_DS41_IDX_VERSION: int = 1
_DS41_IDX_HDR_STRUCT = struct.Struct("<8sIIQQQQII8s")
_DS41_IDX_REC_STRUCT = struct.Struct("<32sQIIIIQ")


def _build_crc32c_table() -> tuple[int, ...]:
    tbl: list[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (0x82F63B78 ^ (c >> 1)) if (c & 1) else (c >> 1)
        tbl.append(c)
    return tuple(tbl)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()


def _crc32c_pure_py(data: bytes | bytearray | memoryview) -> int:
    crc = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    mv = data if isinstance(data, memoryview) else memoryview(data)
    for b in mv.cast("B"):
        crc = (crc >> 8) ^ tbl[(crc ^ b) & 0xFF]
    return (~crc) & 0xFFFFFFFF


def _crc32c_verify_bytes(data: bytes | bytearray | memoryview, *, c_addr: int = 0) -> int:
    """Compute Castagnoli CRC32C via ``libkv_nvme_store.so`` (`__crc32cd`) or table-driven stdlib."""
    ro_lib = _get_kv_ro_index_lib()
    if ro_lib is not None:
        try:
            mv = data if isinstance(data, memoryview) else memoryview(data)
            n = mv.nbytes
            if n == 0:
                return 0
            if c_addr:
                return int(ro_lib.ds41_kv_crc32c(ctypes.c_void_p(int(c_addr)), ctypes.c_size_t(n)))
            if isinstance(data, bytes):
                return int(ro_lib.ds41_kv_crc32c(ctypes.c_char_p(data), ctypes.c_size_t(n)))
            if not mv.readonly and mv.c_contiguous:
                c_view = (ctypes.c_uint8 * n).from_buffer(mv)
                return int(ro_lib.ds41_kv_crc32c(ctypes.addressof(c_view), ctypes.c_size_t(n)))
        except Exception:
            pass
    for mod_name in ("csrc.kv_nvme_store", "kv_nvme_store"):
        try:
            mod = __import__(mod_name, fromlist=["_crc32c_fast"])
            fn = getattr(mod, "_crc32c_fast", None)
            if callable(fn):
                return int(fn(data))
        except Exception:
            continue
    return _crc32c_pure_py(data)


_KV_RO_LIB: Any = None
_KV_RO_LIB_CHECKED: bool = False
_KV_RO_LIB_LOCK = threading.Lock()


def _get_kv_ro_index_lib() -> Any:
    """Optional loader for C ``ds41_kv_ro_index_*`` symbols in ``libkv_nvme_store.so``."""
    global _KV_RO_LIB, _KV_RO_LIB_CHECKED
    if _KV_RO_LIB_CHECKED:
        return _KV_RO_LIB
    with _KV_RO_LIB_LOCK:
        if _KV_RO_LIB_CHECKED:
            return _KV_RO_LIB
        repo_root = Path(__file__).resolve().parents[2]
        candidates = [
            os.environ.get("DS41_KV_NVME_LIB", "").strip(),
            str(repo_root / "csrc" / "build" / "libkv_nvme_store.so"),
            str(repo_root / "csrc" / "libkv_nvme_store.so"),
            "/opt/deepseek-v41-1214/csrc/build/libkv_nvme_store.so",
            "/opt/deepseek-v41-1214/csrc/libkv_nvme_store.so",
            "/usr/local/lib/libkv_nvme_store.so",
        ]
        loaded = None
        for cand in candidates:
            if not cand or not os.path.isfile(cand):
                continue
            try:
                lib = ctypes.CDLL(cand)
                lib.ds41_kv_crc32c.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                lib.ds41_kv_crc32c.restype = ctypes.c_uint32
                if hasattr(lib, "ds41_kv_ro_index_open"):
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
                loaded = lib
                break
            except OSError:
                continue
        _KV_RO_LIB = loaded
        _KV_RO_LIB_CHECKED = True
        return loaded


class _MmapBinaryIdxView(Mapping[str, tuple[int, int, int, str]]):
    """Ref-counted zero-dict ``mmap`` view over a ``DS41KVI1`` ``.idx`` file (<1.5 MiB RSS at 260K keys).

    Uses explicit reader leases (``acquire()`` / ``release()`` / ``retire()``) so
    evicting or refreshing an ``.idx`` snapshot NEVER closes ``self._mm`` while an
    unlocked reader is mid-lookup.
    """

    def __init__(
        self,
        mm: mmap.mmap | bytes,
        *,
        num_entries: int,
        block_align: int,
        capacity_bytes: int,
        sorted_direct: bool,
        perm: array | None,
        prefix_dir: array,
    ) -> None:
        self._mm = mm
        self._num_entries = int(num_entries)
        self.block_align = int(block_align)
        self.capacity_bytes = int(capacity_bytes)
        self._sorted_direct = bool(sorted_direct)
        self._perm = perm
        self._prefix_dir = prefix_dir
        self._ref_lock = threading.Lock()
        self._refs: int = 1
        self._retired: bool = False
        self._closed: bool = False

    def _close_mmap_now(self) -> None:
        mm = self._mm
        if isinstance(mm, mmap.mmap):
            try:
                mm.close()
            except Exception:
                pass

    def acquire(self) -> bool:
        with self._ref_lock:
            if self._closed or (self._retired and self._refs <= 0):
                return False
            self._refs += 1
            return True

    def release(self) -> None:
        do_close = False
        with self._ref_lock:
            if self._refs > 0:
                self._refs -= 1
            if self._retired and self._refs == 0 and not self._closed:
                self._closed = True
                do_close = True
        if do_close:
            self._close_mmap_now()

    def retire(self) -> None:
        do_close = False
        with self._ref_lock:
            if self._retired:
                return
            self._retired = True
            if self._refs > 0:
                self._refs -= 1
            if self._refs == 0 and not self._closed:
                self._closed = True
                do_close = True
        if do_close:
            self._close_mmap_now()

    def close(self) -> None:
        self.retire()

    def _rec_offset_for_rank(self, rank: int) -> int:
        idx = rank if self._sorted_direct or self._perm is None else self._perm[rank]
        return _DS41_IDX_HDR_STRUCT.size + idx * _DS41_IDX_REC_STRUCT.size

    def _key_at_rank(self, rank: int) -> bytes:
        if not self.acquire():
            return b""
        try:
            pos = self._rec_offset_for_rank(rank)
            return bytes(self._mm[pos : pos + 32])
        finally:
            self.release()

    def lookup_raw_full(self, sha_raw: bytes) -> tuple[int, int, int, int, str] | None:
        """Return ``(offset, payload_bytes, aligned_bytes, crc32c, 'crc32c')`` or ``None``."""
        if len(sha_raw) != 32 or self._num_entries <= 0:
            return None
        if not self.acquire():
            return None
        try:
            b0 = sha_raw[0]
            lo = self._prefix_dir[b0]
            hi = self._prefix_dir[b0 + 1]
            mm = self._mm
            while lo < hi:
                mid = (lo + hi) >> 1
                pos = self._rec_offset_for_rank(mid)
                cand = mm[pos : pos + 32]
                if cand < sha_raw:
                    lo = mid + 1
                elif cand > sha_raw:
                    hi = mid
                else:
                    _k, offset, payload_bytes, aligned_bytes, rec_crc, _flags, _lru = (
                        _DS41_IDX_REC_STRUCT.unpack_from(mm, pos)
                    )
                    return (
                        int(offset),
                        int(payload_bytes),
                        int(aligned_bytes),
                        int(rec_crc),
                        "crc32c",
                    )
            return None
        finally:
            self.release()

    def contains_raw(self, sha_raw: bytes) -> bool:
        return self.lookup_raw_full(sha_raw) is not None

    def iter_raw_keys(self) -> Iterator[bytes]:
        if not self.acquire():
            return
        try:
            mm = self._mm
            hdr = _DS41_IDX_HDR_STRUCT.size
            rec_sz = _DS41_IDX_REC_STRUCT.size
            for i in range(self._num_entries):
                pos = hdr + i * rec_sz
                yield bytes(mm[pos : pos + 32])
        finally:
            self.release()

    def __len__(self) -> int:
        return self._num_entries

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str) or not is_valid_sha256_hex(key):
            return False
        return self.lookup_raw_full(bytes.fromhex(key)) is not None

    def __getitem__(self, key: str) -> tuple[int, int, int, str]:
        if not is_valid_sha256_hex(key):
            raise KeyError(key)
        rec = self.lookup_raw_full(bytes.fromhex(key))
        if rec is None:
            raise KeyError(key)
        offset, payload_bytes, _aligned_bytes, rec_crc, kind = rec
        return (offset, payload_bytes, rec_crc, kind)

    def __iter__(self) -> Iterator[str]:
        for raw_k in self.iter_raw_keys():
            yield raw_k.hex()


def _pread_ring_direct_or_dontneed(
    ring_path: str, offset: int, payload_len: int, aligned_len: int, block_align: int
) -> bytes | None:
    """Read ``payload_len`` bytes from ``ring_path`` using ``O_DIRECT`` or ``POSIX_FADV_DONTNEED``."""
    if payload_len <= 0 or offset < 0:
        return None
    align = max(DS41_KV_ODIRECT_ALIGN, int(block_align or DS41_KV_ODIRECT_ALIGN))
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
            dfd = os.open(str(ring_path), os.O_RDONLY | o_direct)
            scratch_mm = mmap.mmap(-1, aligned_len, access=mmap.ACCESS_WRITE)
            # Python 3.8+ os.preadv reads directly into an aligned page-backed mmap buffer!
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
        fd = os.open(str(ring_path), os.O_RDONLY)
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


class _ReadOnlyRingIndexCache:
    """Zero-dict ``mmap`` cached reader for local ``DS41KVI1`` ``.idx`` & ``.idx.json`` rings.

    Eliminates the ~200 MiB 258K-entry Python ``dict`` allocation spike that caused
    ``kvpeer`` OOMs under 256 MiB container limits while preserving post-``pread``
    CRC32C/CRC32 verification and ``O_DIRECT`` / ``POSIX_FADV_DONTNEED`` hygiene.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # idx_path_str -> (mtime_ns, size, MappingView)
        self._cache: dict[str, tuple[int, int, Mapping[str, tuple[int, int, int, str]]]] = {}

    def _load_binary_idx(
        self, idx_path: Path
    ) -> _MmapBinaryIdxView | None:
        fd = -1
        mm_obj: mmap.mmap | bytes | None = None
        try:
            fd = os.open(str(idx_path), os.O_RDONLY)
            st = os.fstat(fd)
            fsize = int(st.st_size)
            if fsize < _DS41_IDX_HDR_STRUCT.size:
                return None
            if fsize == _DS41_IDX_HDR_STRUCT.size:
                mm_obj = os.pread(fd, fsize, 0)
            else:
                mm_obj = mmap.mmap(fd, fsize, access=mmap.ACCESS_READ)
        except OSError:
            return None
        finally:
            if fd >= 0:
                fd_to_close = fd
                fd = -1
                try:
                    os.close(fd_to_close)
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
            ) = _DS41_IDX_HDR_STRUCT.unpack_from(mm_obj, 0)
            if magic != _DS41_IDX_MAGIC or version != _DS41_IDX_VERSION:
                if isinstance(mm_obj, mmap.mmap):
                    mm_obj.close()
                return None
            hdr_zeroed = bytearray(mm_obj[: _DS41_IDX_HDR_STRUCT.size])
            struct.pack_into("<I", hdr_zeroed, 52, 0)
            if _crc32c_verify_bytes(hdr_zeroed) != header_crc:
                if isinstance(mm_obj, mmap.mmap):
                    mm_obj.close()
                return None
            expected_len = _DS41_IDX_HDR_STRUCT.size + int(num_entries) * _DS41_IDX_REC_STRUCT.size
            if len(mm_obj) != expected_len:
                if isinstance(mm_obj, mmap.mmap):
                    mm_obj.close()
                return None
            if num_entries > 0:
                mv = memoryview(mm_obj)[_DS41_IDX_HDR_STRUCT.size : expected_len]
                try:
                    crc_ok = _crc32c_verify_bytes(mv) == table_crc
                finally:
                    mv.release()
                if not crc_ok:
                    if isinstance(mm_obj, mmap.mmap):
                        mm_obj.close()
                    return None
            elif table_crc != 0:
                if isinstance(mm_obj, mmap.mmap):
                    mm_obj.close()
                return None

            n = int(num_entries)
            hdr_sz = _DS41_IDX_HDR_STRUCT.size
            rec_sz = _DS41_IDX_REC_STRUCT.size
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

            return _MmapBinaryIdxView(
                mm_obj,
                num_entries=n,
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

    def get_entries(self, ring_path: str) -> Mapping[str, tuple[int, int, int, str]]:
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
                to_retire: list[Any] = []
                with self._lock:
                    old = self._cache.get(key_s)
                    if len(self._cache) > 16 and old is None:
                        to_retire.extend(view for _, _, view in self._cache.values())
                        self._cache.clear()
                    elif old is not None and old[2] is not parsed:
                        to_retire.append(old[2])
                    self._cache[key_s] = (sig[0], sig[1], parsed)
                for stale_view in to_retire:
                    retire_fn = getattr(stale_view, "retire", None) or getattr(
                        stale_view, "close", None
                    )
                    if callable(retire_fn):
                        retire_fn()
                return parsed
        return {}

    def has_batch_raw(self, ring_path: str, sha_raws: list[bytes]) -> list[bool]:
        if not ring_path or not sha_raws:
            return [False] * len(sha_raws)
        entries = self.get_entries(ring_path)
        if isinstance(entries, _MmapBinaryIdxView):
            return [entries.contains_raw(raw_k) for raw_k in sha_raws]
        if not entries:
            return [False] * len(sha_raws)
        return [raw_k.hex() in entries for raw_k in sha_raws]

    def read_block(self, ring_path: str, sha_hex: str) -> bytes | None:
        if not ring_path or not is_valid_sha256_hex(sha_hex):
            return None
        entries = self.get_entries(ring_path)
        if isinstance(entries, _MmapBinaryIdxView):
            full_rec = entries.lookup_raw_full(bytes.fromhex(sha_hex))
            if full_rec is None:
                return None
            offset, payload_len, aligned_len, expected_crc, crc_kind = full_rec
            block_align = entries.block_align
        else:
            rec = entries.get(sha_hex)
            if rec is None:
                return None
            offset, payload_len, expected_crc, crc_kind = rec
            aligned_len = (
                (payload_len + DS41_KV_ODIRECT_ALIGN - 1) // DS41_KV_ODIRECT_ALIGN
            ) * DS41_KV_ODIRECT_ALIGN
            block_align = DS41_KV_ODIRECT_ALIGN
        if payload_len <= 0 or offset < 0:
            return None
        blob = _pread_ring_direct_or_dontneed(
            ring_path, offset, payload_len, aligned_len, block_align
        )
        if blob is None or len(blob) != payload_len:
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
    return (
        os.environ.get("SPARK_KV_NVME_RING_PATH", "").strip()
        or os.environ.get("SPARK_NVME_KV_RING_PATH", "").strip()
        or os.environ.get("SPARK_KV_NVME_PATH", "").strip()
        or "/var/cache/deepseek-kv/kv_ring.bin"
    )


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
_CUDART_ERROR: bool = False
_CUDART_LOCK = threading.Lock()
_CUDA_MEMCPY_DEFAULT: int = 4


def _is_torch_cuda_active() -> bool:
    """Check whether PyTorch CUDA is already active in-process WITHOUT importing torch."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda_mod = getattr(torch_mod, "cuda", None)
    is_avail = getattr(cuda_mod, "is_available", None)
    if not callable(is_avail):
        return False
    try:
        return bool(is_avail())
    except Exception:
        return False


def _get_cudart() -> Any:
    """Thread-safe double-checked loader for ``libcudart`` (never exposes partial init).

    Returns ``None`` on CPU-only hosts/containers where ``cudaGetDeviceCount``
    reports no CUDA driver/device (so host-pointer tests & CPU-only tools work
    cleanly), and returns the loaded ``libcudart`` handle whenever a GPU device
    is present (in which case ``cudaMemcpy`` errors always fail closed).
    If ``cudaGetDeviceCount`` returns an unexpected CUDA driver/runtime error
    (other than ``cudaErrorNoDevice=100`` or ``cudaErrorInsufficientDriver=35``),
    sets ``_CUDART_ERROR = True`` so callers fail closed instead of host-deref!
    """
    global _CUDART_LIB, _CUDART_CHECKED, _CUDART_ERROR
    if _CUDART_CHECKED:
        return _CUDART_LIB
    with _CUDART_LOCK:
        if _CUDART_CHECKED:
            return _CUDART_LIB
        loaded = None
        saw_runtime_err = False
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
                        if rc == 0:
                            if dev_count.value <= 0:
                                loaded = None
                                break
                        elif rc in (35, 100):
                            # 35=cudaErrorInsufficientDriver, 100=cudaErrorNoDevice (CPU host)
                            loaded = None
                            break
                        else:
                            saw_runtime_err = True
                            loaded = None
                            break
                    except (TypeError, ValueError):
                        # Mocked CDLL in unit tests without real ctypes funcptr
                        pass
                loaded = lib
                break
            except OSError:
                continue
        _CUDART_ERROR = saw_runtime_err
        _CUDART_LIB = loaded
        _CUDART_CHECKED = True
        return loaded


def _is_cuda_active_or_broken() -> bool:
    cudart = _get_cudart()
    return cudart is not None or _CUDART_ERROR or _is_torch_cuda_active()


def _copy_segments_to_bytes(
    segments: list[tuple[int, int]], *, allow_host_fallback: bool = True
) -> bytes | None:
    """Copy multi-segment KV block (host or CUDA UMA/device ptrs) into contiguous bytes.

    Fail-closed safety invariant: whenever CUDA is active (or ``cudaGetDeviceCount``
    reported a runtime error), a missing ``libcudart`` or non-zero ``cudaMemcpy``
    MUST return ``None`` rather than falling back to CPU ``ctypes.string_at``
    (which would dereference CUDA device pointers and crash).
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
    if _CUDART_ERROR or _is_torch_cuda_active() or not allow_host_fallback:
        logger.error("CUDA runtime active/broken without usable cudaMemcpy; refusing host deref fallback")
        return None
    return b"".join(ctypes.string_at(int(ptr), int(sz)) for ptr, sz in segments if int(sz) > 0)


def _copy_ptr_to_segments(
    src_addr: int,
    total_bytes: int,
    segments: list[tuple[int, int]],
    *,
    allow_host_fallback: bool = True,
) -> bool:
    """Scatter ``total_bytes`` directly from C pointer ``src_addr`` into multi-segment KV pointers."""
    expected = sum(int(sz) for _, sz in segments)
    if int(total_bytes) != expected or src_addr <= 0:
        return total_bytes == 0 and expected == 0
    if expected == 0:
        return True
    cudart = _get_cudart()
    if cudart is not None:
        pos = 0
        for ptr, sz in segments:
            sz_i = int(sz)
            if sz_i <= 0:
                continue
            rc = cudart.cudaMemcpy(
                ctypes.c_void_p(int(ptr)),
                ctypes.c_void_p(int(src_addr) + pos),
                ctypes.c_size_t(sz_i),
                ctypes.c_int(_CUDA_MEMCPY_DEFAULT),
            )
            if rc != 0:
                logger.error(
                    "cudaMemcpy ring->KV failed (rc=%d, ptr=0x%x, bytes=%d); refusing host memmove fallback",
                    int(rc),
                    int(ptr),
                    sz_i,
                )
                return False
            pos += sz_i
        return True
    if _CUDART_ERROR or _is_torch_cuda_active() or not allow_host_fallback:
        logger.error("CUDA runtime active/broken without usable cudaMemcpy; refusing host memmove fallback")
        return False
    pos = 0
    for ptr, sz in segments:
        sz_i = int(sz)
        if sz_i > 0:
            ctypes.memmove(int(ptr), int(src_addr) + pos, sz_i)
            pos += sz_i
    return True


class _PeerRingLease:
    """Pinned, generation- & GPU-event-fenced view into ``_BoundedPeerStagingRing``.

    A leased span CANNOT be published until ``mark_crc_verified()`` is called,
    is invalidated across ``reset_cache()`` (``store_generation`` mismatch),
    and its physical slots CANNOT be reused by the ring until ALL pins are
    released AND any attached ``gpu_event.query()`` reports completion.
    """

    __slots__ = (
        "ring",
        "start_slot",
        "num_slots",
        "offset_bytes",
        "payload_len",
        "c_addr",
        "req_generation",
        "store_generation",
        "sha",
        "_crc_verified",
        "_released",
    )

    def __init__(
        self,
        *,
        ring: "_BoundedPeerStagingRing",
        start_slot: int,
        num_slots: int,
        offset_bytes: int,
        payload_len: int,
        c_addr: int,
        req_generation: int,
        store_generation: int,
        sha: bytes = b"",
    ) -> None:
        self.ring = ring
        self.start_slot = int(start_slot)
        self.num_slots = int(num_slots)
        self.offset_bytes = int(offset_bytes)
        self.payload_len = int(payload_len)
        self.c_addr = int(c_addr)
        self.req_generation = int(req_generation)
        self.store_generation = int(store_generation)
        self.sha = sha
        self._crc_verified = False
        self._released = False

    def writable_view(self) -> memoryview:
        return self.ring._slice_view(self.offset_bytes, self.payload_len)

    def mark_crc_verified(self, sha: bytes) -> None:
        self.sha = sha
        self._crc_verified = True
        self.ring._mark_span_verified(
            self.start_slot,
            self.num_slots,
            sha=sha,
            req_generation=self.req_generation,
            store_generation=self.store_generation,
        )

    def is_publishable(
        self,
        *,
        expected_req_generation: int | None = None,
        expected_store_generation: int | None = None,
    ) -> bool:
        if not self._crc_verified:
            return False
        if expected_req_generation is not None and self.req_generation != int(expected_req_generation):
            return False
        if expected_store_generation is not None and self.store_generation != int(expected_store_generation):
            return False
        return self.ring._is_span_valid(
            self.start_slot,
            self.num_slots,
            req_generation=self.req_generation,
            store_generation=self.store_generation,
        )

    def attach_gpu_event(self, gpu_event: Any) -> None:
        if gpu_event is not None:
            self.ring._attach_gpu_event(self.start_slot, self.num_slots, gpu_event)

    def acquire_pin(self) -> "_PeerRingLease":
        self.ring._adjust_pin(self.start_slot, self.num_slots, +1)
        dup = _PeerRingLease(
            ring=self.ring,
            start_slot=self.start_slot,
            num_slots=self.num_slots,
            offset_bytes=self.offset_bytes,
            payload_len=self.payload_len,
            c_addr=self.c_addr,
            req_generation=self.req_generation,
            store_generation=self.store_generation,
            sha=self.sha,
        )
        dup._crc_verified = self._crc_verified
        return dup

    def abort_unverified(self) -> None:
        self._crc_verified = False
        self.ring._invalidate_span(self.start_slot, self.num_slots)
        self.release()

    def quarantine(self) -> None:
        """Permanently fence this span from reuse when a CUDA completion fence fails (#433 P1-10)."""
        self._crc_verified = False
        self.ring._quarantine_span(self.start_slot, self.num_slots)
        self.release()

    def release(self) -> None:
        if not self._released:
            self._released = True
            self.ring._adjust_pin(self.start_slot, self.num_slots, -1)


class _BoundedPeerStagingRing:
    """Fixed ``32 MiB`` 4 KiB-aligned worker staging ring for Wave-2 ``SPARK_V070_KVPEER_STREAM=1``.

    Fences slot reclamation strictly by:
      1. ``pin_counts[slot] == 0`` (neither H2D scatter nor async NVMe promotion active),
      2. ``gpu_events[slot] is None or gpu_events[slot].query() == True`` (GPU DMA retired),
      3. ``store_generations[slot]`` invalidation on ``SparkNVMeOffloadingManager.reset_cache()``,
      4. ``req_generations[slot]`` + ``crc_verified[slot]`` before any consumer reads bytes.
    """

    def __init__(
        self,
        *,
        total_bytes: int | None = None,
        slot_bytes: int = DEFAULT_V070_KV_PEER_RING_SLOT_BYTES,
    ) -> None:
        if total_bytes is None:
            raw_mib = os.environ.get(
                "SPARK_V070_KVPEER_RING_MIB", str(DEFAULT_V070_KV_PEER_RING_MIB)
            ).strip()
            try:
                mib = max(4, min(256, int(raw_mib)))
            except ValueError:
                mib = DEFAULT_V070_KV_PEER_RING_MIB
            total_bytes = mib * 1024 * 1024
        self.slot_bytes = max(DS41_KV_ODIRECT_ALIGN, int(slot_bytes))
        self.num_slots = max(4, int(total_bytes) // self.slot_bytes)
        self.total_bytes = self.num_slots * self.slot_bytes

        self._mm = mmap.mmap(-1, self.total_bytes, access=mmap.ACCESS_WRITE)
        self._c_array = (ctypes.c_ubyte * self.total_bytes).from_buffer(self._mm)
        self._base_addr = int(ctypes.addressof(self._c_array))

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._cursor: int = 0
        self._closed: bool = False
        self._min_valid_store_gen: int = 0
        self._pin_counts: list[int] = [0] * self.num_slots
        self._req_gens: list[int] = [0] * self.num_slots
        self._store_gens: list[int] = [0] * self.num_slots
        self._crc_verified: list[bool] = [False] * self.num_slots
        self._invalidated: list[bool] = [False] * self.num_slots
        self._quarantined: list[bool] = [False] * self.num_slots
        self._gpu_events: list[Any] = [None] * self.num_slots
        self._shas: list[bytes] = [b""] * self.num_slots

        # Telemetry
        self.leases_total: int = 0
        self.gpu_fence_blocks: int = 0
        self.gpu_fence_syncs: int = 0
        self.generation_invalidations: int = 0
        self.crc_abort_drops: int = 0
        self.quarantined_slots_total: int = 0

    def _quarantine_slot_locked(self, idx: int) -> None:
        if not self._quarantined[idx]:
            self._quarantined[idx] = True
            self.quarantined_slots_total += 1
        self._invalidated[idx] = True
        self._crc_verified[idx] = False
        self._gpu_events[idx] = None
        self._shas[idx] = b""

    def _slot_reclaimable_locked(self, idx: int) -> tuple[bool, Any]:
        if self._quarantined[idx] or self._pin_counts[idx] > 0:
            return False, None
        ev = self._gpu_events[idx]
        if ev is not None:
            q_fn = getattr(ev, "query", None)
            if not callable(q_fn):
                self._quarantine_slot_locked(idx)
                return False, None
            try:
                done = bool(q_fn())
            except Exception:
                self._quarantine_slot_locked(idx)
                return False, None
            if not done:
                self.gpu_fence_blocks += 1
                return False, ev
            self._gpu_events[idx] = None
        return True, None

    def acquire_lease(
        self,
        payload_len: int,
        *,
        req_generation: int,
        store_generation: int,
        timeout_s: float = 2.0,
        wait_gpu: bool = True,
    ) -> _PeerRingLease | None:
        nb = int(payload_len)
        if nb <= 0 or nb > self.total_bytes:
            return None
        needed = (nb + self.slot_bytes - 1) // self.slot_bytes
        deadline = time.monotonic() + max(0.01, float(timeout_s))

        with self._cv:
            while not self._closed:
                pending_ev: Any = None
                for step in range(self.num_slots):
                    start = (self._cursor + step) % self.num_slots
                    if start + needed > self.num_slots:
                        continue
                    ok = True
                    for s_idx in range(start, start + needed):
                        reclaimable, blocking_ev = self._slot_reclaimable_locked(s_idx)
                        if not reclaimable:
                            ok = False
                            if blocking_ev is not None and pending_ev is None:
                                pending_ev = blocking_ev
                            break
                    if ok:
                        is_stale = int(store_generation) < self._min_valid_store_gen
                        for s_idx in range(start, start + needed):
                            self._pin_counts[s_idx] = 1
                            self._req_gens[s_idx] = int(req_generation)
                            self._store_gens[s_idx] = int(store_generation)
                            self._crc_verified[s_idx] = False
                            self._invalidated[s_idx] = is_stale
                            self._gpu_events[s_idx] = None
                            self._shas[s_idx] = b""
                        self._cursor = (start + needed) % self.num_slots
                        self.leases_total += 1
                        off = start * self.slot_bytes
                        return _PeerRingLease(
                            ring=self,
                            start_slot=start,
                            num_slots=needed,
                            offset_bytes=off,
                            payload_len=nb,
                            c_addr=self._base_addr + off,
                            req_generation=int(req_generation),
                            store_generation=int(store_generation),
                        )

                if pending_ev is not None and wait_gpu:
                    sync_fn = getattr(pending_ev, "synchronize", None)
                    if callable(sync_fn):
                        self.gpu_fence_syncs += 1
                        sync_failed = False
                        self._cv.release()
                        try:
                            sync_fn()
                        except Exception:
                            sync_failed = True
                        finally:
                            self._cv.acquire()
                        if sync_failed:
                            for s_idx in range(self.num_slots):
                                if self._gpu_events[s_idx] is pending_ev:
                                    self._quarantine_slot_locked(s_idx)
                        continue
                    for s_idx in range(self.num_slots):
                        if self._gpu_events[s_idx] is pending_ev:
                            self._quarantine_slot_locked(s_idx)
                    continue

                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                self._cv.wait(timeout=min(rem, 0.05))
        return None

    def _slice_view(self, offset_bytes: int, payload_len: int) -> memoryview:
        return memoryview(self._mm)[offset_bytes : offset_bytes + payload_len]

    def _mark_span_verified(
        self,
        start_slot: int,
        num_slots: int,
        *,
        sha: bytes,
        req_generation: int,
        store_generation: int,
    ) -> None:
        with self._lock:
            if store_generation < self._min_valid_store_gen:
                return
            for s_idx in range(start_slot, start_slot + num_slots):
                if (
                    self._req_gens[s_idx] == req_generation
                    and self._store_gens[s_idx] == store_generation
                    and not self._invalidated[s_idx]
                ):
                    self._crc_verified[s_idx] = True
                    self._shas[s_idx] = sha

    def _is_span_valid(
        self,
        start_slot: int,
        num_slots: int,
        *,
        req_generation: int,
        store_generation: int,
    ) -> bool:
        with self._lock:
            if self._closed or store_generation < self._min_valid_store_gen:
                return False
            for s_idx in range(start_slot, start_slot + num_slots):
                if (
                    self._quarantined[s_idx]
                    or self._invalidated[s_idx]
                    or not self._crc_verified[s_idx]
                    or self._req_gens[s_idx] != req_generation
                    or self._store_gens[s_idx] != store_generation
                ):
                    return False
            return True

    def _attach_gpu_event(self, start_slot: int, num_slots: int, gpu_event: Any) -> None:
        with self._lock:
            for s_idx in range(start_slot, start_slot + num_slots):
                self._gpu_events[s_idx] = gpu_event

    def _invalidate_span(self, start_slot: int, num_slots: int) -> None:
        with self._lock:
            self.crc_abort_drops += 1
            for s_idx in range(start_slot, start_slot + num_slots):
                self._crc_verified[s_idx] = False
                self._invalidated[s_idx] = True
                self._shas[s_idx] = b""

    def _quarantine_span(self, start_slot: int, num_slots: int) -> None:
        with self._lock:
            for s_idx in range(start_slot, start_slot + num_slots):
                self._quarantine_slot_locked(s_idx)

    def usable_slot_count(self) -> int:
        with self._lock:
            return sum(1 for q in self._quarantined if not q)

    def pinned_slot_count(self) -> int:
        with self._lock:
            return sum(1 for c in self._pin_counts if c > 0)

    def invalidate_store_generation(self, min_valid_store_generation: int) -> int:
        """Invalidate all ring slots from older ``store_generation`` epochs on ``reset_cache()``."""
        invalidated_slots = 0
        target_gen = int(min_valid_store_generation)
        with self._lock:
            if target_gen > self._min_valid_store_gen:
                self._min_valid_store_gen = target_gen
            for s_idx in range(self.num_slots):
                if self._store_gens[s_idx] < target_gen and not self._invalidated[s_idx]:
                    self._invalidated[s_idx] = True
                    self._crc_verified[s_idx] = False
                    self._shas[s_idx] = b""
                    invalidated_slots += 1
            if invalidated_slots:
                self.generation_invalidations += invalidated_slots
        return invalidated_slots

    def _adjust_pin(self, start_slot: int, num_slots: int, delta: int) -> None:
        freed_any = False
        with self._cv:
            for s_idx in range(start_slot, start_slot + num_slots):
                nxt = max(0, self._pin_counts[s_idx] + int(delta))
                self._pin_counts[s_idx] = nxt
                if nxt == 0:
                    freed_any = True
            if freed_any:
                self._cv.notify_all()

    def snapshot_stats(self) -> dict[str, int]:
        with self._lock:
            pinned = sum(1 for c in self._pin_counts if c > 0)
            quarantined = sum(1 for q in self._quarantined if q)
            return {
                "total_bytes": self.total_bytes,
                "slot_bytes": self.slot_bytes,
                "num_slots": self.num_slots,
                "pinned_slots": pinned,
                "quarantined_slots": quarantined,
                "min_valid_store_gen": self._min_valid_store_gen,
                "leases_total": self.leases_total,
                "gpu_fence_blocks": self.gpu_fence_blocks,
                "gpu_fence_syncs": self.gpu_fence_syncs,
                "generation_invalidations": self.generation_invalidations,
                "crc_abort_drops": self.crc_abort_drops,
                "quarantined_slots_total": self.quarantined_slots_total,
            }

    def close(self) -> None:
        with self._cv:
            if self._closed:
                return
            self._closed = True
            for ev in self._gpu_events:
                if ev is not None:
                    sync_fn = getattr(ev, "synchronize", None)
                    if callable(sync_fn):
                        try:
                            sync_fn()
                        except Exception:
                            pass
            self._gpu_events = [None] * self.num_slots
            if all(c == 0 for c in self._pin_counts):
                del self._c_array
                try:
                    self._mm.close()
                except Exception:
                    pass
            self._cv.notify_all()


def _read_exact_into_deadline(
    resp: Any, dst: bytearray | memoryview, deadline_mono: float
) -> bool:
    mv = dst if isinstance(dst, memoryview) else memoryview(dst)
    total = len(mv)
    pos = 0
    try:
        while pos < total:
            if time.monotonic() >= deadline_mono:
                return False
            sub = mv[pos : min(total, pos + 65536)]
            try:
                if hasattr(resp, "readinto"):
                    got = resp.readinto(sub)
                else:
                    chunk = resp.read(len(sub))
                    got = len(chunk)
                    if got > 0:
                        sub[:got] = chunk
            finally:
                sub.release()
            if not got or got <= 0:
                return False
            pos += int(got)
        return True
    finally:
        if not isinstance(dst, memoryview):
            mv.release()


def _copy_bytes_to_segments(
    blob: bytes, segments: list[tuple[int, int]], *, allow_host_fallback: bool = True
) -> bool:
    """Scatter contiguous bytes back into multi-segment KV pointers (host or CUDA).

    Fail-closed safety invariant: whenever CUDA is active (or ``cudaGetDeviceCount``
    reported a runtime error), a missing ``libcudart`` or non-zero ``cudaMemcpy``
    MUST return ``False`` rather than falling back to CPU ``ctypes.memmove``.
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
    if _CUDART_ERROR or _is_torch_cuda_active() or not allow_host_fallback:
        logger.error("CUDA runtime active/broken without usable cudaMemcpy; refusing host memmove fallback")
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
                if is_v080_kvpeer_v2_enabled():
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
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
            released = False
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
                released = True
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
                if not released:
                    self._release(conn, False)
                    released = True
                if from_pool and attempt == 0:
                    continue
                raise
            except Exception:
                if not released:
                    self._release(conn, False)
                    released = True
                raise
        raise OSError(f"Failed POST {full_path} to {self.host}:{self.port}")

    def post_stream_skvb_into_ring(
        self,
        path: str,
        body: bytes,
        headers: dict[str, str],
        *,
        ring: _BoundedPeerStagingRing,
        req_generation: int,
        store_generation: int,
        verify_crc: bool = True,
        max_response_bytes: int = MAX_KV_PEER_RESPONSE_BYTES,
        timeout_s: float | None = None,
    ) -> tuple[int, dict[bytes, _PeerRingLease], int]:
        """Stream an ``SKVB`` response incrementally directly into ``ring`` leases.

        Negotiates ARM64 hardware ``__crc32cd`` Castagnoli CRC32C (`X-Spark-SKVB-CRC: crc32c`)
        when ``SPARK_V080_KVPEER_V2=1`` (preserving legacy IEEE CRC32 fallback) and verifies
        CRC unconditionally **before** ``lease.mark_crc_verified()``!
        Returns ``(http_status, {sha: verified_lease}, crc_errors)``.
        """
        full_path = f"{self.base_path}{path}"
        eff_timeout = max(0.2, float(timeout_s if timeout_s is not None else self.timeout_s))
        deadline_mono = time.monotonic() + eff_timeout
        req_headers = dict(headers)
        req_headers["Content-Length"] = str(len(body))
        req_headers["X-Spark-Deadline-Ms"] = str(max(50, int(eff_timeout * 1000.0)))
        if is_v080_kvpeer_v2_enabled():
            req_headers.setdefault("X-Spark-Accept-SKVB-CRC", "crc32c,ieee")
        req_headers.setdefault("Connection", "keep-alive")

        for attempt in range(2):
            conn, from_pool = self._acquire()
            reusable = False
            released = False
            leases: dict[bytes, _PeerRingLease] = {}
            crc_errors = 0
            try:
                if conn.sock is None:
                    conn.connect()
                    self._enable_nodelay(conn)
                if conn.sock is not None:
                    conn.sock.settimeout(max(0.1, deadline_mono - time.monotonic()))
                conn.request("POST", full_path, body=body, headers=req_headers)
                resp = conn.getresponse()
                status = int(resp.status)
                if status in (404, 501):
                    _ = resp.read(MAX_KV_PEER_RESPONSE_BYTES)
                    conn_hdr = (resp.getheader("Connection") or "").lower()
                    reusable = (
                        not getattr(resp, "will_close", True)
                        and resp.version == 11
                        and "close" not in conn_hdr
                    )
                    self._release(conn, reusable)
                    released = True
                    return status, {}, 0
                if not (200 <= status < 300):
                    _ = resp.read(65536)
                    self._release(conn, False)
                    released = True
                    raise OSError(f"HTTP {status} from {self.host}:{self.port}{full_path}")

                wire_crc_hdr = (resp.getheader("X-Spark-SKVB-CRC") or "ieee").strip().lower()
                use_crc32c_wire = wire_crc_hdr == "crc32c"

                hdr_buf = bytearray(SKVB_HEADER_STRUCT.size)
                if not _read_exact_into_deadline(resp, hdr_buf, deadline_mono):
                    raise OSError("Truncated SKVB stream header")
                magic, count = SKVB_HEADER_STRUCT.unpack_from(hdr_buf, 0)
                if magic != SKVB_MAGIC or count > MAX_KV_PEER_FETCH_KEYS:
                    raise OSError(f"Invalid SKVB stream header magic={magic!r} count={count}")

                item_buf = bytearray(SKVB_ITEM_STRUCT.size)
                bytes_seen = SKVB_HEADER_STRUCT.size
                stream_clean = True
                for _ in range(count):
                    if not _read_exact_into_deadline(resp, item_buf, deadline_mono):
                        crc_errors += 1
                        stream_clean = False
                        break
                    bytes_seen += SKVB_ITEM_STRUCT.size
                    sha_raw, found, expected_crc, plen = SKVB_ITEM_STRUCT.unpack_from(item_buf, 0)
                    if found == 0:
                        continue
                    if plen <= 0 or bytes_seen + plen > max_response_bytes:
                        crc_errors += 1
                        stream_clean = False
                        break
                    rem_s = max(0.05, deadline_mono - time.monotonic())
                    lease = ring.acquire_lease(
                        plen,
                        req_generation=req_generation,
                        store_generation=store_generation,
                        timeout_s=rem_s,
                    )
                    if lease is None:
                        stream_clean = False
                        break
                    # P1-8 per-item `finally:` ownership guard: guarantees `lease` is
                    # unconditionally aborted & unpinned on timeout/exception/CRC failure
                    # unless ownership explicitly transfers into `leases[sha_raw]`!
                    lease_transferred = False
                    try:
                        w_mv = lease.writable_view()
                        try:
                            read_ok = _read_exact_into_deadline(resp, w_mv, deadline_mono)
                            if not read_ok:
                                crc_errors += 1
                                stream_clean = False
                                break
                            bytes_seen += plen
                            if use_crc32c_wire:
                                got_crc = _crc32c_verify_bytes(w_mv, c_addr=lease.c_addr)
                            else:
                                got_crc = zlib.crc32(w_mv) & 0xFFFFFFFF
                        finally:
                            w_mv.release()
                        # P0-6 unconditional CRC verification on streaming paths (never
                        # bypassed by `verify_crc=False` so corrupt blocks NEVER enter ring)!
                        if got_crc != expected_crc:
                            crc_errors += 1
                            continue
                        lease.mark_crc_verified(sha_raw)
                        prev = leases.pop(sha_raw, None)
                        if prev is not None:
                            prev.release()
                        leases[sha_raw] = lease
                        lease_transferred = True
                    finally:
                        if not lease_transferred:
                            lease.abort_unverified()

                if stream_clean:
                    trailing = resp.read(16)
                    conn_hdr = (resp.getheader("Connection") or "").lower()
                    reusable = (
                        trailing == b""
                        and not getattr(resp, "will_close", True)
                        and resp.version == 11
                        and "close" not in conn_hdr
                    )
                self._release(conn, reusable)
                released = True
                return status, leases, crc_errors
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.CannotSendRequest,
                BrokenPipeError,
                ConnectionResetError,
            ):
                for l_item in leases.values():
                    l_item.abort_unverified()
                leases.clear()
                if not released:
                    self._release(conn, False)
                    released = True
                if from_pool and attempt == 0:
                    continue
                raise
            except Exception:
                for l_item in leases.values():
                    l_item.abort_unverified()
                leases.clear()
                if not released:
                    self._release(conn, False)
                    released = True
                raise
        raise OSError(f"Failed streaming POST {full_path} to {self.host}:{self.port}")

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
        self._tier_generation: int = 0
        self._peer_failures: dict[str, int] = {u: 0 for u in self.peer_urls}
        self._peer_backoff_until: dict[str, float] = {u: 0.0 for u in self.peer_urls}
        # sha_hex -> (owner_peer_indices, expires_at, confirmed_miss)
        self._peer_has_cache: dict[str, tuple[tuple[int, ...], float, bool]] = {}
        self._http_pools: dict[str, _PeerHttpPool] = {
            u: _PeerHttpPool(u, timeout_s=self.peer_timeout_s, max_conns=MAX_V080_KV_PEER_STRIPES)
            for u in self.peer_urls
        }
        self._probe_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(
                max_workers=min(16, max(4, len(self.peer_urls) * 4)),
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
        self.l3_corrupt_unlinked = 0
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
            self._tier_generation += 1
            self._peer_has_cache.clear()

    def invalidate_key(self, sha_bytes: bytes) -> None:
        if len(sha_bytes) == 32:
            with self._lock:
                self._peer_has_cache.pop(sha_bytes.hex(), None)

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
            try:
                existing = decode_skv3_block(target.read_bytes(), verify_crc=self.verify_crc)
            except OSError:
                existing = None
            if existing is not None:
                return True
            # Existing file is corrupt/truncated -> unlink and self-heal atomically below
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
            with self._lock:
                self.crc_errors += 1
                self.l3_corrupt_unlinked += 1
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
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
            with self._lock:
                self.crc_errors += 1
                self.l3_corrupt_unlinked += 1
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
            if fails == 3:
                self._peer_backoff_until[url] = time.monotonic() + 2.0
            elif fails == 4:
                self._peer_backoff_until[url] = time.monotonic() + 5.0
            elif fails >= 5:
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
            unconfirmed = bool(isinstance(data, dict) and data.get("unconfirmed"))
            if isinstance(present, list):
                return peer_idx, {str(x).lower() for x in present}, (not unconfirmed)
            return peer_idx, set(), (not unconfirmed)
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
            start_tier_gen = self._tier_generation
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
                gen_valid = self._tier_generation == start_tier_gen
                if gen_valid and len(self._peer_has_cache) > 32_768:
                    self._peer_has_cache.clear()
                for sha, sha_hex in chunk:
                    owners = tuple(sorted(peer_hits[sha_hex]))
                    if owners:
                        if gen_valid:
                            self._peer_has_cache[sha_hex] = (
                                owners,
                                done_at + self.peer_hit_ttl_s,
                                False,
                            )
                        results[sha] = (owners, True)
                    else:
                        ttl = self.peer_miss_ttl_s if all_ok else 0.25
                        if gen_valid:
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
        self,
        keys: list[bytes],
        expected_sizes: Mapping[bytes, int] | None,
        *,
        max_keys_override: int | None = None,
        max_bytes_override: int | None = None,
    ) -> list[list[bytes]]:
        """Partition fetch keys by BOTH count (<=64 or <=256 stream) AND byte budget."""
        chunks: list[list[bytes]] = []
        cur: list[bytes] = []
        cur_bytes = 0
        max_k = (
            max(1, min(MAX_KV_PEER_FETCH_KEYS, int(max_keys_override)))
            if max_keys_override is not None
            else self.fetch_batch_keys
        )
        max_b = (
            max(1024 * 1024, min(MAX_KV_PEER_RESPONSE_BYTES, int(max_bytes_override)))
            if max_bytes_override is not None
            else self.fetch_target_bytes
        )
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

    def _fetch_stream_chunk_into_ring(
        self,
        peer_idx: int,
        peer_url: str,
        chunk: list[bytes],
        *,
        ring: _BoundedPeerStagingRing,
        req_generation: int,
        store_generation: int,
    ) -> tuple[int, dict[bytes, _PeerRingLease], bool]:
        payload_json = json.dumps(
            {"keys": [k.hex() for k in chunk[:MAX_KV_PEER_FETCH_KEYS]]},
            separators=(",", ":"),
        ).encode("utf-8")
        pool = self._http_pools[peer_url]
        with self._lock:
            self.peer_fetch_batches += 1
        try:
            status, leases, n_crc_err = pool.post_stream_skvb_into_ring(
                "/v1/kv/blocks/fetch-batch",
                payload_json,
                self._headers(),
                ring=ring,
                req_generation=req_generation,
                store_generation=store_generation,
                verify_crc=self.verify_crc,
                max_response_bytes=MAX_KV_PEER_RESPONSE_BYTES,
            )
            if status in (404, 501):
                # Rolling upgrade compatibility with v0.6.2 peers exposing `/fetch`
                status, leases, n_crc_err = pool.post_stream_skvb_into_ring(
                    "/v1/kv/blocks/fetch",
                    payload_json,
                    self._headers(),
                    ring=ring,
                    req_generation=req_generation,
                    store_generation=store_generation,
                    verify_crc=self.verify_crc,
                    max_response_bytes=MAX_KV_PEER_RESPONSE_BYTES,
                )
            self._record_peer_ok(peer_url)
            if n_crc_err:
                with self._lock:
                    self.crc_errors += n_crc_err
            return peer_idx, leases, True
        except Exception:
            self._record_peer_err(peer_url)
            return peer_idx, {}, False

    def fetch_blocks_into_ring(
        self,
        sha_keys: list[bytes],
        *,
        ring: _BoundedPeerStagingRing,
        req_generation: int,
        store_generation: int,
        peer_routes: Mapping[bytes, tuple[int, ...]] | None = None,
        expected_sizes: Mapping[bytes, int] | None = None,
        on_lease_ready: Any = None,
    ) -> tuple[dict[bytes, _PeerRingLease], dict[bytes, bytes]]:
        """Wave-2 ``SPARK_V070_KVPEER_STREAM=1`` bounded-wave fetch into ``ring``.

        When ``on_lease_ready(sha, lease)`` is provided (#433 P1-9), partitions
        ``sha_keys`` into bounded waves (``<= usable_slots // 2`` slots per wave)
        and retires each wave's leases via ``on_lease_ready`` before acquiring
        slots for the next wave, allowing arbitrarily large batches (e.g. ``129+``
        or ``2,048`` blocks) to stream through a fixed ``32 MiB`` (``128``-slot)
        ring with zero slot exhaustion.
        """
        l3_found: dict[bytes, bytes] = {}
        leased_found: dict[bytes, _PeerRingLease] = {}
        remaining_all: list[bytes] = []
        seen: set[bytes] = set()
        for sha in sha_keys:
            if sha in seen:
                continue
            seen.add(sha)
            blob = self.read_block_l3(sha)
            if blob is not None:
                l3_found[sha] = blob
            else:
                remaining_all.append(sha)

        if not remaining_all or not self.peer_urls:
            return leased_found, l3_found

        active_list = self._active_peer_entries()
        if not active_list:
            return leased_found, l3_found
        active_by_idx = dict(active_list)
        active_indices = [idx for idx, _ in active_list]

        raw_batch_k = os.environ.get(
            "SPARK_V070_KVPEER_BATCH_KEYS",
            str(DEFAULT_V070_KV_PEER_STREAM_BATCH_KEYS),
        ).strip()
        try:
            stream_batch_k = max(1, min(MAX_KV_PEER_FETCH_KEYS, int(raw_batch_k)))
        except ValueError:
            stream_batch_k = DEFAULT_V070_KV_PEER_STREAM_BATCH_KEYS

        usable_slots = max(1, ring.usable_slot_count())
        wave_slot_cap = max(1, usable_slots // 2)
        wave_byte_cap = max(ring.slot_bytes, wave_slot_cap * ring.slot_bytes)

        # Partition into ring-bounded waves whenever on_lease_ready is supplied
        waves: list[list[bytes]] = []
        if callable(on_lease_ready):
            cur_wave: list[bytes] = []
            cur_slots = 0
            for sha in remaining_all:
                est_b = (
                    int(expected_sizes.get(sha, DS41_FULL_ATTN_BYTES_PER_BLOCK))
                    if expected_sizes
                    else DS41_FULL_ATTN_BYTES_PER_BLOCK
                )
                need_slots = max(1, (max(1, est_b) + ring.slot_bytes - 1) // ring.slot_bytes)
                if cur_wave and (cur_slots + need_slots > wave_slot_cap):
                    waves.append(cur_wave)
                    cur_wave = []
                    cur_slots = 0
                cur_wave.append(sha)
                cur_slots += need_slots
            if cur_wave:
                waves.append(cur_wave)
            stream_target_b = min(DEFAULT_V070_KV_PEER_STREAM_TARGET_BYTES, wave_byte_cap)
        else:
            waves = [remaining_all]
            stream_target_b = min(
                DEFAULT_V070_KV_PEER_STREAM_TARGET_BYTES,
                max(ring.slot_bytes, usable_slots * ring.slot_bytes),
            )

        resolved_shas: set[bytes] = set()

        for remaining in waves:
            wave_leases: dict[bytes, _PeerRingLease] = {}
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

            def _apply_leases(
                req_keys: list[bytes],
                got_leases: dict[bytes, _PeerRingLease],
                p_idx: int,
                *,
                is_routed: bool,
            ) -> list[bytes]:
                missing_here: list[bytes] = []
                for k in req_keys:
                    tried[k].add(p_idx)
                    lease = got_leases.pop(k, None)
                    if lease is not None and lease.is_publishable(
                        expected_req_generation=req_generation,
                        expected_store_generation=store_generation,
                    ):
                        prev = wave_leases.pop(k, None)
                        if prev is not None:
                            prev.release()
                        wave_leases[k] = lease
                        resolved_shas.add(k)
                        with self._lock:
                            self.peer_hits += 1
                            self.peer_bytes_fetched += lease.payload_len
                            if is_routed:
                                self.peer_fetch_routed_hits += 1
                            else:
                                self.peer_fetch_fallback_hits += 1
                        if self.shared_dir is not None:
                            mv = lease.writable_view()
                            try:
                                self.write_block_l3(k, bytes(mv))
                            finally:
                                mv.release()
                    else:
                        if lease is not None:
                            lease.release()
                        missing_here.append(k)
                for extra_lease in got_leases.values():
                    extra_lease.release()
                got_leases.clear()
                return missing_here

            retry_routed: list[bytes] = []
            stripes = get_v080_kvpeer_stripes()
            if routed_by_peer:
                tasks: list[tuple[int, str, list[bytes]]] = []
                for p_idx, p_keys in routed_by_peer.items():
                    p_url = active_by_idx[p_idx]
                    base_max_k = min(
                        stream_batch_k,
                        wave_slot_cap if callable(on_lease_ready) else stream_batch_k,
                    )
                    if stripes > 1 and len(p_keys) >= 4:
                        eff_s = min(stripes, len(p_keys))
                        stripe_k = max(1, min(base_max_k, (len(p_keys) + eff_s - 1) // eff_s))
                    else:
                        stripe_k = base_max_k
                    for chunk in self._chunk_fetch_keys(
                        p_keys,
                        expected_sizes,
                        max_keys_override=stripe_k,
                        max_bytes_override=stream_target_b,
                    ):
                        tasks.append((p_idx, p_url, chunk))

                if len(tasks) == 1 or self._probe_pool is None:
                    for p_idx, p_url, chunk in tasks:
                        _, leases, _ = self._fetch_stream_chunk_into_ring(
                            p_idx,
                            p_url,
                            chunk,
                            ring=ring,
                            req_generation=req_generation,
                            store_generation=store_generation,
                        )
                        retry_routed.extend(_apply_leases(chunk, leases, p_idx, is_routed=True))
                else:
                    futs = [
                        (
                            chunk,
                            self._probe_pool.submit(
                                self._fetch_stream_chunk_into_ring,
                                p_idx,
                                p_url,
                                chunk,
                                ring=ring,
                                req_generation=req_generation,
                                store_generation=store_generation,
                            ),
                        )
                        for p_idx, p_url, chunk in tasks
                    ]
                    for chunk, fut in futs:
                        p_idx, leases, _ = fut.result()
                        retry_routed.extend(_apply_leases(chunk, leases, p_idx, is_routed=True))

            if retry_routed:
                fallback_by_peer: dict[int, list[bytes]] = {}
                for k in retry_routed:
                    if k in wave_leases:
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
                fb_tasks: list[tuple[int, str, list[bytes]]] = []
                for p_idx, p_keys in fallback_by_peer.items():
                    p_url = active_by_idx[p_idx]
                    base_max_k = min(
                        stream_batch_k,
                        wave_slot_cap if callable(on_lease_ready) else stream_batch_k,
                    )
                    stripe_k = (
                        max(1, min(base_max_k, (len(p_keys) + min(stripes, len(p_keys)) - 1) // min(stripes, len(p_keys))))
                        if (stripes > 1 and len(p_keys) >= 4)
                        else base_max_k
                    )
                    for chunk in self._chunk_fetch_keys(
                        p_keys,
                        expected_sizes,
                        max_keys_override=stripe_k,
                        max_bytes_override=stream_target_b,
                    ):
                        fb_tasks.append((p_idx, p_url, chunk))
                if len(fb_tasks) <= 1 or self._probe_pool is None:
                    for p_idx, p_url, chunk in fb_tasks:
                        _, leases, _ = self._fetch_stream_chunk_into_ring(
                            p_idx,
                            p_url,
                            chunk,
                            ring=ring,
                            req_generation=req_generation,
                            store_generation=store_generation,
                        )
                        _apply_leases(chunk, leases, p_idx, is_routed=False)
                else:
                    fb_futs = [
                        (
                            chunk,
                            self._probe_pool.submit(
                                self._fetch_stream_chunk_into_ring,
                                p_idx,
                                p_url,
                                chunk,
                                ring=ring,
                                req_generation=req_generation,
                                store_generation=store_generation,
                            ),
                        )
                        for p_idx, p_url, chunk in fb_tasks
                    ]
                    for chunk, fut in fb_futs:
                        p_idx, leases, _ = fut.result()
                        _apply_leases(chunk, leases, p_idx, is_routed=False)

            if unhinted:
                rem = [k for k in unhinted if k not in wave_leases]
                for p_idx, p_url in active_list:
                    if not rem:
                        break
                    base_max_k = min(
                        stream_batch_k,
                        wave_slot_cap if callable(on_lease_ready) else stream_batch_k,
                    )
                    stripe_k = (
                        max(1, min(base_max_k, (len(rem) + min(stripes, len(rem)) - 1) // min(stripes, len(rem))))
                        if (stripes > 1 and len(rem) >= 4)
                        else base_max_k
                    )
                    uh_chunks = self._chunk_fetch_keys(
                        rem,
                        expected_sizes,
                        max_keys_override=stripe_k,
                        max_bytes_override=stream_target_b,
                    )
                    still_missing: list[bytes] = []
                    if len(uh_chunks) <= 1 or self._probe_pool is None:
                        for chunk in uh_chunks:
                            _, leases, _ = self._fetch_stream_chunk_into_ring(
                                p_idx,
                                p_url,
                                chunk,
                                ring=ring,
                                req_generation=req_generation,
                                store_generation=store_generation,
                            )
                            still_missing.extend(_apply_leases(chunk, leases, p_idx, is_routed=False))
                    else:
                        uh_futs = [
                            (
                                chunk,
                                self._probe_pool.submit(
                                    self._fetch_stream_chunk_into_ring,
                                    p_idx,
                                    p_url,
                                    chunk,
                                    ring=ring,
                                    req_generation=req_generation,
                                    store_generation=store_generation,
                                ),
                            )
                            for chunk in uh_chunks
                        ]
                        for chunk, fut in uh_futs:
                            _, leases, _ = fut.result()
                            still_missing.extend(_apply_leases(chunk, leases, p_idx, is_routed=False))
                    rem = still_missing

            if callable(on_lease_ready):
                try:
                    for k_hit in remaining:
                        w_lease = wave_leases.pop(k_hit, None)
                        if w_lease is not None:
                            on_lease_ready(k_hit, w_lease)
                finally:
                    for unconsumed in wave_leases.values():
                        unconsumed.release()
                    wave_leases.clear()
            else:
                leased_found.update(wave_leases)

        missed_final = sum(1 for k in remaining_all if k not in resolved_shas)
        if missed_final:
            with self._lock:
                self.peer_fetch_missing += missed_final
        return leased_found, l3_found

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
                "l3_corrupt_unlinked": self.l3_corrupt_unlinked,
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
        ring_hits = _RO_RING_CACHE.has_batch_raw(local_ring, sha_raws)
        for k_hex, is_hit in zip(valid_hex, ring_hits):
            if is_hit:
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
        payload_len = sum(max(0, int(sz)) for _ptr, sz in segments)
        if payload_len <= 0:
            raise ValueError("KV block write requires positive segment payload")
        slot_len = self._align_up(max(1, payload_len))
        if slot_len > self.capacity_bytes:
            raise ValueError(
                f"KV block payload {slot_len} exceeds ring capacity {self.capacity_bytes}"
            )
        if self._write_cursor + slot_len > self.capacity_bytes:
            self._write_cursor = 0
        offset = self._write_cursor
        self._evict_overlapping(offset, offset + slot_len)

        crc = 0
        cur_off = offset
        for ptr, sz in segments:
            sz_i = int(sz)
            if sz_i <= 0:
                continue
            seg_view = memoryview((ctypes.c_ubyte * sz_i).from_address(int(ptr)))
            try:
                os.pwrite(self._fd, seg_view, cur_off)
                crc = zlib.crc32(seg_view, crc) & 0xFFFFFFFF
            finally:
                seg_view.release()
            cur_off += sz_i
        pad_len = slot_len - payload_len
        if pad_len > 0:
            os.pwrite(self._fd, b"\x00" * pad_len, cur_off)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(self._fd, offset, slot_len, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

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
    allow_posix_fallback_on_cuda: bool = False,
) -> Any:
    """Open Track A's native ``io_uring`` ``KVNVMeStore`` or fall back cleanly on CPU hosts.

    Fail-closed invariant: when ``register_cuda`` is True and a CUDA runtime /
    GPU device is active in-process, native ``KVNVMeStore`` failure MUST raise
    rather than falling back to ``_PosixFallbackKVStore`` (which dereferences
    segment pointers on CPU via ``ctypes.string_at``).
    """
    cuda_must_fail_closed = (
        bool(prefer_native)
        and bool(register_cuda)
        and not bool(allow_posix_fallback_on_cuda)
        and _is_cuda_active_or_broken()
    )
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
            except Exception as exc:
                if cuda_must_fail_closed:
                    raise RuntimeError(
                        f"Native KVNVMeStore failed to open {ring_path} while CUDA is active; "
                        "refusing unsafe host-deref POSIX fallback"
                    ) from exc
                logger.warning(
                    "Native KVNVMeStore failed to initialize for %s; falling back to POSIX ring",
                    ring_path,
                    exc_info=True,
                )
        elif cuda_must_fail_closed:
            raise RuntimeError(
                f"Native KVNVMeStore library unavailable for {ring_path} while CUDA is active; "
                "refusing unsafe host-deref POSIX fallback"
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
    # 1. Prefer native binary DS41KVI1 `.idx` (via native loader or mmap view)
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
        view = _RO_RING_CACHE._load_binary_idx(bin_idx)
        if view is not None:
            try:
                return set(view.iter_raw_keys())
            finally:
                view.close()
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
    and ``generation`` fence across ``reset_cache()``.
    """

    def __init__(
        self,
        keys: list[Any],
        peer_routes: dict[bytes, tuple[int, ...]] | None = None,
        generation: int | None = None,
        op_id: int | None = None,
        key_tokens: dict[bytes, tuple[int, int]] | None = None,
    ):
        self.keys = list(keys)
        self.peer_routes: dict[bytes, tuple[int, ...]] | None = (
            dict(peer_routes) if peer_routes else None
        )
        self.generation: int | None = generation
        self.op_id: int | None = op_id
        self.key_tokens: dict[bytes, tuple[int, int]] | None = (
            dict(key_tokens) if key_tokens else None
        )


_LEDGER_PUBLISH_LOCK = threading.Lock()
_LAST_LEDGER_PUBLISH_MONO: float = 0.0


def _publish_nvme_ledger_snapshot(*, force: bool = False) -> None:
    """Publish live NVMe manager/worker snapshots into ``attach_ledger`` for off-node ``/v1/kv/stats``."""
    global _LAST_LEDGER_PUBLISH_MONO
    now = time.monotonic()
    if not force and (now - _LAST_LEDGER_PUBLISH_MONO) < 2.0:
        return
    with _LEDGER_PUBLISH_LOCK:
        if not force and (now - _LAST_LEDGER_PUBLISH_MONO) < 2.0:
            return
        _LAST_LEDGER_PUBLISH_MONO = now
    try:
        from .attach_ledger import record_hook_status

        record_hook_status(
            "nvme_kv_connector",
            "on",
            detail={
                "nvme_managers": get_active_nvme_kv_stats(),
                "nvme_workers": get_active_nvme_worker_stats(),
            },
            flush=False,
        )
    except Exception:
        pass


def _atexit_flush_worker_weak(wk_ref: "weakref.ReferenceType[SparkNVMeOffloadingWorker]") -> None:
    wk = wk_ref()
    if wk is not None:
        wk._flush_index_safe()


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


_REQ_CTX_SEQ_LOCK = threading.Lock()
_NEXT_REQ_CTX_SEQ: int = 1
_SLOTTED_CTX_SUBCLASSES: dict[type, type | None] = {}
_REGISTERED_CTX_SEQS: OrderedDict[int, tuple[Any, int]] = OrderedDict()


def _alloc_req_ctx_seq() -> int:
    global _NEXT_REQ_CTX_SEQ
    with _REQ_CTX_SEQ_LOCK:
        seq = _NEXT_REQ_CTX_SEQ
        _NEXT_REQ_CTX_SEQ += 1
        return seq


def _build_tagged_vllm_req_ctx(base_cls: Any, seq: int) -> Any:
    """Instantiate a ``base_cls`` subclass carrying ``_spark_ctx_seq`` (works when ``base_cls`` has ``__slots__ = ()``)."""
    with _REQ_CTX_SEQ_LOCK:
        sub_cls = _SLOTTED_CTX_SUBCLASSES.get(base_cls, False)  # type: ignore[arg-type]
        if sub_cls is False:
            try:
                sub_cls = type(
                    "_SparkRequestOffloadingContext",
                    (base_cls,),
                    {"__slots__": ("_spark_ctx_seq", "__weakref__")},
                )
            except TypeError:
                try:
                    sub_cls = type(
                        "_SparkRequestOffloadingContext",
                        (base_cls,),
                        {"__slots__": ("_spark_ctx_seq",)},
                    )
                except TypeError:
                    sub_cls = None
            _SLOTTED_CTX_SUBCLASSES[base_cls] = sub_cls
    if sub_cls is not None:
        ctx = sub_cls()
        ctx._spark_ctx_seq = int(seq)
        return ctx
    ctx = base_cls()
    try:
        setattr(ctx, "_spark_ctx_seq", int(seq))
    except Exception:
        with _REQ_CTX_SEQ_LOCK:
            _REGISTERED_CTX_SEQS[id(ctx)] = (ctx, int(seq))
            while len(_REGISTERED_CTX_SEQS) > 32_768:
                _REGISTERED_CTX_SEQS.popitem(last=False)
    return ctx


def _unregister_ctx_seq(req_context: Any) -> None:
    if req_context is None or not _REGISTERED_CTX_SEQS:
        return
    cid = id(req_context)
    with _REQ_CTX_SEQ_LOCK:
        entry = _REGISTERED_CTX_SEQS.get(cid)
        if entry is not None and entry[0] is req_context:
            _REGISTERED_CTX_SEQS.pop(cid, None)


class _FallbackRequestOffloadingContext(dict):
    """Dict-compatible fallback ``RequestOffloadingContext`` with monotonic identity."""

    def __init__(self, seq_id: int) -> None:
        super().__init__()
        self._spark_ctx_seq = int(seq_id)


def _req_identity_tag(req_context: Any) -> tuple[str, Any] | None:
    """Extract an explicit, stable request identity tag when available (None if anonymous)."""
    if req_context is None:
        return None
    seq = getattr(req_context, "_spark_ctx_seq", None)
    if seq is not None:
        return ("seq", int(seq))
    if _REGISTERED_CTX_SEQS:
        cid = id(req_context)
        with _REQ_CTX_SEQ_LOCK:
            entry = _REGISTERED_CTX_SEQS.get(cid)
            if entry is not None and entry[0] is req_context:
                return ("seq", entry[1])
    for attr in ("req_id", "request_id"):
        val = getattr(req_context, attr, None)
        if val is not None:
            return ("rid", str(val))
    if isinstance(req_context, Mapping):
        for k in ("req_id", "request_id"):
            val = req_context.get(k)
            if val is not None:
                return ("rid", str(val))
    return None


@dataclass
class _PendingOpRecord:
    generation: int
    op_id: int
    req_tag: tuple[str, Any] | None
    trigger_tag: Any
    is_store: bool
    job_id: int | None = None
    ambiguous: bool = False


@dataclass
class _PendingNVMeJob:
    job_id: int
    future: Future[tuple[bool, int, float]]
    start_time: float
    store_generation: int = 0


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
                    os.environ.get("SPARK_KV_PEER_PROBE_DEADLINE_MS", "150.0")
                )
            except ValueError:
                peer_probe_deadline_ms = 150.0
        self._peer_probe_deadline_s: float = max(0.002, min(5.0, float(peer_probe_deadline_ms) / 1000.0))
        self._max_pending_probes_per_step: int = max(32, int(max_pending_probes_per_step))

        if _HAS_VLLM_OFFLOAD:
            self.medium = _Medium.STORAGE
        # Fast non-blocking state guard (never held across network or disk I/O)
        self._lock = threading.Lock()
        self._next_op_id: int = 1
        # Map 32-byte sha256 -> (generation, op_id) in LRU order
        self._present: OrderedDict[bytes, tuple[int, int]] = OrderedDict()
        # Map 32-byte sha256 -> (generation, op_id) when prepare_store ran in current generation
        self._storing: dict[bytes, tuple[int, int]] = {}
        # Scheduler-owned operation records & job_id -> (gen, op_id, is_store, shas) registry.
        # Un-cleared across reset_cache() so overlapping pre-reset operations are either
        # unambiguously matched via scheduler job_id / req_tag or rejected fail-closed on ambiguity!
        self._pending_store_ops: dict[bytes, list[_PendingOpRecord]] = {}
        self._pending_load_ops: dict[bytes, list[_PendingOpRecord]] = {}
        self._job_spec_tokens: OrderedDict[
            int, tuple[int, int, bool, tuple[bytes, ...]]
        ] = OrderedDict()
        self._staged_step_job_ids: list[int] = []
        # Async peer lookup state (guarded by _lock; probe I/O runs on _probe_executor)
        # Bootstrap scheduler generation from persistent `<ring_path>.epoch` so
        # scheduler and worker agree monotonically across restarts (#441 P1-10)!
        self._cache_generation: int = _read_ring_reset_epoch(self.ring_path)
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
        self._load_failures_total = 0
        self._stale_store_drops_total = 0
        self._ambiguous_completion_drops_total = 0
        self._unmatched_load_drops_total = 0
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
        _publish_nvme_ledger_snapshot(force=True)
        logger.info(
            "SparkNVMeOffloadingManager initialized from %s (%d persisted blocks, shared_tier=%s, async_peer=%s)",
            self.ring_path,
            len(self._present),
            self.shared_tier.enabled,
            self._async_peer_lookup and bool(self.shared_tier.peer_urls),
        )

    def _remember_sha(
        self,
        sha_key: bytes,
        *,
        expected_generation: int | None = None,
        op_id: int | None = None,
    ) -> None:
        with self._lock:
            if (
                expected_generation is not None
                and expected_generation != self._cache_generation
            ):
                return
            eff_op = op_id
            if eff_op is None:
                eff_op = self._next_op_id
                self._next_op_id += 1
            self._present[sha_key] = (self._cache_generation, int(eff_op))
            self._present.move_to_end(sha_key)
            while len(self._present) > self.max_entries:
                self._present.popitem(last=False)
                self._total_evictions += 1
                self._delta_evictions += 1

    def bind_job_spec(
        self, job_id: int, spec: Any, *, is_store: bool | None = None
    ) -> None:
        """Scheduler-owned binding of ``job_id -> (generation, op_id, is_store, shas)``."""
        gen = getattr(spec, "generation", None)
        op_id = getattr(spec, "op_id", None)
        if gen is None or op_id is None:
            return
        jid = int(job_id)
        g_int = int(gen)
        op_int = int(op_id)
        ktoks = getattr(spec, "key_tokens", None)
        if isinstance(ktoks, Mapping) and ktoks:
            shas = tuple(bytes(k) for k in ktoks.keys())
        else:
            raw_keys = getattr(spec, "keys", ()) or ()
            shas = tuple(
                offload_key_to_sha256(k, namespace=self.namespace) for k in raw_keys
            )
        with self._lock:
            matched_store = False
            matched_load = False
            for sha in shas:
                for rec in self._pending_store_ops.get(sha, ()):
                    if rec.generation == g_int and rec.op_id == op_int:
                        rec.job_id = jid
                        matched_store = True
                for rec in self._pending_load_ops.get(sha, ()):
                    if rec.generation == g_int and rec.op_id == op_int:
                        rec.job_id = jid
                        matched_load = True
            eff_store = (
                bool(is_store)
                if is_store is not None
                else (matched_store or not matched_load)
            )
            self._job_spec_tokens[jid] = (g_int, op_int, eff_store, shas)
            while len(self._job_spec_tokens) > 16_384:
                self._job_spec_tokens.popitem(last=False)

    register_job = bind_job_spec

    def stage_step_end_job_ids(self, job_ids: Sequence[int]) -> None:
        """Stage completed scheduler ``job_id`` list for the upcoming ``on_step_end`` call."""
        with self._lock:
            self._staged_step_job_ids = [int(j) for j in job_ids]

    def clear_staged_step_end_job_ids(self) -> None:
        with self._lock:
            self._staged_step_job_ids.clear()

    def evict_sha(
        self,
        sha_key: bytes,
        *,
        expected_generation: int | None = None,
        max_op_id: int | None = None,
    ) -> bool:
        """Generation- and op_id-fenced eviction of a failed/corrupt block.

        Never evicts state created in a newer ``_cache_generation`` or by a store
        operation newer than ``max_op_id``.
        """
        did_evict = False
        with self._lock:
            if (
                expected_generation is not None
                and expected_generation != self._cache_generation
            ):
                return False
            cur_pres = self._present.get(sha_key)
            if cur_pres is not None:
                p_gen, p_op = cur_pres
                if (
                    expected_generation is None or p_gen == expected_generation
                ) and (max_op_id is None or p_op <= max_op_id):
                    self._present.pop(sha_key, None)
                    self._total_evictions += 1
                    self._delta_evictions += 1
                    did_evict = True
            cur_stor = self._storing.get(sha_key)
            if cur_stor is not None:
                s_gen, s_op = cur_stor
                if (
                    expected_generation is None or s_gen == expected_generation
                ) and (max_op_id is None or s_op <= max_op_id):
                    self._storing.pop(sha_key, None)
                    did_evict = True
            p_entry = self._peer_cache.get(sha_key)
            if p_entry is not None and (
                expected_generation is None or p_entry.generation == expected_generation
            ):
                self._peer_cache.pop(sha_key, None)
                did_evict = True
        if did_evict or expected_generation is None:
            self.shared_tier.invalidate_key(sha_key)
        return did_evict

    def on_new_request(self, req_context: Any) -> Any:
        seq = _alloc_req_ctx_seq()
        if _HAS_VLLM_OFFLOAD:
            return _build_tagged_vllm_req_ctx(_RequestOffloadingContext, seq)
        return _FallbackRequestOffloadingContext(seq)

    def on_request_finished(self, req_context: Any) -> None:
        _unregister_ctx_seq(req_context)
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

    def _resolve_pending_op_locked(
        self,
        ops_map: dict[bytes, list[_PendingOpRecord]],
        sha: bytes,
        *,
        is_store: bool,
        job_id: int | None,
        op_id: int | None,
        generation: int | None,
        req_tag: tuple[str, Any] | None,
        trigger_tag: Any = None,
    ) -> tuple[_PendingOpRecord | None, str]:
        """Resolve completion ownership deterministically or fail closed on ambiguity.

        Returns ``(record_or_None, status)`` where ``status`` is one of:
        - ``"matched"``: uniquely identified operation record (consumed from ``ops_map``)
        - ``"ambiguous"``: >=2 indistinguishable uncompleted operations exist for ``sha``
          (or record was previously poisoned by ambiguity); marks colliding candidates
          ``ambiguous=True`` so NO colliding untagged completion can publish or evict!
        - ``"unmatched"``: no matching pending operation exists for ``sha``
        """
        recs = ops_map.get(sha)
        if op_id is not None:
            op_int = int(op_id)
            if recs:
                for idx, rec in enumerate(recs):
                    if rec.op_id == op_int and (
                        generation is None or rec.generation == int(generation)
                    ):
                        del recs[idx]
                        if not recs:
                            ops_map.pop(sha, None)
                        return rec, "matched"
            if generation is not None:
                return (
                    _PendingOpRecord(
                        generation=int(generation),
                        op_id=op_int,
                        req_tag=req_tag,
                        trigger_tag=trigger_tag,
                        is_store=is_store,
                        job_id=job_id,
                    ),
                    "matched",
                )
            return None, "unmatched"

        if job_id is not None:
            jid = int(job_id)
            if recs:
                for idx, rec in enumerate(recs):
                    if rec.job_id == jid:
                        del recs[idx]
                        if not recs:
                            ops_map.pop(sha, None)
                        return rec, "matched"
            return None, "unmatched"

        if generation is not None:
            g_int = int(generation)
            cands = [r for r in (recs or ()) if r.generation == g_int]
            if req_tag is not None and len(cands) > 1:
                req_cands = [r for r in cands if r.req_tag == req_tag]
                if req_cands:
                    cands = req_cands
            if len(cands) == 1:
                rec = cands[0]
                assert recs is not None
                recs.remove(rec)
                if not recs:
                    ops_map.pop(sha, None)
                if rec.ambiguous:
                    return None, "ambiguous"
                return rec, "matched"
            if len(cands) > 1:
                assert recs is not None
                for r in cands:
                    r.ambiguous = True
                recs.remove(cands[0])
                if not recs:
                    ops_map.pop(sha, None)
                return None, "ambiguous"
            if g_int != self._cache_generation:
                return (
                    _PendingOpRecord(
                        generation=g_int,
                        op_id=-1,
                        req_tag=req_tag,
                        trigger_tag=trigger_tag,
                        is_store=is_store,
                    ),
                    "matched",
                )
            return None, "unmatched"

        # Completely untagged completion (no op_id, no job_id, no generation)
        if not recs:
            return None, "unmatched"

        if req_tag is not None:
            # Disambiguate ONLY if req_tag uniquely selects one explicit record and
            # there are no anonymous (req_tag is None) wildcards that could also match.
            cands = [
                r for r in recs if r.req_tag == req_tag or r.req_tag is None
            ]
        else:
            cands = list(recs)

        if not cands:
            return None, "unmatched"

        if len(cands) > 1:
            # Fail closed: multiple in-flight untagged operations for `sha` (e.g.
            # store(K,g0) -> reset -> store(K,g1) completed out-of-order via untagged
            # IOCompletion). Poison all colliding candidates and clear colliding _storing!
            for r in cands:
                r.ambiguous = True
            if is_store:
                live_tok = self._storing.get(sha)
                if live_tok is not None and any(
                    (r.generation, r.op_id) == live_tok for r in cands
                ):
                    self._storing.pop(sha, None)
            recs.remove(cands[0])
            if not recs:
                ops_map.pop(sha, None)
            return None, "ambiguous"

        rec = cands[0]
        recs.remove(rec)
        if not recs:
            ops_map.pop(sha, None)
        if rec.ambiguous:
            if is_store:
                live_tok = self._storing.get(sha)
                if live_tok == (rec.generation, rec.op_id):
                    self._storing.pop(sha, None)
            return None, "ambiguous"
        return rec, "matched"

    def _pop_staged_or_transfer_job_locked(
        self, transfer: Any, *, is_store: bool, transfer_shas: tuple[bytes, ...]
    ) -> tuple[int | None, tuple[int, int] | None]:
        t_jid = getattr(transfer, "job_id", None)
        if t_jid is not None:
            jid = int(t_jid)
            entry = self._job_spec_tokens.pop(jid, None)
            if entry is not None:
                return jid, (entry[0], entry[1])
            return jid, None
        # Check scheduler-staged job_ids from OffloadingConnectorScheduler.update_connector_output
        for idx, cand_jid in enumerate(self._staged_step_job_ids):
            entry = self._job_spec_tokens.get(cand_jid)
            if entry is None:
                continue
            e_gen, e_op, e_store, e_shas = entry
            if e_store == is_store and (not e_shas or e_shas == transfer_shas):
                del self._staged_step_job_ids[idx]
                self._job_spec_tokens.pop(cand_jid, None)
                return cand_jid, (e_gen, e_op)
        return None, None

    def on_step_end(self, context: Any) -> Any:
        """Complete finished worker loads/stores and return StepResult (vLLM 1221 contract)."""
        transfers = getattr(context, "transfers", ()) or ()
        for transfer in transfers:
            ok = bool(getattr(transfer, "success", True))
            is_store = getattr(transfer, "trigger", None) is not None
            t_keys = list(getattr(transfer, "keys", ()) or ())
            t_shas = tuple(
                offload_key_to_sha256(k, namespace=self.namespace) for k in t_keys
            )
            with self._lock:
                t_jid, bound_tok = self._pop_staged_or_transfer_job_locked(
                    transfer, is_store=is_store, transfer_shas=t_shas
                )
            if is_store:
                spec_obj = getattr(transfer, "store_spec", None) or getattr(
                    transfer, "dst_spec", None
                )
                t_gen = getattr(transfer, "generation", None)
                t_op = getattr(transfer, "op_id", None)
                if spec_obj is not None:
                    if t_gen is None:
                        t_gen = getattr(spec_obj, "generation", None)
                    if t_op is None:
                        t_op = getattr(spec_obj, "op_id", None)
                if bound_tok is not None:
                    if t_gen is None:
                        t_gen = bound_tok[0]
                    if t_op is None:
                        t_op = bound_tok[1]
                self.complete_store(
                    t_keys,
                    transfer.req_context,
                    trigger=transfer.trigger,
                    success=ok,
                    generation=t_gen,
                    op_id=t_op,
                    job_id=t_jid,
                )
            else:
                spec_obj = getattr(transfer, "load_spec", None) or getattr(
                    transfer, "src_spec", None
                )
                t_gen = getattr(transfer, "generation", None)
                t_op = getattr(transfer, "op_id", None)
                if spec_obj is not None:
                    if t_gen is None:
                        t_gen = getattr(spec_obj, "generation", None)
                    if t_op is None:
                        t_op = getattr(spec_obj, "op_id", None)
                if bound_tok is not None:
                    if t_gen is None:
                        t_gen = bound_tok[0]
                    if t_op is None:
                        t_op = bound_tok[1]
                self.complete_load(
                    t_keys,
                    transfer.req_context,
                    success=ok,
                    generation=t_gen,
                    op_id=t_op,
                    job_id=t_jid,
                )
        pending = self.has_pending_work()
        stats = self.get_stats() if _HAS_VLLM_OFFLOAD else None
        _publish_nvme_ledger_snapshot(force=False)
        if _StepResult is not None:
            return _StepResult(pending=pending, events=[], stats=stats)
        return {"pending": pending, "events": [], "stats": stats}

    def get_load_source(self, key: Any, req_context: Any) -> Any:
        return _CacheHitSource.DISK if _HAS_VLLM_OFFLOAD else "DISK"

    def prepare_load(self, keys: Collection[Any], req_context: Any) -> SparkNVMeLoadStoreSpec:
        key_list = list(keys)
        peer_routes: dict[bytes, tuple[int, ...]] = {}
        key_tokens: dict[bytes, tuple[int, int]] = {}
        req_tag = _req_identity_tag(req_context)
        with self._lock:
            gen = self._cache_generation
            op_id = self._next_op_id
            self._next_op_id += 1
            now = time.monotonic() if self.shared_tier.peer_urls else 0.0
            for k in key_list:
                sha = offload_key_to_sha256(k, namespace=self.namespace)
                key_tokens[sha] = (gen, op_id)
                recs = self._pending_load_ops.get(sha)
                if recs is None:
                    if len(self._pending_load_ops) > 65_536:
                        self._pending_load_ops.clear()
                    recs = []
                    self._pending_load_ops[sha] = recs
                elif len(recs) >= 64:
                    del recs[0]
                recs.append(
                    _PendingOpRecord(
                        generation=gen,
                        op_id=op_id,
                        req_tag=req_tag,
                        trigger_tag=None,
                        is_store=False,
                    )
                )
                if self.shared_tier.peer_urls and sha not in self._present:
                    entry = self._peer_cache.get(sha)
                    if (
                        entry is not None
                        and entry.generation == gen
                        and entry.owners
                        and now < entry.expires_at + 5.0
                    ):
                        peer_routes[sha] = entry.owners
        return SparkNVMeLoadStoreSpec(
            key_list,
            peer_routes=peer_routes or None,
            generation=gen,
            op_id=op_id,
            key_tokens=key_tokens,
        )

    def complete_load(
        self,
        keys: Collection[Any],
        req_context: Any,
        *,
        success: bool = True,
        generation: int | None = None,
        op_id: int | None = None,
        job_id: int | None = None,
    ) -> None:
        rk = _req_key_from_context(req_context)
        req_tag = _req_identity_tag(req_context)
        failed_shas_to_invalidate: list[bytes] = []
        with self._lock:
            cur_gen = self._cache_generation
            if rk is not None:
                self._req_probe_deadlines.pop(rk, None)
            if success:
                for key in keys:
                    sha = offload_key_to_sha256(key, namespace=self.namespace)
                    rec, status = self._resolve_pending_op_locked(
                        self._pending_load_ops,
                        sha,
                        is_store=False,
                        job_id=job_id,
                        op_id=op_id,
                        generation=generation,
                        req_tag=req_tag,
                    )
                    if status == "ambiguous":
                        self._ambiguous_completion_drops_total += 1
                        continue
                    if rec is not None and rec.generation == cur_gen and sha in self._present:
                        self._present.move_to_end(sha)
            else:
                counted_failure = False
                for key in keys:
                    sha = offload_key_to_sha256(key, namespace=self.namespace)
                    rec, status = self._resolve_pending_op_locked(
                        self._pending_load_ops,
                        sha,
                        is_store=False,
                        job_id=job_id,
                        op_id=op_id,
                        generation=generation,
                        req_tag=req_tag,
                    )
                    if status == "ambiguous":
                        self._ambiguous_completion_drops_total += 1
                        continue
                    if status != "matched" or rec is None:
                        # Unmatched failed load MUST NEVER evict current _present or _storing!
                        self._unmatched_load_drops_total += 1
                        continue
                    if rec.generation != cur_gen:
                        # Stale pre-reset failed load MUST NEVER evict post-reset state!
                        continue
                    eff_op = rec.op_id
                    counted_failure = True
                    cur_pres = self._present.get(sha)
                    if cur_pres is not None:
                        p_gen, p_op = cur_pres
                        if p_gen == cur_gen and p_op <= eff_op:
                            self._present.pop(sha, None)
                            self._total_evictions += 1
                            self._delta_evictions += 1
                            failed_shas_to_invalidate.append(sha)
                    cur_stor = self._storing.get(sha)
                    if cur_stor is not None:
                        s_gen, s_op = cur_stor
                        if s_gen == cur_gen and s_op <= eff_op:
                            self._storing.pop(sha, None)
                            failed_shas_to_invalidate.append(sha)
                    p_entry = self._peer_cache.get(sha)
                    if p_entry is not None and p_entry.generation == cur_gen:
                        self._peer_cache.pop(sha, None)
                        failed_shas_to_invalidate.append(sha)
                if counted_failure:
                    self._load_failures_total += 1
        for sha in dict.fromkeys(failed_shas_to_invalidate):
            self.shared_tier.invalidate_key(sha)

    def prepare_store(
        self,
        keys: Collection[Any],
        req_context: Any,
        *,
        trigger: Any = None,
    ) -> Any:
        keys_to_store: list[Any] = []
        key_tokens: dict[bytes, tuple[int, int]] = {}
        req_tag = _req_identity_tag(req_context)
        with self._lock:
            gen = self._cache_generation
            op_id = self._next_op_id
            self._next_op_id += 1
            for k in keys:
                sha = offload_key_to_sha256(k, namespace=self.namespace)
                if sha not in self._present and sha not in self._storing:
                    tok = (gen, op_id)
                    self._storing[sha] = tok
                    key_tokens[sha] = tok
                    recs = self._pending_store_ops.get(sha)
                    if recs is None:
                        if len(self._pending_store_ops) > 65_536:
                            self._pending_store_ops.clear()
                        recs = []
                        self._pending_store_ops[sha] = recs
                    elif len(recs) >= 64:
                        del recs[0]
                    recs.append(
                        _PendingOpRecord(
                            generation=gen,
                            op_id=op_id,
                            req_tag=req_tag,
                            trigger_tag=trigger,
                            is_store=True,
                        )
                    )
                    keys_to_store.append(k)
        spec = SparkNVMeLoadStoreSpec(
            keys_to_store,
            generation=gen,
            op_id=op_id,
            key_tokens=key_tokens,
        )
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
        generation: int | None = None,
        op_id: int | None = None,
        job_id: int | None = None,
    ) -> None:
        req_tag = _req_identity_tag(req_context)
        with self._lock:
            cur_gen = self._cache_generation
            for k in keys:
                sha = offload_key_to_sha256(k, namespace=self.namespace)
                rec, status = self._resolve_pending_op_locked(
                    self._pending_store_ops,
                    sha,
                    is_store=True,
                    job_id=job_id,
                    op_id=op_id,
                    generation=generation,
                    req_tag=req_tag,
                    trigger_tag=trigger,
                )
                if status == "ambiguous":
                    self._ambiguous_completion_drops_total += 1
                    self._stale_store_drops_total += 1
                    continue
                if status != "matched" or rec is None:
                    self._stale_store_drops_total += 1
                    continue
                live_tok = self._storing.get(sha)
                # Validate exact (generation, op_id) ownership BEFORE mutating _storing or _present!
                if (
                    rec.generation != cur_gen
                    or live_tok is None
                    or live_tok[0] != cur_gen
                    or live_tok[1] != rec.op_id
                ):
                    self._stale_store_drops_total += 1
                    continue
                self._storing.pop(sha, None)
                if success:
                    self._present[sha] = live_tok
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
                "load_failures_total": self._load_failures_total,
                "stale_store_drops_total": self._stale_store_drops_total,
                "ambiguous_completion_drops_total": self._ambiguous_completion_drops_total,
                "unmatched_load_drops_total": self._unmatched_load_drops_total,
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
        persisted_gen = _read_ring_reset_epoch(self.ring_path)
        with self._lock:
            new_gen = max(self._cache_generation, persisted_gen) + 1
            # Persist monotonic `.epoch` BEFORE acknowledging reset_cache() so
            # publication errors propagate cleanly to the caller (#441 P1-10)!
            _write_ring_reset_epoch(self.ring_path, new_gen)
            self._cache_generation = new_gen
            self._present.clear()
            self._storing.clear()
            self._peer_cache.clear()
            self._pending_probe_shas.clear()
            self._req_probe_deadlines.clear()
        self.shared_tier.clear_peer_cache()
        for wk in list(_ACTIVE_WORKERS):
            obs_fn = getattr(wk, "_observe_authoritative_epoch", None)
            if callable(obs_fn):
                obs_fn(new_gen, drain_older_jobs=False)
            else:
                ring = getattr(wk, "_peer_staging_ring", None)
                if ring is not None:
                    ring.invalidate_store_generation(new_gen)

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
        max_pending_promotion_bytes: int | None = None,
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
        if max_pending_promotion_bytes is None:
            try:
                max_pending_promotion_bytes = int(
                    os.environ.get(
                        "SPARK_KV_PROMOTE_MAX_INFLIGHT_BYTES",
                        str(64 * 1024 * 1024),
                    )
                )
            except ValueError:
                max_pending_promotion_bytes = 64 * 1024 * 1024
        self._max_pending_promotion_bytes: int = max(
            1024 * 1024, int(max_pending_promotion_bytes)
        )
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
        self._promote_inflight_bytes: int = 0
        self._promote_pinned_ring_slots: int = 0
        self._promote_futs: set[Future[Any]] = set()
        self._peer_ring_lock = threading.Lock()
        self._peer_staging_ring: _BoundedPeerStagingRing | None = None
        self._next_stream_req_gen: int = 1
        self._authoritative_store_gen: int = _read_ring_reset_epoch(
            str(getattr(self.store, "ring_path", "") or "")
        )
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
        self._promote_dropped_bytes_total = 0
        self._index_syncs_total = 0

        self._jobs: dict[int, _PendingNVMeJob] = {}
        _ACTIVE_WORKERS.append(self)
        _publish_nvme_ledger_snapshot(force=True)
        try:
            atexit.register(_atexit_flush_worker_weak, weakref.ref(self))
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
            prev_since = self._dirty_since
            self._dirty_index = False
            self._dirty_since = 0.0
        with self._flush_exec_lock:
            if self._closed:
                return
            try:
                self.store.sync_index()
                with self._metrics_lock:
                    self._index_syncs_total += 1
            except Exception:
                # Preserve dirty state so next store/retry does not drop index publication
                with self._sync_lock:
                    if not self._closed and not self._dirty_index:
                        self._dirty_index = True
                        self._dirty_since = prev_since or time.monotonic()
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

    def _current_authoritative_store_generation(
        self,
        mgr_generations: list[tuple[Any, int]] | None = None,
    ) -> int:
        """Resolve authoritative store generation across in-process managers and cross-process ``.epoch`` file."""
        rpath = str(getattr(self.store, "ring_path", "") or "")
        disk_gen = _read_ring_reset_epoch(rpath) if rpath else 0
        mgr_max = 0
        for mgr, _g in mgr_generations or ():
            mgr_max = max(mgr_max, int(getattr(mgr, "_cache_generation", 0)))
        for mgr in list(_ACTIVE_MANAGERS):
            mgr_max = max(mgr_max, int(getattr(mgr, "_cache_generation", 0)))
        with self._peer_ring_lock:
            cur = max(self._authoritative_store_gen, disk_gen, mgr_max)
            if cur > self._authoritative_store_gen:
                self._authoritative_store_gen = cur
            ring = self._peer_staging_ring
        if ring is not None and cur > 0:
            ring.invalidate_store_generation(cur)
        return cur

    def _observe_authoritative_epoch(
        self,
        incoming_generation: int | None,
        *,
        drain_older_jobs: bool = False,
    ) -> int:
        """Advance worker store-generation fence on reset / newer ``spec.generation`` and drain older jobs."""
        cur = self._current_authoritative_store_generation()
        inc = int(incoming_generation) if incoming_generation is not None else cur
        advanced = False
        with self._peer_ring_lock:
            if inc > self._authoritative_store_gen:
                self._authoritative_store_gen = inc
                advanced = True
            target = max(cur, self._authoritative_store_gen)
            ring = self._peer_staging_ring
        if ring is not None and target > 0:
            ring.invalidate_store_generation(target)
        if drain_older_jobs and (advanced or target > 0):
            stale_futs = [
                p.future
                for p in list(self._jobs.values())
                if p.store_generation < target and not p.future.done()
            ]
            for sf in stale_futs:
                try:
                    sf.result(timeout=2.0)
                except Exception:
                    pass
            if advanced:
                self.flush_promotions(timeout_s=2.0)
        return target

    def _try_reserve_promotion_budget(
        self,
        nbytes: int,
        *,
        ring_slots: int = 0,
        max_ring_slots: int = 0,
    ) -> bool:
        """Atomically reserve promotion byte (& optional ring-slot) budget BEFORE copying (#441 P1-9)."""
        nb = int(nbytes)
        rs = int(ring_slots)
        if nb <= 0 or self._closed or self._promote_pool is None:
            return False
        with self._promote_lock:
            if self._promote_inflight_bytes + nb > self._max_pending_promotion_bytes:
                return False
            if rs > 0 and (self._promote_pinned_ring_slots + rs > int(max_ring_slots)):
                return False
            self._promote_inflight_bytes += nb
            if rs > 0:
                self._promote_pinned_ring_slots += rs
            return True

    def _refund_promotion_budget(self, nbytes: int, *, ring_slots: int = 0) -> None:
        nb = max(0, int(nbytes))
        rs = max(0, int(ring_slots))
        if nb == 0 and rs == 0:
            return
        with self._promote_lock:
            self._promote_inflight_bytes = max(0, self._promote_inflight_bytes - nb)
            if rs > 0:
                self._promote_pinned_ring_slots = max(
                    0, self._promote_pinned_ring_slots - rs
                )

    def _record_promotion_drop(self, count: int, nbytes: int) -> None:
        if count <= 0 and nbytes <= 0:
            return
        with self._metrics_lock:
            self._promote_dropped_total += max(0, int(count))
            self._promote_dropped_bytes_total += max(0, int(nbytes))

    def _submit_async_host_promotion(
        self,
        items: list[tuple[bytes, bytes]],
        *,
        mgr_generations: list[tuple[Any, int]] | None = None,
        dispatch_store_generation: int | None = None,
        pre_reserved_bytes: int = 0,
    ) -> None:
        """Promote fetched peer/L3 blocks to local NVMe asynchronously without duplicate buffer bloat."""
        reserved_upfront = max(0, int(pre_reserved_bytes))
        if not items or self._closed or self._promote_pool is None:
            if reserved_upfront:
                self._refund_promotion_budget(reserved_upfront)
            items.clear()
            return
        cur_auth_gen = self._current_authoritative_store_generation(mgr_generations)
        if dispatch_store_generation is not None and int(dispatch_store_generation) < cur_auth_gen:
            if reserved_upfront:
                self._refund_promotion_budget(reserved_upfront)
            items.clear()
            return
        if not self._promote_sem.acquire(blocking=False):
            dropped_n = len(items)
            dropped_b = sum(len(b) for _, b in items if b)
            if reserved_upfront:
                self._refund_promotion_budget(reserved_upfront)
            items.clear()
            self._record_promotion_drop(dropped_n, dropped_b)
            return

        accepted: list[tuple[bytes, bytes | bytearray]] = []
        accepted_bytes = 0
        dropped_count = 0
        dropped_bytes = 0
        if reserved_upfront > 0:
            for idx in range(len(items)):
                sha, blob = items[idx]
                items[idx] = (b"", b"")
                if not blob:
                    continue
                if not isinstance(blob, (bytes, bytearray)):
                    blob = bytes(blob)
                accepted.append((sha, blob))
                accepted_bytes += len(blob)
            if reserved_upfront > accepted_bytes:
                self._refund_promotion_budget(reserved_upfront - accepted_bytes)
            elif accepted_bytes > reserved_upfront:
                with self._promote_lock:
                    self._promote_inflight_bytes += (accepted_bytes - reserved_upfront)
        else:
            with self._promote_lock:
                avail_bytes = self._max_pending_promotion_bytes - self._promote_inflight_bytes
                for idx in range(len(items)):
                    sha, blob = items[idx]
                    items[idx] = (b"", b"")
                    if not blob:
                        continue
                    if not isinstance(blob, (bytes, bytearray)):
                        blob = bytes(blob)
                    blen = len(blob)
                    if blen <= avail_bytes:
                        accepted.append((sha, blob))
                        accepted_bytes += blen
                        avail_bytes -= blen
                    else:
                        dropped_count += 1
                        dropped_bytes += blen
                    del blob
                if accepted_bytes > 0:
                    self._promote_inflight_bytes += accepted_bytes

        if not accepted:
            self._promote_sem.release()
            if dropped_count:
                self._record_promotion_drop(dropped_count, dropped_bytes)
            return

        with self._metrics_lock:
            self._promote_queued_total += len(accepted)
            if dropped_count:
                self._promote_dropped_total += dropped_count
                self._promote_dropped_bytes_total += dropped_bytes

        eff_mgr_generations: list[tuple[Any, int]] = (
            list(mgr_generations)
            if mgr_generations is not None
            else [
                (mgr, getattr(mgr, "_cache_generation", 0))
                for mgr in list(_ACTIVE_MANAGERS)
            ]
        )
        expected_epoch = (
            int(dispatch_store_generation)
            if dispatch_store_generation is not None
            else cur_auth_gen
        )

        def _promote(
            batch: list[tuple[bytes, bytes | bytearray]] = accepted,
            reserved_bytes: int = accepted_bytes,
            mgr_gens: list[tuple[Any, int]] = eff_mgr_generations,
            exp_epoch: int = expected_epoch,
        ) -> None:
            try:
                if self._closed:
                    return
                if self._current_authoritative_store_generation(mgr_gens) > exp_epoch:
                    return
                p_keys: list[bytes] = []
                p_pin_refs: list[Any] = []
                p_ops: list[tuple[int, int]] = []
                for sha, raw_buf in batch:
                    blen = len(raw_buf)
                    if isinstance(raw_buf, bytes):
                        cptr = ctypes.c_char_p(raw_buf)
                        ptr_val = ctypes.cast(cptr, ctypes.c_void_p).value
                        if not ptr_val:
                            continue
                        p_pin_refs.append((raw_buf, cptr))
                        p_keys.append(sha)
                        p_ops.append((int(ptr_val), blen))
                    else:
                        cview = (ctypes.c_ubyte * blen).from_buffer(raw_buf)
                        p_pin_refs.append((raw_buf, cview))
                        p_keys.append(sha)
                        p_ops.append((ctypes.addressof(cview), blen))
                if not p_keys:
                    return
                p_id = self.store.submit_write_batch(p_keys, p_ops)
                p_ok, _p_bytes, _ = self._wait_store_job(p_id)
                p_pin_refs.clear()
                if p_ok and self._current_authoritative_store_generation(mgr_gens) == exp_epoch:
                    self._schedule_debounced_index_sync()
                    with self.shared_tier._lock:
                        self.shared_tier.promoted_to_local_nvme += len(p_keys)
                    for mgr, expected_gen in mgr_gens:
                        if expected_gen == exp_epoch:
                            for pk in p_keys:
                                mgr._remember_sha(pk, expected_generation=expected_gen)
                batch.clear()
            except Exception:
                logger.debug("Async host-buffer peer -> local NVMe promotion skipped", exc_info=True)
            finally:
                self._refund_promotion_budget(reserved_bytes)
                self._promote_sem.release()

        try:
            fut = self._promote_pool.submit(_promote)
        except RuntimeError:
            self._refund_promotion_budget(accepted_bytes)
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

    def _get_or_create_peer_staging_ring(self) -> _BoundedPeerStagingRing:
        ring = self._peer_staging_ring
        if ring is not None:
            return ring
        with self._peer_ring_lock:
            if self._peer_staging_ring is None:
                self._peer_staging_ring = _BoundedPeerStagingRing()
            return self._peer_staging_ring

    def _submit_async_ring_promotion(
        self,
        pinned_leases: list[tuple[bytes, _PeerRingLease]],
        *,
        expected_req_generation: int | None = None,
        expected_store_generation: int | None = None,
        mgr_generations: list[tuple[Any, int]] | None = None,
        pre_reserved_bytes: int = 0,
        pre_reserved_slots: int = 0,
    ) -> None:
        """Zero-copy local NVMe promotion directly from pinned ``32 MiB`` ring slots.

        Fences against authoritative current store generation (#433/#441 P1-10),
        honors pre-reserved per-wave byte/slot budgets (#441 P1-9), and accurately
        records dropped counts BEFORE clearing ``pinned_leases`` (#433 P2).
        """
        res_b = max(0, int(pre_reserved_bytes))
        res_s = max(0, int(pre_reserved_slots))
        if not pinned_leases:
            if res_b or res_s:
                self._refund_promotion_budget(res_b, ring_slots=res_s)
            return
        if self._closed or self._promote_pool is None:
            for _s, lp in pinned_leases:
                lp.release()
            pinned_leases.clear()
            if res_b or res_s:
                self._refund_promotion_budget(res_b, ring_slots=res_s)
            return
        if not self._promote_sem.acquire(blocking=False):
            dropped_n = len(pinned_leases)
            dropped_b = sum(lp.payload_len for _, lp in pinned_leases)
            for _s, lp in pinned_leases:
                lp.release()
            pinned_leases.clear()
            if res_b or res_s:
                self._refund_promotion_budget(res_b, ring_slots=res_s)
            self._record_promotion_drop(dropped_n, dropped_b)
            return

        cur_auth_gen = self._current_authoritative_store_generation(mgr_generations)
        target_store_gen = (
            max(cur_auth_gen, int(expected_store_generation))
            if expected_store_generation is not None
            else cur_auth_gen
        )
        accepted: list[tuple[bytes, _PeerRingLease]] = []
        accepted_bytes = 0
        accepted_slots = 0
        dropped_count = 0
        dropped_bytes = 0

        if res_b > 0 or res_s > 0:
            refund_b = 0
            refund_s = 0
            for sha, lp in pinned_leases:
                req_g = (
                    int(expected_req_generation)
                    if expected_req_generation is not None
                    else lp.req_generation
                )
                if lp.is_publishable(
                    expected_req_generation=req_g,
                    expected_store_generation=target_store_gen,
                ):
                    accepted.append((sha, lp))
                    accepted_bytes += lp.payload_len
                    accepted_slots += lp.num_slots
                else:
                    dropped_count += 1
                    dropped_bytes += lp.payload_len
                    refund_b += lp.payload_len
                    refund_s += lp.num_slots
                    lp.release()
            pinned_leases.clear()
            if refund_b or refund_s:
                self._refund_promotion_budget(refund_b, ring_slots=refund_s)
        else:
            with self._promote_lock:
                avail_bytes = self._max_pending_promotion_bytes - self._promote_inflight_bytes
                for sha, lp in pinned_leases:
                    blen = lp.payload_len
                    req_g = (
                        int(expected_req_generation)
                        if expected_req_generation is not None
                        else lp.req_generation
                    )
                    if blen <= avail_bytes and lp.is_publishable(
                        expected_req_generation=req_g,
                        expected_store_generation=target_store_gen,
                    ):
                        accepted.append((sha, lp))
                        accepted_bytes += blen
                        accepted_slots += lp.num_slots
                        avail_bytes -= blen
                    else:
                        dropped_count += 1
                        dropped_bytes += blen
                        lp.release()
                pinned_leases.clear()
                if accepted_bytes > 0:
                    self._promote_inflight_bytes += accepted_bytes
                    self._promote_pinned_ring_slots += accepted_slots

        if not accepted:
            self._promote_sem.release()
            if dropped_count:
                self._record_promotion_drop(dropped_count, dropped_bytes)
            return

        with self._metrics_lock:
            self._promote_queued_total += len(accepted)
            if dropped_count:
                self._promote_dropped_total += dropped_count
                self._promote_dropped_bytes_total += dropped_bytes

        eff_mgr_generations: list[tuple[Any, int]] = (
            list(mgr_generations)
            if mgr_generations is not None
            else [
                (mgr, getattr(mgr, "_cache_generation", 0))
                for mgr in list(_ACTIVE_MANAGERS)
            ]
        )

        def _promote_ring(
            batch: list[tuple[bytes, _PeerRingLease]] = accepted,
            reserved_bytes: int = accepted_bytes,
            reserved_slots: int = accepted_slots,
            mgr_gens: list[tuple[Any, int]] = eff_mgr_generations,
            exp_req_gen: int | None = expected_req_generation,
            exp_store_gen: int = target_store_gen,
        ) -> None:
            try:
                if self._closed:
                    return
                live_auth_gen = self._current_authoritative_store_generation(mgr_gens)
                if live_auth_gen != exp_store_gen:
                    return
                p_keys: list[bytes] = []
                p_ops: list[tuple[int, int]] = []
                for sha, lp in batch:
                    rg = exp_req_gen if exp_req_gen is not None else lp.req_generation
                    if lp.is_publishable(
                        expected_req_generation=rg,
                        expected_store_generation=live_auth_gen,
                    ):
                        p_keys.append(sha)
                        p_ops.append((lp.c_addr, lp.payload_len))
                if not p_keys:
                    return
                p_id = self.store.submit_write_batch(p_keys, p_ops)
                p_ok, _p_bytes, _ = self._wait_store_job(p_id)
                if p_ok and self._current_authoritative_store_generation(mgr_gens) == exp_store_gen:
                    self._schedule_debounced_index_sync()
                    with self.shared_tier._lock:
                        self.shared_tier.promoted_to_local_nvme += len(p_keys)
                    for mgr, expected_gen in mgr_gens:
                        if expected_gen == exp_store_gen:
                            for pk in p_keys:
                                mgr._remember_sha(pk, expected_generation=expected_gen)
            except Exception:
                logger.debug("Async ring-buffer peer -> local NVMe promotion skipped", exc_info=True)
            finally:
                for _sha, lp in batch:
                    lp.release()
                batch.clear()
                self._refund_promotion_budget(reserved_bytes, ring_slots=reserved_slots)
                self._promote_sem.release()

        try:
            fut = self._promote_pool.submit(_promote_ring)
        except RuntimeError:
            for _sha, lp in accepted:
                lp.release()
            accepted.clear()
            self._refund_promotion_budget(accepted_bytes, ring_slots=accepted_slots)
            self._promote_sem.release()
            return
        with self._promote_lock:
            self._promote_futs.add(fut)
        fut.add_done_callback(lambda f: self._discard_promote_fut(f))

    def snapshot_worker_stats(self) -> dict[str, Any]:
        with self._promote_lock:
            inflight_b = self._promote_inflight_bytes
            pinned_s = self._promote_pinned_ring_slots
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
                "promote_dropped_bytes_total": self._promote_dropped_bytes_total,
                "promote_inflight_bytes": inflight_b,
                "promote_pinned_ring_slots": pinned_s,
                "promote_max_inflight_bytes": self._max_pending_promotion_bytes,
                "index_syncs_total": self._index_syncs_total,
            }

    def _record_ready_event(self) -> Any:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return None
        cuda_mod = getattr(torch_mod, "cuda", None)
        is_avail = getattr(cuda_mod, "is_available", None)
        if not callable(is_avail) or not is_avail():
            return None
        # Fail closed if event creation/recording fails on an active CUDA worker
        # rather than returning None and racing unsynchronized GPU KV memory!
        ev_cls = getattr(cuda_mod, "Event", None) or getattr(torch_mod, "Event", None)
        if ev_cls is None:
            raise RuntimeError("PyTorch CUDA is active but Event class is unavailable")
        ev = ev_cls()
        ev.record()
        return ev

    def _dispatch(
        self,
        job_id: int,
        device_ptrs: Any,
        keys: list[Any],
        *,
        is_store: bool,
        peer_routes: Mapping[bytes, tuple[int, ...]] | None = None,
        spec_generation: int | None = None,
        spec_op_id: int | None = None,
    ) -> bool:
        sha_keys, segs_list = _extract_vbatch_from_device_pointers(
            device_ptrs, keys, self.blocks_per_chunk, namespace=self.namespace
        )
        # Propagate cross-process / scheduler authoritative epoch and drain older-epoch
        # jobs before dispatching post-reset work (#433 P1-10)!
        observed_epoch = self._observe_authoritative_epoch(
            spec_generation, drain_older_jobs=(spec_generation is not None)
        )
        eff_spec_gen = (
            int(spec_generation) if spec_generation is not None else observed_epoch
        )
        dispatch_mgr_gens: list[tuple[Any, int]] = [
            (
                mgr,
                eff_spec_gen
                if spec_generation is not None
                else max(observed_epoch, int(getattr(mgr, "_cache_generation", 0))),
            )
            for mgr in list(_ACTIVE_MANAGERS)
        ]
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
                if not ok:
                    for mgr, exp_gen in dispatch_mgr_gens:
                        for sha in sha_keys:
                            mgr.evict_sha(
                                sha,
                                expected_generation=exp_gen,
                                max_op_id=spec_op_id,
                            )
                _publish_nvme_ledger_snapshot(force=False)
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
                if is_v070_kvpeer_stream_enabled() or is_v080_kvpeer_v2_enabled():
                    ring = self._get_or_create_peer_staging_ring()
                    with self._peer_ring_lock:
                        req_gen = self._next_stream_req_gen
                        self._next_stream_req_gen += 1
                    store_gen = max(
                        eff_spec_gen,
                        self._current_authoritative_store_generation(dispatch_mgr_gens),
                    )
                    if store_gen > eff_spec_gen and spec_generation is not None:
                        # Reset happened after prepare_load -> fail closed!
                        return False, 0, max(1e-6, time.perf_counter() - io_t0)

                    # P1-9 Bounded-wave fetch -> scatter -> GPU-fence -> retire pipeline:
                    # each wave acquires <= usable_slots // 2 slots, scatters & attaches
                    # GPU completion fences, caps zero-copy ring promotion pins to
                    # <= usable_slots // 4 (spilling excess promotions to bounded host
                    # bytes), and releases ALL wave scatter pins before the next wave!
                    usable_slots = max(1, ring.usable_slot_count())
                    wave_slot_cap = max(1, usable_slots // 2)
                    promo_pin_slot_cap = max(1, usable_slots // 4)
                    waves_items: list[list[tuple[bytes, list[tuple[int, int]]]]] = []
                    cur_w: list[tuple[bytes, list[tuple[int, int]]]] = []
                    cur_w_slots = 0
                    for sha_i, segs_i in remote_items:
                        need_sl = max(
                            1,
                            (max(1, expected_sizes[sha_i]) + ring.slot_bytes - 1)
                            // ring.slot_bytes,
                        )
                        if cur_w and (cur_w_slots + need_sl > wave_slot_cap):
                            waves_items.append(cur_w)
                            cur_w = []
                            cur_w_slots = 0
                        cur_w.append((sha_i, segs_i))
                        cur_w_slots += need_sl
                    if cur_w:
                        waves_items.append(cur_w)

                    failed_shas_s: list[bytes] = []

                    for wave in waves_items:
                        if self._current_authoritative_store_generation(dispatch_mgr_gens) != store_gen:
                            ok = False
                            failed_shas_s.extend(s for s, _ in wave)
                            break
                        pf_t0 = time.perf_counter()
                        ring_leases, l3_blobs = self.shared_tier.fetch_blocks_into_ring(
                            [sha for sha, _ in wave],
                            ring=ring,
                            req_generation=req_gen,
                            store_generation=store_gen,
                            peer_routes=peer_routes,
                            expected_sizes=expected_sizes,
                        )
                        peer_fetch_s += max(0.0, time.perf_counter() - pf_t0)

                        sc_t0 = time.perf_counter()
                        used_ring_leases: list[tuple[bytes, _PeerRingLease]] = []
                        wave_promote_ring: list[tuple[bytes, _PeerRingLease]] = []
                        wave_promote_bytes: list[tuple[bytes, bytes]] = []
                        wave_res_ring_bytes = 0
                        wave_res_ring_slots = 0
                        wave_res_host_bytes = 0
                        wave_ok = True
                        cuda_needs_fence = _is_cuda_active_or_broken()
                        fence_failed = False
                        promotions_cleaned_up = False
                        try:
                            for sha, segs in wave:
                                lease = ring_leases.pop(sha, None)
                                if lease is not None:
                                    expected_len = expected_sizes[sha]
                                    live_gen = self._current_authoritative_store_generation(
                                        dispatch_mgr_gens
                                    )
                                    if (
                                        live_gen == store_gen
                                        and lease.payload_len == expected_len
                                        and lease.is_publishable(
                                            expected_req_generation=req_gen,
                                            expected_store_generation=store_gen,
                                        )
                                        and _copy_ptr_to_segments(
                                            lease.c_addr, lease.payload_len, segs
                                        )
                                    ):
                                        total_bytes += lease.payload_len
                                        used_ring_leases.append((sha, lease))
                                        # P1-9: Reserve promotion budget BEFORE copying any host bytes
                                        # (tracking dedicated `_promote_pinned_ring_slots`, never foreground
                                        # scatter pins), and drop optional promotion immediately on exhaustion!
                                        if self._promote_pool is not None and not self._closed:
                                            if self._try_reserve_promotion_budget(
                                                lease.payload_len,
                                                ring_slots=lease.num_slots,
                                                max_ring_slots=promo_pin_slot_cap,
                                            ):
                                                wave_res_ring_bytes += lease.payload_len
                                                wave_res_ring_slots += lease.num_slots
                                                wave_promote_ring.append(
                                                    (sha, lease.acquire_pin())
                                                )
                                            elif self._try_reserve_promotion_budget(
                                                lease.payload_len
                                            ):
                                                wave_res_host_bytes += lease.payload_len
                                                mv_p = lease.writable_view()
                                                try:
                                                    wave_promote_bytes.append(
                                                        (sha, bytes(mv_p))
                                                    )
                                                finally:
                                                    mv_p.release()
                                            else:
                                                self._record_promotion_drop(
                                                    1, lease.payload_len
                                                )
                                    else:
                                        ok = False
                                        wave_ok = False
                                        failed_shas_s.append(sha)
                                        lease.release()
                                    continue

                                blob_l3 = l3_blobs.pop(sha, None)
                                if blob_l3 is None or not _copy_bytes_to_segments(blob_l3, segs):
                                    ok = False
                                    wave_ok = False
                                    failed_shas_s.append(sha)
                                else:
                                    total_bytes += len(blob_l3)
                                    if self._try_reserve_promotion_budget(len(blob_l3)):
                                        wave_res_host_bytes += len(blob_l3)
                                        wave_promote_bytes.append((sha, blob_l3))
                                    else:
                                        self._record_promotion_drop(1, len(blob_l3))
                            l3_blobs.clear()
                            if used_ring_leases:
                                post_h2d_ev: Any = None
                                try:
                                    post_h2d_ev = self._record_ready_event()
                                except Exception:
                                    post_h2d_ev = None
                                    if cuda_needs_fence:
                                        fence_failed = True
                                if cuda_needs_fence and post_h2d_ev is None:
                                    fence_failed = True
                                if fence_failed:
                                    ok = False
                                    wave_ok = False
                                    for q_sha, q_lease in used_ring_leases:
                                        failed_shas_s.append(q_sha)
                                        q_lease.quarantine()
                                elif post_h2d_ev is not None:
                                    for _u_sha, ul in used_ring_leases:
                                        ul.attach_gpu_event(post_h2d_ev)
                        finally:
                            for _u_sha, ul in used_ring_leases:
                                ul.release()
                            for leftover in ring_leases.values():
                                leftover.release()
                            ring_leases.clear()
                            if not (wave_ok and not fence_failed) or sys.exc_info()[0] is not None:
                                for _s, lp in wave_promote_ring:
                                    lp.release()
                                wave_promote_ring.clear()
                                wave_promote_bytes.clear()
                                self._refund_promotion_budget(
                                    wave_res_ring_bytes + wave_res_host_bytes,
                                    ring_slots=wave_res_ring_slots,
                                )
                                promotions_cleaned_up = True
                        scatter_s += max(0.0, time.perf_counter() - sc_t0)

                        # Submit optional promotions PER WAVE (never accumulating unbudgeted
                        # host copies across waves)!
                        if not promotions_cleaned_up:
                            if wave_promote_ring:
                                self._submit_async_ring_promotion(
                                    wave_promote_ring,
                                    expected_req_generation=req_gen,
                                    expected_store_generation=store_gen,
                                    mgr_generations=dispatch_mgr_gens,
                                    pre_reserved_bytes=wave_res_ring_bytes,
                                    pre_reserved_slots=wave_res_ring_slots,
                                )
                            if wave_promote_bytes:
                                self._submit_async_host_promotion(
                                    wave_promote_bytes,
                                    mgr_generations=dispatch_mgr_gens,
                                    dispatch_store_generation=store_gen,
                                    pre_reserved_bytes=wave_res_host_bytes,
                                )

                    if failed_shas_s:
                        for mgr, exp_gen in dispatch_mgr_gens:
                            for f_sha in dict.fromkeys(failed_shas_s):
                                mgr.evict_sha(
                                    f_sha,
                                    expected_generation=exp_gen,
                                    max_op_id=spec_op_id,
                                )
                else:
                    pf_t0 = time.perf_counter()
                    fetched = self.shared_tier.fetch_blocks(
                        [sha for sha, _ in remote_items],
                        peer_routes=peer_routes,
                        expected_sizes=expected_sizes,
                    )
                    peer_fetch_s = max(0.0, time.perf_counter() - pf_t0)

                    sc_t0 = time.perf_counter()
                    promote_items: list[tuple[bytes, bytes]] = []
                    failed_shas: list[bytes] = []
                    for sha, segs in remote_items:
                        blob = fetched.pop(sha, None)
                        if blob is None or not _copy_bytes_to_segments(blob, segs):
                            ok = False
                            failed_shas.append(sha)
                        else:
                            total_bytes += len(blob)
                            promote_items.append((sha, blob))
                    fetched.clear()
                    scatter_s = max(0.0, time.perf_counter() - sc_t0)

                    if failed_shas:
                        for mgr, exp_gen in dispatch_mgr_gens:
                            for f_sha in failed_shas:
                                mgr.evict_sha(
                                    f_sha,
                                    expected_generation=exp_gen,
                                    max_op_id=spec_op_id,
                                )

                    # Async host-buffer promotion into local L2 NVMe ring (zero TTFT stall!)
                    if promote_items:
                        self._submit_async_host_promotion(
                            promote_items,
                            mgr_generations=dispatch_mgr_gens,
                            dispatch_store_generation=eff_spec_gen,
                        )

            io_elapsed = max(1e-6, time.perf_counter() - io_t0)
            with self._metrics_lock:
                self._load_jobs_total += 1
                self._load_ready_wait_s += ready_wait
                self._load_native_io_s += local_io_s
                self._load_peer_fetch_s += peer_fetch_s
                self._load_scatter_s += scatter_s
            _publish_nvme_ledger_snapshot(force=False)
            return bool(ok), int(total_bytes), io_elapsed

        fut = self._pool.submit(_run)
        self._jobs[int(job_id)] = _PendingNVMeJob(
            job_id=int(job_id),
            future=fut,
            start_time=t0,
            store_generation=eff_spec_gen,
        )
        return True

    def submit_store(
        self, job_id: int, device_ptrs: Any, dst_spec: Any
    ) -> bool:
        keys = getattr(dst_spec, "keys", dst_spec)
        spec_gen = getattr(dst_spec, "generation", None)
        spec_op = getattr(dst_spec, "op_id", None)
        return self._dispatch(
            job_id,
            device_ptrs,
            list(keys),
            is_store=True,
            spec_generation=spec_gen,
            spec_op_id=spec_op,
        )

    def submit_load(
        self,
        job_id: int,
        src_spec: Any,
        device_ptrs: Any,
        expedited: bool = False,
    ) -> bool:
        keys = getattr(src_spec, "keys", src_spec)
        peer_routes = getattr(src_spec, "peer_routes", None)
        spec_gen = getattr(src_spec, "generation", None)
        spec_op = getattr(src_spec, "op_id", None)
        return self._dispatch(
            job_id,
            device_ptrs,
            list(keys),
            is_store=False,
            peer_routes=peer_routes,
            spec_generation=spec_gen,
            spec_op_id=spec_op,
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
            if self._peer_staging_ring is not None:
                self._peer_staging_ring.close()
                self._peer_staging_ring = None
            # Serialize against any already-running debounced timer thread inside
            # _flush_index_safe() so store.close() never races sync_index()!
            with self._flush_exec_lock:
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
                _resolve_local_ring_path(),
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


def _bind_specs_from_connector_meta(mgr: SparkNVMeOffloadingManager, meta: Any) -> int:
    """Scan scheduler ``KVConnectorMetadata`` for ``(job_id, ... SparkNVMeLoadStoreSpec ...)``."""
    if meta is None:
        return 0
    bound = 0
    containers: list[Any] = [meta]
    if hasattr(meta, "__dict__"):
        containers.extend(vars(meta).values())
    for item in containers:
        if isinstance(item, Mapping):
            for k, v in item.items():
                if isinstance(k, int):
                    if isinstance(v, SparkNVMeLoadStoreSpec):
                        mgr.bind_job_spec(k, v)
                        bound += 1
                    elif isinstance(v, (tuple, list)):
                        for sub in v:
                            if isinstance(sub, SparkNVMeLoadStoreSpec):
                                mgr.bind_job_spec(k, sub)
                                bound += 1
        elif isinstance(item, (list, tuple, set)):
            for elem in item:
                if isinstance(elem, (tuple, list)) and len(elem) >= 2 and isinstance(elem[0], int):
                    jid = int(elem[0])
                    for sub in elem[1:]:
                        if isinstance(sub, SparkNVMeLoadStoreSpec):
                            mgr.bind_job_spec(jid, sub)
                            bound += 1
                else:
                    jid_attr = getattr(elem, "job_id", None)
                    if isinstance(jid_attr, int):
                        for attr_n in ("src_spec", "dst_spec", "load_spec", "store_spec", "spec"):
                            sp = getattr(elem, attr_n, None)
                            if isinstance(sp, SparkNVMeLoadStoreSpec):
                                mgr.bind_job_spec(jid_attr, sp)
                                bound += 1
    return bound


def _extract_finished_job_ids_from_output(connector_output: Any) -> list[int]:
    if connector_output is None:
        return []
    out: list[int] = []
    candidates: list[Any] = [connector_output]
    if hasattr(connector_output, "__dict__"):
        candidates.extend(vars(connector_output).values())
    for obj in candidates:
        if isinstance(obj, (list, tuple)):
            for r in obj:
                jid = getattr(r, "job_id", None)
                if jid is None and isinstance(r, Mapping):
                    jid = r.get("job_id")
                if isinstance(jid, int):
                    out.append(int(jid))
    return out


def install_offloading_scheduler_job_hook(scheduler_cls: Any | None = None) -> bool:
    """Hook vLLM ``OffloadingConnectorScheduler`` in the scheduler process so ``job_id``
    is bound to ``(generation, op_id)`` before worker IPC and staged into ``on_step_end``.
    """
    classes: list[Any] = []
    if scheduler_cls is not None:
        classes.append(scheduler_cls)
    else:
        for mod_name in (
            "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler",
            "vllm.distributed.kv_transfer.kv_connector.v1.offloading",
        ):
            try:
                mod = __import__(mod_name, fromlist=["*"])
            except Exception:
                continue
            for attr_name in dir(mod):
                obj = getattr(mod, attr_name, None)
                if (
                    isinstance(obj, type)
                    and callable(getattr(obj, "build_connector_meta", None))
                    and callable(getattr(obj, "update_connector_output", None))
                ):
                    classes.append(obj)
    patched = False
    for cls in classes:
        orig_build = getattr(cls, "build_connector_meta", None)
        if callable(orig_build) and not getattr(orig_build, "_ds41_job_map_patched", False):

            def _wrapped_build(self_sched: Any, *args: Any, _orig=orig_build, **kwargs: Any) -> Any:
                meta = _orig(self_sched, *args, **kwargs)
                mgr = getattr(self_sched, "manager", None) or getattr(self_sched, "_manager", None)
                if isinstance(mgr, SparkNVMeOffloadingManager):
                    _bind_specs_from_connector_meta(mgr, meta)
                else:
                    for active_mgr in list(_ACTIVE_MANAGERS):
                        _bind_specs_from_connector_meta(active_mgr, meta)
                return meta

            _wrapped_build._ds41_job_map_patched = True  # type: ignore[attr-defined]
            cls.build_connector_meta = _wrapped_build
            patched = True

        orig_update = getattr(cls, "update_connector_output", None)
        if callable(orig_update) and not getattr(orig_update, "_ds41_job_map_patched", False):

            def _wrapped_update(
                self_sched: Any, connector_output: Any, *args: Any, _orig=orig_update, **kwargs: Any
            ) -> Any:
                jids = _extract_finished_job_ids_from_output(connector_output)
                mgr = getattr(self_sched, "manager", None) or getattr(self_sched, "_manager", None)
                targets = (
                    [mgr]
                    if isinstance(mgr, SparkNVMeOffloadingManager)
                    else list(_ACTIVE_MANAGERS)
                )
                if jids:
                    for m in targets:
                        m.stage_step_end_job_ids(jids)
                try:
                    return _orig(self_sched, connector_output, *args, **kwargs)
                finally:
                    if jids:
                        for m in targets:
                            m.clear_staged_step_end_job_ids()

            _wrapped_update._ds41_job_map_patched = True  # type: ignore[attr-defined]
            cls.update_connector_output = _wrapped_update
            patched = True
    return patched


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
        install_offloading_scheduler_job_hook()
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
