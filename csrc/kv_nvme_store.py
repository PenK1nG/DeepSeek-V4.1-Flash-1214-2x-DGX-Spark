# SPDX-License-Identifier: Apache-2.0
"""Python ctypes wrapper for libkv_nvme_store.so (DS41KVS1 Persistent NVMe 500K KV Block Store).

Implements the exact KVNVMeStore contract consumed by `patches/spark_ds41_trellismx/nvme_kv_connector.py`:
  - Content-addressed by 32-byte SHA-256 block hashes (`bytes`, length 32)
  - Single pre-allocated 4 KiB-aligned circular LRU ring file (`O_DIRECT` + `io_uring`)
  - Atomic crash-safe `.idx` persistence across container restarts
  - Automatic `cudaMalloc` device pointer pipelined UMA bounce vs zero-copy `O_DIRECT` host/UMA DMA
  - Hardware-accelerated Castagnoli CRC32C verification on every read
"""

from __future__ import annotations

import ctypes
import os
import struct
from pathlib import Path
from typing import Iterable, Sequence

KEY_BYTES = 32
_IDX_MAGIC = b"DS41KVI1"
_IDX_VERSION = 1
_IDX_HDR_STRUCT = struct.Struct("<8sIIQQQQII8s")
_IDX_REC_SIZE = 64


class DS41KvConfig(ctypes.Structure):
    _fields_ = [
        ("ring_path", ctypes.c_char_p),
        ("capacity_bytes", ctypes.c_uint64),
        ("queue_depth", ctypes.c_uint32),
        ("block_align", ctypes.c_uint32),
        ("bounce_mib", ctypes.c_uint32),
        ("direct", ctypes.c_int),
        ("verify_crc", ctypes.c_int),
        ("register_cuda", ctypes.c_int),
        ("cpuset_spec", ctypes.c_char_p),
    ]


class DS41KvSegment(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_uint64),
        ("size_bytes", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class DS41KvCompletion(ctypes.Structure):
    _fields_ = [
        ("job_id", ctypes.c_uint64),
        ("bytes_transferred", ctypes.c_uint64),
        ("elapsed_us", ctypes.c_double),
        ("status", ctypes.c_int32),
        ("items_ok", ctypes.c_uint32),
        ("items_total", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class DS41KvStats(ctypes.Structure):
    _fields_ = [
        ("capacity_bytes", ctypes.c_uint64),
        ("used_bytes", ctypes.c_uint64),
        ("write_cursor", ctypes.c_uint64),
        ("num_entries", ctypes.c_uint64),
        ("writes_ok", ctypes.c_uint64),
        ("reads_ok", ctypes.c_uint64),
        ("read_misses", ctypes.c_uint64),
        ("crc_errors", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("bytes_written", ctypes.c_uint64),
        ("bytes_read", ctypes.c_uint64),
        ("zero_copy_ops", ctypes.c_uint64),
        ("bounce_ops", ctypes.c_uint64),
        ("last_write_gibs", ctypes.c_double),
        ("last_read_gibs", ctypes.c_double),
        ("backend_kind", ctypes.c_int32),
        ("direct_active", ctypes.c_int32),
        ("cuda_active", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]

    def to_dict(self) -> dict[str, object]:
        backend_names = {1: "liburing", 2: "raw_io_uring", 3: "posix_fallback"}
        return {
            "capacity_bytes": int(self.capacity_bytes),
            "used_bytes": int(self.used_bytes),
            "write_cursor": int(self.write_cursor),
            "num_entries": int(self.num_entries),
            "writes_ok": int(self.writes_ok),
            "reads_ok": int(self.reads_ok),
            "read_misses": int(self.read_misses),
            "crc_errors": int(self.crc_errors),
            "evictions": int(self.evictions),
            "bytes_written": int(self.bytes_written),
            "bytes_read": int(self.bytes_read),
            "zero_copy_ops": int(self.zero_copy_ops),
            "bounce_ops": int(self.bounce_ops),
            "last_write_gibs": float(self.last_write_gibs),
            "last_read_gibs": float(self.last_read_gibs),
            "backend_kind": int(self.backend_kind),
            "backend_name": backend_names.get(int(self.backend_kind), "unknown"),
            "direct_active": bool(self.direct_active),
            "cuda_active": bool(self.cuda_active),
        }


class DS41KvUmaBuffer(ctypes.Structure):
    _fields_ = [
        ("host_ptr", ctypes.c_void_p),
        ("device_ptr", ctypes.c_void_p),
        ("requested_bytes", ctypes.c_size_t),
        ("allocated_bytes", ctypes.c_size_t),
        ("cuda_registered", ctypes.c_int),
    ]


_LIB: ctypes.CDLL | None = None


def _default_lib_candidates() -> list[Path]:
    here = Path(__file__).resolve().parent
    out: list[Path] = []
    for env_key in ("DS41_KV_STORE_LIB", "SPARK_KV_NVME_LIB"):
        env_path = os.environ.get(env_key)
        if env_path:
            p = Path(env_path)
            if p not in out:
                out.append(p)
    for ext in ("so", "dylib"):
        out.append(here / "build" / f"libkv_nvme_store.{ext}")
        out.append(here / f"libkv_nvme_store.{ext}")
    return out


def load_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and lib_path is None:
        return _LIB

    candidates = [Path(lib_path)] if lib_path is not None else _default_lib_candidates()
    chosen: Path | None = None
    for p in candidates:
        if p.is_file():
            chosen = p
            break
    if chosen is None:
        raise FileNotFoundError(
            "libkv_nvme_store.so not found. Build with: make -C csrc libkv_nvme_store.so"
        )

    lib = ctypes.CDLL(str(chosen))

    lib.ds41_kv_uma_alloc.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(DS41KvUmaBuffer)]
    lib.ds41_kv_uma_alloc.restype = ctypes.c_int
    lib.ds41_kv_uma_free.argtypes = [ctypes.POINTER(DS41KvUmaBuffer)]
    lib.ds41_kv_uma_free.restype = None

    lib.ds41_kv_crc32c.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ds41_kv_crc32c.restype = ctypes.c_uint32

    lib.ds41_kv_store_open.argtypes = [ctypes.POINTER(DS41KvConfig)]
    lib.ds41_kv_store_open.restype = ctypes.c_void_p
    lib.ds41_kv_store_close.argtypes = [ctypes.c_void_p]
    lib.ds41_kv_store_close.restype = None
    lib.ds41_kv_store_sync_index.argtypes = [ctypes.c_void_p]
    lib.ds41_kv_store_sync_index.restype = ctypes.c_int

    lib.ds41_kv_store_contains_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ds41_kv_store_contains_batch.restype = None

    lib.ds41_kv_store_submit_write_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    lib.ds41_kv_store_submit_write_batch.restype = ctypes.c_uint64

    lib.ds41_kv_store_submit_read_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    lib.ds41_kv_store_submit_read_batch.restype = ctypes.c_uint64

    lib.ds41_kv_store_submit_write_vbatch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(DS41KvSegment),
        ctypes.c_uint32,
    ]
    lib.ds41_kv_store_submit_write_vbatch.restype = ctypes.c_uint64

    lib.ds41_kv_store_submit_read_vbatch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(DS41KvSegment),
        ctypes.c_uint32,
    ]
    lib.ds41_kv_store_submit_read_vbatch.restype = ctypes.c_uint64

    lib.ds41_kv_store_poll_completions.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(DS41KvCompletion),
        ctypes.c_uint32,
    ]
    lib.ds41_kv_store_poll_completions.restype = ctypes.c_uint32

    lib.ds41_kv_store_wait_job.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(DS41KvCompletion),
    ]
    lib.ds41_kv_store_wait_job.restype = ctypes.c_int

    lib.ds41_kv_store_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(DS41KvStats)]
    lib.ds41_kv_store_get_stats.restype = None

    if lib_path is None:
        _LIB = lib
    return lib


def crc32c(data: bytes | bytearray | memoryview, lib_path: str | Path | None = None) -> int:
    lib = load_lib(lib_path)
    buf = (ctypes.c_char * len(data)).from_buffer_copy(data)
    return int(lib.ds41_kv_crc32c(ctypes.cast(buf, ctypes.c_void_p), len(data)))


def _crc32c_pure_py(data: bytes | memoryview) -> int:
    """Pure-Python Castagnoli CRC32C fallback when libkv_nvme_store.so is not loaded."""
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return (~crc) & 0xFFFFFFFF


def _crc32c_fast(data: bytes | memoryview, lib_path: str | Path | None = None) -> int:
    try:
        return crc32c(data, lib_path=lib_path)
    except FileNotFoundError:
        return _crc32c_pure_py(data)


def load_index_keys(ring_path: str | Path, *, lib_path: str | Path | None = None) -> set[bytes]:
    """Read-only snapshot of all persisted 32-byte SHA-256 keys from `<ring_path>.idx`.

    Safe to call from vLLM's Scheduler / EngineCore process without opening the ring
    read-write or taking any worker lock. Returns an empty set if missing or corrupt.
    """
    idx_path = Path(f"{ring_path}.idx")
    if not idx_path.is_file():
        return set()
    try:
        raw = idx_path.read_bytes()
    except OSError:
        return set()
    if len(raw) < _IDX_HDR_STRUCT.size:
        return set()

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
    ) = _IDX_HDR_STRUCT.unpack_from(raw, 0)
    if magic != _IDX_MAGIC or version != _IDX_VERSION:
        return set()

    hdr_zeroed = bytearray(raw[: _IDX_HDR_STRUCT.size])
    struct.pack_into("<I", hdr_zeroed, 52, 0)
    if _crc32c_fast(hdr_zeroed, lib_path=lib_path) != header_crc:
        return set()

    table = memoryview(raw)[_IDX_HDR_STRUCT.size :]
    if len(table) != num_entries * _IDX_REC_SIZE:
        return set()
    if num_entries > 0 and _crc32c_fast(table, lib_path=lib_path) != table_crc:
        return set()

    keys: set[bytes] = set()
    for i in range(num_entries):
        off = i * _IDX_REC_SIZE
        keys.add(bytes(table[off : off + KEY_BYTES]))
    return keys


def _pack_keys(keys_u8_32: Sequence[bytes]) -> tuple[ctypes.Array, int]:
    n = len(keys_u8_32)
    flat = bytearray(n * KEY_BYTES)
    for i, k in enumerate(keys_u8_32):
        if not isinstance(k, (bytes, bytearray, memoryview)) or len(k) != KEY_BYTES:
            raise ValueError(f"Key at index {i} must be exactly {KEY_BYTES} bytes, got {type(k).__name__} len={len(k) if hasattr(k, '__len__') else 'n/a'}")
        flat[i * KEY_BYTES : (i + 1) * KEY_BYTES] = k
    arr = (ctypes.c_uint8 * len(flat)).from_buffer(flat)
    # Keep `flat` alive alongside `arr` by returning an owning ctypes array
    return arr, n


class KvUmaBuffer:
    """RAII 64 KiB-aligned, 4 KiB-rounded UMA buffer (usable for zero-copy O_DIRECT DMA)."""

    def __init__(self, nbytes: int, *, register_cuda: bool = False, lib_path: str | Path | None = None):
        self._lib = load_lib(lib_path)
        self._raw = DS41KvUmaBuffer()
        rc = self._lib.ds41_kv_uma_alloc(int(nbytes), 1 if register_cuda else 0, ctypes.byref(self._raw))
        if rc != 0:
            raise OSError(f"ds41_kv_uma_alloc({nbytes}, cuda={register_cuda}) failed: rc={rc}")

    @property
    def host_ptr(self) -> int:
        return int(self._raw.host_ptr or 0)

    @property
    def device_ptr(self) -> int:
        return int(self._raw.device_ptr or 0)

    @property
    def allocated_bytes(self) -> int:
        return int(self._raw.allocated_bytes)

    @property
    def cuda_registered(self) -> bool:
        return bool(self._raw.cuda_registered)

    def as_memoryview(self) -> memoryview:
        if not self._raw.host_ptr:
            raise RuntimeError("Buffer already freed")
        arr = (ctypes.c_uint8 * self._raw.allocated_bytes).from_address(self._raw.host_ptr)
        return memoryview(arr).cast("B")

    def close(self) -> None:
        if self._raw.host_ptr:
            self._lib.ds41_kv_uma_free(ctypes.byref(self._raw))

    def __enter__(self) -> "KvUmaBuffer":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class KVNVMeStore:
    """Persistent content-addressed PCIe Gen5 NVMe 500K KV block store."""

    def __init__(
        self,
        ring_path: str | Path,
        capacity_bytes: int,
        *,
        queue_depth: int = 32,
        block_align: int = 4096,
        bounce_mib: int = 64,
        direct: bool = True,
        verify_crc: bool = True,
        register_cuda: bool = True,
        cpuset: str | None = None,
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib = load_lib(lib_path)
        self._handle: int | None = None

        ring_p = Path(ring_path)
        ring_p.parent.mkdir(parents=True, exist_ok=True)

        cfg = DS41KvConfig(
            ring_path=os.fsencode(str(ring_p)),
            capacity_bytes=int(capacity_bytes),
            queue_depth=int(queue_depth),
            block_align=int(block_align),
            bounce_mib=int(bounce_mib),
            direct=1 if direct else 0,
            verify_crc=1 if verify_crc else 0,
            register_cuda=1 if register_cuda else 0,
            cpuset_spec=cpuset.encode("utf-8") if cpuset else None,
        )
        handle = self._lib.ds41_kv_store_open(ctypes.byref(cfg))
        if not handle:
            raise OSError(f"ds41_kv_store_open({ring_p}, capacity={capacity_bytes}) failed")
        self._handle = int(handle)

    def _check_open(self) -> int:
        if not self._handle:
            raise RuntimeError("KVNVMeStore is closed")
        return self._handle

    def contains(self, key: bytes) -> bool:
        return self.contains_batch([key])[0]

    def contains_batch(self, keys_u8_32: Sequence[bytes]) -> list[bool]:
        h = self._check_open()
        if not keys_u8_32:
            return []
        keys_arr, n = _pack_keys(keys_u8_32)
        out = (ctypes.c_uint8 * n)()
        self._lib.ds41_kv_store_contains_batch(h, keys_arr, n, out)
        return [bool(out[i]) for i in range(n)]

    def submit_write_batch(
        self,
        keys_u8_32: Sequence[bytes],
        ops: Sequence[tuple[int, int]],
    ) -> int:
        h = self._check_open()
        if len(keys_u8_32) != len(ops):
            raise ValueError(f"keys ({len(keys_u8_32)}) and ops ({len(ops)}) length mismatch")
        if not keys_u8_32:
            raise ValueError("Empty batch")
        keys_arr, n = _pack_keys(keys_u8_32)
        ptrs = (ctypes.c_uint64 * n)(*(int(p) for p, _ in ops))
        sizes = (ctypes.c_uint32 * n)(*(int(sz) for _, sz in ops))
        jid = int(self._lib.ds41_kv_store_submit_write_batch(h, keys_arr, ptrs, sizes, n))
        if jid == 0:
            raise RuntimeError("ds41_kv_store_submit_write_batch failed")
        return jid

    def submit_read_batch(
        self,
        keys_u8_32: Sequence[bytes],
        ops: Sequence[tuple[int, int]],
    ) -> int:
        h = self._check_open()
        if len(keys_u8_32) != len(ops):
            raise ValueError(f"keys ({len(keys_u8_32)}) and ops ({len(ops)}) length mismatch")
        if not keys_u8_32:
            raise ValueError("Empty batch")
        keys_arr, n = _pack_keys(keys_u8_32)
        ptrs = (ctypes.c_uint64 * n)(*(int(p) for p, _ in ops))
        sizes = (ctypes.c_uint32 * n)(*(int(sz) for _, sz in ops))
        jid = int(self._lib.ds41_kv_store_submit_read_batch(h, keys_arr, ptrs, sizes, n))
        if jid == 0:
            raise RuntimeError("ds41_kv_store_submit_read_batch failed")
        return jid

    def submit_write_vbatch(
        self,
        keys_u8_32: Sequence[bytes],
        seg_lists: Sequence[Sequence[tuple[int, int]]],
    ) -> int:
        return self._submit_vbatch(True, keys_u8_32, seg_lists)

    def submit_read_vbatch(
        self,
        keys_u8_32: Sequence[bytes],
        seg_lists: Sequence[Sequence[tuple[int, int]]],
    ) -> int:
        return self._submit_vbatch(False, keys_u8_32, seg_lists)

    def _submit_vbatch(
        self,
        is_write: bool,
        keys_u8_32: Sequence[bytes],
        seg_lists: Sequence[Sequence[tuple[int, int]]],
    ) -> int:
        h = self._check_open()
        if len(keys_u8_32) != len(seg_lists):
            raise ValueError(f"keys ({len(keys_u8_32)}) and seg_lists ({len(seg_lists)}) length mismatch")
        if not keys_u8_32:
            raise ValueError("Empty vbatch")
        keys_arr, n = _pack_keys(keys_u8_32)
        offsets_py = [0]
        flat_segs: list[DS41KvSegment] = []
        for sl in seg_lists:
            for ptr, sz in sl:
                flat_segs.append(DS41KvSegment(ptr=int(ptr), size_bytes=int(sz), _pad=0))
            offsets_py.append(len(flat_segs))
        seg_offsets = (ctypes.c_uint32 * (n + 1))(*offsets_py)
        seg_arr = (DS41KvSegment * len(flat_segs))(*flat_segs)
        fn = (
            self._lib.ds41_kv_store_submit_write_vbatch
            if is_write
            else self._lib.ds41_kv_store_submit_read_vbatch
        )
        jid = int(fn(h, keys_arr, seg_offsets, seg_arr, n))
        if jid == 0:
            raise RuntimeError(f"ds41_kv_store_submit_{'write' if is_write else 'read'}_vbatch failed")
        return jid

    def poll_completions(self, max_out: int = 64) -> list[tuple[int, bool, int]]:
        """Return list of `(job_id, ok, bytes_transferred)` tuples matching `#205` contract."""
        h = self._check_open()
        buf = (DS41KvCompletion * max_out)()
        n = int(self._lib.ds41_kv_store_poll_completions(h, buf, max_out))
        return [
            (
                int(buf[i].job_id),
                buf[i].status == 0 and buf[i].items_ok == buf[i].items_total,
                int(buf[i].bytes_transferred),
            )
            for i in range(n)
        ]

    def poll_completions_detailed(self, max_out: int = 64) -> list[dict[str, object]]:
        h = self._check_open()
        buf = (DS41KvCompletion * max_out)()
        n = int(self._lib.ds41_kv_store_poll_completions(h, buf, max_out))
        return [
            {
                "job_id": int(buf[i].job_id),
                "ok": buf[i].status == 0 and buf[i].items_ok == buf[i].items_total,
                "status": int(buf[i].status),
                "bytes_transferred": int(buf[i].bytes_transferred),
                "elapsed_us": float(buf[i].elapsed_us),
                "items_ok": int(buf[i].items_ok),
                "items_total": int(buf[i].items_total),
            }
            for i in range(n)
        ]

    def wait(self, job_id: int) -> tuple[bool, int]:
        comp = self.wait_detailed(job_id)
        return bool(comp["ok"]), int(comp["bytes_transferred"])

    def wait_detailed(self, job_id: int) -> dict[str, object]:
        h = self._check_open()
        comp = DS41KvCompletion()
        rc = int(self._lib.ds41_kv_store_wait_job(h, int(job_id), ctypes.byref(comp)))
        if rc != 0:
            raise KeyError(f"wait_job({job_id}) failed: rc={rc}")
        return {
            "job_id": int(comp.job_id),
            "ok": comp.status == 0 and comp.items_ok == comp.items_total,
            "status": int(comp.status),
            "bytes_transferred": int(comp.bytes_transferred),
            "elapsed_us": float(comp.elapsed_us),
            "items_ok": int(comp.items_ok),
            "items_total": int(comp.items_total),
        }

    def sync_index(self) -> None:
        h = self._check_open()
        rc = int(self._lib.ds41_kv_store_sync_index(h))
        if rc != 0:
            raise OSError(f"ds41_kv_store_sync_index failed: rc={rc}")

    def stats(self) -> dict[str, object]:
        h = self._check_open()
        st = DS41KvStats()
        self._lib.ds41_kv_store_get_stats(h, ctypes.byref(st))
        return st.to_dict()

    def close(self) -> None:
        if self._handle:
            self._lib.ds41_kv_store_close(self._handle)
            self._handle = None

    def __enter__(self) -> "KVNVMeStore":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
