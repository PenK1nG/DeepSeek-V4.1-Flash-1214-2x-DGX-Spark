"""Zero-dependency ctypes Python wrapper for `liburing_expert_io.so`."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


class _DS41UmaBuffer(ctypes.Structure):
    _fields_ = [
        ("host_ptr", ctypes.c_void_p),
        ("device_ptr", ctypes.c_void_p),
        ("requested_bytes", ctypes.c_size_t),
        ("allocated_bytes", ctypes.c_size_t),
        ("cuda_registered", ctypes.c_int),
    ]


class _DS41IoStats(ctypes.Structure):
    _fields_ = [
        ("bytes_read", ctypes.c_uint64),
        ("elapsed_us", ctypes.c_double),
        ("bandwidth_gibs", ctypes.c_double),
        ("requests_done", ctypes.c_uint32),
        ("nowait_hits", ctypes.c_uint32),
        ("uring_fallbacks", ctypes.c_uint32),
        ("status", ctypes.c_int),
    ]


@dataclass
class IoStats:
    bytes_read: int
    elapsed_us: float
    bandwidth_gibs: float
    requests_done: int
    nowait_hits: int
    uring_fallbacks: int
    status: int

    @classmethod
    def from_c(cls, st: _DS41IoStats) -> "IoStats":
        return cls(
            bytes_read=int(st.bytes_read),
            elapsed_us=float(st.elapsed_us),
            bandwidth_gibs=float(st.bandwidth_gibs),
            requests_done=int(st.requests_done),
            nowait_hits=int(st.nowait_hits),
            uring_fallbacks=int(st.uring_fallbacks),
            status=int(st.status),
        )


def _find_lib(lib_path: Optional[str | Path] = None) -> Path:
    if lib_path is not None:
        return Path(lib_path)
    env_path = os.environ.get("DS41_URING_IO_LIB")
    if env_path:
        return Path(env_path)
    here = Path(__file__).resolve().parent
    for candidate in (
        here / "build" / "liburing_expert_io.so",
        here / "liburing_expert_io.so",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find liburing_expert_io.so next to {here}. "
        f"Build it with `make -C csrc build/liburing_expert_io.so` (or `make -C csrc liburing_expert_io.so`) "
        f"or set DS41_URING_IO_LIB."
    )


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def load_uring_lib(lib_path: Optional[str | Path] = None) -> ctypes.CDLL:
    p = _find_lib(lib_path).resolve()
    if p in _LIB_CACHE:
        return _LIB_CACHE[p]
    lib = ctypes.CDLL(str(p))

    c_vp = ctypes.c_void_p
    c_cp = ctypes.c_char_p
    c_int = ctypes.c_int
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_sz = ctypes.c_size_t

    lib.ds41_io_backend_kind.argtypes = []
    lib.ds41_io_backend_kind.restype = c_int

    lib.ds41_pin_thread_cpuset.argtypes = [c_cp]
    lib.ds41_pin_thread_cpuset.restype = c_int

    lib.ds41_uma_alloc.argtypes = [c_sz, c_int, ctypes.POINTER(_DS41UmaBuffer)]
    lib.ds41_uma_alloc.restype = c_int
    lib.ds41_uma_free.argtypes = [ctypes.POINTER(_DS41UmaBuffer)]
    lib.ds41_uma_free.restype = None

    lib.ds41_uring_reader_open.argtypes = [c_cp, c_int, c_u32, c_cp]
    lib.ds41_uring_reader_open.restype = c_vp
    lib.ds41_uring_reader_close.argtypes = [c_vp]
    lib.ds41_uring_reader_close.restype = None
    lib.ds41_uring_read_batch.argtypes = [
        c_vp,
        ctypes.POINTER(c_u64),
        ctypes.POINTER(c_vp),
        ctypes.POINTER(c_u32),
        c_u32,
        ctypes.POINTER(_DS41IoStats),
    ]
    lib.ds41_uring_read_batch.restype = c_int
    lib.ds41_uring_read_records.argtypes = [
        c_vp,
        c_u64,
        c_u32,
        ctypes.POINTER(c_u32),
        ctypes.POINTER(c_vp),
        c_u32,
        ctypes.POINTER(_DS41IoStats),
    ]
    lib.ds41_uring_read_records.restype = c_int

    lib.ds41_layer_ring_create.argtypes = [c_cp, c_sz, c_u32, c_int, c_int, c_cp]
    lib.ds41_layer_ring_create.restype = c_vp
    lib.ds41_layer_ring_destroy.argtypes = [c_vp]
    lib.ds41_layer_ring_destroy.restype = None
    lib.ds41_layer_ring_slot_host_ptr.argtypes = [c_vp, c_int]
    lib.ds41_layer_ring_slot_host_ptr.restype = c_vp
    lib.ds41_layer_ring_slot_dev_ptr.argtypes = [c_vp, c_int]
    lib.ds41_layer_ring_slot_dev_ptr.restype = c_vp
    lib.ds41_layer_ring_slot_capacity.argtypes = [c_vp]
    lib.ds41_layer_ring_slot_capacity.restype = c_sz
    lib.ds41_layer_ring_submit_extent.argtypes = [c_vp, c_int, c_u64, c_sz, c_u32]
    lib.ds41_layer_ring_submit_extent.restype = c_int
    lib.ds41_layer_ring_submit_records.argtypes = [c_vp, c_int, ctypes.POINTER(c_u64), c_u32, c_u32]
    lib.ds41_layer_ring_submit_records.restype = c_int
    lib.ds41_layer_ring_poll.argtypes = [c_vp, c_int]
    lib.ds41_layer_ring_poll.restype = c_int
    lib.ds41_layer_ring_wait.argtypes = [c_vp, c_int, ctypes.POINTER(_DS41IoStats)]
    lib.ds41_layer_ring_wait.restype = c_int

    lib.ds41_engram_reader_open.argtypes = [c_cp, c_int, c_u32]
    lib.ds41_engram_reader_open.restype = c_vp
    lib.ds41_engram_reader_close.argtypes = [c_vp]
    lib.ds41_engram_reader_close.restype = None
    lib.ds41_engram_read_nowait_batch.argtypes = [
        c_vp,
        ctypes.POINTER(c_u64),
        ctypes.POINTER(c_vp),
        ctypes.POINTER(c_u32),
        c_u32,
        ctypes.POINTER(_DS41IoStats),
    ]
    lib.ds41_engram_read_nowait_batch.restype = c_int
    lib.ds41_engram_read_uring_batch.argtypes = [
        c_vp,
        ctypes.POINTER(c_u64),
        ctypes.POINTER(c_vp),
        ctypes.POINTER(c_u32),
        c_u32,
        ctypes.POINTER(_DS41IoStats),
    ]
    lib.ds41_engram_read_uring_batch.restype = c_int

    _LIB_CACHE[p] = lib
    return lib


class UmaDirectBuffer:
    """64 KiB-aligned, 4 KiB-rounded O_DIRECT + optional CUDA-registered GB10 UMA buffer."""

    def __init__(self, nbytes: int, register_cuda: bool = True, lib_path: Optional[str | Path] = None):
        self._lib = load_uring_lib(lib_path)
        self._buf = _DS41UmaBuffer()
        rc = self._lib.ds41_uma_alloc(int(nbytes), 1 if register_cuda else 0, ctypes.byref(self._buf))
        if rc != 0:
            raise OSError(f"ds41_uma_alloc(nbytes={nbytes}, register_cuda={register_cuda}) failed with rc={rc}")

    @property
    def host_ptr(self) -> int:
        return int(self._buf.host_ptr or 0)

    @property
    def device_ptr(self) -> int:
        return int(self._buf.device_ptr or 0)

    @property
    def allocated_bytes(self) -> int:
        return int(self._buf.allocated_bytes)

    @property
    def cuda_registered(self) -> bool:
        return bool(self._buf.cuda_registered)

    def as_numpy(self, nbytes: Optional[int] = None) -> np.ndarray:
        n = self.allocated_bytes if nbytes is None else int(nbytes)
        arr_type = ctypes.c_uint8 * n
        return np.ctypeslib.as_array(arr_type.from_address(self.host_ptr))

    def close(self) -> None:
        if self._buf.host_ptr:
            self._lib.ds41_uma_free(ctypes.byref(self._buf))

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "UmaDirectBuffer":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class UringExpertReader:
    """Sliding-window QD=4..16 io_uring + O_DIRECT cold-expert batch reader."""

    def __init__(
        self,
        path: str | Path,
        qd: int = 4,
        direct: bool = True,
        cpuset: Optional[str] = None,
        lib_path: Optional[str | Path] = None,
    ):
        self._lib = load_uring_lib(lib_path)
        self._handle = self._lib.ds41_uring_reader_open(
            str(path).encode("utf-8"),
            1 if direct else 0,
            int(qd),
            cpuset.encode("utf-8") if cpuset else None,
        )
        if not self._handle:
            raise OSError(f"ds41_uring_reader_open failed for {path} (direct={direct}, qd={qd})")

    def read_batch(
        self,
        offsets: Sequence[int],
        dst_ptrs: Sequence[int],
        lengths: Sequence[int],
    ) -> IoStats:
        n = len(offsets)
        assert len(dst_ptrs) == n and len(lengths) == n
        c_off = (ctypes.c_uint64 * n)(*offsets)
        c_dst = (ctypes.c_void_p * n)(*dst_ptrs)
        c_len = (ctypes.c_uint32 * n)(*lengths)
        st = _DS41IoStats()
        rc = self._lib.ds41_uring_read_batch(self._handle, c_off, c_dst, c_len, n, ctypes.byref(st))
        if rc != 0:
            raise OSError(f"ds41_uring_read_batch failed with rc={rc}")
        return IoStats.from_c(st)

    def read_records(
        self,
        data_offset: int,
        record_bytes: int,
        phys_record_ids: Sequence[int],
        dst_ptrs: Sequence[int],
    ) -> IoStats:
        n = len(phys_record_ids)
        assert len(dst_ptrs) == n
        c_ids = (ctypes.c_uint32 * n)(*phys_record_ids)
        c_dst = (ctypes.c_void_p * n)(*dst_ptrs)
        st = _DS41IoStats()
        rc = self._lib.ds41_uring_read_records(
            self._handle, int(data_offset), int(record_bytes), c_ids, c_dst, n, ctypes.byref(st)
        )
        if rc != 0:
            raise OSError(f"ds41_uring_read_records failed with rc={rc}")
        return IoStats.from_c(st)

    def close(self) -> None:
        if self._handle:
            self._lib.ds41_uring_reader_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "UringExpertReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class LayerStreamRing:
    """Double-buffered Layer-(L+1) async O_DIRECT streaming ring pinned to Grace big cores."""

    def __init__(
        self,
        path: str | Path,
        max_bytes_per_slot: int,
        qd: int = 4,
        direct: bool = True,
        register_cuda: bool = True,
        cpuset: Optional[str] = "5-9,15-19",
        lib_path: Optional[str | Path] = None,
    ):
        self._lib = load_uring_lib(lib_path)
        self._handle = self._lib.ds41_layer_ring_create(
            str(path).encode("utf-8"),
            int(max_bytes_per_slot),
            int(qd),
            1 if direct else 0,
            1 if register_cuda else 0,
            cpuset.encode("utf-8") if cpuset else None,
        )
        if not self._handle:
            raise OSError(f"ds41_layer_ring_create failed for {path}")

    def slot_host_ptr(self, slot: int) -> int:
        return int(self._lib.ds41_layer_ring_slot_host_ptr(self._handle, int(slot) & 1) or 0)

    def slot_device_ptr(self, slot: int) -> int:
        return int(self._lib.ds41_layer_ring_slot_dev_ptr(self._handle, int(slot) & 1) or 0)

    def slot_as_numpy(self, slot: int, nbytes: Optional[int] = None) -> np.ndarray:
        cap = int(self._lib.ds41_layer_ring_slot_capacity(self._handle))
        n = cap if nbytes is None else int(nbytes)
        arr_type = ctypes.c_uint8 * n
        return np.ctypeslib.as_array(arr_type.from_address(self.slot_host_ptr(slot)))

    def submit_extent(self, slot: int, file_offset: int, total_bytes: int, chunk_bytes: int = 0) -> None:
        rc = self._lib.ds41_layer_ring_submit_extent(
            self._handle, int(slot) & 1, int(file_offset), int(total_bytes), int(chunk_bytes)
        )
        if rc != 0:
            raise OSError(f"ds41_layer_ring_submit_extent failed with rc={rc}")

    def submit_records(self, slot: int, file_offsets: Sequence[int], record_bytes: int) -> None:
        n = len(file_offsets)
        c_off = (ctypes.c_uint64 * n)(*file_offsets)
        rc = self._lib.ds41_layer_ring_submit_records(
            self._handle, int(slot) & 1, c_off, n, int(record_bytes)
        )
        if rc != 0:
            raise OSError(f"ds41_layer_ring_submit_records failed with rc={rc}")

    def poll(self, slot: int) -> bool:
        rc = self._lib.ds41_layer_ring_poll(self._handle, int(slot) & 1)
        if rc < 0:
            raise OSError(f"ds41_layer_ring_poll failed with rc={rc}")
        return rc == 1

    def wait(self, slot: int) -> IoStats:
        st = _DS41IoStats()
        rc = self._lib.ds41_layer_ring_wait(self._handle, int(slot) & 1, ctypes.byref(st))
        if rc != 0:
            raise OSError(f"ds41_layer_ring_wait failed with rc={rc}")
        return IoStats.from_c(st)

    def close(self) -> None:
        if self._handle:
            self._lib.ds41_layer_ring_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "LayerStreamRing":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class EngramBatchReader:
    """Batched Engram table lookup via preadv2(RWF_NOWAIT) + io_uring."""

    def __init__(
        self,
        path: str | Path,
        qd: int = 32,
        direct: bool = False,
        lib_path: Optional[str | Path] = None,
    ):
        self._lib = load_uring_lib(lib_path)
        self._handle = self._lib.ds41_engram_reader_open(str(path).encode("utf-8"), 1 if direct else 0, int(qd))
        if not self._handle:
            raise OSError(f"ds41_engram_reader_open failed for {path}")

    def read_nowait_batch(self, offsets: Sequence[int], dst_ptrs: Sequence[int], lengths: Sequence[int]) -> IoStats:
        n = len(offsets)
        c_off = (ctypes.c_uint64 * n)(*offsets)
        c_dst = (ctypes.c_void_p * n)(*dst_ptrs)
        c_len = (ctypes.c_uint32 * n)(*lengths)
        st = _DS41IoStats()
        rc = self._lib.ds41_engram_read_nowait_batch(self._handle, c_off, c_dst, c_len, n, ctypes.byref(st))
        if rc != 0:
            raise OSError(f"ds41_engram_read_nowait_batch failed with rc={rc}")
        return IoStats.from_c(st)

    def read_uring_batch(self, offsets: Sequence[int], dst_ptrs: Sequence[int], lengths: Sequence[int]) -> IoStats:
        n = len(offsets)
        c_off = (ctypes.c_uint64 * n)(*offsets)
        c_dst = (ctypes.c_void_p * n)(*dst_ptrs)
        c_len = (ctypes.c_uint32 * n)(*lengths)
        st = _DS41IoStats()
        rc = self._lib.ds41_engram_read_uring_batch(self._handle, c_off, c_dst, c_len, n, ctypes.byref(st))
        if rc != 0:
            raise OSError(f"ds41_engram_read_uring_batch failed with rc={rc}")
        return IoStats.from_c(st)

    def close(self) -> None:
        if self._handle:
            self._lib.ds41_engram_reader_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "EngramBatchReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()
