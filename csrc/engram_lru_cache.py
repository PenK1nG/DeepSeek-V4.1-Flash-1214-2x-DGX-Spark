# SPDX-License-Identifier: Apache-2.0
"""Python ctypes wrapper for libengram_lru_cache.so (C++17 L1 RAM SLRU Engram hot cache).

Zero-allocation batched interface matching spark_ds41/engram_rows buffers:
  - Weight rows: 256 bytes (F8_E4M3)
  - Scale rows:    8 bytes (F8_E8M0)
  - Supports raw ctypes pointers, NumPy arrays, bytearrays/memoryviews, and
    PyTorch CPU/pinned tensors (zero-copy via data_ptr()).
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENGRAM_WEIGHT_BYTES = 256
ENGRAM_SCALE_BYTES = 8
ENGRAM_ROW_BYTES = 264


class _Ds41EngramCacheConfig(ctypes.Structure):
    _fields_ = [
        ("capacity_rows", ctypes.c_uint64),
        ("num_shards", ctypes.c_uint32),
        ("protected_fraction", ctypes.c_float),
        ("prefill_doorkeeper", ctypes.c_uint32),
    ]


class _Ds41EngramCacheStats(ctypes.Structure):
    _fields_ = [
        ("capacity_rows", ctypes.c_uint64),
        ("resident_rows", ctypes.c_uint64),
        ("probationary_rows", ctypes.c_uint64),
        ("protected_rows", ctypes.c_uint64),
        ("num_shards", ctypes.c_uint64),
        ("memory_bytes", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("probationary_hits", ctypes.c_uint64),
        ("protected_hits", ctypes.c_uint64),
        ("promotions", ctypes.c_uint64),
        ("demotions", ctypes.c_uint64),
        ("inserts", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("prefill_bypasses", ctypes.c_uint64),
        ("skipped_invalid", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class EngramCacheStats:
    capacity_rows: int
    resident_rows: int
    probationary_rows: int
    protected_rows: int
    num_shards: int
    memory_bytes: int
    lookups: int
    hits: int
    misses: int
    probationary_hits: int
    protected_hits: int
    promotions: int
    demotions: int
    inserts: int
    evictions: int
    prefill_bypasses: int
    skipped_invalid: int

    @property
    def hit_rate(self) -> float:
        return (self.hits / self.lookups) if self.lookups else 0.0

    @property
    def memory_mib(self) -> float:
        return self.memory_bytes / (1024.0 * 1024.0)

    def format_summary(self) -> str:
        return (
            f"resident={self.resident_rows}/{self.capacity_rows} "
            f"(prob={self.probationary_rows}, prot={self.protected_rows}) "
            f"ram={self.memory_mib:.1f} MiB "
            f"hit={self.hit_rate * 100.0:.2f}% ({self.hits}/{self.lookups}) "
            f"prom={self.promotions} evict={self.evictions} "
            f"prefill_bypass={self.prefill_bypasses}"
        )


def _find_library(lib_path: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_p = os.environ.get("DS41_ENGRAM_LRU_LIB")
    if env_p:
        candidates.append(Path(env_p))
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "build" / "libengram_lru_cache.so",
        here / "libengram_lru_cache.so",
        Path("/usr/local/lib/libengram_lru_cache.so"),
    ])
    for p in candidates:
        if p.is_file():
            return p
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"libengram_lru_cache.so not found (searched: {searched}). "
        "Build it with: make -C csrc libengram_lru_cache.so"
    )


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def _load_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    resolved = _find_library(lib_path).resolve()
    if resolved in _LIB_CACHE:
        return _LIB_CACHE[resolved]

    lib = ctypes.CDLL(str(resolved))
    lib.ds41_engram_cache_create.argtypes = [ctypes.POINTER(_Ds41EngramCacheConfig)]
    lib.ds41_engram_cache_create.restype = ctypes.c_void_p

    lib.ds41_engram_cache_destroy.argtypes = [ctypes.c_void_p]
    lib.ds41_engram_cache_destroy.restype = None

    lib.ds41_engram_cache_clear.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ds41_engram_cache_clear.restype = None

    lib.ds41_engram_cache_lookup_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ds41_engram_cache_lookup_batch.restype = ctypes.c_int

    lib.ds41_engram_cache_insert_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.ds41_engram_cache_insert_batch.restype = ctypes.c_int64

    lib.ds41_engram_cache_insert_scattered.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.ds41_engram_cache_insert_scattered.restype = ctypes.c_int64

    lib.ds41_engram_cache_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Ds41EngramCacheStats),
    ]
    lib.ds41_engram_cache_get_stats.restype = ctypes.c_int

    lib.ds41_engram_cache_export_hot_keys.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ds41_engram_cache_export_hot_keys.restype = ctypes.c_int64

    _LIB_CACHE[resolved] = lib
    return lib


def _raw_ptr(buf: Any) -> int:
    """Resolve raw integer address from torch.Tensor, numpy.ndarray, ctypes, or int."""
    if buf is None:
        return 0
    if isinstance(buf, int):
        return buf
    if hasattr(buf, "data_ptr") and callable(buf.data_ptr):
        if hasattr(buf, "is_cuda") and buf.is_cuda:
            raise ValueError("EngramLruCache expects CPU / host-mapped buffers, not CUDA device memory")
        if hasattr(buf, "is_contiguous") and not buf.is_contiguous():
            raise ValueError("Tensor buffer must be contiguous")
        return int(buf.data_ptr())
    if hasattr(buf, "ctypes") and hasattr(buf.ctypes, "data"):
        if hasattr(buf, "flags") and not buf.flags["C_CONTIGUOUS"]:
            raise ValueError("NumPy array must be C-contiguous")
        return int(buf.ctypes.data)
    if isinstance(buf, ctypes.Array):
        return ctypes.addressof(buf)
    if isinstance(buf, (bytearray, memoryview)):
        arr_t = ctypes.c_char * len(buf)
        return ctypes.addressof(arr_t.from_buffer(buf))
    return int(ctypes.cast(buf, ctypes.c_void_p).value or 0)


def capacity_rows_for_budget_mib(budget_mib: float, *, prefill_doorkeeper: bool = True) -> int:
    """Compute row capacity fitting within an exact host RAM budget in MiB.

    Accounting per row:
      256 B weights + 8 B scales + 24 B SlotNode + ~32 B hash bucket (2x load)
      + 1 B doorkeeper (~8 bits/row) ≈ 321 B/row (or 320 B/row without doorkeeper).
    """
    bytes_per_row = 321.0 if prefill_doorkeeper else 320.0
    rows = int((budget_mib * 1024.0 * 1024.0) / bytes_per_row)
    return max(64, (rows // 64) * 64)


class EngramLruCache:
    """Fixed-slab scan-resistant SLRU L1 RAM hot cache for disk-backed Engram rows."""

    def __init__(
        self,
        *,
        capacity_rows: int | None = None,
        budget_mib: float | None = 320.0,
        num_shards: int = 16,
        protected_fraction: float = 0.75,
        prefill_doorkeeper: bool = True,
        lib_path: str | Path | None = None,
    ) -> None:
        if capacity_rows is None:
            if budget_mib is None or budget_mib <= 0:
                raise ValueError("Either capacity_rows or positive budget_mib must be provided")
            capacity_rows = capacity_rows_for_budget_mib(
                budget_mib, prefill_doorkeeper=prefill_doorkeeper
            )
        self._lib = _load_lib(lib_path)
        cfg = _Ds41EngramCacheConfig(
            capacity_rows=int(capacity_rows),
            num_shards=int(num_shards),
            protected_fraction=float(protected_fraction),
            prefill_doorkeeper=1 if prefill_doorkeeper else 0,
        )
        handle = self._lib.ds41_engram_cache_create(ctypes.byref(cfg))
        if not handle:
            raise MemoryError(
                f"ds41_engram_cache_create failed (capacity_rows={capacity_rows}, num_shards={num_shards})"
            )
        self._handle: int | None = int(handle)

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._lib.ds41_engram_cache_destroy(ctypes.c_void_p(h))
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "EngramLruCache":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _require_handle(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("EngramLruCache is closed")
        return ctypes.c_void_p(self._handle)

    def clear(self, *, reset_stats: bool = False) -> None:
        self._lib.ds41_engram_cache_clear(self._require_handle(), 1 if reset_stats else 0)

    def lookup_batch(
        self,
        layer_id: int,
        row_ids: Any,
        n_lookups: int,
        dst_weights: Any = None,
        dst_scales: Any = None,
        miss_indices: Any = None,
        miss_row_ids: Any = None,
    ) -> int:
        """Lookup n_lookups rows, scattering hits into dst_weights/dst_scales and returning n_misses."""
        n_misses = ctypes.c_uint32(0)
        rc = self._lib.ds41_engram_cache_lookup_batch(
            self._require_handle(),
            int(layer_id),
            int(n_lookups),
            ctypes.c_void_p(_raw_ptr(row_ids)),
            ctypes.c_void_p(_raw_ptr(dst_weights)),
            ctypes.c_void_p(_raw_ptr(dst_scales)),
            ctypes.c_void_p(_raw_ptr(miss_indices)),
            ctypes.c_void_p(_raw_ptr(miss_row_ids)),
            ctypes.byref(n_misses),
        )
        if rc != 0:
            raise OSError(-rc, f"ds41_engram_cache_lookup_batch failed with rc={rc}")
        return int(n_misses.value)

    def insert_batch(
        self,
        layer_id: int,
        row_ids: Any,
        n_rows: int,
        src_weights: Any,
        src_scales: Any,
        *,
        is_prefill: bool = False,
    ) -> int:
        """Insert n_rows contiguous (weight[256], scale[8]) rows; returns number admitted."""
        rc = self._lib.ds41_engram_cache_insert_batch(
            self._require_handle(),
            int(layer_id),
            int(n_rows),
            ctypes.c_void_p(_raw_ptr(row_ids)),
            ctypes.c_void_p(_raw_ptr(src_weights)),
            ctypes.c_void_p(_raw_ptr(src_scales)),
            1 if is_prefill else 0,
        )
        if rc < 0:
            raise OSError(-rc, f"ds41_engram_cache_insert_batch failed with rc={rc}")
        return int(rc)

    def insert_scattered(
        self,
        layer_id: int,
        miss_indices: Any,
        miss_row_ids: Any,
        n_misses: int,
        src_weights: Any,
        src_scales: Any,
        *,
        is_prefill: bool = False,
    ) -> int:
        """Zero-copy insert directly from scattered dst_weights/dst_scales after io_uring completes."""
        rc = self._lib.ds41_engram_cache_insert_scattered(
            self._require_handle(),
            int(layer_id),
            int(n_misses),
            ctypes.c_void_p(_raw_ptr(miss_indices)),
            ctypes.c_void_p(_raw_ptr(miss_row_ids)),
            ctypes.c_void_p(_raw_ptr(src_weights)),
            ctypes.c_void_p(_raw_ptr(src_scales)),
            1 if is_prefill else 0,
        )
        if rc < 0:
            raise OSError(-rc, f"ds41_engram_cache_insert_scattered failed with rc={rc}")
        return int(rc)

    def stats(self) -> EngramCacheStats:
        raw = _Ds41EngramCacheStats()
        rc = self._lib.ds41_engram_cache_get_stats(self._require_handle(), ctypes.byref(raw))
        if rc != 0:
            raise OSError(-rc, f"ds41_engram_cache_get_stats failed with rc={rc}")
        return EngramCacheStats(
            capacity_rows=int(raw.capacity_rows),
            resident_rows=int(raw.resident_rows),
            probationary_rows=int(raw.probationary_rows),
            protected_rows=int(raw.protected_rows),
            num_shards=int(raw.num_shards),
            memory_bytes=int(raw.memory_bytes),
            lookups=int(raw.lookups),
            hits=int(raw.hits),
            misses=int(raw.misses),
            probationary_hits=int(raw.probationary_hits),
            protected_hits=int(raw.protected_hits),
            promotions=int(raw.promotions),
            demotions=int(raw.demotions),
            inserts=int(raw.inserts),
            evictions=int(raw.evictions),
            prefill_bypasses=int(raw.prefill_bypasses),
            skipped_invalid=int(raw.skipped_invalid),
        )

    def export_hot_keys(
        self,
        max_keys: int,
        *,
        layer_id: int | None = None,
    ) -> tuple[list[int], list[int]]:
        """Export up to max_keys hottest (layer_id, row_id) pairs ordered Protected-first."""
        out_layers = (ctypes.c_uint8 * max_keys)()
        out_rows = (ctypes.c_int64 * max_keys)()
        flt = 0xFF if layer_id is None else int(layer_id)
        n = self._lib.ds41_engram_cache_export_hot_keys(
            self._require_handle(),
            flt,
            int(max_keys),
            ctypes.cast(out_layers, ctypes.c_void_p),
            ctypes.cast(out_rows, ctypes.c_void_p),
        )
        if n < 0:
            raise OSError(-n, f"ds41_engram_cache_export_hot_keys failed with rc={n}")
        return [int(out_layers[i]) for i in range(n)], [int(out_rows[i]) for i in range(n)]
