#!/usr/bin/env python3
"""
DS41EPK2 TP=2 Expert Store Packer for DeepSeek-V4.1-Flash-1214 (2x DGX Spark GB10).

Key design guarantees:
  1. Strict `model.safetensors.index.json` tensor resolution (never hardcodes shard filenames;
     handles `-1214` vision tensors interleaved into shards 03..34).
  2. Zero-copy-friendly constant 4 KiB-aligned 8,990,720 B (2,195 x 4 KiB) TP=2 record format:
       [0x000000..0x59FFFF]  5,898,240 B  w13_fp4   (OCP MXFP4 e2m1fn_x2, [2304, 2560] uint8)
       [0x5A0000..0x86FFFF]  2,949,120 B  w2_fp4    (OCP MXFP4 e2m1fn_x2, [5120,  576] uint8)
       [0x870000..0x8867FF]     92,160 B  w13_sf2b  (Mode-2 2-bit LUT in 128x4 SfAtom order)
       [0x886800..0x891BFF]     46,080 B  w2_sf2b   (Mode-2 2-bit LUT in 128x4 SfAtom order)
       [0x891C00..0x891C3F]         64 B  ExpertScaleFooter
       [0x891C40..0x892FFF]      5,056 B  inline_exc[1264] (uint32: (sf_atom_idx << 8) | e8m0)
     Plus optional 4 KiB-aligned tail overflow table for 100% lossless arbitrary >1,264 exceptions.
  3. Zero GB10 UMA page-cache bloat: reads raw tensor slices with `os.pread` + flushes both
     input shards and output pack files with `fdatasync` + `POSIX_FADV_DONTNEED`.
  4. Optional `--hot-order <json>` lays out physical records in `(layer, cold_rank)` order so
     Layer-(L+1) prefill streaming reads all cold experts of a layer in ONE contiguous extent.
  5. Supports `--single-shard-test` / partial-checkpoint verification on already-downloaded shards.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Binary format constants (must match csrc/ds41epk2_format.h byte-for-byte)
# ---------------------------------------------------------------------------

DS41EPK2_MAGIC = b"DS41EPK2"
DS41EPK2_VERSION = 2
DS41EPK2_PAGE_BYTES = 4096
DS41EPK2_TP_WORLD = 2

BACKBONE_LAYERS = 40
MTP_LAYERS = 3
NUM_LAYERS = BACKBONE_LAYERS + MTP_LAYERS  # 43
BACKBONE_EXPERTS = 384
MTP_EXPERTS = 128
TOTAL_RECORDS = BACKBONE_LAYERS * BACKBONE_EXPERTS + MTP_LAYERS * MTP_EXPERTS  # 15,744

# Full checkpoint (unsharded) tensor shapes
FULL_W13_ROWS = 2304
FULL_W13_FP4_COLS = 2560
FULL_W13_SF_COLS = 160
FULL_W2_ROWS = 5120
FULL_W2_FP4_COLS = 1152
FULL_W2_SF_COLS = 72

# TP=2 per-rank shapes
TP2_GATE_ROWS = FULL_W13_ROWS // 2          # 1152
TP2_W13_ROWS = TP2_GATE_ROWS * 2            # 2304
TP2_W13_FP4_COLS = FULL_W13_FP4_COLS        # 2560
TP2_W13_SF_COLS = FULL_W13_SF_COLS          # 160
TP2_W13_SF_ELEMS = TP2_W13_ROWS * TP2_W13_SF_COLS  # 368,640
TP2_W13_SF2B_U32 = TP2_W13_SF_ELEMS // 16   # 23,040

TP2_W2_ROWS = FULL_W2_ROWS                  # 5120
TP2_W2_FP4_COLS = FULL_W2_FP4_COLS // 2     # 576
TP2_W2_SF_COLS = FULL_W2_SF_COLS // 2       # 36
TP2_W2_SF_ELEMS = TP2_W2_ROWS * TP2_W2_SF_COLS  # 184,320
TP2_W2_SF2B_U32 = TP2_W2_SF_ELEMS // 16     # 11,520

# Record internal offsets
OFF_W13_FP4 = 0x000000
SIZE_W13_FP4 = 5_898_240
OFF_W2_FP4 = 0x5A0000
SIZE_W2_FP4 = 2_949_120
OFF_W13_SF2B = 0x870000
SIZE_W13_SF2B = 92_160
OFF_W2_SF2B = 0x886800
SIZE_W2_SF2B = 46_080
OFF_FOOTER = 0x891C00
SIZE_FOOTER = 64
OFF_INLINE_EXC = 0x891C40
SIZE_INLINE_EXC = 5_056
INLINE_EXC_CAP = 1_264
RECORD_BYTES = 8_990_720  # 0x893000 = 2,195 * 4096

INDEX_OFFSET = 4096
DATA_OFFSET = ((INDEX_OFFSET + TOTAL_RECORDS * 16 + DS41EPK2_PAGE_BYTES - 1) // DS41EPK2_PAGE_BYTES) * DS41EPK2_PAGE_BYTES
assert DATA_OFFSET == 258_048

FLAG_HAS_OVERFLOW_EXC = 1 << 0
FLAG_IS_MTP = 1 << 1
FLAG_IS_PRESENT = 1 << 2
PHYS_ABSENT = 0xFFFFFFFF

HDR_W13_ORDER_UP_GATE = 1 << 0
HDR_LAYOUT_HOT_FIRST = 1 << 1
HDR_PARTIAL_PACK = 1 << 2

HEADER_STRUCT = struct.Struct("<8s10I5Q4008s")
INDEX_STRUCT = struct.Struct("<4I")
FOOTER_STRUCT = struct.Struct("<2I2HB3s3I36s")

assert HEADER_STRUCT.size == 4096
assert INDEX_STRUCT.size == 16
assert FOOTER_STRUCT.size == 64


def align_up(val: int, align: int = DS41EPK2_PAGE_BYTES) -> int:
    return (val + align - 1) & ~(align - 1)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def logical_record_id(layer_id: int, expert_id: int) -> int:
    if layer_id < BACKBONE_LAYERS:
        return layer_id * BACKBONE_EXPERTS + expert_id
    return BACKBONE_LAYERS * BACKBONE_EXPERTS + (layer_id - BACKBONE_LAYERS) * MTP_EXPERTS + expert_id


def experts_in_layer(layer_id: int) -> int:
    return BACKBONE_EXPERTS if layer_id < BACKBONE_LAYERS else MTP_EXPERTS


def fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    """Drop page cache pages on Linux (no-op on macOS / platforms without posix_fadvise)."""
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def fdatasync_fd(fd: int) -> None:
    if hasattr(os, "fdatasync"):
        os.fdatasync(fd)
    else:
        os.fsync(fd)


# ---------------------------------------------------------------------------
# 128x4 Blackwell SfAtom Swizzle + Mode-2 2-bit LUT Codec (100% Bit-Exact)
# ---------------------------------------------------------------------------

def to_blocked_sf_atom(sf_row_major: np.ndarray) -> np.ndarray:
    """
    Exact NumPy mirror of PyTorch/CUTLASS/FlashInfer `to_blocked` / `convert_sf_to_mma_layout`:
      atom_off = (m % 32) * 16 + ((m % 128) // 32) * 4 + (k_sf % 4)
    """
    if sf_row_major.ndim != 2 or sf_row_major.dtype != np.uint8:
        raise ValueError(f"Expected 2D uint8 array, got shape={sf_row_major.shape}, dtype={sf_row_major.dtype}")
    rows, cols = sf_row_major.shape
    nr = ceil_div(rows, 128)
    nc = ceil_div(cols, 4)
    if rows == nr * 128 and cols == nc * 4:
        padded = sf_row_major
    else:
        padded = np.zeros((nr * 128, nc * 4), dtype=np.uint8)
        padded[:rows, :cols] = sf_row_major
    blocks = padded.reshape(nr, 128, nc, 4).transpose(0, 2, 1, 3)       # [nr, nc, 128, 4]
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(0, 2, 1, 3)    # [nr*nc, 32, 4, 4]
    return np.ascontiguousarray(rearranged).reshape(-1)


_SHIFTS_16 = (np.arange(16, dtype=np.uint32) * 2)[None, :]


def pack_e8m0_mode2_sfatom(sf_row_major: np.ndarray) -> Tuple[np.ndarray, int, np.ndarray]:
    """
    Pre-swizzle [M, K_sf] uint8 E8M0 scales into 128x4 SfAtom order, then pack into
    Mode-2 2-bit LUT (16 scales per uint32) + sparse uint32 exceptions ((idx << 8) | e8m0).
    Returns: (packed_u32 [N/16], lut_u32 (little-endian int), exceptions_u32 [n_exc]).
    """
    swizzled = to_blocked_sf_atom(sf_row_major)
    n = swizzled.size
    if n % 16 != 0:
        raise ValueError(f"SfAtom length {n} must be multiple of 16")
    if n >= (1 << 24):
        raise ValueError(f"SfAtom length {n} exceeds 24-bit exception index range")

    counts = np.bincount(swizzled, minlength=256)
    nz_vals = np.flatnonzero(counts)
    # Sort descending by count, deterministic tie-break by exponent value ascending
    order = np.lexsort((nz_vals, -counts[nz_vals]))
    top_vals = nz_vals[order[:4]].astype(np.uint8)

    lut = np.zeros(4, dtype=np.uint8)
    lut[: len(top_vals)] = top_vals
    lut_u32 = int(lut[0]) | (int(lut[1]) << 8) | (int(lut[2]) << 16) | (int(lut[3]) << 24)

    inv = np.full(256, 255, dtype=np.uint8)
    for code, v in enumerate(top_vals):
        inv[int(v)] = code

    codes = inv[swizzled]
    if len(nz_vals) <= 4:
        exceptions = np.empty(0, dtype=np.uint32)
        codes_u8 = codes
    else:
        exc_idxs = np.flatnonzero(codes == 255).astype(np.uint32)
        exc_vals = swizzled[exc_idxs].astype(np.uint32)
        exceptions = (exc_idxs << np.uint32(8)) | exc_vals
        codes_u8 = np.where(codes == 255, np.uint8(0), codes)

    # Fast 4-way uint8 pack -> little-endian uint32 (16 x 2-bit codes per uint32)
    c4 = codes_u8.reshape(-1, 4)
    packed_bytes = (c4[:, 0] | (c4[:, 1] << np.uint8(2)) | (c4[:, 2] << np.uint8(4)) | (c4[:, 3] << np.uint8(6)))
    packed_u32 = np.ascontiguousarray(packed_bytes).view("<u4")
    return packed_u32, lut_u32, exceptions.astype("<u4", copy=False)


def unpack_e8m0_mode2_sfatom_ref(
    packed_u32: np.ndarray,
    lut_u32: int,
    inline_exc: np.ndarray,
    overflow_exc: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Bit-exact CPU reference mirror of the CUDA unpack + scatter kernels."""
    lut = np.array(
        [lut_u32 & 0xFF, (lut_u32 >> 8) & 0xFF, (lut_u32 >> 16) & 0xFF, (lut_u32 >> 24) & 0xFF],
        dtype=np.uint8,
    )
    codes = ((packed_u32.astype(np.uint32)[:, None] >> _SHIFTS_16) & np.uint32(0x3)).reshape(-1)
    out = lut[codes].copy()
    if inline_exc.size > 0:
        out[inline_exc >> np.uint32(8)] = (inline_exc & np.uint32(0xFF)).astype(np.uint8)
    if overflow_exc is not None and overflow_exc.size > 0:
        out[overflow_exc >> np.uint32(8)] = (overflow_exc & np.uint32(0xFF)).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Zero-Page-Cache-Bloat Safetensors Reader (os.pread + POSIX_FADV_DONTNEED)
# ---------------------------------------------------------------------------

class SafetensorsShardReader:
    """
    Minimal pure-Python safetensors reader using `os.pread` (no mmap!) and
    `POSIX_FADV_DONTNEED` so reading 10 GiB shards never bloats GB10 UMA page cache.
    """

    def __init__(self, path: Path, evict_cache: bool = True):
        self.path = path
        self.evict_cache = evict_cache
        self.fd = os.open(str(path), os.O_RDONLY)
        try:
            hdr_len_bytes = self._pread_exact(0, 8)
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            hdr_json = self._pread_exact(8, hdr_len)
            self.data_base = 8 + hdr_len
            self.header: Dict[str, dict] = json.loads(hdr_json.decode("utf-8"))
        except Exception:
            os.close(self.fd)
            raise

    def _pread_exact(self, offset: int, size: int) -> bytes:
        chunks = []
        rem = size
        pos = offset
        while rem > 0:
            data = os.pread(self.fd, rem, pos)
            if not data:
                raise EOFError(f"Unexpected EOF reading {self.path} at offset {pos} (remaining {rem})")
            chunks.append(data)
            pos += len(data)
            rem -= len(data)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def read_tensor_u8(self, name: str, expected_dtypes: Sequence[str], expected_shape: Tuple[int, ...]) -> np.ndarray:
        meta = self.header.get(name)
        if meta is None:
            raise KeyError(f"Tensor {name!r} not found in shard {self.path.name}")
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        if dtype not in expected_dtypes:
            raise ValueError(f"Tensor {name}: expected dtype in {expected_dtypes}, got {dtype}")
        if shape != expected_shape:
            raise ValueError(f"Tensor {name}: expected shape {expected_shape}, got {shape}")
        rel_start, rel_end = meta["data_offsets"]
        nbytes = rel_end - rel_start
        expected_nbytes = int(np.prod(expected_shape))
        if nbytes != expected_nbytes:
            raise ValueError(f"Tensor {name}: expected {expected_nbytes} bytes, got {nbytes}")
        abs_off = self.data_base + rel_start
        raw = self._pread_exact(abs_off, nbytes)
        if self.evict_cache:
            # Drop read pages immediately behind us
            fadvise_dontneed(self.fd, abs_off & ~4095, align_up(nbytes + (abs_off & 4095), 4096))
        return np.frombuffer(raw, dtype=np.uint8).reshape(expected_shape)

    def close(self) -> None:
        if self.fd >= 0:
            if self.evict_cache:
                fadvise_dontneed(self.fd, 0, 0)
            os.close(self.fd)
            self.fd = -1


class ShardPool:
    """Small LRU pool of open SafetensorsShardReader instances (bounds open FDs and page cache)."""

    def __init__(self, model_dir: Path, max_open: int = 2, evict_cache: bool = True):
        self.model_dir = model_dir
        self.max_open = max_open
        self.evict_cache = evict_cache
        self._open: "OrderedDict[str, SafetensorsShardReader]" = OrderedDict()

    def get(self, shard_name: str) -> SafetensorsShardReader:
        rdr = self._open.get(shard_name)
        if rdr is not None:
            self._open.move_to_end(shard_name)
            return rdr
        while len(self._open) >= self.max_open:
            _, evicted = self._open.popitem(last=False)
            evicted.close()
        rdr = SafetensorsShardReader(self.model_dir / shard_name, evict_cache=self.evict_cache)
        self._open[shard_name] = rdr
        return rdr

    def close_all(self) -> None:
        while self._open:
            _, rdr = self._open.popitem(last=False)
            rdr.close()


# ---------------------------------------------------------------------------
# Strict Index-Driven Tensor Resolution & Hot/Cold Ordering
# ---------------------------------------------------------------------------

def resolve_expert_tensor_names(
    weight_map: Dict[str, str],
    layer_id: int,
    expert_id: int,
) -> Dict[str, Tuple[str, str]]:
    """
    Resolve all 6 tensors for `(layer_id, expert_id)` strictly from `model.safetensors.index.json`.
    Supports native DeepSeek-V4.1-Flash-1214 naming (`layers.{L}.ffn.experts.{E}.*` and
    `mtp.{M}.ffn.experts.{E}.*`) as well as optional `model.` / `mlp` / `weight_scale_inv` aliases.
    """
    is_mtp = layer_id >= BACKBONE_LAYERS
    if is_mtp:
        m = layer_id - BACKBONE_LAYERS
        prefixes = [
            f"mtp.{m}.ffn.experts.{expert_id}",
            f"model.mtp.{m}.ffn.experts.{expert_id}",
            f"mtp.{m}.mlp.experts.{expert_id}",
            f"model.mtp.{m}.mlp.experts.{expert_id}",
        ]
    else:
        prefixes = [
            f"layers.{layer_id}.ffn.experts.{expert_id}",
            f"model.layers.{layer_id}.ffn.experts.{expert_id}",
            f"layers.{layer_id}.mlp.experts.{expert_id}",
            f"model.layers.{layer_id}.mlp.experts.{expert_id}",
        ]

    chosen_prefix = None
    for p in prefixes:
        if f"{p}.w1.weight" in weight_map:
            chosen_prefix = p
            break
    if chosen_prefix is None:
        raise KeyError(
            f"Could not resolve expert ({'mtp.' + str(layer_id - BACKBONE_LAYERS) if is_mtp else 'layers.' + str(layer_id)}, "
            f"expert {expert_id}) in model.safetensors.index.json"
        )

    out: Dict[str, Tuple[str, str]] = {}
    for proj in ("w1", "w2", "w3"):
        w_key = f"{chosen_prefix}.{proj}.weight"
        if w_key not in weight_map:
            raise KeyError(f"Missing tensor {w_key!r} in model.safetensors.index.json")
        out[f"{proj}.weight"] = (w_key, weight_map[w_key])

        s_key = f"{chosen_prefix}.{proj}.scale"
        if s_key not in weight_map:
            alt_s_key = f"{chosen_prefix}.{proj}.weight_scale_inv"
            if alt_s_key in weight_map:
                s_key = alt_s_key
            else:
                raise KeyError(f"Missing scale tensor {s_key!r} in model.safetensors.index.json")
        out[f"{proj}.scale"] = (s_key, weight_map[s_key])
    return out


def load_hot_order(
    hot_order_path: Optional[Path],
    layout_order: str = "cold_first",
) -> Dict[int, List[int]]:
    """
    Build physical expert ordering per logical layer (0..42).

    Accepted `--hot-order` JSON schemas (values list experts from HOTTEST to COLDEST):
      1. {"layers": {"0": [...], ...}, "mtp": {"0": [...]}}
      2. {"0": [...], ..., "42": [...]}
      3. {"hot_order": [[...], ...]}  (list of 40 or 43 lists)
      4. [[...], ...]                  (bare list of 40 or 43 lists)

    When `layout_order == "cold_first"` (default, matching DS41EPK2 spec), physical slots within
    each layer are ordered `(layer, cold_rank)` = reversed `hot_order`, so the coldest `E_cold`
    experts occupy ONE contiguous extent starting at the layer's first physical record!
    """
    raw_hot: Dict[int, List[int]] = {}
    if hot_order_path is not None:
        with open(hot_order_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for idx, lst in enumerate(data):
                raw_hot[idx] = [int(x) for x in lst]
        elif isinstance(data, dict):
            if "hot_order" in data and isinstance(data["hot_order"], list):
                for idx, lst in enumerate(data["hot_order"]):
                    raw_hot[idx] = [int(x) for x in lst]
            elif "layers" in data and isinstance(data["layers"], dict):
                for k, lst in data["layers"].items():
                    raw_hot[int(k)] = [int(x) for x in lst]
                if "mtp" in data and isinstance(data["mtp"], dict):
                    for k, lst in data["mtp"].items():
                        raw_hot[BACKBONE_LAYERS + int(k)] = [int(x) for x in lst]
            else:
                for k, lst in data.items():
                    if k.isdigit():
                        raw_hot[int(k)] = [int(x) for x in lst]
                    elif k.startswith("mtp.") and k[4:].isdigit():
                        raw_hot[BACKBONE_LAYERS + int(k[4:])] = [int(x) for x in lst]
        else:
            raise ValueError(f"Unsupported hot-order JSON structure in {hot_order_path}")

    phys_order: Dict[int, List[int]] = {}
    for layer_id in range(NUM_LAYERS):
        n_exp = experts_in_layer(layer_id)
        if layer_id in raw_hot:
            order = raw_hot[layer_id]
            if len(order) != n_exp or sorted(order) != list(range(n_exp)):
                raise ValueError(
                    f"hot-order for layer {layer_id} must be a permutation of 0..{n_exp - 1} "
                    f"(got len={len(order)})"
                )
            phys_order[layer_id] = list(reversed(order)) if layout_order == "cold_first" else list(order)
        else:
            phys_order[layer_id] = list(range(n_exp))
    return phys_order


# ---------------------------------------------------------------------------
# Record Builder & Verifier
# ---------------------------------------------------------------------------

@dataclass
class PackedRecordResult:
    record_bytes: bytearray
    crc32_meta: int
    w13_n_exc: int
    w2_n_exc: int
    w13_overflow_exc: np.ndarray
    w2_overflow_exc: np.ndarray
    w13_lut_u32: int
    w2_lut_u32: int


def build_tp2_record(
    w1_fp4: np.ndarray,
    w1_sf: np.ndarray,
    w3_fp4: np.ndarray,
    w3_sf: np.ndarray,
    w2_fp4: np.ndarray,
    w2_sf: np.ndarray,
    tp_rank: int,
    w13_order: str = "gate_up",
    verify_roundtrip: bool = False,
    compute_full_crc: bool = False,
) -> PackedRecordResult:
    """Build one exact 8,990,720-byte DS41EPK2 TP=2 rank record from full expert tensors."""
    if tp_rank not in (0, 1):
        raise ValueError(f"tp_rank must be 0 or 1, got {tp_rank}")

    r0 = tp_rank * TP2_GATE_ROWS
    r1 = r0 + TP2_GATE_ROWS
    c0_fp4 = tp_rank * TP2_W2_FP4_COLS
    c1_fp4 = c0_fp4 + TP2_W2_FP4_COLS
    c0_sf = tp_rank * TP2_W2_SF_COLS
    c1_sf = c0_sf + TP2_W2_SF_COLS

    w1_fp4_s = w1_fp4[r0:r1, :]
    w3_fp4_s = w3_fp4[r0:r1, :]
    w1_sf_s = w1_sf[r0:r1, :]
    w3_sf_s = w3_sf[r0:r1, :]

    if w13_order == "gate_up":
        w13_fp4_s = np.concatenate((w1_fp4_s, w3_fp4_s), axis=0)
        w13_sf_s = np.concatenate((w1_sf_s, w3_sf_s), axis=0)
    elif w13_order == "up_gate":
        w13_fp4_s = np.concatenate((w3_fp4_s, w1_fp4_s), axis=0)
        w13_sf_s = np.concatenate((w3_sf_s, w1_sf_s), axis=0)
    else:
        raise ValueError(f"Invalid w13_order={w13_order!r}")

    w2_fp4_s = np.ascontiguousarray(w2_fp4[:, c0_fp4:c1_fp4])
    w2_sf_s = np.ascontiguousarray(w2_sf[:, c0_sf:c1_sf])

    w13_sf2b, w13_lut_u32, w13_exc = pack_e8m0_mode2_sfatom(w13_sf_s)
    w2_sf2b, w2_lut_u32, w2_exc = pack_e8m0_mode2_sfatom(w2_sf_s)

    # Split inline exceptions (up to 1,264 total) vs tail overflow table (for arbitrary >1,264 inputs)
    w13_inline_n = min(int(w13_exc.size), INLINE_EXC_CAP)
    rem_cap = INLINE_EXC_CAP - w13_inline_n
    w2_inline_n = min(int(w2_exc.size), rem_cap)

    w13_inline = w13_exc[:w13_inline_n]
    w13_overflow = w13_exc[w13_inline_n:]
    w2_inline = w2_exc[:w2_inline_n]
    w2_overflow = w2_exc[w2_inline_n:]

    buf = bytearray(RECORD_BYTES)
    mv = memoryview(buf)

    w13_fp4_b = np.ascontiguousarray(w13_fp4_s).tobytes()
    w2_fp4_b = w2_fp4_s.tobytes()
    w13_sf2b_b = w13_sf2b.tobytes()
    w2_sf2b_b = w2_sf2b.tobytes()

    assert len(w13_fp4_b) == SIZE_W13_FP4
    assert len(w2_fp4_b) == SIZE_W2_FP4
    assert len(w13_sf2b_b) == SIZE_W13_SF2B
    assert len(w2_sf2b_b) == SIZE_W2_SF2B

    mv[OFF_W13_FP4 : OFF_W13_FP4 + SIZE_W13_FP4] = w13_fp4_b
    mv[OFF_W2_FP4 : OFF_W2_FP4 + SIZE_W2_FP4] = w2_fp4_b
    mv[OFF_W13_SF2B : OFF_W13_SF2B + SIZE_W13_SF2B] = w13_sf2b_b
    mv[OFF_W2_SF2B : OFF_W2_SF2B + SIZE_W2_SF2B] = w2_sf2b_b

    exc_off = OFF_INLINE_EXC
    if w13_inline_n > 0:
        b = w13_inline.tobytes()
        mv[exc_off : exc_off + len(b)] = b
        exc_off += len(b)
    if w2_inline_n > 0:
        b = w2_inline.tobytes()
        mv[exc_off : exc_off + len(b)] = b

    full_crc = 0
    if compute_full_crc:
        # CRC over FP4 weights + packed scales + inline exceptions (excluding footer itself)
        c = zlib.crc32(mv[OFF_W13_FP4 : OFF_FOOTER])
        full_crc = zlib.crc32(mv[OFF_INLINE_EXC:RECORD_BYTES], c) & 0xFFFFFFFF

    footer_bytes = FOOTER_STRUCT.pack(
        w13_lut_u32,
        w2_lut_u32,
        w13_inline_n,
        w2_inline_n,
        2,  # scale_mode = 2
        b"\x00\x00\x00",
        int(w13_overflow.size),
        int(w2_overflow.size),
        full_crc,
        b"\x00" * 36,
    )
    mv[OFF_FOOTER : OFF_FOOTER + SIZE_FOOTER] = footer_bytes

    crc32_meta = zlib.crc32(mv[OFF_W13_SF2B:RECORD_BYTES]) & 0xFFFFFFFF

    if verify_roundtrip:
        rec_w13 = unpack_e8m0_mode2_sfatom_ref(w13_sf2b, w13_lut_u32, w13_inline, w13_overflow)
        ref_w13 = to_blocked_sf_atom(w13_sf_s)
        if not np.array_equal(rec_w13, ref_w13):
            raise AssertionError("Bit-exact roundtrip verification FAILED for w13 scales!")
        rec_w2 = unpack_e8m0_mode2_sfatom_ref(w2_sf2b, w2_lut_u32, w2_inline, w2_overflow)
        ref_w2 = to_blocked_sf_atom(w2_sf_s)
        if not np.array_equal(rec_w2, ref_w2):
            raise AssertionError("Bit-exact roundtrip verification FAILED for w2 scales!")

    return PackedRecordResult(
        record_bytes=buf,
        crc32_meta=crc32_meta,
        w13_n_exc=int(w13_exc.size),
        w2_n_exc=int(w2_exc.size),
        w13_overflow_exc=w13_overflow,
        w2_overflow_exc=w2_overflow,
        w13_lut_u32=w13_lut_u32,
        w2_lut_u32=w2_lut_u32,
    )


# ---------------------------------------------------------------------------
# DS41EPK2 Reader / Inspector (for verification & downstream consumers)
# ---------------------------------------------------------------------------

class DS41EPK2Reader:
    """Lightweight reader & verifier for packed DS41EPK2 files."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.fd = os.open(str(self.path), os.O_RDONLY)
        hdr_raw = os.pread(self.fd, 4096, 0)
        fields = HEADER_STRUCT.unpack(hdr_raw)
        if fields[0] != DS41EPK2_MAGIC:
            os.close(self.fd)
            raise ValueError(f"Bad magic in {path}: {fields[0]!r}")
        self.version = fields[1]
        self.tp_rank = fields[2]
        self.tp_world = fields[3]
        self.num_layers = fields[4]
        self.backbone_experts = fields[5]
        self.mtp_experts = fields[6]
        self.total_records = fields[7]
        self.record_bytes = fields[8]
        self.scale_mode = fields[9]
        self.header_flags = fields[10]
        self.index_offset = fields[11]
        self.data_offset = fields[12]
        self.overflow_exc_off = fields[13]
        self.num_phys_records = fields[14]
        self.overflow_exc_cnt = fields[15]

        idx_raw = os.pread(self.fd, self.total_records * 16, self.index_offset)
        self.index: List[Tuple[int, int, int, int]] = [
            INDEX_STRUCT.unpack_from(idx_raw, i * 16) for i in range(self.total_records)
        ]

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "DS41EPK2Reader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def get_entry(self, layer_id: int, expert_id: int) -> Tuple[int, int, int, int]:
        return self.index[logical_record_id(layer_id, expert_id)]

    def read_record(self, layer_id: int, expert_id: int) -> Tuple[bytes, dict]:
        phys_id, flags, ovf_off, crc_meta = self.get_entry(layer_id, expert_id)
        if not (flags & FLAG_IS_PRESENT) or phys_id == PHYS_ABSENT:
            raise KeyError(f"Record (layer={layer_id}, expert={expert_id}) is not present in {self.path}")
        byte_off = self.data_offset + phys_id * self.record_bytes
        raw = os.pread(self.fd, self.record_bytes, byte_off)
        if len(raw) != self.record_bytes:
            raise EOFError(f"Short read at phys_id={phys_id}: got {len(raw)} bytes")
        calc_crc = zlib.crc32(raw[OFF_W13_SF2B:]) & 0xFFFFFFFF
        if calc_crc != crc_meta:
            raise ValueError(
                f"CRC32 mismatch for (layer={layer_id}, expert={expert_id}): "
                f"expected 0x{crc_meta:08x}, got 0x{calc_crc:08x}"
            )
        f = FOOTER_STRUCT.unpack_from(raw, OFF_FOOTER)
        w13_lut_u32, w2_lut_u32, w13_n_exc, w2_n_exc, scale_mode, _, w13_ovf_n, w2_ovf_n, rec_crc, _ = f

        w13_ovf = np.empty(0, dtype=np.uint32)
        w2_ovf = np.empty(0, dtype=np.uint32)
        if flags & FLAG_HAS_OVERFLOW_EXC:
            total_ovf = w13_ovf_n + w2_ovf_n
            ovf_bytes = os.pread(self.fd, total_ovf * 4, self.overflow_exc_off + ovf_off * 4)
            ovf_arr = np.frombuffer(ovf_bytes, dtype="<u4")
            w13_ovf = ovf_arr[:w13_ovf_n].copy()
            w2_ovf = ovf_arr[w13_ovf_n : w13_ovf_n + w2_ovf_n].copy()

        meta = {
            "phys_record_id": phys_id,
            "byte_offset": byte_off,
            "flags": flags,
            "w13_lut_u32": w13_lut_u32,
            "w2_lut_u32": w2_lut_u32,
            "w13_n_exc": w13_n_exc,
            "w2_n_exc": w2_n_exc,
            "scale_mode": scale_mode,
            "w13_overflow_exc": w13_ovf,
            "w2_overflow_exc": w2_ovf,
            "record_crc32": rec_crc,
        }
        return raw, meta

    def unpack_record_arrays(self, layer_id: int, expert_id: int) -> Dict[str, np.ndarray]:
        raw, meta = self.read_record(layer_id, expert_id)
        mv = memoryview(raw)
        w13_fp4 = np.frombuffer(mv[OFF_W13_FP4 : OFF_W13_FP4 + SIZE_W13_FP4], dtype=np.uint8).reshape(
            TP2_W13_ROWS, TP2_W13_FP4_COLS
        )
        w2_fp4 = np.frombuffer(mv[OFF_W2_FP4 : OFF_W2_FP4 + SIZE_W2_FP4], dtype=np.uint8).reshape(
            TP2_W2_ROWS, TP2_W2_FP4_COLS
        )
        w13_sf2b = np.frombuffer(mv[OFF_W13_SF2B : OFF_W13_SF2B + SIZE_W13_SF2B], dtype="<u4")
        w2_sf2b = np.frombuffer(mv[OFF_W2_SF2B : OFF_W2_SF2B + SIZE_W2_SF2B], dtype="<u4")
        inline_exc = np.frombuffer(mv[OFF_INLINE_EXC : OFF_INLINE_EXC + SIZE_INLINE_EXC], dtype="<u4")
        w13_in = inline_exc[: meta["w13_n_exc"]]
        w2_in = inline_exc[meta["w13_n_exc"] : meta["w13_n_exc"] + meta["w2_n_exc"]]

        w13_sf_atom = unpack_e8m0_mode2_sfatom_ref(w13_sf2b, meta["w13_lut_u32"], w13_in, meta["w13_overflow_exc"])
        w2_sf_atom = unpack_e8m0_mode2_sfatom_ref(w2_sf2b, meta["w2_lut_u32"], w2_in, meta["w2_overflow_exc"])
        return {
            "w13_fp4": w13_fp4.copy(),
            "w2_fp4": w2_fp4.copy(),
            "w13_sf_atom": w13_sf_atom,
            "w2_sf_atom": w2_sf_atom,
            "meta": meta,
        }


# ---------------------------------------------------------------------------
# Streaming Multi-Rank Packer
# ---------------------------------------------------------------------------

def write_exact_at(fd: int, data: bytes | bytearray | memoryview, offset: int) -> None:
    mv = memoryview(data)
    written = 0
    total = len(mv)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"os.pwrite returned {n} at offset {offset + written}")
        written += n


def pack_expert_store(
    model_dir: Path,
    output_dir: Path,
    ranks: Sequence[int] = (0, 1),
    hot_order_path: Optional[Path] = None,
    layout_order: str = "cold_first",
    w13_order: str = "gate_up",
    layers_filter: Optional[Sequence[int]] = None,
    max_experts_per_layer: Optional[int] = None,
    single_shard_test: bool = False,
    shard_filter: Optional[str] = None,
    verify_roundtrip: bool = False,
    compute_full_crc: bool = False,
    flush_every: int = 32,
    evict_cache: bool = True,
    quiet: bool = False,
) -> Dict[str, object]:
    """
    Pack DeepSeek-V4.1-Flash-1214 routed experts into DS41EPK2 TP=2 binary files
    (`expert_pack_rank0.bin`, `expert_pack_rank1.bin`) strictly via `model.safetensors.index.json`.
    """
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing required safetensors index: {index_path}")
    with open(index_path, "r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    phys_order = load_hot_order(hot_order_path, layout_order=layout_order)
    target_layers = list(range(NUM_LAYERS)) if layers_filter is None else list(layers_filter)

    # Determine available shards on disk (for --single-shard-test / partial checkpoints)
    existing_shards = {
        p.name for p in model_dir.glob("*.safetensors") if p.is_file() and not p.name.endswith(".part")
    }

    # Build ordered packing plan: list of (layer_id, expert_id, tensor_map)
    plan: List[Tuple[int, int, Dict[str, Tuple[str, str]]]] = []
    skipped_missing_shard = 0
    for layer_id in target_layers:
        order = phys_order[layer_id]
        if max_experts_per_layer is not None:
            order = order[:max_experts_per_layer]
        for expert_id in order:
            tmap = resolve_expert_tensor_names(weight_map, layer_id, expert_id)
            shards_needed = {s for _, s in tmap.values()}
            if shard_filter is not None and shard_filter not in shards_needed:
                continue
            if not shards_needed.issubset(existing_shards):
                if single_shard_test:
                    skipped_missing_shard += 1
                    continue
                missing = sorted(shards_needed - existing_shards)
                raise FileNotFoundError(
                    f"Missing shard(s) {missing} required for layer={layer_id}, expert={expert_id}. "
                    f"Use --single-shard-test to pack only already-downloaded shards."
                )
            plan.append((layer_id, expert_id, tmap))

    if not plan:
        raise RuntimeError(
            f"No packable experts found in {model_dir} "
            f"(existing complete shards: {sorted(existing_shards)}; skipped={skipped_missing_shard})."
        )

    is_partial = (len(plan) < TOTAL_RECORDS) or single_shard_test
    hdr_flags = 0
    if w13_order == "up_gate":
        hdr_flags |= HDR_W13_ORDER_UP_GATE
    if layout_order == "hot_first":
        hdr_flags |= HDR_LAYOUT_HOT_FIRST
    if is_partial:
        hdr_flags |= HDR_PARTIAL_PACK

    ranks = tuple(sorted(set(int(r) for r in ranks)))
    for r in ranks:
        if r not in (0, 1):
            raise ValueError(f"Unsupported TP=2 rank {r}; expected 0 or 1")

    # Open output files for requested ranks
    out_fds: Dict[int, int] = {}
    out_paths: Dict[int, Path] = {}
    index_entries: Dict[int, List[Tuple[int, int, int, int]]] = {}
    overflow_tables: Dict[int, List[np.ndarray]] = {}
    overflow_counts: Dict[int, int] = {}
    max_w13_exc: Dict[int, int] = {r: 0 for r in ranks}
    max_w2_exc: Dict[int, int] = {r: 0 for r in ranks}
    total_w13_exc: Dict[int, int] = {r: 0 for r in ranks}
    total_w2_exc: Dict[int, int] = {r: 0 for r in ranks}

    for r in ranks:
        p = output_dir / f"expert_pack_rank{r}.bin"
        out_paths[r] = p
        fd = os.open(str(p), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
        out_fds[r] = fd
        # Pre-write zeroed header + index region so data writes start at exact DATA_OFFSET
        write_exact_at(fd, b"\x00" * DATA_OFFSET, 0)
        index_entries[r] = [(PHYS_ABSENT, 0, 0, 0)] * TOTAL_RECORDS
        overflow_tables[r] = []
        overflow_counts[r] = 0

    shard_pool = ShardPool(model_dir, max_open=2, evict_cache=evict_cache)
    t0 = time.monotonic()
    last_flush_end = DATA_OFFSET

    try:
        for phys_id, (layer_id, expert_id, tmap) in enumerate(plan):
            # Read all 6 tensors for this expert strictly via resolved shard names
            def _load(key: str, dtypes: Sequence[str], shape: Tuple[int, ...]) -> np.ndarray:
                tname, sname = tmap[key]
                return shard_pool.get(sname).read_tensor_u8(tname, dtypes, shape)

            w1_fp4 = _load("w1.weight", ("I8", "U8"), (FULL_W13_ROWS, FULL_W13_FP4_COLS))
            w1_sf = _load("w1.scale", ("F8_E8M0", "U8"), (FULL_W13_ROWS, FULL_W13_SF_COLS))
            w3_fp4 = _load("w3.weight", ("I8", "U8"), (FULL_W13_ROWS, FULL_W13_FP4_COLS))
            w3_sf = _load("w3.scale", ("F8_E8M0", "U8"), (FULL_W13_ROWS, FULL_W13_SF_COLS))
            w2_fp4 = _load("w2.weight", ("I8", "U8"), (FULL_W2_ROWS, FULL_W2_FP4_COLS))
            w2_sf = _load("w2.scale", ("F8_E8M0", "U8"), (FULL_W2_ROWS, FULL_W2_SF_COLS))

            log_id = logical_record_id(layer_id, expert_id)
            rec_off = DATA_OFFSET + phys_id * RECORD_BYTES
            is_mtp_flag = FLAG_IS_MTP if layer_id >= BACKBONE_LAYERS else 0

            for r in ranks:
                res = build_tp2_record(
                    w1_fp4,
                    w1_sf,
                    w3_fp4,
                    w3_sf,
                    w2_fp4,
                    w2_sf,
                    tp_rank=r,
                    w13_order=w13_order,
                    verify_roundtrip=verify_roundtrip,
                    compute_full_crc=compute_full_crc,
                )
                write_exact_at(out_fds[r], res.record_bytes, rec_off)

                flags = FLAG_IS_PRESENT | is_mtp_flag
                ovf_off = 0
                if res.w13_overflow_exc.size > 0 or res.w2_overflow_exc.size > 0:
                    flags |= FLAG_HAS_OVERFLOW_EXC
                    ovf_off = overflow_counts[r]
                    if res.w13_overflow_exc.size > 0:
                        overflow_tables[r].append(res.w13_overflow_exc)
                        overflow_counts[r] += int(res.w13_overflow_exc.size)
                    if res.w2_overflow_exc.size > 0:
                        overflow_tables[r].append(res.w2_overflow_exc)
                        overflow_counts[r] += int(res.w2_overflow_exc.size)

                index_entries[r][log_id] = (phys_id, flags, ovf_off, res.crc32_meta)
                max_w13_exc[r] = max(max_w13_exc[r], res.w13_n_exc)
                max_w2_exc[r] = max(max_w2_exc[r], res.w2_n_exc)
                total_w13_exc[r] += res.w13_n_exc
                total_w2_exc[r] += res.w2_n_exc

            # Periodic fdatasync + POSIX_FADV_DONTNEED to prevent GB10 UMA page-cache bloat
            if flush_every > 0 and ((phys_id + 1) % flush_every == 0):
                cur_end = DATA_OFFSET + (phys_id + 1) * RECORD_BYTES
                for r in ranks:
                    fdatasync_fd(out_fds[r])
                    if evict_cache:
                        fadvise_dontneed(out_fds[r], last_flush_end, cur_end - last_flush_end)
                last_flush_end = cur_end
                if not quiet:
                    dt = max(time.monotonic() - t0, 1e-6)
                    rate = (phys_id + 1) / dt
                    print(
                        f"[pack] {phys_id + 1}/{len(plan)} experts ({rate:.1f} exp/s, "
                        f"last L{layer_id}.E{expert_id})",
                        flush=True,
                    )

        # Finalize overflow tables, index tables, and 4 KiB headers
        data_end = DATA_OFFSET + len(plan) * RECORD_BYTES
        assert data_end % DS41EPK2_PAGE_BYTES == 0

        for r in ranks:
            fd = out_fds[r]
            ovf_file_off = 0
            if overflow_counts[r] > 0:
                ovf_file_off = data_end
                ovf_concat = np.concatenate(overflow_tables[r]).astype("<u4", copy=False).tobytes()
                padded_len = align_up(len(ovf_concat), DS41EPK2_PAGE_BYTES)
                write_exact_at(fd, ovf_concat, ovf_file_off)
                if padded_len > len(ovf_concat):
                    write_exact_at(fd, b"\x00" * (padded_len - len(ovf_concat)), ovf_file_off + len(ovf_concat))

            idx_buf = bytearray(TOTAL_RECORDS * 16)
            for i, entry in enumerate(index_entries[r]):
                INDEX_STRUCT.pack_into(idx_buf, i * 16, *entry)
            write_exact_at(fd, idx_buf, INDEX_OFFSET)

            hdr_bytes = HEADER_STRUCT.pack(
                DS41EPK2_MAGIC,
                DS41EPK2_VERSION,
                r,
                DS41EPK2_TP_WORLD,
                NUM_LAYERS,
                BACKBONE_EXPERTS,
                MTP_EXPERTS,
                TOTAL_RECORDS,
                RECORD_BYTES,
                2,  # scale_mode
                hdr_flags,
                INDEX_OFFSET,
                DATA_OFFSET,
                ovf_file_off,
                len(plan),
                overflow_counts[r],
                b"\x00" * 4008,
            )
            write_exact_at(fd, hdr_bytes, 0)
            fdatasync_fd(fd)
            if evict_cache:
                fadvise_dontneed(fd, 0, 0)
    finally:
        shard_pool.close_all()
        for fd in out_fds.values():
            os.close(fd)

    elapsed = time.monotonic() - t0
    summary = {
        "records_packed": len(plan),
        "skipped_missing_shard": skipped_missing_shard,
        "ranks": list(ranks),
        "output_files": {str(r): str(out_paths[r]) for r in ranks},
        "file_sizes_bytes": {str(r): out_paths[r].stat().st_size for r in ranks},
        "record_bytes": RECORD_BYTES,
        "layout_order": layout_order,
        "w13_order": w13_order,
        "elapsed_s": round(elapsed, 3),
        "experts_per_sec": round(len(plan) / max(elapsed, 1e-6), 2),
        "max_w13_exc": {str(r): max_w13_exc[r] for r in ranks},
        "max_w2_exc": {str(r): max_w2_exc[r] for r in ranks},
        "avg_w13_exc": {str(r): round(total_w13_exc[r] / len(plan), 2) for r in ranks},
        "avg_w2_exc": {str(r): round(total_w2_exc[r] / len(plan), 2) for r in ranks},
        "overflow_exc_count": {str(r): overflow_counts[r] for r in ranks},
        "verified_roundtrip": verify_roundtrip,
    }

    manifest_path = output_dir / "expert_pack_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not quiet:
        print(json.dumps(summary, indent=2))
    return summary


def parse_int_list(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pack DeepSeek-V4.1-Flash-1214 MXFP4 experts into DS41EPK2 TP=2 O_DIRECT binary stores."
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="Checkpoint dir containing model.safetensors.index.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination directory for expert_pack_rank{0,1}.bin")
    parser.add_argument("--ranks", type=str, default="0,1", help="Comma-separated TP=2 ranks to emit (0, 1, or 0,1)")
    parser.add_argument("--hot-order", type=Path, default=None, help="Optional JSON listing hottest-to-coldest expert IDs per layer")
    parser.add_argument(
        "--layout-order",
        choices=("cold_first", "hot_first"),
        default="cold_first",
        help="Physical ordering within each layer when --hot-order is given (default: cold_first = (layer, cold_rank))",
    )
    parser.add_argument(
        "--w13-order",
        choices=("gate_up", "up_gate"),
        default="gate_up",
        help="Row concatenation order for fused w13 (default: gate_up = [w1, w3])",
    )
    parser.add_argument("--layers", type=str, default=None, help="Optional layer filter, e.g. '0,1,40-42'")
    parser.add_argument("--max-experts", type=int, default=None, help="Cap experts packed per layer (for fast tests)")
    parser.add_argument(
        "--single-shard-test",
        action="store_true",
        help="Allow partial checkpoints: pack all experts whose shards are currently present on disk",
    )
    parser.add_argument("--shard", type=str, default=None, help="Restrict packing to experts residing in this shard filename")
    parser.add_argument("--verify-roundtrip", action="store_true", help="Verify 100%% bit-exact SfAtom roundtrip on every packed record")
    parser.add_argument("--full-crc", action="store_true", help="Compute full-record CRC32 in ExpertScaleFooter (slower)")
    parser.add_argument("--flush-every", type=int, default=32, help="fdatasync + POSIX_FADV_DONTNEED interval in experts")
    parser.add_argument("--no-evict-cache", action="store_true", help="Disable POSIX_FADV_DONTNEED (not recommended on GB10)")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args(argv)

    ranks = parse_int_list(args.ranks)
    layers_filter = parse_int_list(args.layers) if args.layers is not None else None

    pack_expert_store(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        ranks=ranks,
        hot_order_path=args.hot_order,
        layout_order=args.layout_order,
        w13_order=args.w13_order,
        layers_filter=layers_filter,
        max_experts_per_layer=args.max_experts,
        single_shard_test=args.single_shard_test,
        shard_filter=args.shard,
        verify_roundtrip=args.verify_roundtrip,
        compute_full_crc=args.full_crc,
        flush_every=args.flush_every,
        evict_cache=not args.no_evict_cache,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
