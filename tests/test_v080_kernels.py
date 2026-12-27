# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CPU CI unit tests for v0.7.1 + v0.8.0 Kernel Track (S1/K1/K2/K3/K4).

Executes cleanly both in standard Python environments and when third-party
packages (``torch``, ``numpy``) are explicitly blocked via ``sys.modules[...] = None``.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import py_compile
import random
import struct
import symtable
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = ROOT / "patches"
TRELLISMX_DIR = PATCHES_DIR / "spark_ds41_trellismx"
V070_UPSTREAM_DIR = PATCHES_DIR / "v070_upstream"
V080_UPSTREAM_DIR = PATCHES_DIR / "v080_upstream"

if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))


OWNED_KERNEL_FILES: tuple[Path, ...] = (
    V070_UPSTREAM_DIR / "mhc.py",
    V070_UPSTREAM_DIR / "indexer.py",
    V070_UPSTREAM_DIR / "fused_wqa_wkv.py",
    V070_UPSTREAM_DIR / "grouped_fc2_grid376.py",
    TRELLISMX_DIR / "hybrid_moe.py",
    TRELLISMX_DIR / "p8_direct_roce.py",
    TRELLISMX_DIR / "short_indexer_skip_hook.py",
    V080_UPSTREAM_DIR / "sparse_mla.py",
)


# ---------------------------------------------------------------------------
# Exact IEEE-754 Single-Precision / BF16 / TF32 / E8M0 Pure-Python Arithmetic
# ---------------------------------------------------------------------------


_ST_F32 = struct.Struct("<f")
_ST_U32 = struct.Struct("<I")


def _f32(x: float) -> float:
    """Round Python float64 to exact IEEE-754 binary32 (round-to-nearest-even)."""
    if math.isnan(x):
        return float("nan")
    try:
        return _ST_F32.unpack(_ST_F32.pack(float(x)))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


def _f32_bits(x: float) -> int:
    return _ST_U32.unpack(_ST_F32.pack(_f32(x)))[0]


def _bits_to_f32(bits: int) -> float:
    return _ST_F32.unpack(_ST_U32.pack(bits & 0xFFFFFFFF))[0]


def _f32_add(a: float, b: float) -> float:
    return _f32(_f32(a) + _f32(b))


def _f32_sub(a: float, b: float) -> float:
    return _f32(_f32(a) - _f32(b))


def _f32_mul(a: float, b: float) -> float:
    return _f32(_f32(a) * _f32(b))


def _f32_div(a: float, b: float) -> float:
    return _f32(_f32(a) / _f32(b))


def _f32_fma(a: float, b: float, c: float) -> float:
    """Single-rounding IEEE-754 binary32 fused multiply-add via hardware C math.fma."""
    fa, fb, fc = _f32(a), _f32(b), _f32(c)
    if hasattr(math, "fma"):
        return _f32(math.fma(fa, fb, fc))
    return _f32(fa * fb + fc)


def _f32_to_bf16_bits(x: float) -> int:
    """IEEE-754 binary32 -> bfloat16 round-to-nearest-even (matching __float2bfloat16_rn)."""
    bits = _f32_bits(x)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF and mant != 0:
        return 0x7FC0
    lsb = (bits >> 16) & 1
    round_bias = 0x7FFF + lsb
    return ((bits + round_bias) >> 16) & 0xFFFF


def _bf16_bits_to_f32(b16: int) -> float:
    return _bits_to_f32((b16 & 0xFFFF) << 16)


def _round_bf16(x: float) -> float:
    return _bf16_bits_to_f32(_f32_to_bf16_bits(x))


def _tf32_trunc(x: float) -> float:
    """Truncate binary32 mantissa to 10 bits (matching PTX cvt.rna/trunc TF32 split)."""
    return _bits_to_f32(_f32_bits(x) & 0xFFFFE000)


def _bf16_bits_to_key16(bits: int) -> int:
    """Order-preserving uint16 key mapping matching indexer.py __tl_bf16_bits_to_key16."""
    b = bits & 0xFFFF
    return (b ^ 0xFFFF) if (b >= 0x8000) else (b | 0x8000)


def _key16_to_bf16_bits(key: int) -> int:
    k = key & 0xFFFF
    return (k & 0x7FFF) if (k >= 0x8000) else (k ^ 0xFFFF)


def _swizzle_key_idx(j: int) -> int:
    return j ^ ((j >> 5) & 31)


def _quantize_mxfp8_block32(vals_f32: list[float]) -> tuple[list[int], int]:
    """Reference block-N E8M0 + E4M3fn quantizer for mHC ring parity checks."""
    n_el = len(vals_f32)
    amax = max(abs(_f32(v)) for v in vals_f32)
    if amax == 0.0:
        return [0] * n_el, 0
    # E8M0 unbiased exponent covering amax / 448.0
    raw_exp = math.floor(math.log2(amax / 448.0)) + 1
    e8m0 = max(0, min(254, raw_exp + 127))
    scale = 2.0 ** (e8m0 - 127)
    inv_scale = _f32(1.0 / scale)
    q_bytes: list[int] = []
    for v in vals_f32:
        sv = max(-448.0, min(448.0, _f32_mul(v, inv_scale)))
        # Encode deterministic sign + quantized magnitude byte
        sign = 0x80 if math.copysign(1.0, sv) < 0.0 and sv != 0.0 else 0x00
        mag = min(0x7E, int(round(abs(sv) * (126.0 / 448.0))))
        q_bytes.append(sign | mag)
    return q_bytes, e8m0


# ---------------------------------------------------------------------------
# Lightweight Fake Torch / Tensor Stubs (100% pure-stdlib, torch=None safe)
# ---------------------------------------------------------------------------


class _FakeDType:
    def __init__(self, name: str, itemsize: int) -> None:
        self.name = name
        self.itemsize = itemsize

    def __repr__(self) -> str:
        return f"fake_torch.{self.name}"


_DT_U8 = _FakeDType("uint8", 1)
_DT_I8 = _FakeDType("int8", 1)
_DT_I32 = _FakeDType("int32", 4)
_DT_U32 = _FakeDType("uint32", 4)
_DT_I64 = _FakeDType("int64", 8)
_DT_BF16 = _FakeDType("bfloat16", 2)
_DT_F32 = _FakeDType("float32", 4)
_DT_FP8 = _FakeDType("float8_e4m3fn", 1)


class _FakeDevice:
    def __init__(self, dev_type: str = "cuda", index: int = 0) -> None:
        self.type = dev_type
        self.index = index

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.type == other or f"{self.type}:{self.index}" == other
        return (
            isinstance(other, _FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )

    def __hash__(self) -> int:
        return hash((self.type, self.index))

    def __str__(self) -> str:
        return f"{self.type}:{self.index}" if self.type == "cuda" else self.type


def _prod(shape: tuple[int, ...]) -> int:
    acc = 1
    for d in shape:
        acc *= int(d)
    return acc


class _SliceTensor:
    """2D/3D integer/float list-backed fake tensor supporting row slicing & views."""

    _next_ptr: int = 0x5000_0000

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: _FakeDType = _DT_I32,
        device: _FakeDevice | None = None,
        *,
        rows_data: list | None = None,
        ptr: int | None = None,
    ) -> None:
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self.device = device or _FakeDevice("cuda", 0)
        if ptr is None:
            ptr = _SliceTensor._next_ptr
            _SliceTensor._next_ptr += max(64, _prod(self.shape) * dtype.itemsize)
        self._ptr = ptr
        if rows_data is not None:
            self.data = rows_data
        elif len(self.shape) == 1:
            self.data = [[0] for _ in range(self.shape[0])]
        elif len(self.shape) == 2:
            self.data = [[0] * self.shape[1] for _ in range(self.shape[0])]
        else:
            cols = _prod(self.shape[1:])
            self.data = [[0] * cols for _ in range(self.shape[0])]

    def data_ptr(self) -> int:
        return self._ptr

    def element_size(self) -> int:
        return self.dtype.itemsize

    def numel(self) -> int:
        return _prod(self.shape)

    def view(self, *args) -> "_SliceTensor":
        if len(args) == 1 and isinstance(args[0], _FakeDType):
            dt = args[0]
            scale_num = self.dtype.itemsize
            scale_den = dt.itemsize
            new_last = (self.shape[-1] * scale_num) // scale_den
            return _SliceTensor(
                (*self.shape[:-1], new_last),
                dtype=dt,
                device=self.device,
                rows_data=self.data,
                ptr=self._ptr,
            )
        new_shape = args[0] if (len(args) == 1 and isinstance(args[0], tuple)) else args
        resolved: list[int] = []
        neg_idx = -1
        known = 1
        for idx, d in enumerate(new_shape):
            if d == -1:
                neg_idx = idx
                resolved.append(1)
            else:
                resolved.append(int(d))
                known *= max(1, int(d))
        if neg_idx >= 0:
            resolved[neg_idx] = self.numel() // known
        return _SliceTensor(
            tuple(resolved),
            dtype=self.dtype,
            device=self.device,
            rows_data=self.data,
            ptr=self._ptr,
        )

    def reshape(self, *shape: int) -> "_SliceTensor":
        return self.view(*shape)

    def zero_(self) -> "_SliceTensor":
        for r in self.data:
            for c in range(len(r)):
                r[c] = 0
        return self

    def item(self) -> int | float:
        return self.data[0][0]

    def __getitem__(self, idx) -> "_SliceTensor":
        if isinstance(idx, tuple):
            row_idx = idx[0]
        else:
            row_idx = idx
        if isinstance(row_idx, slice):
            start, stop, _ = row_idx.indices(self.shape[0])
            sub_rows = self.data[start:stop]
            new_shape = (len(sub_rows), *self.shape[1:])
            row_bytes = _prod(self.shape[1:]) * self.dtype.itemsize
            return _SliceTensor(
                new_shape,
                dtype=self.dtype,
                device=self.device,
                rows_data=sub_rows,
                ptr=self._ptr + start * row_bytes,
            )
        assert isinstance(row_idx, int)
        sub_row = self.data[row_idx]
        return _SliceTensor(
            self.shape[1:] or (1,),
            dtype=self.dtype,
            device=self.device,
            rows_data=[sub_row],
            ptr=self._ptr,
        )

    def clamp(self, min: int = 0, max: int = 0) -> "_SliceTensor":
        lo, hi = min, max
        clamped = [
            [builtins.max(lo, builtins.min(hi, v)) for v in r] for r in self.data
        ]
        return _SliceTensor(
            self.shape, dtype=self.dtype, device=self.device, rows_data=clamped
        )

    def unsqueeze(self, dim: int) -> "_SliceTensor":
        if dim == 1:
            return _SliceTensor(
                (len(self.data), 1),
                dtype=self.dtype,
                device=self.device,
                rows_data=[[r[0]] for r in self.data],
            )
        return _SliceTensor(
            (1, len(self.data[0])),
            dtype=self.dtype,
            device=self.device,
            rows_data=[list(self.data[0])],
        )

    def copy_(self, other: "_SliceTensor") -> "_SliceTensor":
        for i in range(len(self.data)):
            src = other.data[i]
            dst = self.data[i]
            for j in range(builtins.min(len(dst), len(src))):
                dst[j] = src[j]
        return self

    def __add__(self, val: int) -> "_SliceTensor":
        return _SliceTensor(
            self.shape,
            dtype=self.dtype,
            device=self.device,
            rows_data=[[v + val for v in r] for r in self.data],
        )

    def __floordiv__(self, val: int) -> "_SliceTensor":
        return _SliceTensor(
            self.shape,
            dtype=self.dtype,
            device=self.device,
            rows_data=[[v // val for v in r] for r in self.data],
        )

    def __lt__(self, other: "_SliceTensor") -> "_SliceTensor":
        rows = len(other.data)
        cols = len(self.data[0])
        return _SliceTensor(
            (rows, cols),
            dtype=self.dtype,
            device=self.device,
            rows_data=[
                [1 if self.data[0][c] < other.data[r][0] else 0 for c in range(cols)]
                for r in range(rows)
            ],
        )


def _make_fake_torch(*, sms: int = 48, capturing: bool = False):
    state = {"sms": sms, "capturing": capturing, "waited_streams": []}

    def _where(cond: _SliceTensor, x: _SliceTensor, y: _SliceTensor, *, out: _SliceTensor):
        fill_v = y.data[0][0]
        for r in range(len(cond.data)):
            for c in range(len(cond.data[r])):
                out.data[r][c] = x.data[0][c] if cond.data[r][c] else fill_v
        return out

    def _empty(shape, *, dtype=_DT_U8, device=None):
        sh = (shape,) if isinstance(shape, int) else tuple(shape)
        dev = _FakeDevice("cuda", 0) if isinstance(device, str) or device is None else device
        return _SliceTensor(sh, dtype=dtype, device=dev)

    def _zeros(shape, *, dtype=_DT_U8, device=None):
        return _empty(shape, dtype=dtype, device=device)

    def _ones(shape, *, dtype=_DT_U8, device=None):
        t = _empty(shape, dtype=dtype, device=device)
        for r in t.data:
            for c in range(len(r)):
                r[c] = 1
        return t

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_current_stream_capturing=lambda: bool(state["capturing"]),
        current_device=lambda: 0,
        get_device_properties=lambda dev=None: types.SimpleNamespace(
            multi_processor_count=int(state["sms"])
        ),
        current_stream=lambda dev=None: types.SimpleNamespace(
            cuda_stream=0x1111,
            wait_stream=lambda s: state["waited_streams"].append(s),
        ),
    )

    ns = types.SimpleNamespace(
        Tensor=_SliceTensor,
        device=lambda d="cuda", idx=0: (
            d
            if isinstance(d, _FakeDevice)
            else _FakeDevice("cuda", int(d.split(":")[1]) if ":" in str(d) else idx)
        ),
        uint8=_DT_U8,
        int8=_DT_I8,
        int32=_DT_I32,
        uint32=_DT_U32,
        int64=_DT_I64,
        bfloat16=_DT_BF16,
        float32=_DT_F32,
        float8_e4m3fn=_DT_FP8,
        empty=_empty,
        zeros=_zeros,
        ones=_ones,
        arange=lambda w, dtype=_DT_I32, device=None: _SliceTensor(
            (1, int(w)), dtype=dtype, device=device, rows_data=[list(range(int(w)))]
        ),
        full=lambda shape, val, dtype=_DT_I32, device=None: _SliceTensor(
            tuple(shape), dtype=dtype, device=device, rows_data=[[int(val)]]
        ),
        where=_where,
        cuda=fake_cuda,
        _state=state,
    )
    return ns


# ---------------------------------------------------------------------------
# Reference Simulators for K1 (mHC), K2 (128-thread Strip v2), K4 (SparseMLA)
# ---------------------------------------------------------------------------


def _sinkhorn_20_f32(p_vec: list[float], n: int = 4, iters: int = 20) -> list[float]:
    """Exact FP32 20-iteration Sinkhorn-Knopp over an n x n stream matrix."""
    mat = [math.exp(_f32(v)) for v in p_vec]
    mat = [_f32(v) for v in mat]
    for _ in range(iters):
        # Row normalization
        for r in range(n):
            s = _f32(0.0)
            for c in range(n):
                s = _f32_add(s, mat[r * n + c])
            inv = _f32_div(1.0, _f32_add(s, 1e-12))
            for c in range(n):
                mat[r * n + c] = _f32_mul(mat[r * n + c], inv)
        # Column normalization
        for c in range(n):
            s = _f32(0.0)
            for r in range(n):
                s = _f32_add(s, mat[r * n + c])
            inv = _f32_div(1.0, _f32_add(s, 1e-12))
            for r in range(n):
                mat[r * n + c] = _f32_mul(mat[r * n + c], inv)
    return mat


def _sim_mhc_two_pass_vs_persistent_ring(
    *,
    rows: int,
    splits: int,
    block_h: int = 32,
    n_streams: int = 4,
    mode: str = "post_pre",
    seed: int = 20260801,
) -> tuple[tuple, tuple]:
    """Compare 2-pass mHC (global C + S + P + Q) against 4-slot persistent L2 ring
    (register C elision + generation-tagged ring slots + in-place R_out == R)."""
    rng = random.Random(seed)
    hidden = splits * block_h
    m_dim = n_streams * n_streams + 2 * n_streams  # 24 for n=4

    # Inputs: R [rows, n, hidden] BF16, Fn [rows, hidden] BF16, H_post_prev [rows, n] FP32
    R_init = [
        [[_round_bf16(rng.uniform(-1.5, 1.5)) for _ in range(hidden)] for _ in range(n_streams)]
        for _ in range(rows)
    ]
    Fn = [[_round_bf16(rng.uniform(-1.0, 1.0)) for _ in range(hidden)] for _ in range(rows)]
    H_prev = [[_f32(rng.uniform(0.1, 0.9)) for _ in range(n_streams)] for _ in range(rows)]
    Phi = [
        [[_f32(rng.uniform(-0.25, 0.25)) for _ in range(m_dim)] for _ in range(hidden)]
        for _ in range(n_streams)
    ]
    Bias = [_f32(rng.uniform(-0.1, 0.1)) for _ in range(m_dim)]
    Gamma = [_f32(rng.uniform(0.75, 1.25)) for _ in range(hidden)]
    eps = _f32(1e-6)

    def _split_produce_row_slice(r_row_slice, fn_slice, hp_row, h_offset: int):
        # Update residual stream slice in registers: r'_i = bf16(r_i + hp_i * fn) (if post_pre)
        r_upd = [[0.0] * block_h for _ in range(n_streams)]
        for s in range(n_streams):
            for c in range(block_h):
                base_r = r_row_slice[s][c]
                if mode == "post_pre":
                    val = _round_bf16(_f32_fma(hp_row[s], fn_slice[c], base_r))
                else:
                    val = base_r
                r_upd[s][c] = val

        # Partial norm squares S_part[s] and TF32-like projection partials P_part[m]
        s_part = [_f32(0.0) for _ in range(n_streams)]
        p_part = [_f32(0.0) for _ in range(m_dim)]
        for s in range(n_streams):
            sq = _f32(0.0)
            for c in range(block_h):
                v = r_upd[s][c]
                sq = _f32_fma(v, v, sq)
                vt = _tf32_trunc(v)
                phi_col = Phi[s][h_offset + c]
                for m in range(m_dim):
                    p_part[m] = _f32_fma(vt, _tf32_trunc(phi_col[m]), p_part[m])
            s_part[s] = sq
        return r_upd, p_part, s_part

    def _sinkhorn_from_partials(p_parts_per_split, s_parts_per_split):
        # Reduce S across splits -> rsqrt
        s_tot = [_f32(0.0) for _ in range(n_streams)]
        for sp in range(splits):
            for s in range(n_streams):
                s_tot[s] = _f32_add(s_tot[s], s_parts_per_split[sp][s])
        mean_sq = _f32_div(
            sum(s_tot, _f32(0.0)), _f32(float(n_streams * hidden))
        )
        inv_rms = _f32(1.0 / math.sqrt(_f32_add(mean_sq, eps)))

        p_tot = [_f32(0.0) for _ in range(m_dim)]
        for sp in range(splits):
            for m in range(m_dim):
                p_tot[m] = _f32_add(p_tot[m], p_parts_per_split[sp][m])
        logits = [_f32_fma(p_tot[m], inv_rms, Bias[m]) for m in range(m_dim)]
        m_mat = _sinkhorn_20_f32(logits[: n_streams * n_streams], n=n_streams, iters=20)
        h_pre = [
            _f32(1.0 / (1.0 + math.exp(-_f32(logits[n_streams * n_streams + i]))))
            for i in range(n_streams)
        ]
        h_post = [
            _f32(2.0 / (1.0 + math.exp(-_f32(logits[n_streams * n_streams + n_streams + i]))))
            for i in range(n_streams)
        ]
        return m_mat, h_pre, h_post

    def _epilogue_mix_and_norm(r_upd_per_split, m_mat, h_pre, h_post):
        x_pre = [_f32(0.0) * hidden for _ in range(hidden)]
        r_next = [[0.0] * hidden for _ in range(n_streams)]
        q_parts = [_f32(0.0) for _ in range(splits)]
        for sp in range(splits):
            h0 = sp * block_h
            q_sq = _f32(0.0)
            for c in range(block_h):
                xp = _f32(0.0)
                for s in range(n_streams):
                    xp = _f32_fma(h_pre[s], r_upd_per_split[sp][s][c], xp)
                xp_bf16 = _round_bf16(xp)
                x_pre[h0 + c] = xp_bf16
                q_sq = _f32_fma(xp_bf16, xp_bf16, q_sq)
                if mode == "broadcast":
                    for s in range(n_streams):
                        r_next[s][h0 + c] = r_upd_per_split[sp][s][c]
                else:
                    for s_dst in range(n_streams):
                        acc = _f32(0.0)
                        for s_src in range(n_streams):
                            acc = _f32_fma(
                                m_mat[s_dst * n_streams + s_src],
                                r_upd_per_split[sp][s_src][c],
                                acc,
                            )
                        r_next[s_dst][h0 + c] = _round_bf16(acc)
            q_parts[sp] = q_sq

        # Reduce Q_ring across splits -> inline RMSNorm -> MXFP8
        q_sum = _f32(0.0)
        for sp in range(splits):
            q_sum = _f32_add(q_sum, q_parts[sp])
        x_inv_rms = _f32(1.0 / math.sqrt(_f32_add(_f32_div(q_sum, _f32(float(hidden))), eps)))
        xq_bytes: list[int] = []
        x_scales: list[int] = []
        for sp in range(splits):
            h0 = sp * block_h
            normed = [
                _f32_mul(_f32_mul(x_pre[h0 + c], x_inv_rms), Gamma[h0 + c])
                for c in range(block_h)
            ]
            qb, sc = _quantize_mxfp8_block32(normed)
            xq_bytes.extend(qb)
            x_scales.append(sc)
        return r_next, xq_bytes, x_scales, h_post

    # --- Arm A: 2-pass reference (writes global C_global[rows, n, hidden], separate R_out) ---
    C_global = [[[0.0] * hidden for _ in range(n_streams)] for _ in range(rows)]
    P_global = [[[0.0] * m_dim for _ in range(splits)] for _ in range(rows)]
    S_global = [[[0.0] * n_streams for _ in range(splits)] for _ in range(rows)]
    for r in range(rows):
        for sp in range(splits):
            h0 = sp * block_h
            r_sl = [R_init[r][s][h0 : h0 + block_h] for s in range(n_streams)]
            r_upd, pp, sp_sq = _split_produce_row_slice(r_sl, Fn[r][h0 : h0 + block_h], H_prev[r], h0)
            for s in range(n_streams):
                C_global[r][s][h0 : h0 + block_h] = r_upd[s]
            P_global[r][sp] = pp
            S_global[r][sp] = sp_sq

    ref_R_out = []
    ref_Xq = []
    ref_Xs = []
    ref_Hpost = []
    for r in range(rows):
        m_mat, h_pre, h_post = _sinkhorn_from_partials(P_global[r], S_global[r])
        c_per_split = [
            [C_global[r][s][sp * block_h : (sp + 1) * block_h] for s in range(n_streams)]
            for sp in range(splits)
        ]
        rn, xq, xs, hp = _epilogue_mix_and_norm(c_per_split, m_mat, h_pre, h_post)
        ref_R_out.append(rn)
        ref_Xq.append(xq)
        ref_Xs.append(xs)
        ref_Hpost.append(hp)

    # --- Arm B: 4-slot x 16-row persistent L2 ring with generation tags & in-place R_out == R ---
    ring_slots = 4
    tile_rows = 16
    P_ring = [[[[0.0] * m_dim for _ in range(splits)] for _ in range(tile_rows)] for _ in range(ring_slots)]
    S_ring = [[[[0.0] * n_streams for _ in range(splits)] for _ in range(tile_rows)] for _ in range(ring_slots)]
    SlotGen = [[0] * splits for _ in range(ring_slots)]
    # In-place R buffer (aliased R_out == R!)
    R_inplace = [[[v for v in R_init[r][s]] for s in range(n_streams)] for r in range(rows)]
    ring_Xq = [[] for _ in range(rows)]
    ring_Xs = [[] for _ in range(rows)]
    ring_Hpost = [[] for _ in range(rows)]

    num_tiles = (rows + tile_rows - 1) // tile_rows
    reg_C_prev: list | None = None
    for t_idx in range(num_tiles + 1):
        # Producer phase for tile t_idx into slot = t_idx & 3 with generation = t_idx + 1
        reg_C_cur = None
        if t_idx < num_tiles:
            slot = t_idx & 3
            gen = t_idx + 1
            r0 = t_idx * tile_rows
            r1 = min(rows, r0 + tile_rows)
            reg_C_cur = {}
            for r in range(r0, r1):
                tr = r - r0
                reg_C_cur[r] = []
                for sp in range(splits):
                    h0 = sp * block_h
                    # Read from R_inplace BEFORE any write to R_inplace[r] (guarded by sync_threads/grid barrier)
                    r_sl = [R_inplace[r][s][h0 : h0 + block_h] for s in range(n_streams)]
                    r_upd, pp, sp_sq = _split_produce_row_slice(
                        r_sl, Fn[r][h0 : h0 + block_h], H_prev[r], h0
                    )
                    reg_C_cur[r].append(r_upd)
                    P_ring[slot][tr][sp] = pp
                    S_ring[slot][tr][sp] = sp_sq
            for sp in range(splits):
                SlotGen[slot][sp] = gen

        # Grid barrier 1: Sinkhorn consumers verify SlotGen[prev_slot] == prev_gen & consume tile t_idx - 1
        if t_idx > 0:
            prev_t = t_idx - 1
            prev_slot = prev_t & 3
            prev_gen = prev_t + 1
            for sp in range(splits):
                assert SlotGen[prev_slot][sp] == prev_gen, "Ring slot generation tag mismatch!"
            r0 = prev_t * tile_rows
            r1 = min(rows, r0 + tile_rows)
            assert reg_C_prev is not None
            for r in range(r0, r1):
                tr = r - r0
                m_mat, h_pre, h_post = _sinkhorn_from_partials(
                    P_ring[prev_slot][tr], S_ring[prev_slot][tr]
                )
                rn, xq, xs, hp = _epilogue_mix_and_norm(reg_C_prev[r], m_mat, h_pre, h_post)
                # Write R_inplace[r] IN-PLACE after all reads of R_inplace[r] completed!
                R_inplace[r] = rn
                ring_Xq[r] = xq
                ring_Xs[r] = xs
                ring_Hpost[r] = hp
        reg_C_prev = reg_C_cur

    return (ref_R_out, ref_Xq, ref_Xs, ref_Hpost), (R_inplace, ring_Xq, ring_Xs, ring_Hpost)


def _sim_radix_select_threads(
    keys_logical: list[int],
    n_active: int,
    *,
    threads: int,
    topk: int,
) -> tuple[list[int], list[int]]:
    """Bit-exact simulator of indexer.py's 2-pass uint16 radix select + ascending tie compaction
    for arbitrary THREADS in {128, 256, 512} (verifying __tl_suffix_counts_128 & __tl_radix_select_128)."""
    max_keys = len(keys_logical)
    assert max_keys % threads == 0
    own = max_keys // threads
    swizzled = [0] * max_keys
    for j in range(n_active):
        swizzled[_swizzle_key_idx(j)] = keys_logical[j] & 0xFFFF

    if n_active <= topk:
        out_idx = [j for j in range(n_active) if swizzled[_swizzle_key_idx(j)] > 0]
        out_key = [swizzled[_swizzle_key_idx(j)] for j in out_idx]
        return out_idx, out_key

    # Pass 1: high byte histogram -> suffix counts (256 bins; 2 bins/thread when threads == 128!)
    hist = [0] * 257
    for j in range(n_active):
        b = (swizzled[_swizzle_key_idx(j)] >> 8) & 0xFF
        hist[b] += 1
    suffix = [0] * 257
    running = 0
    for b in range(255, -1, -1):
        running += hist[b]
        suffix[b] = running
    hi_b = 0
    for b in range(256):
        if suffix[b] >= topk and suffix[b + 1] < topk:
            hi_b = b
            break
    rem = topk - suffix[hi_b + 1]

    # Pass 2: low byte histogram within hi_b
    hist2 = [0] * 257
    for j in range(n_active):
        k = swizzled[_swizzle_key_idx(j)]
        if (k >> 8) == hi_b:
            hist2[k & 0xFF] += 1
    suffix2 = [0] * 257
    running = 0
    for b in range(255, -1, -1):
        running += hist2[b]
        suffix2[b] = running
    lo_b = 0
    for b in range(256):
        if suffix2[b] >= rem and suffix2[b + 1] < rem:
            lo_b = b
            break
    thresh = (hi_b << 8) | lo_b
    if thresh == 0:
        out_idx = [j for j in range(n_active) if swizzled[_swizzle_key_idx(j)] > 0]
        out_key = [swizzled[_swizzle_key_idx(j)] for j in out_idx]
        return out_idx, out_key
    tie_quota = rem - suffix2[lo_b + 1]

    # Contiguous per-thread slice [tx * own, (tx + 1) * own) ensures identical ascending tie compaction!
    gt_counts = [0] * threads
    eq_counts = [0] * threads
    for tx in range(threads):
        lo_i = tx * own
        hi_i = min(lo_i + own, n_active)
        for idx in range(lo_i, hi_i):
            kv = swizzled[_swizzle_key_idx(idx)]
            if kv > thresh:
                gt_counts[tx] += 1
            elif kv == thresh:
                eq_counts[tx] += 1

    gt_pref = [0] * threads
    eq_pref = [0] * threads
    g_acc = 0
    e_acc = 0
    for tx in range(threads):
        gt_pref[tx] = g_acc
        eq_pref[tx] = e_acc
        g_acc += gt_counts[tx]
        e_acc += eq_counts[tx]

    sel_idx = [-1] * topk
    sel_key = [0] * topk
    for tx in range(threads):
        lo_i = tx * own
        hi_i = min(lo_i + own, n_active)
        eq_rank = eq_pref[tx]
        # Thread-local write position interleaves >thresh and surviving ==thresh in ascending idx order!
        surv_eq = max(0, min(eq_counts[tx], tie_quota - eq_pref[tx]))
        pos = gt_pref[tx] + max(0, min(eq_pref[tx], tie_quota))
        used_eq = 0
        for idx in range(lo_i, hi_i):
            kv = swizzled[_swizzle_key_idx(idx)]
            if kv > thresh:
                sel_idx[pos] = idx
                sel_key[pos] = kv
                pos += 1
            elif kv == thresh and used_eq < surv_eq:
                _ = eq_rank
                sel_idx[pos] = idx
                sel_key[pos] = kv
                pos += 1
                used_eq += 1
    return sel_idx, sel_key


def _sim_indexer_monolithic_512t(
    scores_bf16: list[int],
    length: int,
    active_cap: int,
    *,
    width: int,
    topk: int = 512,
    candidate_blocks: bool = False,
) -> tuple[list[int], list[int] | None, int | None]:
    """Reference 512-thread monolithic BlockMax + TopK (with Active[0] cap)."""
    g_ext = max(0, min(length, active_cap, width))
    if g_ext == 0:
        cand_out = ([-1] * 2048) if candidate_blocks else None
        cand_len = 0 if candidate_blocks else None
        return [-1] * topk, cand_out, cand_len

    bm_topk = 2048 if candidate_blocks else topk
    n_sb = (g_ext + 31) // 32
    sb_pad = ((max(1, width // 32) + 511) // 512) * 512
    sb_keys = [0] * sb_pad
    last_sb = (g_ext - 1) // 32
    for sb in range(n_sb):
        best = 0
        base = sb * 32
        for k in range(32):
            if base + k < g_ext:
                best = max(best, _bf16_bits_to_key16(scores_bf16[base + k]))
        if candidate_blocks and sb == last_sb:
            best = 0xFF80
        sb_keys[sb] = best
    win_sbs, _ = _sim_radix_select_threads(sb_keys, n_sb, threads=512, topk=bm_topk)

    if not candidate_blocks:
        n_fine = len(win_sbs) * 32
        fine_pad = ((bm_topk * 32 + 511) // 512) * 512
        fine_keys = [0] * fine_pad
        fine_pos = [-1] * n_fine
        for i, sb in enumerate(win_sbs):
            for k in range(32):
                p = sb * 32 + k
                fine_pos[i * 32 + k] = p
                if p < g_ext:
                    fine_keys[i * 32 + k] = _bf16_bits_to_key16(scores_bf16[p])
        sel_slots, _ = _sim_radix_select_threads(fine_keys, n_fine, threads=512, topk=topk)
        out = [fine_pos[s] for s in sel_slots]
        out.extend([-1] * (topk - len(out)))
        return out, None, None

    # L20 candidate_blocks=True (group=8): 4 blocks of 8 tokens per 32-token superblock
    n_blk = len(win_sbs) * 4
    blk_pad = ((bm_topk * 4 + 511) // 512) * 512
    blk_keys = [0] * blk_pad
    blk_ids = [-1] * n_blk
    last_blk = (g_ext - 1) // 8
    for i, sb in enumerate(win_sbs):
        for b_sub in range(4):
            blk = sb * 4 + b_sub
            blk_ids[i * 4 + b_sub] = blk
            base = blk * 8
            if base < g_ext:
                if blk == last_blk:
                    blk_keys[i * 4 + b_sub] = 0xFF80
                else:
                    best = 0
                    for k in range(8):
                        if base + k < g_ext:
                            best = max(best, _bf16_bits_to_key16(scores_bf16[base + k]))
                    blk_keys[i * 4 + b_sub] = best
    valid_n_blk = sum(1 for b in blk_ids if b >= 0 and b * 8 < g_ext)
    # Trim inactive trailing blocks past g_ext
    compact_keys = [0] * blk_pad
    compact_blks: list[int] = []
    for idx_b, blk in enumerate(blk_ids):
        if blk >= 0 and blk * 8 < g_ext:
            compact_keys[len(compact_blks)] = blk_keys[idx_b]
            compact_blks.append(blk)
    _ = valid_n_blk
    sel_b_slots, _ = _sim_radix_select_threads(
        compact_keys, len(compact_blks), threads=512, topk=2048
    )
    cand_blks = [compact_blks[s] for s in sel_b_slots]
    cand_len = sum(min(8, g_ext - b * 8) for b in cand_blks)
    cand_out = cand_blks + [-1] * (2048 - len(cand_blks))

    # Gather 2048 * 8 = 16384 scores from KPool and select top-512 positions
    g_keys = [0] * 16384
    g_pos = [-1] * 16384
    for bi, blk in enumerate(cand_out):
        if blk >= 0:
            for k in range(8):
                p = blk * 8 + k
                g_pos[bi * 8 + k] = p
                if p < g_ext:
                    g_keys[bi * 8 + k] = _bf16_bits_to_key16(scores_bf16[p])
    n_cand_slots = len(cand_blks) * 8
    sel_p_slots, _ = _sim_radix_select_threads(g_keys, n_cand_slots, threads=512, topk=topk)
    out = [g_pos[s] for s in sel_p_slots]
    out.extend([-1] * (topk - len(out)))
    return out, cand_out, cand_len


def _sim_indexer_v080_strip_v2_128t(
    scores_bf16: list[int],
    length: int,
    active_cap: int,
    *,
    width: int,
    strip_width: int = 32768,
    topk: int = 512,
    candidate_blocks: bool = False,
) -> tuple[list[int], list[int] | None, int | None, int]:
    """Simulator of K2 SPARK_V080_INDEX_STRIP_V2:
    - Device-side live_strips = min(num_strips, ceildiv(g_ext, 32768))
    - 128-thread __tl_suffix_counts_128 + __tl_radix_select_128 inside persistent strip loop
    - L20 saves 8 BF16 scores per strip winner and propagates through indexer_topk_merge_cand_scores_v41
      with ZERO KPool re-scoring!
    Returns (out, cand_out, cand_len, strips_executed)."""
    num_strips = width // strip_width
    bm_topk = 2048 if candidate_blocks else topk
    g_ext = max(0, min(length, active_cap, width))
    live_strips = min(num_strips, (g_ext + strip_width - 1) // strip_width) if g_ext > 0 else 0

    work_entries = [-1] * (num_strips * bm_topk)
    work_keys = [0] * (num_strips * bm_topk)
    # Saved 8-BF16 block scores on L20 (ZERO KPool re-read!)
    work_block_scores = [[0xFF80] * 8 for _ in range(num_strips * bm_topk)]

    last_global_sb = (g_ext - 1) // 32 if g_ext > 0 else -1
    last_global_blk = (g_ext - 1) // 8 if g_ext > 0 else -1

    for s_idx in range(live_strips):
        s_off = s_idx * strip_width
        rem_ext = max(0, min(g_ext - s_off, strip_width))
        n_sb = (rem_ext + 31) // 32
        sb_keys = [0] * 1024  # 32768 / 32 = 1024 (divisible by 128!)
        for sb in range(n_sb):
            best = 0
            base = s_off + sb * 32
            for k in range(32):
                if base + k < g_ext:
                    best = max(best, _bf16_bits_to_key16(scores_bf16[base + k]))
            if candidate_blocks and (s_off // 32 + sb) == last_global_sb:
                best = 0xFF80
            sb_keys[sb] = best
        win_sbs, _ = _sim_radix_select_threads(sb_keys, n_sb, threads=128, topk=bm_topk)

        if not candidate_blocks:
            max_fine = bm_topk * 32  # 16384 (divisible by 128!)
            fine_keys = [0] * max_fine
            fine_pos = [-1] * max_fine
            n_fine = len(win_sbs) * 32
            for i, sb in enumerate(win_sbs):
                for k in range(32):
                    local_p = sb * 32 + k
                    g_p = s_off + local_p
                    fine_pos[i * 32 + k] = g_p
                    if local_p < rem_ext:
                        fine_keys[i * 32 + k] = _bf16_bits_to_key16(scores_bf16[g_p])
            sel_slots, sel_k = _sim_radix_select_threads(
                fine_keys, n_fine, threads=128, topk=bm_topk
            )
            for slot_i, (ss, kv) in enumerate(zip(sel_slots, sel_k)):
                if fine_pos[ss] < g_ext:
                    work_entries[s_idx * bm_topk + slot_i] = fine_pos[ss]
                    work_keys[s_idx * bm_topk + slot_i] = kv
        else:
            max_blk_cand = bm_topk * 4  # 8192 (divisible by 128!)
            blk_keys = [0] * max_blk_cand
            blk_local_ids: list[int] = []
            for sb in win_sbs:
                for b_sub in range(4):
                    l_blk = sb * 4 + b_sub
                    if l_blk * 8 < rem_ext:
                        g_blk = (s_off // 8) + l_blk
                        if g_blk == last_global_blk:
                            kv = 0xFF80
                        else:
                            kv = 0
                            for k in range(8):
                                gp = g_blk * 8 + k
                                if gp < g_ext:
                                    kv = max(kv, _bf16_bits_to_key16(scores_bf16[gp]))
                        blk_keys[len(blk_local_ids)] = kv
                        blk_local_ids.append(l_blk)
            sel_b_slots, sel_bk = _sim_radix_select_threads(
                blk_keys, len(blk_local_ids), threads=128, topk=bm_topk
            )
            for slot_i, (ss, kv) in enumerate(zip(sel_b_slots, sel_bk)):
                l_blk = blk_local_ids[ss]
                g_blk = (s_off // 8) + l_blk
                dst_idx = s_idx * bm_topk + slot_i
                work_entries[dst_idx] = g_blk
                work_keys[dst_idx] = kv
                # Save the 8 BF16 scores directly from ScoresStrip into WorkBlockScores (-inf padded!)
                saved8 = [0xFF80] * 8
                for k in range(8):
                    lp = l_blk * 8 + k
                    if lp < rem_ext:
                        saved8[k] = scores_bf16[s_off + lp]
                work_block_scores[dst_idx] = saved8

    # Merge across live_strips (matching indexer_topk_merge_v41 / indexer_topk_merge_cand_scores_v41)
    if live_strips == 0:
        cand_out = ([-1] * 2048) if candidate_blocks else None
        cand_len = 0 if candidate_blocks else None
        return [-1] * topk, cand_out, cand_len, 0

    merge_keys_arr: list[int] = []
    merge_entries_arr: list[int] = []
    merge_saved8_arr: list[list[int]] = []
    for s_idx in range(live_strips):
        for j in range(bm_topk):
            idx_w = s_idx * bm_topk + j
            ent = work_entries[idx_w]
            if ent >= 0:
                merge_keys_arr.append(work_keys[idx_w])
                merge_entries_arr.append(ent)
                if candidate_blocks:
                    merge_saved8_arr.append(work_block_scores[idx_w])

    n_merge = len(merge_entries_arr)
    pad_merge = ((max(1, n_merge) + 511) // 512) * 512
    padded_mkeys = merge_keys_arr + [0] * (pad_merge - n_merge)
    win_m_slots, _ = _sim_radix_select_threads(padded_mkeys, n_merge, threads=512, topk=bm_topk)

    if not candidate_blocks:
        out = [merge_entries_arr[s] for s in win_m_slots]
        out.extend([-1] * (topk - len(out)))
        return out, None, None, live_strips

    # L20 final merge writes candidate_out, candidate_out_lengths, AND cand_scores_strip
    cand_blks = [merge_entries_arr[s] for s in win_m_slots]
    cand_saved8 = [merge_saved8_arr[s] for s in win_m_slots]
    cand_len = sum(min(8, g_ext - b * 8) for b in cand_blks)
    cand_out = cand_blks + [-1] * (2048 - len(cand_blks))

    # Select top-512 positions strictly from cand_saved8 WITHOUT touching scores_bf16 / KPool!
    cand_flat_keys = [0] * 16384
    cand_flat_pos = [-1] * 16384
    for bi, (blk, sv8) in enumerate(zip(cand_blks, cand_saved8)):
        for k in range(8):
            p = blk * 8 + k
            cand_flat_pos[bi * 8 + k] = p
            if p < g_ext:
                cand_flat_keys[bi * 8 + k] = _bf16_bits_to_key16(sv8[k])
    sel_p, _ = _sim_radix_select_threads(
        cand_flat_keys, len(cand_blks) * 8, threads=512, topk=topk
    )
    out = [cand_flat_pos[s] for s in sel_p]
    out.extend([-1] * (topk - len(out)))
    return out, cand_out, cand_len, live_strips


def _butterfly_max_32_f32(vals32: list[float]) -> float:
    """Exact 8-lane x 4-col FP32 butterfly max tree matching smla4_qk_softmax & 32H extend."""
    assert len(vals32) == 32
    lane_m = [0.0] * 8
    for g in range(8):
        # Thread g holds cols [2*(g//4)*... ] -> 4 values reduced pairwise (0,1), (2,3) then pair
        c0, c1, c2, c3 = (_f32(vals32[g * 4 + j]) for j in range(4))
        lane_m[g] = max(max(c0, c1), max(c2, c3))
    # xor-4, xor-2, xor-1 butterfly across 8 threads
    for xor_mask in (4, 2, 1):
        nxt = [0.0] * 8
        for g in range(8):
            nxt[g] = max(lane_m[g], lane_m[g ^ xor_mask])
        lane_m = nxt
    return lane_m[0]


def _butterfly_sum_32_f32(vals32: list[float]) -> float:
    """Exact 8-lane x 4-col FP32 butterfly sum tree: ((c0+c1)+(c2+c3)) + xor 4, 2, 1."""
    assert len(vals32) == 32
    lane_s = [0.0] * 8
    for g in range(8):
        c0, c1, c2, c3 = (_f32(vals32[g * 4 + j]) for j in range(4))
        lane_s[g] = _f32_add(_f32_add(c0, c1), _f32_add(c2, c3))
    for xor_mask in (4, 2, 1):
        nxt = [0.0] * 8
        for g in range(8):
            nxt[g] = _f32_add(lane_s[g], lane_s[g ^ xor_mask])
        lane_s = nxt
    return lane_s[0]


def _sim_smla_routes_f32(
    *,
    rows: int,
    heads: int = 8,
    head_dim: int = 4,
    segments: int = 3,
    chunks_per_seg: int = 2,
    block_i: int = 32,
    seed: int = 20260804,
) -> dict[str, list[list[list[int]]]]:
    """Simulate 16H split, 32H smla4 decode, 32H extend, and 48+tail extend_tail
    using identical IEEE-754 binary32 butterfly trees and fma(l, b, fmul(L, a)) segment folds."""
    rng = random.Random(seed)
    total_chunks = segments * chunks_per_seg
    log2e = _f32(1.4426950408889634)

    # Generate Q*K^T tile scores (with masked -inf slots at causal/page boundaries), V, and Sinks
    qk_scores = [
        [
            [
                [
                    _f32(float("-inf"))
                    if (ch == total_chunks - 1 and col >= 19 + (r % 7))
                    else _f32(rng.uniform(-2.0, 2.0))
                    for col in range(block_i)
                ]
                for ch in range(total_chunks)
            ]
            for h in range(heads)
        ]
        for r in range(rows)
    ]
    v_vals = [
        [
            [[_round_bf16(rng.uniform(-1.0, 1.0)) for _ in range(head_dim)] for _ in range(block_i)]
            for _ in range(total_chunks)
        ]
        for _ in range(rows)
    ]
    sinks = [_f32(rng.uniform(-1.5, 0.5)) for _ in range(heads)]

    def _run_segment_online(r: int, h: int, seg: int) -> tuple[list[float], float, float]:
        o_acc = [_f32(0.0) for _ in range(head_dim)]
        m_cur = _f32(float("-inf"))
        l_cur = _f32(0.0)
        for c_sub in range(chunks_per_seg):
            ch = seg * chunks_per_seg + c_sub
            sc32 = [_f32_mul(qk_scores[r][h][ch][j], log2e) for j in range(block_i)]
            tile_max = _butterfly_max_32_f32(sc32)
            m_new = max(m_cur, tile_max)
            alpha = _f32(0.0) if m_cur == float("-inf") else _f32(2.0 ** _f32_sub(m_cur, m_new))
            p32 = [
                _f32(0.0)
                if (s == float("-inf") or m_new == float("-inf"))
                else _f32(2.0 ** _f32_sub(s, m_new))
                for s in sc32
            ]
            p_sum = _butterfly_sum_32_f32(p32)
            l_cur = _f32_fma(l_cur, alpha, p_sum)
            for d in range(head_dim):
                pv = _butterfly_sum_32_f32(
                    [_f32_mul(_round_bf16(p32[j]), v_vals[r][ch][j][d]) for j in range(block_i)]
                )
                o_acc[d] = _f32_fma(o_acc[d], alpha, pv)
            m_cur = m_new
        return o_acc, m_cur, l_cur

    def _fold_segments_and_finalize(r: int, h: int) -> list[int]:
        # Both sparse_mla_merge_v41 (split/decode) and extend_body fold segments 0..S-1
        # in order via M_new = max(M, m), a = exp2(M - M_new), b = exp2(m - M_new),
        # L = fma(l, b, fmul(L, a)), O = fma(o, b, fmul(O, a)), then fold sink exp2(sink*log2e - M).
        O = [_f32(0.0) for _ in range(head_dim)]
        M = _f32(float("-inf"))
        L = _f32(0.0)
        for seg in range(segments):
            o_s, m_s, l_s = _run_segment_online(r, h, seg)
            if seg == 0:
                O, M, L = o_s, m_s, l_s
            else:
                M_new = max(M, m_s)
                a = _f32(0.0) if M == float("-inf") else _f32(2.0 ** _f32_sub(M, M_new))
                b = _f32(0.0) if m_s == float("-inf") else _f32(2.0 ** _f32_sub(m_s, M_new))
                L = _f32_fma(l_s, b, _f32_mul(L, a))
                O = [_f32_fma(o_s[d], b, _f32_mul(O[d], a)) for d in range(head_dim)]
                M = M_new
        sink_s = _f32_mul(sinks[h], log2e)
        M_fin = max(M, sink_s)
        a_fin = _f32(0.0) if M == float("-inf") else _f32(2.0 ** _f32_sub(M, M_fin))
        b_sink = _f32(2.0 ** _f32_sub(sink_s, M_fin))
        denom = _f32_fma(_f32(1.0), b_sink, _f32_mul(L, a_fin))
        scale = _f32_div(a_fin, denom)
        return [_f32_to_bf16_bits(_f32_mul(O[d], scale)) for d in range(head_dim)]

    # 1) 16H split: processes 2 head blocks [0..half-1] and [half..heads-1], per segment -> merge
    half_h = heads // 2
    out_split = [[[] for _ in range(heads)] for _ in range(rows)]
    for r in range(rows):
        for hb in (0, half_h):
            for h in range(hb, hb + half_h):
                out_split[r][h] = _fold_segments_and_finalize(r, h)

    # 2) 32H smla4 decode: processes all heads in 1 CTA (4 warps x (heads/4) heads/warp) -> merge
    per_w = heads // 4
    out_decode32 = [[[] for _ in range(heads)] for _ in range(rows)]
    for r in range(rows):
        for warp_id in range(4):
            for h_sub in range(per_w):
                h = warp_id * per_w + h_sub
                out_decode32[r][h] = _fold_segments_and_finalize(r, h)

    # 3) 32H extend: serial segment scan in 1 CTA per row
    out_extend32 = [
        [_fold_segments_and_finalize(r, h) for h in range(heads)] for r in range(rows)
    ]

    # 4) 48 + tail extend_tail (for rows > 48): rows[:48] via extend32, rows[48:] via split/decode32
    wave = min(48, rows)
    tail = rows - wave
    out_tail = list(out_extend32[:wave])
    if tail > 0:
        tail_src = out_split[wave:] if tail <= 6 else out_decode32[wave:]
        out_tail.extend(tail_src)

    return {
        "split16": out_split,
        "decode32": out_decode32,
        "extend32": out_extend32,
        "extend_tail": out_tail,
    }


# ---------------------------------------------------------------------------
# Symbol-Table & AST Extraction Helpers
# ---------------------------------------------------------------------------

_BUILTIN_SYMS = set(dir(builtins)) | {
    "__annotations__",
    "__annotate__",
    "__conditional_annotations__",
    "__class__",
    "__classcell__",
    "__classdict__",
    "__doc__",
    "__file__",
    "__firstlineno__",
    "__name__",
    "__package__",
    "__spec__",
    "__static_attributes__",
}


def _find_undefined_globals(py_path: Path) -> list[str]:
    src = py_path.read_text(encoding="utf-8")
    top = symtable.symtable(src, str(py_path), "exec")
    top_defined = {
        sym.get_name()
        for sym in top.get_symbols()
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace()
    }
    if "import *" in src:
        return []
    missing: set[str] = set()

    def _walk(tbl: symtable.SymbolTable, enclosing_defs: set[str]) -> None:
        local_defs = set(enclosing_defs)
        for sym in tbl.get_symbols():
            if (
                sym.is_assigned()
                or sym.is_imported()
                or sym.is_parameter()
                or sym.is_namespace()
            ):
                local_defs.add(sym.get_name())
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if (
                sym.is_global()
                and sym.is_referenced()
                and not (sym.is_assigned() or sym.is_imported())
            ):
                if (
                    name not in top_defined
                    and name not in local_defs
                    and name not in _BUILTIN_SYMS
                ):
                    missing.add(f"{tbl.get_name()}:{name}")
        for child in tbl.get_children():
            next_defs = enclosing_defs if tbl.get_type() == "class" else local_defs
            _walk(child, next_defs)

    _walk(top, top_defined)
    return sorted(missing)


def _exec_ast_defs(
    py_path: Path,
    func_names: set[str],
    extra_ns: dict[str, object],
    *,
    class_methods: dict[str, set[str]] | None = None,
) -> dict[str, object]:
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in func_names:
            selected.append(node)
        elif (
            class_methods
            and isinstance(node, ast.ClassDef)
            and node.name in class_methods
        ):
            want = class_methods[node.name]
            body = [
                item
                for item in node.body
                if (isinstance(item, ast.FunctionDef) and item.name in want)
                or isinstance(item, (ast.Assign, ast.AnnAssign))
            ]
            selected.append(
                ast.ClassDef(
                    name=node.name,
                    bases=[],
                    keywords=[],
                    body=body,
                    decorator_list=[],
                    type_params=[],
                )
            )
    mod_ast = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns: dict[str, object] = {"os": os, **extra_ns}
    exec(compile(mod_ast, str(py_path), "exec"), ns)
    return ns


# ===========================================================================
# Main Test Suite
# ===========================================================================


class TestV080Kernels(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Static Build Gates: py_compile, symtable, lazy imports, default=0
    # ------------------------------------------------------------------
    def test_owned_files_compile_symtable_lazy_import_and_prompt_agnostic(self) -> None:
        all_files = (*OWNED_KERNEL_FILES, Path(__file__).resolve())
        forbidden_prompt_tokens = (
            "site_a_prompt",
            "site_b_prompt",
            "tool_call_magic",
            "hardcoded_prompt",
        )
        for p in all_files:
            self.assertTrue(p.is_file(), f"Missing owned file: {p}")
            py_compile.compile(str(p), doraise=True)
            bad_globals = _find_undefined_globals(p)
            self.assertEqual(
                bad_globals, [], f"Undefined global symbols in {p}: {bad_globals}"
            )
            if p != Path(__file__).resolve():
                low = p.read_text(encoding="utf-8").lower()
                for tok in forbidden_prompt_tokens:
                    self.assertNotIn(tok, low, f"Non-agnostic token {tok!r} in {p}")

        # Verify importing spark_ds41_trellismx & short_indexer_skip_hook never imports torch/numpy
        saved = {
            k: sys.modules.pop(k, None)
            for k in list(sys.modules)
            if k in ("torch", "numpy") or k.startswith("spark_ds41_trellismx")
        }
        try:
            pkg = importlib.import_module("spark_ds41_trellismx")
            sih = importlib.import_module("spark_ds41_trellismx.short_indexer_skip_hook")
            self.assertNotIn("torch", sys.modules)
            self.assertNotIn("numpy", sys.modules)
            self.assertTrue(hasattr(pkg, "install_short_indexer_skip_hook"))
            self.assertFalse(sih._v071_eager_diag_enabled())
        finally:
            for k in [m for m in sys.modules if m.startswith("spark_ds41_trellismx")]:
                sys.modules.pop(k, None)
            for k, v in saved.items():
                if v is not None:
                    sys.modules[k] = v

        # Verify all new v0.7.1 + v0.8.0 kernel switches default strictly to False (0)
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("SPARK_V071_", "SPARK_V080_"))
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            mhc_ns = _exec_ast_defs(
                V070_UPSTREAM_DIR / "mhc.py",
                {"_v080_mhc_persist_enabled", "_v080_mhc_decode_enabled"},
                {},
            )
            idx_ns = _exec_ast_defs(
                V070_UPSTREAM_DIR / "indexer.py",
                {"_v080_index_strip_v2_enabled"},
                {},
            )
            wqa_ns = _exec_ast_defs(
                V070_UPSTREAM_DIR / "fused_wqa_wkv.py",
                {"_v071_eager_diag_enabled"},
                {},
            )
            fc2_ns = _exec_ast_defs(
                V070_UPSTREAM_DIR / "grouped_fc2_grid376.py",
                {"_v080_fc2_cs_enabled"},
                {},
            )
            hm_ns = _exec_ast_defs(
                TRELLISMX_DIR / "hybrid_moe.py",
                {"_v070_flag", "_v080_fc2_cs_enabled"},
                {},
            )
            smla_ns = _exec_ast_defs(
                V080_UPSTREAM_DIR / "sparse_mla.py",
                {"_v080_flag", "_v080_smla32_enabled", "_v080_smla_tail_enabled"},
                {},
            )
            self.assertFalse(mhc_ns["_v080_mhc_persist_enabled"]())  # type: ignore[operator]
            self.assertFalse(mhc_ns["_v080_mhc_decode_enabled"]())  # type: ignore[operator]
            self.assertFalse(idx_ns["_v080_index_strip_v2_enabled"]())  # type: ignore[operator]
            self.assertFalse(wqa_ns["_v071_eager_diag_enabled"]())  # type: ignore[operator]
            self.assertFalse(fc2_ns["_v080_fc2_cs_enabled"]())  # type: ignore[operator]
            self.assertFalse(hm_ns["_v080_fc2_cs_enabled"]())  # type: ignore[operator]
            self.assertFalse(smla_ns["_v080_smla32_enabled"]())  # type: ignore[operator]
            self.assertFalse(smla_ns["_v080_smla_tail_enabled"]())  # type: ignore[operator]

    # ------------------------------------------------------------------
    # 2. v0.7.1: Inline forward_mqa Short-Indexer Parity, TP Split & Eager Diag
    # ------------------------------------------------------------------
    def test_v071_short_indexer_inline_mqa_tp_split_sp_full_and_eager_diag(self) -> None:
        import spark_ds41_trellismx.short_indexer_skip_hook as sih

        # 2a) Verify forward_mqa in fused_wqa_wkv.py routes through self._run_indexer(...)
        wqa_src = (V070_UPSTREAM_DIR / "fused_wqa_wkv.py").read_text(encoding="utf-8")
        wqa_tree = ast.parse(wqa_src)
        attn_cls = next(
            n
            for n in wqa_tree.body
            if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4Attention"
        )
        fmqa_fn = next(
            n
            for n in attn_cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "forward_mqa"
        )
        fmqa_calls = [
            c.func.attr
            for c in ast.walk(fmqa_fn)
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
        ]
        self.assertIn("_run_indexer", fmqa_calls)
        self.assertNotIn(
            "_index_chunk",
            fmqa_calls,
            "forward_mqa must delegate indexer selection to _run_indexer so short_indexer_skip_hook intercepts inline MQA",
        )

        # 2b) Test unsplit, TP-split (rows=28 >= 24), sp_full, ratio=2, capturing, & SPARK_V071_EAGER_DIAG
        fake_torch = _make_fake_torch(sms=48, capturing=False)
        dev = _FakeDevice("cuda", 0)
        sih._IOTA_CACHE.clear()
        sih._NEG_ONE_CACHE.clear()
        sih.reset_short_indexer_skip_stats()

        class _FakeSplit:
            def __init__(self, start: int, real_rows: int, local_rows: int) -> None:
                self.start = start
                self.real_rows = real_rows
                self.local_rows = local_rows
                self.gather_calls = 0

            def gather(self, t):
                self.gather_calls += 1
                return t

        class _AttnHarness:
            compress_ratio = 2
            layer_id = 20
            candidate_source_layer = 20
            indexer = types.SimpleNamespace(
                k_cache=types.SimpleNamespace(prefix="idx_l20")
            )

            def __init__(self, rows: int, max_seq: int, lengths_list: list[int]) -> None:
                self._max_seq = max_seq
                self._lengths = _SliceTensor(
                    (rows,),
                    dtype=_DT_I32,
                    device=dev,
                    rows_data=[[v] for v in lengths_list],
                )
                self.topk_indices_buffer = _SliceTensor(
                    (rows, 512),
                    dtype=_DT_I32,
                    device=dev,
                    rows_data=[[-99] * 512 for _ in range(rows)],
                )
                self._candidates = _SliceTensor(
                    (rows, 2048),
                    dtype=_DT_I32,
                    device=dev,
                    rows_data=[[-99] * 2048 for _ in range(rows)],
                )
                self._candidate_lens = _SliceTensor(
                    (rows,),
                    dtype=_DT_I32,
                    device=dev,
                    rows_data=[[-99] for _ in range(rows)],
                )
                self.orig_calls = 0
                self.last_orig_kwargs: dict[str, object] = {}

            def _query_metadata(self, _entry):
                return types.SimpleNamespace(
                    max_seq_len=self._max_seq, cache_lengths=self._lengths
                )

            def _run_indexer(
                self,
                mode,
                rows,
                decode_rows,
                device,
                metadata,
                index_query,
                pad_mask,
                pending_aux,
                issue_pending_aux,
                **kwargs,
            ):
                self.orig_calls += 1
                self.last_orig_kwargs = dict(kwargs)
                issue_pending_aux()
                return ("orig_path", None, pending_aux)

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.dict(
                os.environ,
                {"SPARK_SHORT_INDEXER_SKIP": "1", "SPARK_V071_EAGER_DIAG": "0"},
            ),
        ):
            self.assertTrue(sih.install_short_indexer_skip_hook(_AttnHarness))

            # Case 1: TP-split active (rows=28 >= 24) at max_seq=1024, ratio=2 -> cdiv(1024,2)=512 <= 512!
            # P0-1: Must bypass GPU scoring for local slice [14:28] while preserving the
            # exact split.gather collective in lockstep across TP ranks!
            lens_28 = [(i * 7 + 3) % 500 + 1 for i in range(28)]
            h_split = _AttnHarness(28, max_seq=1024, lengths_list=lens_28)

            class _PeerSplit(_FakeSplit):
                def gather(self, local_t):
                    self.gather_calls += 1
                    # Simulate peer rank 0 contributing rows [0:14] + this rank 1 contributing [14:28]
                    peer_rows = [
                        list(range(lens_28[r])) + [-1] * (512 - lens_28[r])
                        for r in range(14)
                    ]
                    return _SliceTensor(
                        (28, 512),
                        dtype=_DT_I32,
                        device=dev,
                        rows_data=peer_rows + [list(r) for r in local_t.data],
                    )

            split_obj = _PeerSplit(start=14, real_rows=14, local_rows=14)
            aux_issued = [0]
            aux_marker = object()
            res = h_split._run_indexer(
                "decode",
                28,
                28,
                dev,
                {"idx_l20": object()},
                ("iq", "qs", "iw", split_obj, None),
                None,
                aux_marker,
                lambda: aux_issued.__setitem__(0, aux_issued[0] + 1),
            )
            self.assertEqual(res, (None, None, aux_marker))
            self.assertEqual(h_split.orig_calls, 0)
            self.assertEqual(split_obj.gather_calls, 1)
            self.assertEqual(aux_issued[0], 1)
            for r_i, l_val in enumerate(lens_28):
                expected_idx = list(range(l_val)) + [-1] * (512 - l_val)
                self.assertEqual(h_split.topk_indices_buffer.data[r_i], expected_idx)
            # Rank 1 owns L20 candidates [14:28]; rows [0:14] stay local to rank 0!
            for r_i in range(14, 28):
                l_val = lens_28[r_i]
                n_blk = (l_val + 7) // 8
                expected_cands = list(range(n_blk)) + [-1] * (2048 - n_blk)
                self.assertEqual(h_split._candidates.data[r_i], expected_cands)
                self.assertEqual(h_split._candidate_lens.data[r_i][0], l_val)

            st = sih.get_short_indexer_skip_stats()
            self.assertEqual(st.bypass_calls, 1)
            self.assertEqual(st.split_bypass_calls, 1)
            self.assertEqual(st.eager_diag_events, 0)
            self.assertIsNone(st.last_diag)

            # Case 2: sp_full=True (local_start=4, local_real=4 of 8 rows) with SPARK_V071_EAGER_DIAG=1
            with mock.patch.dict(os.environ, {"SPARK_V071_EAGER_DIAG": "1"}):
                h_sp = _AttnHarness(8, max_seq=64, lengths_list=[2, 4, 6, 8, 9, 17, 1, 0])
                res_sp = h_sp._run_indexer(
                    "extend",
                    8,
                    0,
                    dev,
                    {"idx_l20": object()},
                    ("iq", "qs", "iw", split_obj, None),
                    None,
                    None,
                    lambda: None,
                    sp_full=True,
                    local_start=4,
                    local_real=4,
                )
                self.assertEqual(res_sp, (None, None, None))
                self.assertEqual(h_sp.orig_calls, 0)
                # Rows 0..3 untouched (-99); rows 4..7 filled with exact iota!
                for r_untouched in range(4):
                    self.assertEqual(h_sp.topk_indices_buffer.data[r_untouched][0], -99)
                for r_local, l_val in zip(range(4, 8), [9, 17, 1, 0]):
                    self.assertEqual(
                        h_sp.topk_indices_buffer.data[r_local][:20],
                        list(range(l_val)) + [-1] * (20 - l_val),
                    )
                self.assertEqual(st.sp_full_bypass_calls, 1)
                self.assertEqual(st.eager_diag_events, 1)
                assert st.last_diag is not None
                self.assertTrue(st.last_diag["bypassed"])
                self.assertEqual(st.last_diag["bypass_kind"], "sp_full")

                # Case 3: max_seq=1025 at ratio=2 -> cdiv(1025,2)=513 > 512 -> passthrough!
                h_long = _AttnHarness(4, max_seq=1025, lengths_list=[10, 10, 10, 10])
                res_long = h_long._run_indexer(
                    "extend",
                    4,
                    0,
                    dev,
                    {"idx_l20": object()},
                    ("iq", "qs", "iw", None, None),
                    None,
                    None,
                    lambda: None,
                )
                self.assertEqual(res_long[0], "orig_path")
                self.assertEqual(h_long.orig_calls, 1)
                self.assertFalse(st.last_diag["bypassed"])

        # 2c) Test fused_wqa_wkv._record_v071_eager_diag zero-sync counters
        wqa_diag_ns = _exec_ast_defs(
            V070_UPSTREAM_DIR / "fused_wqa_wkv.py",
            {
                "_v071_eager_diag_enabled",
                "get_v071_eager_diag_stats",
                "reset_v071_eager_diag_stats",
                "_record_v071_eager_diag",
            },
            {"torch": fake_torch, "dataclass": __import__("dataclasses").dataclass},
            class_methods={"V071EagerDiagStats": set()},
        )
        wqa_diag_ns["_V071_EAGER_DIAG_STATS"] = wqa_diag_ns["V071EagerDiagStats"]()  # type: ignore[operator]
        dummy_attn = types.SimpleNamespace(
            layer_id=8,
            indexer=types.SimpleNamespace(k_cache=types.SimpleNamespace(prefix="k8")),
            _query_metadata=lambda m: m,
        )
        wqa_diag_ns["_record_v071_eager_diag"](  # type: ignore[operator]
            dummy_attn,
            entry="forward_mqa",
            mode="decode",
            rows=36,
            decode_rows=36,
            swa=types.SimpleNamespace(is_decode=True),
            metadata={"k8": types.SimpleNamespace(max_seq_len=36)},
            index_query=("iq", "qs", "iw", object(), None),
            sp_full=False,
        )
        dstats = wqa_diag_ns["get_v071_eager_diag_stats"]()  # type: ignore[operator]
        self.assertEqual(dstats.eager_calls, 1)
        self.assertEqual(dstats.decode_mode_calls, 1)
        self.assertEqual(dstats.inline_mqa_calls, 1)
        self.assertEqual(dstats.tp_index_split_calls, 1)
        self.assertEqual(dstats.last_record["rows"], 36)
        self.assertTrue(dstats.last_record["split_active"])

    # ------------------------------------------------------------------
    # 3. K1 (mhc.py): 260 KiB L2 Ring, Occupancy Safety & 0-ULP Parity
    # ------------------------------------------------------------------
    def test_k1_mhc_260kib_ring_occupancy_barriers_and_0ulp_parity(self) -> None:
        mhc_path = V070_UPSTREAM_DIR / "mhc.py"
        mhc_src = mhc_path.read_text(encoding="utf-8")

        # 3a) Exact 260 KiB (266,240 B) ring geometry verification for hidden=5120
        ok_torch = _make_fake_torch(sms=48)
        mhc_ns = _exec_ast_defs(
            mhc_path,
            {
                "compute_v080_mhc_ring_geometry",
                "_v080_mhc_ring_buffers",
                "_v080_mhc_coop_ctrl",
                "_v080_roce_spec_key",
                "_v080_tp_world_size_active",
                "_negotiate_v080_mhc_tp_unanimity",
                "_verify_v080_mhc_coop_proof_tag",
                "_probe_v080_mhc_persist_ready",
                "_probe_v080_mhc_decode_ready",
            },
            {
                "BLOCK_H": 128,
                "BLOCK_M": 16,
                "MULT": 4,
                "N_STREAMS": 4,
                "MIXES": 24,
                "_V080_COOP_PROOF_MAGIC": 0xC009A57A,
                "_V080_MHC_RING_SLOTS": 4,
                "_V080_MHC_SINKHORN_CTAS": 8,
                "_V080_MHC_RING_SLABS": {},
                "_V080_MHC_COOP_CTRL": {},
                "_V080_MHC_PERSIST_READY": {},
                "_V080_MHC_DECODE_READY": {},
                "DirectRoceSpec": object,
                "get_tensor_model_parallel_world_size": lambda: 1,
                "_normalize_device": lambda d: (
                    d if isinstance(d, _FakeDevice) else _FakeDevice("cuda", 0)
                ),
                "_device_sm_count": lambda d: mhc_ns["torch"].cuda.get_device_properties(
                    d
                ).multi_processor_count,
                "scale_words": lambda h: (h + 127) // 128,
                "torch": ok_torch,
                "logger": types.SimpleNamespace(
                    warning=lambda *a, **k: None, debug=lambda *a, **k: None
                ),
            },
        )
        geom = mhc_ns["compute_v080_mhc_ring_geometry"](5120)  # type: ignore[operator]
        self.assertEqual(geom["splits"], 40)
        self.assertEqual(geom["ring_slots"], 4)
        self.assertEqual(geom["block_m"], 16)
        self.assertEqual(geom["p_slot_bytes"], 16 * 40 * 24 * 4)  # 61,440 B (60 KiB)
        self.assertEqual(geom["s_slot_bytes"], 16 * 40 * 4)       # 2,560 B (2.5 KiB)
        self.assertEqual(geom["q_slot_bytes"], 16 * 40 * 4)       # 2,560 B (2.5 KiB)
        self.assertEqual(geom["slot_bytes"], 66_560)
        self.assertEqual(geom["ring_bytes"], 266_240)
        self.assertEqual(geom["ring_bytes"], 260 * 1024)
        self.assertEqual(geom["total_ctas"], 48)

        # 3b) Occupancy-proven cooperative readiness probes:
        #     - <48 SMs (e.g. 40 SMs) MUST return False immediately without launching!
        low_sm_torch = _make_fake_torch(sms=40)
        mhc_ns["torch"] = low_sm_torch
        probe_launches = [0]

        def _should_not_run(*_a, **_kw):
            probe_launches[0] += 1

        mhc_ns["_mhc_persist_coop"] = lambda *_a, **_k: _should_not_run
        mhc_ns["_mhc_decode_coop"] = lambda *_a, **_k: _should_not_run
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                _FakeDevice("cuda", 0), 5120, 1e-6, 1e-12, 20
            )
        )
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_decode_ready"](  # type: ignore[operator]
                _FakeDevice("cuda", 0), 5120, 1e-6, 1e-12, 20, None
            )
        )
        self.assertEqual(
            probe_launches[0],
            0,
            "Cooperative kernel must NEVER launch on a GPU with < 48 SMs!",
        )

        #     - 48 SMs where cooperative interceptor did NOT stamp 0xC009 tag -> returns False!
        ok_sm_torch = _make_fake_torch(sms=48)
        mhc_ns["torch"] = ok_sm_torch
        mhc_ns["_V080_MHC_PERSIST_READY"].clear()  # type: ignore[attr-defined]
        mhc_ns["_mhc_persist_coop"] = lambda *_a, **_k: (lambda *_ka: None)
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                _FakeDevice("cuda", 0), 5120, 1e-6, 1e-12, 20
            )
        )

        #     - 48 SMs where bypassed non-coop launch stamps only gridDim ((0xC009 << 16) | 48) -> False!
        mhc_ns["_V080_MHC_PERSIST_READY"].clear()  # type: ignore[attr-defined]

        def _grid_only_persist_kern(*kargs):
            kargs[-5].data[2][0] = (0xC009 << 16) | 48

        mhc_ns["_mhc_persist_coop"] = lambda *_a, **_k: _grid_only_persist_kern
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                _FakeDevice("cuda", 0), 5120, 1e-6, 1e-12, 20
            )
        )

        #     - 48 SMs where occupancy-verified cooperative launcher stamps full 64-bit proof -> True!
        mhc_ns["_V080_MHC_PERSIST_READY"].clear()  # type: ignore[attr-defined]

        def _stamping_persist_kern(*kargs):
            ctrl_t = kargs[-5]
            probe_only = kargs[-1]
            self.assertEqual(probe_only, 1)
            ctrl_t.data[2][0] = (0xC009A57A << 32) | (48 << 16) | 48

        mhc_ns["_mhc_persist_coop"] = lambda *_a, **_k: _stamping_persist_kern
        self.assertTrue(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                _FakeDevice("cuda", 0), 5120, 1e-6, 1e-12, 20
            )
        )

        # 3c) Verify cooperative C++/TileLang contracts:
        #     - occupancy check + cudaLaunchCooperativeKernel
        #     - 64-bit barrier counter (2^32 % 48 == 16 != 0!)
        #     - generation-tagged ring slots
        #     - T.sync_threads() before in-place R_out writes
        #     - no per-sublayer cudaCtxResetPersistingL2Cache() when _ACTIVE_L2_PERSIST_STREAM is held
        self.assertEqual((1 << 32) % 48, 16)
        self.assertIn("cudaOccupancyMaxActiveBlocksPerMultiprocessor", mhc_src)
        self.assertIn("cudaLaunchCooperativeKernel", mhc_src)
        self.assertIn("tl_mhc_coop_grid_barrier_u64", mhc_src)
        self.assertIn("unsigned long long", mhc_src)
        self.assertIn("tl_mhc_publish_slot_gen", mhc_src)
        self.assertIn("tl_mhc_verify_slot_gen", mhc_src)
        self.assertIn("def mhc_persistent_coop_v080(", mhc_src)
        self.assertIn("def mhc_decode_coop_v080(", mhc_src)
        self.assertIn("def mhc_decode_roce_coop_v080(", mhc_src)

        persist_block = mhc_src[
            mhc_src.index("def mhc_persistent_coop_v080(") : mhc_src.index("def mhc_decode_coop_v080(")
        ]
        # Every R_out[...] write in mhc_persistent_coop_v080 occurs strictly after T.sync_threads()
        # following the R[...] reads for that row tile!
        r_read_pos = persist_block.index("= R[")
        rout_write_pos = persist_block.index("R_out[")
        sync_between = persist_block[r_read_pos:rout_write_pos]
        self.assertIn("T.sync_threads()", sync_between)

        # Verify persistent prefill call site respects active l2_persist_scope / L2_ONCE
        # without per-sublayer cudaCtxResetPersistingL2Cache() thrash!
        persist_call_region = mhc_src[
            mhc_src.index("_probe_v080_mhc_persist_ready(\n                dev,")
            - 120 : mhc_src.index(
                "proj_c = _project_chunk(hidden, world, bands, mode)\n        fin_c = _finalize_prefill("
            )
        ]
        self.assertIn("_L2_PERSIST_SCOPE_DEPTH.get(dev_idx, 0) == 0", persist_call_region)
        self.assertIn("not _l2_once_enabled()", persist_call_region)
        self.assertNotIn("cudaCtxResetPersistingL2Cache", persist_call_region)

        # 3d) Pure-Python IEEE-754 0-ULP equivalence across 5 ring tiles (72 rows, wrapping 4-slot ring)
        #     and decode M=17 across post_pre, pre, and broadcast modes!
        for mode in ("post_pre", "pre", "broadcast"):
            for rows in (72, 17):
                ref_out, ring_out = _sim_mhc_two_pass_vs_persistent_ring(
                    rows=rows, splits=4, block_h=8, mode=mode, seed=20260801 + rows
                )
                self.assertEqual(
                    ring_out[0],
                    ref_out[0],
                    f"K1 R_out 0-ULP mismatch for mode={mode}, rows={rows}",
                )
                self.assertEqual(
                    ring_out[1],
                    ref_out[1],
                    f"K1 X_fp8 0-ULP mismatch for mode={mode}, rows={rows}",
                )
                self.assertEqual(
                    ring_out[2],
                    ref_out[2],
                    f"K1 X_scale 0-ULP mismatch for mode={mode}, rows={rows}",
                )
                self.assertEqual(
                    ring_out[3],
                    ref_out[3],
                    f"K1 H_post 0-ULP mismatch for mode={mode}, rows={rows}",
                )

    # ------------------------------------------------------------------
    # 4. K2 (indexer.py): 128-Thread Persistent Strip v2 & L20 Zero-Rescore
    # ------------------------------------------------------------------
    def test_k2_index_strip_v2_128t_radix_active_cap_and_l20_zero_rescore(self) -> None:
        idx_path = V070_UPSTREAM_DIR / "indexer.py"
        idx_src = idx_path.read_text(encoding="utf-8")

        self.assertIn("def indexer_strip_persistent_v2_v41(", idx_src)
        self.assertIn("def indexer_strip_select_v2_v41(", idx_src)
        self.assertIn("def indexer_topk_merge_cand_scores_v41(", idx_src)
        self.assertIn("__tl_suffix_counts_128", idx_src)
        self.assertIn("__tl_radix_select_128", idx_src)
        self.assertIn("tl_idx_coop_grid_barrier_u64", idx_src)
        self.assertIn("cudaOccupancyMaxActiveBlocksPerMultiprocessor", idx_src)

        # 4a) 128-thread vs 512-thread radix select bit-identity under extreme ties, -inf, & NaN
        rng = random.Random(20260802)
        for max_keys, n_active, topk in (
            (1024, 913, 512),
            (8192, 6500, 2048),
            (16384, 16384, 512),
            (1024, 300, 512),
        ):
            # Construct adversarial distribution: massive multi-hundred ties + -inf (0x007F) + NaN (0xFFC0)
            tie_pool = [0x007F, 0x3E80, 0x8000, 0xBF80, 0xC000, 0xFFC0]
            keys = [
                tie_pool[i % len(tie_pool)] if (i % 3 != 0) else rng.randint(0x3F00, 0x3F04)
                for i in range(max_keys)
            ]
            idx_512, key_512 = _sim_radix_select_threads(
                keys, n_active, threads=512, topk=topk
            )
            idx_128, key_128 = _sim_radix_select_threads(
                keys, n_active, threads=128, topk=topk
            )
            self.assertEqual(idx_128, idx_512)
            self.assertEqual(key_128, key_512)

        # 4b) End-to-end 0-ULP equivalence of K2 128-thread Strip v2 (with Active[0] cap
        #     and L20 saved 8-BF16 zero-rescore merge) vs 512-thread monolithic BlockMax!
        width = 131072  # 4 x 32,768 strips
        palette = [0x0000, 0x3F80, 0x4000, 0x4120, 0xBF80, 0xC200, 0xFF80, 0x4248]
        scores = [
            palette[i % len(palette)]
            if (i % 5 == 0)
            else rng.choice([0xBF80, 0xC100, rng.randint(0x3A00, 0x4300)])
            for i in range(width)
        ]
        # Force -64.0 (0xC280) around strip boundaries & Active[0] cap boundaries
        for center in (32767, 32768, 40004, 65535, 65540, 98304):
            for p in range(max(0, center - 16), min(width, center + 16)):
                scores[p] = 0xC280

        for length, active_cap, expected_strips in (
            (131072, 0, 0),
            (131072, 19, 1),
            (131072, 32768, 1),
            (131072, 40005, 2),
            (98305, 65540, 3),
            (131072, 131072, 4),
        ):
            ref_d, _, _ = _sim_indexer_monolithic_512t(
                scores, length, active_cap, width=width, topk=512, candidate_blocks=False
            )
            got_d, _, _, s_exec_d = _sim_indexer_v080_strip_v2_128t(
                scores, length, active_cap, width=width, topk=512, candidate_blocks=False
            )
            self.assertEqual(s_exec_d, expected_strips)
            self.assertEqual(
                got_d,
                ref_d,
                f"K2 dense 0-ULP mismatch at length={length}, active={active_cap}",
            )

            ref_co, ref_cb, ref_cl = _sim_indexer_monolithic_512t(
                scores, length, active_cap, width=width, topk=512, candidate_blocks=True
            )
            got_co, got_cb, got_cl, s_exec_c = _sim_indexer_v080_strip_v2_128t(
                scores, length, active_cap, width=width, topk=512, candidate_blocks=True
            )
            self.assertEqual(s_exec_c, expected_strips)
            self.assertEqual(
                got_cb,
                ref_cb,
                f"K2 L20 candidate_out mismatch at length={length}, active={active_cap}",
            )
            self.assertEqual(
                got_cl,
                ref_cl,
                f"K2 L20 candidate_out_lengths mismatch at length={length}, active={active_cap}",
            )
            self.assertEqual(
                got_co,
                ref_co,
                f"K2 L20 zero-rescore final top-512 mismatch at length={length}, active={active_cap}",
            )

        # 4c) AST-extract IndexerV41Plan.scratch_specs & IndexerV41Plan.run:
        #     Verify SPARK_V080_INDEX_STRIP_V2=1 skips _strip_cand_score completely on L20!
        fake_torch = _make_fake_torch(sms=48)
        idx_ns = _exec_ast_defs(
            idx_path,
            {
                "_v070_index_strip_enabled",
                "_v080_index_strip_v2_enabled",
                "_take",
            },
            {
                "torch": fake_torch,
                "page_bytes": lambda ps: ps * 132,
                "_V070_STRIP_WIDTH": 32768,
                "_BLOCKMAX_BLOCK": 32,
                "_BLOCKMAX_MIN_ROWS": 97,
                "_BLOCKMAX_DECODE_MIN_ROWS": 6,
                "_BLOCKMAX_DECODE_MIN_CELLS": 4_194_304,
                "_BLOCKMAX_SMALL_MAX_ROWS": 32,
                "_DECODE_SCORE_MAX_ROWS": 96,
                "_LONG_SEGMENT_ENTRIES": 16384,
                "_LONG_TOPK_MAX": 2048,
                "CANDIDATE_BLOCKS": 2048,
                "CANDIDATE_BLOCK": 8,
                "_probe_v080_strip_coop_ready": lambda *a, **k: True,
                "_get_v080_strip_coop_ctrl": lambda dev: _SliceTensor((4,), dtype=_DT_I64),
            },
            class_methods={
                "IndexerV41Plan": {
                    "_gather_from_blocks",
                    "_use_blockmax",
                    "_use_index_strip_v2",
                    "_use_index_strip",
                    "_should_use_blockmax",
                    "scratch_specs",
                    "peak_scratch_specs",
                    "run",
                }
            },
        )
        PlanCls = idx_ns["IndexerV41Plan"]

        with mock.patch.dict(
            os.environ,
            {"SPARK_V070_INDEX_STRIP": "0", "SPARK_V080_INDEX_STRIP_V2": "1"},
        ):
            self.assertTrue(
                PlanCls._use_index_strip_v2(524288, 64, 512, False, True)  # type: ignore[attr-defined]
            )
            self.assertTrue(
                PlanCls._use_index_strip(524288, 64, 512, False, True)  # type: ignore[attr-defined]
            )

        class _StubSelect:
            def __init__(self) -> None:
                self.calls = 0

            def scratch_specs(self, _rows: int):
                return (((1024,), _DT_U8),)

            def run(self, *_a, **_kw):
                self.calls += 1

        plan = PlanCls()  # type: ignore[operator]
        plan.width = 524288
        plan.page_size = 64
        plan.topk = 512
        plan._blockmax = True
        plan._index_strip = True
        plan._index_strip_v2 = True
        plan._num_strips = 16
        plan._strip_sub_rows = 24
        plan._bm_topk = 2048
        plan._bm_group = 8
        merge_calls: list[int] = []
        plan._strip_merge_levels = [
            (lambda *a: merge_calls.append(len(a)), 16, 4),
            (lambda *a: merge_calls.append(len(a)), 4, 1),
        ]
        plan.select_blocks = _StubSelect()
        plan._strip_cand_select = _StubSelect()
        plan.select = _StubSelect()
        plan._fast_prefill_score = None
        persist_calls = [0]
        rescore_calls = [0]
        plan._strip_persist_v2 = lambda *a: persist_calls.__setitem__(0, persist_calls[0] + 1)
        plan._strip_cand_score = lambda *a: rescore_calls.__setitem__(0, rescore_calls[0] + 1)
        plan._strip_cand_score_decode = lambda *a: rescore_calls.__setitem__(0, rescore_calls[0] + 1)

        peak_bytes = max(
            sum(_prod(sh) * dt.itemsize for sh, dt in sp)
            for sp in plan.peak_scratch_specs(128)
        )
        # Even with saved 8-BF16 block score ping-pong buffers, L20 524K scratch is < 25 MiB (vs >260 MiB monolithic)!
        self.assertLess(peak_bytes, 25 * 1024 * 1024)

        rows = 16
        plan.run(
            _SliceTensor((rows, 64, 32), dtype=_DT_U8),
            _SliceTensor((rows, 64, 4), dtype=_DT_U8),
            _SliceTensor((rows, 64), dtype=_DT_BF16),
            _SliceTensor((8, 64 * 132), dtype=_DT_U8),
            _SliceTensor((rows, 8192), dtype=_DT_I32),
            _SliceTensor((rows,), dtype=_DT_I32),
            _SliceTensor((1,), dtype=_DT_I32),
            out=_SliceTensor((rows, 512), dtype=_DT_I32),
            candidate_out=_SliceTensor((rows, 2048), dtype=_DT_I32),
            candidate_out_lengths=_SliceTensor((rows,), dtype=_DT_I32),
        )
        self.assertEqual(persist_calls[0], 1, "Single persistent strip v2 launch expected")
        self.assertEqual(
            rescore_calls[0],
            0,
            "L20 _strip_cand_score MUST NOT run when SPARK_V080_INDEX_STRIP_V2=1!",
        )
        self.assertEqual(plan._strip_cand_select.calls, 1)
        self.assertEqual(merge_calls, [8, 9])

    # ------------------------------------------------------------------
    # 5. K3 (grouped_fc2_grid376.py, hybrid_moe.py, p8_direct_roce.py): FC2_CS
    # ------------------------------------------------------------------
    def test_k3_fc2_cs_streaming_stores_cache_isolation_and_pdl_safety(self) -> None:
        fc2_src = (V070_UPSTREAM_DIR / "grouped_fc2_grid376.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};", fc2_src)
        self.assertIn("st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};", fc2_src)
        self.assertIn("self.p8_fc2_cs = bool(_v080_fc2_cs_enabled())", fc2_src)

        # Verify BOTH P8CoupledPrefillFC2Kernel (M256/N64 + M128/M64 FP16 & FP32)
        # AND _P8ColdM16FromM64FC2Kernel (_run_task & _run_task_strip) wire self.p8_fc2_cs!
        self.assertGreaterEqual(fc2_src.count("_p8_fc2_st_global_cs_v4_u32("), 4)
        self.assertGreaterEqual(fc2_src.count("_p8_fc2_st_global_cs_v4_f32("), 3)
        cold_cls_src = fc2_src[fc2_src.index("class _P8ColdM16FromM64FC2Kernel(") :]
        self.assertIn("def _run_task(", cold_cls_src)
        self.assertIn("def _run_task_strip(", cold_cls_src)
        self.assertIn(
            'if cutlass.const_expr(bool(getattr(self, "p8_fc2_cs", False))):',
            cold_cls_src,
        )
        self.assertIn("super()._run_task(", cold_cls_src)

        # Verify hybrid_moe._sync_b12x_fc2_cs_compile_version isolates b12x KernelCompileSpec caches!
        hm_ns = _exec_ast_defs(
            TRELLISMX_DIR / "hybrid_moe.py",
            {"_v070_flag", "_v080_fc2_cs_enabled", "_sync_b12x_fc2_cs_compile_version"},
            {
                "sys": sys,
                "_BASE_P8_NATIVE_COMPILE_VERSION": {},
                "_V080_FC2_CS_COMPILE_VERSION_OFFSET": 10000,
            },
        )
        fake_p8_nk = types.ModuleType("b12x.moe._shared.p8.p8_native_kernel")
        fake_p8_nk.P8_NATIVE_COMPILE_VERSION = 42  # type: ignore[attr-defined]
        sync_fn = hm_ns["_sync_b12x_fc2_cs_compile_version"]
        with mock.patch.dict(
            sys.modules, {"b12x.moe._shared.p8.p8_native_kernel": fake_p8_nk}
        ):
            with mock.patch.dict(os.environ, {"SPARK_V080_FC2_CS": "0"}):
                cs_on = sync_fn()  # type: ignore[operator]
                self.assertFalse(cs_on)
                self.assertEqual(fake_p8_nk.P8_NATIVE_COMPILE_VERSION, 42)
            with mock.patch.dict(os.environ, {"SPARK_V080_FC2_CS": "1"}):
                cs_on = sync_fn()  # type: ignore[operator]
                self.assertTrue(cs_on)
                self.assertEqual(fake_p8_nk.P8_NATIVE_COMPILE_VERSION, 10042)
                # Idempotent on repeated calls while SPARK_V080_FC2_CS=1
                sync_fn()  # type: ignore[operator]
                self.assertEqual(fake_p8_nk.P8_NATIVE_COMPILE_VERSION, 10042)
            with mock.patch.dict(os.environ, {"SPARK_V080_FC2_CS": "0"}):
                cs_on = sync_fn()  # type: ignore[operator]
                self.assertFalse(cs_on)
                self.assertEqual(fake_p8_nk.P8_NATIVE_COMPILE_VERSION, 42)

        # Verify p8_direct_roce.py keeps USE_PDL_WAIT=false on banded kernels & ld.global.cs on route reads
        from spark_ds41_trellismx import p8_direct_roce as p8r

        roce_cu = p8r.render_p8_roce_cuda_source(
            topk=6, hidden=5120, experts=192, intermediate=1536
        )
        self.assertIn("p8_ld_global_cs_v2_u32(", roce_cu)
        self.assertIn("ld.global.cs.v4.f32", roce_cu)
        self.assertLess(
            roce_cu.index("griddepcontrol.wait;"),
            roce_cu.index("p8_ld_global_bf16x4_to_f32x4(sh_ptr"),
        )
        banded_combine = roce_cu[
            roce_cu.index("void p8_banded_combine_impl(") : roce_cu.index("void p8_banded_direct_impl(")
        ]
        self.assertIn("SHARED_MODE, false>", banded_combine)
        self.assertNotIn("SHARED_MODE, true>", banded_combine)

    # ------------------------------------------------------------------
    # 6. K4 (sparse_mla.py & MANIFEST.kernels.json): 32H SMLA32, Tail & 0-ULP
    # ------------------------------------------------------------------
    def test_k4_sparse_mla_manifest_routes_tail_workspace_and_0ulp_parity(self) -> None:
        manifest_path = V080_UPSTREAM_DIR / "MANIFEST.kernels.json"
        self.assertTrue(manifest_path.is_file())
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(mdata["version"], "v0.8.0")
        self.assertEqual(mdata["base_image"], "deepseek-v41-1214-spark:v0.7.0")
        self.assertEqual(len(mdata["files"]), 1)
        entry = mdata["files"][0]
        self.assertEqual(entry["source"], "patches/v080_upstream/sparse_mla.py")
        self.assertEqual(
            entry["container_dest"],
            "/usr/local/lib/python3.12/dist-packages/spark_ds41/tilelang/sparse_mla.py",
        )
        self.assertEqual(
            entry["base_v070_sha256"],
            "b3115f0950a51b55595add6cfefb2e5f3352b0cbb76d7ed3425fedfb47e2c865",
        )
        self.assertEqual(
            entry["feature_flags"], ["SPARK_V080_SMLA32", "SPARK_V080_SMLA_TAIL"]
        )

        smla_path = V080_UPSTREAM_DIR / "sparse_mla.py"
        smla_src = smla_path.read_text(encoding="utf-8")
        self.assertIn("use_smla4_decode: bool = False", smla_src)
        self.assertIn("use_smla4_qk_decode", smla_src)
        self.assertIn("smla4_qk_softmax(", smla_src)

        # 6a) AST-extract SparseMlaV41Plan and test all route transitions on TP=2 (32H, 48 SMs)
        fake_torch = _make_fake_torch(sms=48)
        fake_tilelang = types.SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)
        fake_prepare = types.SimpleNamespace(
            call=lambda fn, *args, **kwargs: (fn, args, kwargs)
        )

        def _stub_fwd(*_a, **_kw):
            return "fwd_stub"

        def _stub_tp8(*_a, **_kw):
            return "tp8_stub"

        def _stub_merge(*_a, **_kw):
            return "merge_stub"

        def _take_scratch(scratch, specs):
            if scratch is not None:
                return list(scratch)
            return [fake_torch.empty(sh, dtype=dt) for sh, dt in specs]

        smla_ns = _exec_ast_defs(
            smla_path,
            {"_v080_flag", "_v080_smla32_enabled", "_v080_smla_tail_enabled"},
            {
                "SimpleNamespace": types.SimpleNamespace,
                "torch": fake_torch,
                "tilelang": fake_tilelang,
                "prepare": fake_prepare,
                "HEAD_DIM": 512,
                "ROPE_DIM": 64,
                "SWA_RECORD_BYTES": 528,
                "IDX_RECORD_BYTES": 288,
                "SEGMENT_CHUNKS": 4,
                "DECODE_MAX_WAVES": 4,
                "sparse_mla_fwd_v41": _stub_fwd,
                "sparse_mla_tp8_decode_v41": _stub_tp8,
                "sparse_mla_merge_v41": _stub_merge,
                "_take": _take_scratch,
            },
            class_methods={
                "SparseMlaV41Plan": {
                    "__init__",
                    "routes",
                    "calls",
                    "_use_tail_split",
                    "_tail_kernel_for",
                    "scratch_specs",
                    "kernel_for",
                    "run",
                }
            },
        )
        Plan = smla_ns["SparseMlaV41Plan"]

        # Arm 1: Default (SMLA32=0, SMLA_TAIL=0) -> v0.7.0 behavior preserved 100%!
        with mock.patch.dict(
            os.environ, {"SPARK_V080_SMLA32": "0", "SPARK_V080_SMLA_TAIL": "0"}
        ):
            r_def = Plan.routes(32, 128, 512, max_rows=64)  # type: ignore[attr-defined]
            self.assertEqual(r_def.segments, 5)
            self.assertEqual(r_def.split_max_rows, 8)
            self.assertEqual(r_def.decode_max_rows, 8)
            self.assertEqual(r_def.extend_compact_max_rows, 24)
            self.assertEqual(r_def.tail_wave_rows, 0)
            self.assertIn("extend_compact", r_def.kernels)

        # Arm 2: SPARK_V080_SMLA32=1, SPARK_V080_SMLA_TAIL=0
        # Eliminates 2x-KV-dequantizing 16H extend_compact; routes M=1..6 -> split, M=7..19 -> 32H smla4 decode, M>=20 -> 32H extend!
        with mock.patch.dict(
            os.environ, {"SPARK_V080_SMLA32": "1", "SPARK_V080_SMLA_TAIL": "0"}
        ):
            r_32 = Plan.routes(32, 128, 512, max_rows=64)  # type: ignore[attr-defined]
            self.assertEqual(r_32.extend_compact_max_rows, 0)
            self.assertNotIn("extend_compact", r_32.kernels)
            self.assertEqual(r_32.split_max_rows, 6)
            self.assertEqual(r_32.decode_max_rows, 19)
            self.assertEqual(r_32.tail_wave_rows, 0)
            dec_call = r_32.kernels["decode"]
            self.assertEqual(dec_call[2]["block_H"], 32)
            self.assertEqual(dec_call[2]["threads"], 256)
            self.assertTrue(dec_call[2]["use_smla4_decode"])

            p_32 = object.__new__(Plan)  # type: ignore[arg-type]
            p_32.max_rows = 64
            p_32.segments = r_32.segments
            p_32.heads = 32
            p_32.split_max_rows = r_32.split_max_rows
            p_32.decode_max_rows = r_32.decode_max_rows
            p_32.extend_compact_max_rows = r_32.extend_compact_max_rows
            p_32.tail_wave_rows = r_32.tail_wave_rows
            p_32.tail_split_max_rows = r_32.tail_split_max_rows
            p_32.kernels = dict(r_32.kernels)
            self.assertEqual(p_32.kernel_for(6), "split")
            self.assertEqual(p_32.kernel_for(7), "decode")
            self.assertEqual(p_32.kernel_for(19), "decode")
            self.assertEqual(p_32.kernel_for(20), "extend")
            self.assertEqual(p_32.kernel_for(48), "extend")
            self.assertEqual(p_32.kernel_for(49), "extend")

        # Arm 3: SPARK_V080_SMLA32=1, SPARK_V080_SMLA_TAIL=1
        # Validates M=48 -> extend, M=49..54 -> extend_tail (tail -> split), M=55..64 -> extend_tail (tail -> decode),
        # zero post-profile WorkspaceManager growth (tail_rows <= decode_max_rows=19), and BF16 + MXFP8 tuple out execution!
        with mock.patch.dict(
            os.environ, {"SPARK_V080_SMLA32": "1", "SPARK_V080_SMLA_TAIL": "1"}
        ):
            r_tail = Plan.routes(32, 128, 512, max_rows=80)  # type: ignore[attr-defined]
            self.assertEqual(r_tail.tail_wave_rows, 48)
            self.assertEqual(r_tail.tail_split_max_rows, 64)

            dispatched: list[tuple[str, int]] = []
            p_tail = object.__new__(Plan)  # type: ignore[arg-type]
            p_tail.max_rows = 80
            p_tail.idx_width = 512
            p_tail.swa_bytes = 528
            p_tail.idx_bytes = 64 * 288
            p_tail.segments = r_tail.segments
            p_tail.heads = 32
            p_tail.split_max_rows = r_tail.split_max_rows
            p_tail.decode_max_rows = r_tail.decode_max_rows
            p_tail.extend_compact_max_rows = 0
            p_tail.tail_wave_rows = r_tail.tail_wave_rows
            p_tail.tail_split_max_rows = r_tail.tail_split_max_rows
            p_tail.emit_mxfp8 = True
            p_tail.apply_q_rope = False
            p_tail.kernels = {
                "extend": lambda q_t, *_rest: dispatched.append(("extend", q_t.shape[0])),
                "split": lambda q_t, *_rest: dispatched.append(("split", q_t.shape[0])),
                "decode": lambda q_t, *_rest: dispatched.append(("decode", q_t.shape[0])),
                "merge": lambda partial_t, *_rest: dispatched.append(("merge", partial_t.shape[0])),
            }

            self.assertEqual(p_tail.kernel_for(48), "extend")
            self.assertEqual(p_tail.scratch_specs(48), ())
            self.assertEqual(p_tail.kernel_for(49), "extend_tail")
            self.assertEqual(p_tail.kernel_for(64), "extend_tail")
            self.assertEqual(p_tail.kernel_for(65), "extend")

            max_profile_scratch = sum(
                _prod(sh) * dt.itemsize
                for sh, dt in p_tail.scratch_specs(p_tail.decode_max_rows)
            )
            for m_tail in (49, 54, 55, 64):
                tail_scratch = sum(
                    _prod(sh) * dt.itemsize for sh, dt in p_tail.scratch_specs(m_tail)
                )
                self.assertLessEqual(
                    tail_scratch,
                    max_profile_scratch,
                    f"extend_tail scratch at M={m_tail} must never exceed profiled decode_max_rows scratch!",
                )

            for m_run, exp_tail_kern in ((49, "split"), (60, "decode")):
                dispatched.clear()
                out_mxfp8 = (
                    _SliceTensor((m_run, 32, 512), dtype=_DT_FP8),
                    _SliceTensor((m_run, 32, 16), dtype=_DT_U8),
                )
                p_tail.run(
                    _SliceTensor((m_run, 32, 512), dtype=_DT_BF16),
                    _SliceTensor((16, 528), dtype=_DT_U8),
                    _SliceTensor((m_run, 128), dtype=_DT_I32),
                    _SliceTensor((m_run,), dtype=_DT_I32),
                    _SliceTensor((32,), dtype=_DT_F32),
                    _SliceTensor((m_run,), dtype=_DT_I64),
                    _SliceTensor((128, 64), dtype=_DT_F32),
                    out_mxfp8,
                    idx_cache=_SliceTensor((16, 64 * 288), dtype=_DT_U8),
                    idx_indices=_SliceTensor((m_run, 512), dtype=_DT_I32),
                    idx_lengths=_SliceTensor((m_run,), dtype=_DT_I32),
                    idx_page_table=_SliceTensor((m_run, 16), dtype=_DT_I32),
                )
                self.assertEqual(
                    dispatched,
                    [
                        ("extend", 48),
                        (exp_tail_kern, m_run - 48),
                    ],
                )

        # 6b) Pure-Python IEEE-754 binary32 0-ULP butterfly + fma segment-fold parity
        #     across ALL mandatory #521 transition boundaries: M in {6, 7, 19, 20, 48, 49, 64}!
        for m_boundary in (6, 7, 19, 20, 48, 49, 64):
            sim = _sim_smla_routes_f32(rows=m_boundary, seed=20260804 + m_boundary)
            self.assertEqual(
                sim["decode32"],
                sim["extend32"],
                f"K4 32H smla4 decode vs 32H extend 0-ULP mismatch at M={m_boundary}",
            )
            self.assertEqual(
                sim["split16"],
                sim["extend32"],
                f"K4 16H split vs 32H extend 0-ULP mismatch at M={m_boundary}",
            )
            self.assertEqual(
                sim["extend_tail"],
                sim["extend32"],
                f"K4 48+tail extend_tail vs 32H extend 0-ULP mismatch at M={m_boundary}",
            )

    # ------------------------------------------------------------------
    # 7. [P0-1] [R] Asymmetric TP Gather Under Transient Single-Rank Failure
    # ------------------------------------------------------------------
    def test_p0_1_repro_asymmetric_tp_split_gather_lockstep(self) -> None:
        import spark_ds41_trellismx.short_indexer_skip_hook as sih

        fake_torch = _make_fake_torch(sms=48, capturing=False)
        dev = _FakeDevice("cuda", 0)
        sih._IOTA_CACHE.clear()
        sih._NEG_ONE_CACHE.clear()
        sih.reset_short_indexer_skip_stats()

        import threading

        rows = 36  # M=36 >= 24 triggers _decode_index_split on TP=2 (18 rows/rank)
        lens_36 = [(i * 5 + 1) % 36 + 1 for i in range(rows)]
        collective_staging: dict[int, list[list[int]]] = {}
        tp_barrier = threading.Barrier(2, timeout=3.0)

        class _TwoRankSplit:
            def __init__(self, rank: int) -> None:
                self.rank = rank
                self.start = rank * 18
                self.real_rows = 18
                self.local_rows = 18
                self.gather_calls = 0

            def gather(self, local_selected: _SliceTensor) -> _SliceTensor:
                self.gather_calls += 1
                collective_staging[self.rank] = [list(r) for r in local_selected.data]
                tp_barrier.wait()
                return _SliceTensor(
                    (rows, 512),
                    dtype=_DT_I32,
                    device=dev,
                    rows_data=[list(r) for r in collective_staging[0]]
                    + [list(r) for r in collective_staging[1]],
                )

        class _RankAttn:
            compress_ratio = 1
            layer_id = 20
            candidate_source_layer = 20
            indexer = types.SimpleNamespace(
                k_cache=types.SimpleNamespace(prefix="idx_p01")
            )

            def __init__(self, rank: int, inject_transient_meta_fail: bool) -> None:
                self.rank = rank
                self._fail_once = inject_transient_meta_fail
                self._lengths = _SliceTensor(
                    (rows,),
                    dtype=_DT_I32,
                    device=dev,
                    rows_data=[[v] for v in lens_36],
                )
                self.topk_indices_buffer = _SliceTensor(
                    (rows, 512), dtype=_DT_I32, device=dev
                )
                self._candidates = _SliceTensor(
                    (rows, 2048), dtype=_DT_I32, device=dev
                )
                self._candidate_lens = _SliceTensor(
                    (rows,), dtype=_DT_I32, device=dev
                )
                self.orig_calls = 0

            def _query_metadata(self, _entry):
                if self._fail_once:
                    self._fail_once = False
                    raise RuntimeError("transient rank-local metadata lookup failure")
                return types.SimpleNamespace(
                    max_seq_len=36, cache_lengths=self._lengths
                )

            def _run_indexer(
                self,
                mode,
                n_rows,
                decode_rows,
                device_arg,
                metadata,
                index_query,
                pad_mask,
                pending_aux,
                issue_pending_aux,
            ):
                self.orig_calls += 1
                split = index_query[-2]
                # Original unbypassed path computes local 18 rows & calls split.gather!
                sel = _SliceTensor((split.local_rows, 512), dtype=_DT_I32, device=device_arg)
                for idx_local in range(split.real_rows):
                    g_row = split.start + idx_local
                    lv = lens_36[g_row]
                    sel.data[idx_local] = list(range(lv)) + [-1] * (512 - lv)
                issue_pending_aux()
                self.topk_indices_buffer[:n_rows].copy_(split.gather(sel))
                return None, None, pending_aux

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.dict(os.environ, {"SPARK_SHORT_INDEXER_SKIP": "1"}),
        ):
            self.assertTrue(sih.install_short_indexer_skip_hook(_RankAttn))
            r0 = _RankAttn(rank=0, inject_transient_meta_fail=False)
            r1 = _RankAttn(rank=1, inject_transient_meta_fail=True)
            sp0 = _TwoRankSplit(rank=0)
            sp1 = _TwoRankSplit(rank=1)
            aux0, aux1 = [0], [0]
            errs: list[BaseException] = []

            def _run_rank(r_obj, sp_obj, aux_box):
                try:
                    r_obj._run_indexer(
                        "decode",
                        rows,
                        rows,
                        dev,
                        {"idx_p01": object()},
                        ("iq", "qs", "iw", sp_obj, None),
                        None,
                        None,
                        lambda: aux_box.__setitem__(0, aux_box[0] + 1),
                    )
                except BaseException as exc:
                    tp_barrier.abort()
                    errs.append(exc)

            t0 = threading.Thread(target=_run_rank, args=(r0, sp0, aux0))
            t1 = threading.Thread(target=_run_rank, args=(r1, sp1, aux1))
            t0.start()
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
            self.assertEqual(errs, [])

            # Rank 0 bypassed scoring (orig_calls==0); Rank 1 fell back to orig_fn (orig_calls==1);
            # BOTH synchronized at tp_barrier inside split.gather ONCE with bit-identical [36, 512] outputs!
            self.assertEqual(r0.orig_calls, 0)
            self.assertEqual(r1.orig_calls, 1)
            self.assertEqual(sp0.gather_calls, 1)
            self.assertEqual(sp1.gather_calls, 1)
            self.assertEqual(aux0[0], 1)
            self.assertEqual(aux1[0], 1)
            for g_r, lv in enumerate(lens_36):
                expected_row = list(range(lv)) + [-1] * (512 - lv)
                self.assertEqual(r0.topk_indices_buffer.data[g_r], expected_row)
                self.assertEqual(r1.topk_indices_buffer.data[g_r], expected_row)

    # ------------------------------------------------------------------
    # 8. [P0-2/P0-3/P0-4] Barrier Publication, Exact Spec Probes & Non-Coop Split
    # ------------------------------------------------------------------
    def test_p0_2_p0_3_p0_4_barriers_exact_spec_probes_and_header_isolation(
        self,
    ) -> None:
        mhc_path = V070_UPSTREAM_DIR / "mhc.py"
        idx_path = V070_UPSTREAM_DIR / "indexer.py"
        mhc_src = mhc_path.read_text(encoding="utf-8")
        idx_src = idx_path.read_text(encoding="utf-8")

        # P0-2: Device-scope acquire-release arrival + ordered epoch publication in BOTH mhc & indexer
        for label, src, fn_name in (
            ("mhc.py", mhc_src, "tl_mhc_coop_grid_barrier_u64"),
            ("indexer.py", idx_src, "tl_idx_coop_grid_barrier_u64"),
        ):
            pos = src.index(fn_name)
            barrier_body = src[pos : pos + 1300]
            self.assertNotIn(
                "atomicAdd(&ctrl[0]",
                barrier_body,
                f"{label} must not use relaxed atomicAdd on cooperative barrier arrival",
            )
            arr_pos = barrier_body.index("atom.acq_rel.gpu.global.add.u64")
            fen_pos = barrier_body.index("fence.acq_rel.gpu;")
            pub_pos = barrier_body.index("st.release.gpu.global.u64")
            acq_pos = barrier_body.index("ld.acquire.gpu.global.u64")
            self.assertLess(arr_pos, fen_pos)
            self.assertLess(fen_pos, pub_pos)
            self.assertLess(pub_pos, acq_pos)

        # P0-3 + P0-4: Zero fake `return cudaSuccess`, zero `g_dsv41_*_coop_tag` silent no-ops,
        # and complete separation of `_V080_STRIP_DEVICE_HELPERS_HEADER` from `_V080_COOP_LAUNCH_HEADER`!
        self.assertNotIn("g_dsv41_mhc_coop_tag", mhc_src)
        self.assertNotIn("g_dsv41_idx_coop_tag", idx_src)
        self.assertNotIn("return cudaSuccess;", mhc_src)
        self.assertNotIn("return cudaSuccess;", idx_src)

        helpers_hdr = idx_src[
            idx_src.index("_V080_STRIP_DEVICE_HELPERS_HEADER =") : idx_src.index(
                "_PURE_SCORE_PASS_CONFIGS ="
            )
        ]
        self.assertNotIn("cudaLaunchKernel", helpers_hdr)
        self.assertNotIn("cudaLaunchCooperativeKernel", helpers_hdr)

        sel_v2_body = idx_src[
            idx_src.index("def indexer_strip_select_v2_v41(") : idx_src.index(
                "def indexer_topk_merge_cand_scores_v41("
            )
        ]
        merge_v2_body = idx_src[
            idx_src.index("def indexer_topk_merge_cand_scores_v41(") : idx_src.index(
                "def indexer_strip_persistent_v2_v41("
            )
        ]
        self.assertIn("_V080_STRIP_DEVICE_HELPERS_HEADER", sel_v2_body)
        self.assertNotIn("_V080_COOP_LAUNCH_HEADER", sel_v2_body)
        self.assertIn("_V080_STRIP_DEVICE_HELPERS_HEADER", merge_v2_body)
        self.assertNotIn("_V080_COOP_LAUNCH_HEADER", merge_v2_body)

        # P0-3 [R]: Probing one specialization MUST NEVER authorize distinct mode, write_bf16,
        # numerical eps/iters, world/bands, or RoCE geometry specializations during capture or TP>1!
        fake_torch = _make_fake_torch(sms=48, capturing=False)
        tp_world_box = [1]
        mhc_ns = _exec_ast_defs(
            mhc_path,
            {
                "compute_v080_mhc_ring_geometry",
                "_v080_mhc_ring_buffers",
                "_v080_mhc_coop_ctrl",
                "_v080_roce_spec_key",
                "_negotiate_v080_mhc_tp_unanimity",
                "_verify_v080_mhc_coop_proof_tag",
                "_probe_v080_mhc_persist_ready",
                "_probe_v080_mhc_decode_ready",
            },
            {
                "BLOCK_H": 128,
                "BLOCK_M": 16,
                "MULT": 4,
                "N_STREAMS": 4,
                "MIXES": 24,
                "_V080_COOP_PROOF_MAGIC": 0xC009A57A,
                "_V080_MHC_RING_SLOTS": 4,
                "_V080_MHC_SINKHORN_CTAS": 8,
                "_V080_MHC_RING_SLABS": {},
                "_V080_MHC_COOP_CTRL": {},
                "_V080_MHC_PERSIST_READY": {},
                "_V080_MHC_DECODE_READY": {},
                "DirectRoceSpec": object,
                "_v080_tp_world_size_active": lambda: tp_world_box[0],
                "_normalize_device": lambda d: (
                    d if isinstance(d, _FakeDevice) else _FakeDevice("cuda", 0)
                ),
                "_device_sm_count": lambda d: fake_torch.cuda.get_device_properties(
                    d
                ).multi_processor_count,
                "scale_words": lambda h: (h + 127) // 128,
                "torch": fake_torch,
                "logger": types.SimpleNamespace(
                    warning=lambda *a, **k: None, debug=lambda *a, **k: None
                ),
            },
        )

        def _stamp_persist(*kargs):
            kargs[-5].data[2][0] = (0xC009A57A << 32) | (48 << 16) | 48

        def _stamp_decode(*kargs):
            kargs[-3].data[2][0] = (0xC009A57A << 32) | (48 << 16) | 48

        def _stamp_roce(*kargs):
            kargs[-14].data[2][0] = (0xC009A57A << 32) | (48 << 16) | 48

        mhc_ns["_mhc_persist_coop"] = lambda *_a, **_k: _stamp_persist
        mhc_ns["_mhc_decode_coop"] = lambda *_a, **_k: _stamp_decode
        mhc_ns["_mhc_decode_roce_coop"] = lambda *_a, **_k: _stamp_roce
        dev = _FakeDevice("cuda", 0)

        # Probe ONLY ("post_pre", write_bf16=True, eps=1e-6, world=1, bands=1)
        self.assertTrue(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                dev, 5120, 1e-6, 1e-12, 20, 1, 1, "post_pre", True, allow_lazy_probe=True
            )
        )
        spec_roce_2w = types.SimpleNamespace(ring4=False, world_size=2, lanes=2, flag_stride=64)
        spec_roce_4w = types.SimpleNamespace(ring4=False, world_size=4, lanes=4, flag_stride=128)
        self.assertTrue(
            mhc_ns["_probe_v080_mhc_decode_ready"](  # type: ignore[operator]
                dev,
                5120,
                1e-6,
                1e-12,
                20,
                spec_roce_2w,
                mode="post_pre",
                write_bf16=True,
                allow_lazy_probe=True,
            )
        )

        # Enter stream capture (or TP=2 runtime): ONLY the exact probed specialization is authorized!
        fake_torch._state["capturing"] = True
        self.assertTrue(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                dev, 5120, 1e-6, 1e-12, 20, 1, 1, "post_pre", True
            )
        )
        # Distinct mode ("pre"), write_bf16 (False), eps (1e-5), world/bands (2, 10) -> ALL False!
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                dev, 5120, 1e-6, 1e-12, 20, 1, 1, "pre", True
            )
        )
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                dev, 5120, 1e-6, 1e-12, 20, 1, 1, "post_pre", False
            )
        )
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                dev, 5120, 1e-5, 1e-12, 20, 1, 1, "post_pre", True
            )
        )
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                dev, 5120, 1e-6, 1e-12, 20, 2, 10, "post_pre", True
            )
        )
        # Distinct RoCE geometry (4-way vs 2-way) or write_bf16=False -> False!
        self.assertTrue(
            mhc_ns["_probe_v080_mhc_decode_ready"](  # type: ignore[operator]
                dev, 5120, 1e-6, 1e-12, 20, spec_roce_2w, write_bf16=True
            )
        )
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_decode_ready"](  # type: ignore[operator]
                dev, 5120, 1e-6, 1e-12, 20, spec_roce_4w, write_bf16=True
            )
        )
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_decode_ready"](  # type: ignore[operator]
                dev, 5120, 1e-6, 1e-12, 20, spec_roce_2w, write_bf16=False
            )
        )

        # Even outside capture, multi-rank TP>1 runtime refuses un-negotiated specializations!
        fake_torch._state["capturing"] = False
        tp_world_box[0] = 2
        self.assertFalse(
            mhc_ns["_probe_v080_mhc_persist_ready"](  # type: ignore[operator]
                dev, 5120, 1e-6, 1e-12, 20, 1, 1, "broadcast", True
            )
        )

        # Verify TP unanimity collective disables any specialization where a peer rank reported 0
        def _fake_all_gather_obj(out_list, local_vec, group=None):
            _ = group
            out_list[0] = list(local_vec)
            out_list[1] = [1, 0, 1]

        fake_torch.distributed = types.SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            all_gather_object=_fake_all_gather_obj,
        )
        fake_vllm_dist = types.SimpleNamespace(
            get_tp_group=lambda: types.SimpleNamespace(world_size=2, cpu_group="cpu_g")
        )
        with mock.patch.dict(sys.modules, {"vllm.distributed": fake_vllm_dist}):
            unanimous = mhc_ns["_negotiate_v080_mhc_tp_unanimity"]([1, 1, 1])  # type: ignore[operator]
            self.assertEqual(unanimous, [True, False, True])

    # ------------------------------------------------------------------
    # 9. [P1-1/P1-2/P1-3] Aliased b12x Version, SMLA_TAIL Isolation & Header Patch
    # ------------------------------------------------------------------
    def test_p1_1_p1_2_p1_3_regressions(self) -> None:
        import tempfile

        # P1-1 [R]: Aliased sys.modules names pointing to the SAME module object
        # MUST transition 7 -> 10007 -> 7 (NEVER 7 -> 20007 -> 10007), and
        # build_p8_runtime_from_sidecar MUST sync version BEFORE runtime.launch_spec!
        hm_path = TRELLISMX_DIR / "hybrid_moe.py"
        hm_src = hm_path.read_text(encoding="utf-8")
        sync_pos = hm_src.index("fc2_cs_flag = int(_sync_b12x_fc2_cs_compile_version())")
        lspec_pos = hm_src.index("runtime.launch_spec(launch_config)")
        self.assertLess(
            sync_pos,
            lspec_pos,
            "_sync_b12x_fc2_cs_compile_version() must execute BEFORE runtime.launch_spec(launch_config)",
        )

        hm_ns = _exec_ast_defs(
            hm_path,
            {"_v070_flag", "_v080_fc2_cs_enabled", "_sync_b12x_fc2_cs_compile_version"},
            {
                "sys": sys,
                "_BASE_P8_NATIVE_COMPILE_VERSION": {},
                "_V080_FC2_CS_COMPILE_VERSION_OFFSET": 10000,
            },
        )
        aliased_mod = types.ModuleType("b12x.moe._shared.p8.p8_native_kernel")
        aliased_mod.P8_NATIVE_COMPILE_VERSION = 7  # type: ignore[attr-defined]
        sync_fn = hm_ns["_sync_b12x_fc2_cs_compile_version"]
        with mock.patch.dict(
            sys.modules,
            {
                "flashinfer.experimental.b12x.moe._shared.p8.p8_native_kernel": aliased_mod,
                "b12x.moe._shared.p8.p8_native_kernel": aliased_mod,
            },
        ):
            with mock.patch.dict(os.environ, {"SPARK_V080_FC2_CS": "1"}):
                self.assertTrue(sync_fn())  # type: ignore[operator]
                self.assertEqual(aliased_mod.P8_NATIVE_COMPILE_VERSION, 10007)
            with mock.patch.dict(os.environ, {"SPARK_V080_FC2_CS": "0"}):
                self.assertFalse(sync_fn())  # type: ignore[operator]
                self.assertEqual(aliased_mod.P8_NATIVE_COMPILE_VERSION, 7)
            with mock.patch.dict(os.environ, {"SPARK_V080_FC2_CS": "1"}):
                self.assertTrue(sync_fn())  # type: ignore[operator]
                self.assertEqual(aliased_mod.P8_NATIVE_COMPILE_VERSION, 10007)

        # P1-2 [R]: SPARK_V080_SMLA_TAIL=1 with SPARK_V080_SMLA32=0 MUST NOT alter
        # ordinary M=9..16 dispatch or increase decode_max_rows workspace!
        smla_path = V080_UPSTREAM_DIR / "sparse_mla.py"
        smla_src = smla_path.read_text(encoding="utf-8")
        fake_torch = _make_fake_torch(sms=48)
        smla_ns = _exec_ast_defs(
            smla_path,
            {
                "_v080_flag",
                "_v080_smla32_enabled",
                "_v080_smla_tail_enabled",
                "_atomic_write_header",
                "apply_v080_tilelang_cuda_header_patches",
                "verify_v080_tilelang_cuda_header_patches",
            },
            {
                "Path": Path,
                "tempfile": tempfile,
                "SimpleNamespace": types.SimpleNamespace,
                "torch": fake_torch,
                "tilelang": types.SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
                "prepare": types.SimpleNamespace(
                    call=lambda fn, *a, **kw: (fn, a, kw)
                ),
                "HEAD_DIM": 512,
                "ROPE_DIM": 64,
                "SWA_RECORD_BYTES": 528,
                "IDX_RECORD_BYTES": 288,
                "SEGMENT_CHUNKS": 4,
                "DECODE_MAX_WAVES": 4,
                "sparse_mla_fwd_v41": lambda *a, **k: "fwd",
                "sparse_mla_tp8_decode_v41": lambda *a, **k: "tp8",
                "sparse_mla_merge_v41": lambda *a, **k: "mrg",
                "_take": lambda s, sp: s,
                "_TILELANG_OLD_FP4_CVT": (
                    "TL_DEVICE __nv_bfloat162\n"
                    "__tl_cvt_fp4x2_to_bfloat162(const __nv_fp4x2_storage_t src) {\n"
                    "  float2 tmp = __tl_cvt_fp4x2_to_float2(src);\n"
                    "  return __floats2bfloat162_rn(tmp.x, tmp.y);\n"
                    "}"
                ),
                "_TILELANG_NEW_FP4_CVT": (
                    "TL_DEVICE __nv_bfloat162\n"
                    "__tl_cvt_fp4x2_to_bfloat162(const __nv_fp4x2_storage_t src) {\n"
                    "  // cvt.rn.bf16x2.e2m1x2\n"
                    "}"
                ),
                "_TILELANG_OLD_FP8_ELIF": (
                    "#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)\n"
                    "  // fp8 -> half2, then two exact cvt.bf16.f16 (no fp32 detour).\n"
                    "  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(x, __NV_E4M3);\n"
                    "  __nv_bfloat162_raw b;\n"
                    '  asm("cvt.rn.bf16.f16 %0, %1;" : "=h"(b.x) : "h"(h.x));\n'
                    '  asm("cvt.rn.bf16.f16 %0, %1;" : "=h"(b.y) : "h"(h.y));\n'
                    "  return *reinterpret_cast<__nv_bfloat162 *>(&b);\n"
                ),
            },
            class_methods={
                "SparseMlaV41Plan": {
                    "routes",
                    "_use_tail_split",
                    "_tail_kernel_for",
                    "scratch_specs",
                    "kernel_for",
                }
            },
        )
        Plan = smla_ns["SparseMlaV41Plan"]
        with mock.patch.dict(
            os.environ, {"SPARK_V080_SMLA32": "0", "SPARK_V080_SMLA_TAIL": "1"}
        ):
            r_tail_only = Plan.routes(32, 128, 512, max_rows=64)  # type: ignore[attr-defined]
            self.assertEqual(r_tail_only.decode_max_rows, 8)
            self.assertEqual(r_tail_only.split_max_rows, 8)
            self.assertEqual(r_tail_only.extend_compact_max_rows, 24)
            self.assertEqual(r_tail_only.tail_wave_rows, 0)
            self.assertEqual(r_tail_only.tail_split_max_rows, 0)
            p_to = object.__new__(Plan)  # type: ignore[arg-type]
            p_to.split_max_rows = r_tail_only.split_max_rows
            p_to.decode_max_rows = r_tail_only.decode_max_rows
            p_to.extend_compact_max_rows = r_tail_only.extend_compact_max_rows
            p_to.tail_wave_rows = r_tail_only.tail_wave_rows
            p_to.tail_split_max_rows = r_tail_only.tail_split_max_rows
            p_to.kernels = dict(r_tail_only.kernels)
            for m_ord in (9, 12, 16):
                self.assertEqual(p_to.kernel_for(m_ord), "extend_compact")

        # P1-3 [S/R]: Zero JIT-time write_text/suppress(OSError) in sparse_mla_fwd_v41,
        # and deterministic atomic build-time header patcher + verifier!
        fwd_src = smla_src[
            smla_src.index("def sparse_mla_fwd_v41(") : smla_src.index(
                "class SparseMlaV41Plan:"
            )
        ]
        self.assertNotIn("write_text(", fwd_src)
        self.assertNotIn("suppress(OSError)", fwd_src)

        apply_hdr = smla_ns["apply_v080_tilelang_cuda_header_patches"]
        verify_hdr = smla_ns["verify_v080_tilelang_cuda_header_patches"]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "cuda_fp4.h").write_text(
                "// header\n" + str(smla_ns["_TILELANG_OLD_FP4_CVT"]) + "\n",
                encoding="utf-8",
            )
            (td_p / "cuda_fp8.h").write_text(
                "__nv_bfloat162 __tl_cvt() {\n"
                "#if 0\n"
                + str(smla_ns["_TILELANG_OLD_FP8_ELIF"])
                + "#endif\n}\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                verify_hdr(td_p)  # type: ignore[operator]
            st1 = apply_hdr(td_p)  # type: ignore[operator]
            self.assertEqual(
                st1, {"cuda_fp4.h": "patched", "cuda_fp8.h": "patched"}
            )
            st2 = apply_hdr(td_p)  # type: ignore[operator]
            self.assertEqual(
                st2,
                {"cuda_fp4.h": "already_patched", "cuda_fp8.h": "already_patched"},
            )
            st_v = verify_hdr(td_p)  # type: ignore[operator]
            self.assertEqual(
                st_v, {"cuda_fp4.h": "verified", "cuda_fp8.h": "verified"}
            )

    # ------------------------------------------------------------------
    # 10. [P0-3 Delta #546] Asymmetric Bind Lockstep (47v48 SM, Cached, Compile Fail)
    #     & Positive Launcher-Level Cooperative Proof Verification
    # ------------------------------------------------------------------
    def test_p0_3_delta_asymmetric_bind_lockstep_and_launcher_proof(self) -> None:
        import threading

        idx_path = V070_UPSTREAM_DIR / "indexer.py"
        mhc_path = V070_UPSTREAM_DIR / "mhc.py"
        idx_src = idx_path.read_text(encoding="utf-8")
        mhc_src = mhc_path.read_text(encoding="utf-8")

        # 10a) Verify positive launcher-level symbol proof + trap-on-bypass in BOTH C++ headers
        self.assertIn("g_dsv41_idx_coop_launch_proof", idx_src)
        self.assertIn("g_dsv41_mhc_coop_launch_proof", mhc_src)
        self.assertIn("cudaMemcpyToSymbolAsync", idx_src)
        self.assertIn("cudaMemcpyToSymbolAsync", mhc_src)
        self.assertIn('asm volatile("trap;");', idx_src)
        self.assertIn('asm volatile("trap;");', mhc_src)

        # 10b) Real 2-thread collective barrier tests for indexer.py `_bind_and_negotiate_v080_strip_coop`
        #      across ALL THREE #546 asymmetric bind scenarios:
        #      (1) TP0=47 SMs vs TP1=48 SMs
        #      (2) TP0=Cached specialization vs TP1=Uncached specialization
        #      (3) TP0=Compile exception vs TP1=Compile success
        PROOF_OK = (0xC009A57A << 32) | (48 << 16) | 48

        def _make_idx_rank_ns(sms: int, all_gather_fn):
            rt_torch = _make_fake_torch(sms=sms, capturing=False)
            rt_torch.distributed = types.SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                all_gather_object=all_gather_fn,
            )
            return _exec_ast_defs(
                idx_path,
                {
                    "_get_v080_strip_coop_ctrl",
                    "_negotiate_v080_strip_tp_unanimity",
                    "_verify_v080_strip_coop_proof_tag",
                    "_probe_v080_strip_coop_ready",
                    "_bind_and_negotiate_v080_strip_coop",
                },
                {
                    "torch": rt_torch,
                    "page_bytes": lambda ps: ps * 132,
                    "INDEX_HEADS": 64,
                    "INDEX_DIM": 128,
                    "CANDIDATE_BLOCK": 8,
                    "_BLOCKMAX_BLOCK": 32,
                    "_V080_STRIP_COOP_CTAS": 48,
                    "_V080_COOP_PROOF_MAGIC": 0xC009A57A,
                    "_V080_STRIP_COOP_CTRL": {},
                    "_V080_STRIP_COOP_READY": {},
                },
            )

        fake_vllm_tp2 = types.SimpleNamespace(
            model_parallel_is_initialized=lambda: True,
            get_tensor_model_parallel_world_size=lambda: 2,
            get_tp_group=lambda: types.SimpleNamespace(world_size=2, cpu_group="tp_cpu"),
        )

        def _run_two_rank_idx_scenario(
            sms0: int,
            sms1: int,
            *,
            pre_cache_r0: bool = False,
            fail_compile_r0: bool = False,
        ) -> tuple[tuple[object | None, bool], tuple[object | None, bool], list[int]]:
            bar = threading.Barrier(2, timeout=3.0)
            shared_vals = [0, 0]
            coll_counts = [0, 0]

            def _make_ag(rank: int):
                def _ag(out_list, val, group=None):
                    _ = group
                    coll_counts[rank] += 1
                    shared_vals[rank] = int(val)
                    bar.wait()
                    out_list[0] = shared_vals[0]
                    out_list[1] = shared_vals[1]

                return _ag

            ns0 = _make_idx_rank_ns(sms0, _make_ag(0))
            ns1 = _make_idx_rank_ns(sms1, _make_ag(1))

            # Reject gridDim-only stamp ((0xC009 << 16) | 48) and plain 48!
            verify_fn = ns0["_verify_v080_strip_coop_proof_tag"]
            self.assertFalse(verify_fn(48, 48))  # type: ignore[operator]
            self.assertFalse(verify_fn((0xC009 << 16) | 48, 48))  # type: ignore[operator]
            self.assertTrue(verify_fn(PROOF_OK, 48))  # type: ignore[operator]

            def _valid_kern(*kargs):
                kargs[-2].data[2][0] = PROOF_OK

            if pre_cache_r0:
                key0 = (0, 32768, 524288, 16, 64, 512, 1, id(_valid_kern))
                ns0["_V080_STRIP_COOP_READY"][key0] = True  # type: ignore[index]

            out_box: list[tuple[object | None, bool] | None] = [None, None]
            errs: list[BaseException] = []

            def _worker(rank: int, ns: dict[str, object]):
                try:
                    def _mk():
                        if rank == 0 and fail_compile_r0:
                            raise RuntimeError("simulated single-rank TileLang compile failure")
                        return _valid_kern

                    out_box[rank] = ns["_bind_and_negotiate_v080_strip_coop"](  # type: ignore[operator]
                        strip_width=32768,
                        full_width=524288,
                        num_strips=16,
                        page_size=64,
                        bm_topk=512,
                        bm_group=1,
                        make_persist_fn=_mk,
                    )
                except BaseException as exc:
                    bar.abort()
                    errs.append(exc)

            t0 = threading.Thread(target=_worker, args=(0, ns0))
            t1 = threading.Thread(target=_worker, args=(1, ns1))
            t0.start()
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
            self.assertEqual(errs, [])
            assert out_box[0] is not None and out_box[1] is not None
            return out_box[0], out_box[1], coll_counts

        with mock.patch.dict(sys.modules, {"vllm.distributed": fake_vllm_tp2}):
            # Scenario 1: TP0 = 47 SMs, TP1 = 48 SMs -> 1/1 collective calls, both False!
            r0_47, r1_48, cc_sm = _run_two_rank_idx_scenario(47, 48)
            self.assertEqual(cc_sm, [1, 1])
            self.assertEqual(r0_47, (None, False))
            self.assertEqual(r1_48, (None, False))

            # Scenario 2: TP0 = Cached specialization, TP1 = Uncached specialization -> 1/1 collectives, both True!
            r0_c, r1_uc, cc_cache = _run_two_rank_idx_scenario(
                48, 48, pre_cache_r0=True
            )
            self.assertEqual(cc_cache, [1, 1])
            self.assertTrue(r0_c[1] and r1_uc[1])
            self.assertIsNotNone(r0_c[0])
            self.assertIsNotNone(r1_uc[0])

            # Scenario 3: TP0 = Compile error, TP1 = Compile success -> 1/1 collectives, both False!
            r0_cf, r1_cs, cc_cf = _run_two_rank_idx_scenario(
                48, 48, fail_compile_r0=True
            )
            self.assertEqual(cc_cf, [1, 1])
            self.assertEqual(r0_cf, (None, False))
            self.assertEqual(r1_cs, (None, False))

            # 10c) Real 2-thread collective barrier test for mhc.py `_bind_and_negotiate_v080_mhc_persist_specs`
            #      and `_bind_and_negotiate_v080_mhc_decode_specs` under single-rank compile failure & 47v48 SM!
            mhc_bar = threading.Barrier(2, timeout=3.0)
            mhc_vecs: list[list[int]] = [[], []]
            mhc_cc = [0, 0]

            def _make_mhc_rank_ns(rank: int, sms: int, fail_pre_mode_compile: bool):
                rt = _make_fake_torch(sms=sms, capturing=False)

                def _ag(out_list, vec, group=None):
                    _ = group
                    mhc_cc[rank] += 1
                    mhc_vecs[rank] = list(vec)
                    mhc_bar.wait()
                    out_list[0] = list(mhc_vecs[0])
                    out_list[1] = list(mhc_vecs[1])

                rt.distributed = types.SimpleNamespace(
                    is_available=lambda: True,
                    is_initialized=lambda: True,
                    all_gather_object=_ag,
                )
                ns = _exec_ast_defs(
                    mhc_path,
                    {
                        "compute_v080_mhc_ring_geometry",
                        "_v080_mhc_ring_buffers",
                        "_v080_mhc_coop_ctrl",
                        "_v080_roce_spec_key",
                        "_v080_tp_world_size_active",
                        "_negotiate_v080_mhc_tp_unanimity",
                        "_verify_v080_mhc_coop_proof_tag",
                        "_probe_v080_mhc_persist_ready",
                        "_probe_v080_mhc_decode_ready",
                        "_bind_and_negotiate_v080_mhc_persist_specs",
                        "_bind_and_negotiate_v080_mhc_decode_specs",
                    },
                    {
                        "BLOCK_H": 128,
                        "BLOCK_M": 16,
                        "MULT": 4,
                        "N_STREAMS": 4,
                        "MIXES": 24,
                        "_V080_COOP_PROOF_MAGIC": 0xC009A57A,
                        "_V080_MHC_RING_SLOTS": 4,
                        "_V080_MHC_SINKHORN_CTAS": 8,
                        "_V080_MHC_RING_SLABS": {},
                        "_V080_MHC_COOP_CTRL": {},
                        "_V080_MHC_PERSIST_READY": {},
                        "_V080_MHC_DECODE_READY": {},
                        "DirectRoceSpec": object,
                        "get_tensor_model_parallel_world_size": lambda: 2,
                        "_normalize_device": lambda d: (
                            d if isinstance(d, _FakeDevice) else _FakeDevice("cuda", 0)
                        ),
                        "_device_sm_count": lambda d: rt.cuda.get_device_properties(
                            d
                        ).multi_processor_count,
                        "scale_words": lambda h: (h + 127) // 128,
                        "torch": rt,
                        "logger": types.SimpleNamespace(
                            warning=lambda *a, **k: None, debug=lambda *a, **k: None
                        ),
                    },
                )

                def _compile_persist(_h, _re, _he, _it, _w, _b, mode_arg, _wb):
                    if fail_pre_mode_compile and mode_arg == "pre":
                        raise RuntimeError("simulated single-rank mhc compile failure on mode='pre'")
                    return lambda *ka: ka[-5].data[2].__setitem__(0, PROOF_OK)

                def _compile_decode(_h, mode_arg, _re, _he, _it, _wb):
                    if fail_pre_mode_compile and mode_arg == "pre":
                        raise RuntimeError("simulated single-rank decode compile failure on mode='pre'")
                    return lambda *ka: ka[-3].data[2].__setitem__(0, PROOF_OK)

                ns["_mhc_persist_coop"] = _compile_persist
                ns["_mhc_decode_coop"] = _compile_decode
                ns["_mhc_decode_roce_coop"] = (
                    lambda *_a, **_k: (lambda *ka: ka[-14].data[2].__setitem__(0, PROOF_OK))
                )
                return ns

            m_ns0 = _make_mhc_rank_ns(0, 48, fail_pre_mode_compile=True)
            m_ns1 = _make_mhc_rank_ns(1, 48, fail_pre_mode_compile=False)
            m_res: list[tuple[dict, dict] | None] = [None, None]
            m_errs: list[BaseException] = []
            roce_sp = types.SimpleNamespace(ring4=False, world_size=2, lanes=2)

            def _mhc_worker(rk: int, ns: dict[str, object]):
                try:
                    dev_r = _FakeDevice("cuda", 0)
                    pr = ns["_bind_and_negotiate_v080_mhc_persist_specs"](  # type: ignore[operator]
                        dev_r, 5120, (1e-6, 1e-12, 20), [("post_pre", 1), ("pre", 1)]
                    )
                    dr = ns["_bind_and_negotiate_v080_mhc_decode_specs"](  # type: ignore[operator]
                        dev_r, 5120, (1e-6, 1e-12, 20), roce_sp
                    )
                    m_res[rk] = (pr, dr)
                except BaseException as exc:
                    mhc_bar.abort()
                    m_errs.append(exc)

            mt0 = threading.Thread(target=_mhc_worker, args=(0, m_ns0))
            mt1 = threading.Thread(target=_mhc_worker, args=(1, m_ns1))
            mt0.start()
            mt1.start()
            mt0.join(timeout=5.0)
            mt1.join(timeout=5.0)
            self.assertEqual(m_errs, [])
            self.assertEqual(mhc_cc, [2, 2])
            assert m_res[0] is not None and m_res[1] is not None
            # Both ranks MUST have 100% identical readiness maps: post_pre=True, pre=False!
            self.assertEqual(m_res[0][0], m_res[1][0])
            self.assertEqual(m_res[0][1], m_res[1][1])
            self.assertTrue(
                m_res[1][0][(0, 5120, 1e-6, 1e-12, 20, 1, 1, "post_pre", True)]
            )
            self.assertFalse(
                m_res[1][0][(0, 5120, 1e-6, 1e-12, 20, 1, 1, "pre", True)]
            )

    def test_tilelang_jit_prim_func_and_macro_lowered_block_depth_below_co_maxblocks_20(
        self,
    ) -> None:
        """[R] #572: Simulate TileLang's `ctx_if` -> 2 nested `for` loops AST lowering and compile() every `@tilelang.jit`, `@T.prim_func`, and `@T.macro` under Python 3.12 (`CO_MAXBLOCKS = 20`)."""
        import copy

        class _ExactTileLangLowerer(ast.NodeTransformer):
            def __init__(self) -> None:
                self.uid = 0

            def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
                new_node = copy.copy(node)
                new_node.decorator_list = []
                new_body: list[ast.stmt] = []
                for stmt in node.body:
                    res = self.visit(copy.deepcopy(stmt))
                    if isinstance(res, list):
                        new_body.extend(res)
                    elif res is not None:
                        new_body.append(res)
                new_node.body = new_body or [ast.Pass()]
                return ast.fix_missing_locations(new_node)

            def visit_If(self, node: ast.If) -> ast.For:
                self.uid += 1
                uid = self.uid
                then_body: list[ast.stmt] = []
                for s in node.body:
                    r = self.visit(s)
                    if isinstance(r, list):
                        then_body.extend(r)
                    elif r is not None:
                        then_body.append(r)
                inner_then = ast.For(
                    target=ast.Name(id=f"_tl_th_{uid}", ctx=ast.Store()),
                    iter=ast.Constant(value=()),
                    body=then_body or [ast.Pass()],
                    orelse=[],
                )
                outer_body: list[ast.stmt] = [inner_then]
                if node.orelse:
                    else_body: list[ast.stmt] = []
                    for s in node.orelse:
                        r = self.visit(s)
                        if isinstance(r, list):
                            else_body.extend(r)
                        elif r is not None:
                            else_body.append(r)
                    inner_else = ast.For(
                        target=ast.Name(id=f"_tl_el_{uid}", ctx=ast.Store()),
                        iter=ast.Constant(value=()),
                        body=else_body or [ast.Pass()],
                        orelse=[],
                    )
                    outer_body.append(inner_else)
                return ast.For(
                    target=ast.Name(id=f"_tl_if_{uid}", ctx=ast.Store()),
                    iter=ast.Constant(value=()),
                    body=outer_body,
                    orelse=[],
                )

        checked_fns = 0
        for py_path in sorted(PATCHES_DIR.rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for fn in ast.walk(tree):
                if not isinstance(fn, ast.FunctionDef):
                    continue
                decs = [ast.unparse(d) for d in fn.decorator_list]
                if not any(
                    "prim_func" in d or "macro" in d or "jit" in d for d in decs
                ):
                    continue
                low_fn = _ExactTileLangLowerer().visit(fn)
                mod = ast.fix_missing_locations(
                    ast.Module(body=[low_fn], type_ignores=[])
                )
                compile(mod, f"{py_path}:{fn.lineno}:{fn.name}", "exec")
                checked_fns += 1
        self.assertGreaterEqual(checked_fns, 120)


if __name__ == "__main__":
    unittest.main()
