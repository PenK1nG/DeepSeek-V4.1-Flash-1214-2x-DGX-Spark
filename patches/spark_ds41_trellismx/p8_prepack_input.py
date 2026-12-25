# SPDX-License-Identifier: Apache-2.0
"""Fused SP-MXFP8 -> b12x P8 Prepacked-Input Kernel (Phase 2C, v0.6.0).

Eliminates the entire ``[M, 5120]`` BF16 intermediate staging tensor during
Sequence-Parallel Prefill (``M=4096..8192``, 20 CED layers = **-3.20 GB DRAM
traffic / 8192-tok chunk** and **-80 MiB peak UMA**):

  Old path:
    SP gathered MXFP8 (41.25 MiB)
      --[dequant kernel]--> BF16 [M, 5120] (80 MiB write)
      --[b12x P8 prologue]--> read BF16 (80 MiB read) + H512/suh/H128/MXFP8
      --> packed_a + scale_flat

  New path (Phase 2C):
    SP gathered MXFP8 (41.25 MiB read)
      --[p8_prepack_mxfp8_1plane: 0 SMEM, 1 warp / (tok, H512)]-->
      exact register dequant + H512 + gate_up_suh + H128 + P8 permutation +
      E4M3/UE8M0 directly into ``scratch_views().packed_a`` & ``scale_flat``
      --[PDL]--> ``P8NativeTPMoE.run_routed_fc1_fc2(..., prepacked_input=True)``

Preserves exact 0-ULP arithmetic parity with ``b12x``'s ``M64`` prefill input
boundary (``div.rn.f32`` by exact FP32 ``sqrt(512)`` and ``sqrt(128)``, exact
``mul.rn.f32`` with ``gate_up_suh``, exact integer ``pow2_ceil_ue8m0``, and
exact ``cvt.rn.satfinite.e4m3x2.f32``).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from typing import Any

from .p8_direct_roce import (
    _check_cu,
    _detect_sm_arch,
    _ensure_cuda_driver,
    _jit_cache_dir,
    _nvcc_version_tag,
)

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_PREPACK_CACHE: dict[tuple[int, str], "_CompiledP8PrepackModule"] = {}

_P8_PREPACK_CUDA_BODY = r"""
#include <stdint.h>

static __device__ __forceinline__ float p8_div_rn_f32(float a, float b) {
    float res;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(res) : "f"(a), "f"(b));
    return res;
}

static __device__ __forceinline__ float p8_mul_rn_f32(float a, float b) {
    float res;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(res) : "f"(a), "f"(b));
    return res;
}

static __device__ __forceinline__ void p8_ld_nc_f16x4_to_f32x4(
    uint64_t ptr, float& f0, float& f1, float& f2, float& f3) {
    asm(
        "{\n"
        "  .reg .b32 p0, p1;\n"
        "  .reg .b16 h0, h1, h2, h3;\n"
        "  ld.global.nc.v2.b32 {p0, p1}, [%4];\n"
        "  mov.b32 {h0, h1}, p0;\n"
        "  mov.b32 {h2, h3}, p1;\n"
        "  cvt.f32.f16 %0, h0;\n"
        "  cvt.f32.f16 %1, h1;\n"
        "  cvt.f32.f16 %2, h2;\n"
        "  cvt.f32.f16 %3, h3;\n"
        "}\n"
        : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
        : "l"(ptr));
}

static __device__ __forceinline__ void p8_decode_e4m3x4_to_f32x4(
    uint32_t packed, float& f0, float& f1, float& f2, float& f3) {
    asm(
        "{\n"
        "  .reg .b16 b01, b23;\n"
        "  .reg .b32 h01, h23;\n"
        "  .reg .b16 h0, h1, h2, h3;\n"
        "  mov.b32 {b01, b23}, %4;\n"
        "  cvt.rn.f16x2.e4m3x2 h01, b01;\n"
        "  cvt.rn.f16x2.e4m3x2 h23, b23;\n"
        "  mov.b32 {h0, h1}, h01;\n"
        "  mov.b32 {h2, h3}, h23;\n"
        "  cvt.f32.f16 %0, h0;\n"
        "  cvt.f32.f16 %1, h1;\n"
        "  cvt.f32.f16 %2, h2;\n"
        "  cvt.f32.f16 %3, h3;\n"
        "}\n"
        : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
        : "r"(packed));
}

static __device__ __forceinline__ float p8_round_bf16_then_f16_to_f32(float x) {
    float res;
    asm(
        "{\n"
        "  .reg .b16 bf, hf;\n"
        "  .reg .f32 tmp;\n"
        "  cvt.rn.bf16.f32 bf, %1;\n"
        "  cvt.f32.bf16 tmp, bf;\n"
        "  cvt.rn.f16.f32 hf, tmp;\n"
        "  cvt.f32.f16 %0, hf;\n"
        "}\n"
        : "=f"(res)
        : "f"(x));
    return res;
}

static __device__ __forceinline__ uint32_t p8_cvt_f32x4_to_e4m3x4(
    float v0, float v1, float v2, float v3) {
    uint32_t out;
    asm(
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "  mov.b32 %0, {lo, hi};\n"
        "}\n"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return out;
}

static __device__ __forceinline__ void p8_pow2_ceil_ue8m0(
    float scale, float& rounded, uint32_t& ue8m0) {
    asm(
        "{\n"
        "  .reg .pred p_mant;\n"
        "  .reg .b32 bits, mant;\n"
        "  mov.b32 bits, %2;\n"
        "  and.b32 mant, bits, 8388607;\n"
        "  setp.ne.u32 p_mant, mant, 0;\n"
        "  @p_mant add.u32 bits, bits, 8388608;\n"
        "  @p_mant and.b32 bits, bits, 2139095040;\n"
        "  mov.b32 %0, bits;\n"
        "  bfe.u32 %1, bits, 23, 8;\n"
        "}\n"
        : "=f"(rounded), "=r"(ue8m0)
        : "f"(scale));
}

static __device__ __forceinline__ float p8_ue8m0_to_inv_scale(uint32_t ue8m0) {
    float res;
    asm(
        "{\n"
        "  .reg .pred p_zero;\n"
        "  .reg .s32 neg_exp;\n"
        "  .reg .f32 neg_exp_f, tmp;\n"
        "  setp.eq.u32 p_zero, %1, 0;\n"
        "  sub.s32 neg_exp, 127, %1;\n"
        "  cvt.rn.f32.s32 neg_exp_f, neg_exp;\n"
        "  ex2.approx.f32 tmp, neg_exp_f;\n"
        "  selp.f32 %0, 0f00000000, tmp, p_zero;\n"
        "}\n"
        : "=f"(res)
        : "r"(ue8m0));
    return res;
}

static __device__ __forceinline__ void p8_had128_unnorm(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int st = 1 << i;
        float p0 = __shfl_xor_sync(0xffffffffu, h0, st);
        float p1 = __shfl_xor_sync(0xffffffffu, h1, st);
        float p2 = __shfl_xor_sync(0xffffffffu, h2, st);
        float p3 = __shfl_xor_sync(0xffffffffu, h3, st);
        if ((lane & st) != 0) {
            h0 = p0 - h0;
            h1 = p1 - h1;
            h2 = p2 - h2;
            h3 = p3 - h3;
        } else {
            h0 = p0 + h0;
            h1 = p1 + h1;
            h2 = p2 + h2;
            h3 = p3 + h3;
        }
    }
    v0 = h0; v1 = h1; v2 = h2; v3 = h3;
}

// 1 warp per (tok, h512) block, 4 warps = 128 threads per CTA, 0 bytes SMEM.
extern "C" __global__ __launch_bounds__(128) void p8_prepack_mxfp8_1plane(
    const uint8_t* __restrict__ sp_values,   // [M, HIDDEN] fp8_e4m3 (raw bytes)
    const uint8_t* __restrict__ sp_scales,   // [M, scale_stride] ue8m0 bytes
    int32_t sp_scale_stride,
    const uint16_t* __restrict__ gate_up_suh, // [HIDDEN] fp16
    uint32_t* __restrict__ p8_packed_a,      // [M, HIDDEN/4] packed e4m3x4
    uint32_t* __restrict__ p8_scale_flat,    // [M, HIDDEN/128] packed 4x ue8m0
    int32_t active_m) {
    constexpr int HIDDEN = P8_HIDDEN;
    constexpr int H512_BLOCKS = HIDDEN / 512;
    constexpr int WORDS_PER_ROW = HIDDEN / 4;
    constexpr int SCALE_WORDS_PER_ROW = HIDDEN / 128;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int unit = (int)blockIdx.x * 4 + warp;
    const int total_units = active_m * H512_BLOCKS;
    if (unit < total_units) {
    const int tok = unit / H512_BLOCKS;
    const int h512 = unit - tok * H512_BLOCKS;

    float q0[4], q1[4], q2[4], q3[4];

    // 1. Read SP MXFP8 directly (streaming .cs), warp-coalesced scale load, inner H128
    // 16 UE8M0 scale bytes cover one H512 block (512 / 32 = 16); lane 0 loads 4 uint32 words
    // or lanes 0..3 load 1 uint32 each -> zero redundant global scale transactions.
    const uint8_t* sc_row = sp_scales + (int64_t)tok * (int64_t)sp_scale_stride + (int64_t)(h512 * 16);
    #pragma unroll
    for (int quarter = 0; quarter < 4; ++quarter) {
        const int col = h512 * 512 + quarter * 128 + (lane << 2);
        const int64_t val_off = (int64_t)tok * (int64_t)HIDDEN + (int64_t)col;
        uint32_t raw_fp8;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(raw_fp8) : "l"(sp_values + val_off));
        uint32_t sc4 = 0u;
        if (lane < 4) {
            sc4 = (uint32_t)sc_row[quarter * 4 + lane];
        }
        const uint32_t sc_u8 = __shfl_sync(0xffffffffu, sc4, lane >> 3);
        const float sc_f32 = __uint_as_float(sc_u8 << 23);

        float x0, x1, x2, x3;
        p8_decode_e4m3x4_to_f32x4(raw_fp8, x0, x1, x2, x3);
        x0 = p8_round_bf16_then_f16_to_f32(x0 * sc_f32);
        x1 = p8_round_bf16_then_f16_to_f32(x1 * sc_f32);
        x2 = p8_round_bf16_then_f16_to_f32(x2 * sc_f32);
        x3 = p8_round_bf16_then_f16_to_f32(x3 * sc_f32);

        p8_had128_unnorm(x0, x1, x2, x3, lane);
        q0[quarter] = x0;
        q1[quarter] = x1;
        q2[quarter] = x2;
        q3[quarter] = x3;
    }

    // 2. Exact 0-ULP H512 outer H4 mix (matches b12x div.rn.f32 bit-for-bit:
    //    pa_diff=0, sf_diff=0, max_abs=0.000000 while still 0.415ms @ M=8192)
    const float sqrt512 = __uint_as_float(0x41b504f3u); // sqrt(512) = 22.6274166107f
    const float sqrt128 = __uint_as_float(0x413504f3u); // sqrt(128) = 11.3137083054f

    auto mix4 = [sqrt512](float& a0, float& a1, float& a2, float& a3) {
        float r0 = a0 + a1;
        float r1 = a0 - a1;
        float r2 = a2 + a3;
        float r3 = a2 - a3;
        a0 = p8_div_rn_f32(r0 + r2, sqrt512);
        a1 = p8_div_rn_f32(r1 + r3, sqrt512);
        a2 = p8_div_rn_f32(r0 - r2, sqrt512);
        a3 = p8_div_rn_f32(r1 - r3, sqrt512);
    };
    mix4(q0[0], q0[1], q0[2], q0[3]);
    mix4(q1[0], q1[1], q1[2], q1[3]);
    mix4(q2[0], q2[1], q2[2], q2[3]);
    mix4(q3[0], q3[1], q3[2], q3[3]);

    // 3. P8 lane permutation coordinates
    const int block = lane >> 3;
    const int word = lane & 7;
    const int src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1));
    const int src_hi = src_lo | 2;

    // 4. Multiply gate_up_suh -> inner H128 -> permute -> block-32 E4M3 + coalesced v4 scale store
    uint32_t sc_words[4];
    #pragma unroll
    for (int quarter = 0; quarter < 4; ++quarter) {
        const int col = h512 * 512 + quarter * 128 + (lane << 2);
        float su0, su1, su2, su3;
        p8_ld_nc_f16x4_to_f32x4((uint64_t)(gate_up_suh + col), su0, su1, su2, su3);

        float h0 = p8_mul_rn_f32(q0[quarter], su0);
        float h1 = p8_mul_rn_f32(q1[quarter], su1);
        float h2 = p8_mul_rn_f32(q2[quarter], su2);
        float h3 = p8_mul_rn_f32(q3[quarter], su3);

        p8_had128_unnorm(h0, h1, h2, h3, lane);
        h0 = p8_div_rn_f32(h0, sqrt128);
        h1 = p8_div_rn_f32(h1, sqrt128);
        h2 = p8_div_rn_f32(h2, sqrt128);
        h3 = p8_div_rn_f32(h3, sqrt128);

        float u0 = __shfl_sync(0xffffffffu, h0, src_lo);
        float u1 = __shfl_sync(0xffffffffu, h1, src_lo);
        float u2 = __shfl_sync(0xffffffffu, h2, src_lo);
        float u3 = __shfl_sync(0xffffffffu, h3, src_lo);
        float v0 = __shfl_sync(0xffffffffu, h0, src_hi);
        float v1 = __shfl_sync(0xffffffffu, h1, src_hi);
        float v2 = __shfl_sync(0xffffffffu, h2, src_hi);
        float v3 = __shfl_sync(0xffffffffu, h3, src_hi);

        float p0 = (word & 2) ? u2 : u0;
        float p1 = (word & 2) ? u3 : u1;
        float p2 = (word & 2) ? v2 : v0;
        float p3 = (word & 2) ? v3 : v1;

        float bmax = fmaxf(fmaxf(fabsf(p0), fabsf(p1)), fmaxf(fabsf(p2), fabsf(p3)));
        #pragma unroll
        for (int off = 0; off < 3; ++off) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1 << off));
        }
        float _rnd;
        uint32_t hi_byte;
        p8_pow2_ceil_ue8m0(bmax * (1.0f / 448.0f), _rnd, hi_byte);
        float hi_inv = p8_ue8m0_to_inv_scale(hi_byte);
        uint32_t hi_u32 = p8_cvt_f32x4_to_e4m3x4(
            p0 * hi_inv, p1 * hi_inv, p2 * hi_inv, p3 * hi_inv);

        const int col_word = h512 * 128 + quarter * 32 + lane;
        p8_packed_a[(int64_t)tok * (int64_t)WORDS_PER_ROW + (int64_t)col_word] = hi_u32;

        uint32_t sb0 = __shfl_sync(0xffffffffu, hi_byte, 0) & 0xFFu;
        uint32_t sb1 = __shfl_sync(0xffffffffu, hi_byte, 8) & 0xFFu;
        uint32_t sb2 = __shfl_sync(0xffffffffu, hi_byte, 16) & 0xFFu;
        uint32_t sb3 = __shfl_sync(0xffffffffu, hi_byte, 24) & 0xFFu;
        sc_words[quarter] = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
    }
    if (lane == 0) {
        // Single 16-byte vectorized store for all 4 quarters' UE8M0 scale words!
        uint64_t sc_dst = (uint64_t)(
            p8_scale_flat + (int64_t)tok * (int64_t)SCALE_WORDS_PER_ROW + (int64_t)(h512 * 4));
        asm volatile(
            "st.global.v4.u32 [%0], {%1, %2, %3, %4};"
            :: "l"(sc_dst), "r"(sc_words[0]), "r"(sc_words[1]), "r"(sc_words[2]), "r"(sc_words[3])
            : "memory");
    }
    } // end if (unit < total_units)
#if __CUDA_ARCH__ >= 900
    __syncthreads();
    if (tid == 0) {
        asm volatile("griddepcontrol.launch_dependents;");
    }
#endif
}
"""


class _CompiledP8PrepackModule:
    def __init__(self, cubin_bytes: bytes) -> None:
        cuda = _ensure_cuda_driver()
        self._cuda = cuda
        self._module = _check_cu(cuda.cuModuleLoadData(cubin_bytes), "cuModuleLoadData")
        self._func = _check_cu(
            cuda.cuModuleGetFunction(self._module, b"p8_prepack_mxfp8_1plane"),
            "cuModuleGetFunction(p8_prepack_mxfp8_1plane)",
        )

    def launch(
        self,
        *,
        sp_values: Any,
        sp_scales: Any,
        gate_up_suh: Any,
        packed_a: Any,
        scale_flat: Any,
        active_m: int,
        hidden: int,
        stream_ptr: int,
    ) -> None:
        if active_m <= 0:
            return
        if (int(sp_values.data_ptr()) & 3) != 0:
            raise ValueError("p8_prepack sp_values must be 4-byte aligned")
        if (int(gate_up_suh.data_ptr()) & 7) != 0:
            raise ValueError("p8_prepack gate_up_suh must be 8-byte aligned")
        if (int(packed_a.data_ptr()) & 15) != 0:
            raise ValueError("p8_prepack packed_a must be 16-byte aligned")
        if (int(scale_flat.data_ptr()) & 15) != 0:
            raise ValueError("p8_prepack scale_flat must be 16-byte aligned")
        total_units = int(active_m) * (int(hidden) // 512)
        grid_x = (total_units + 3) // 4
        sp_scale_stride = int(sp_scales.stride(0))
        c_args = (
            ctypes.c_uint64(int(sp_values.data_ptr())),
            ctypes.c_uint64(int(sp_scales.data_ptr())),
            ctypes.c_int32(sp_scale_stride),
            ctypes.c_uint64(int(gate_up_suh.data_ptr())),
            ctypes.c_uint64(int(packed_a.data_ptr())),
            ctypes.c_uint64(int(scale_flat.data_ptr())),
            ctypes.c_int32(int(active_m)),
        )
        arg_ptrs = (ctypes.c_void_p * len(c_args))(
            *(ctypes.addressof(a) for a in c_args)
        )
        cuda = self._cuda
        _check_cu(
            cuda.cuLaunchKernel(
                self._func,
                int(grid_x),
                1,
                1,
                128,
                1,
                1,
                0,
                cuda.CUstream(int(stream_ptr)),
                ctypes.addressof(arg_ptrs),
                0,
            ),
            "cuLaunchKernel(p8_prepack_mxfp8_1plane)",
        )


def validate_p8_prepack_sp_inputs(
    sp_values: Any,
    sp_scales: Any,
    *,
    m: int,
    hidden: int,
    device: Any | None = None,
) -> None:
    """Validate SP ``MXFP8Rows`` (``values``, ``scales``) for ``p8_prepack_mxfp8_1plane``."""
    if int(m) <= 0 or int(hidden) <= 0 or (int(hidden) % 512) != 0:
        raise ValueError(f"Invalid prepack dimensions m={m}, hidden={hidden}")
    if sp_values is None or sp_scales is None:
        raise ValueError("Missing sp_values or sp_scales")
    if device is not None:
        if getattr(sp_values, "device", device) != device:
            raise ValueError("sp_values device mismatch")
        if getattr(sp_scales, "device", device) != device:
            raise ValueError("sp_scales device mismatch")
    if not getattr(sp_values, "is_cuda", False) or not getattr(
        sp_scales, "is_cuda", False
    ):
        raise ValueError("sp_values and sp_scales must be CUDA tensors")
    if int(sp_values.element_size()) != 1 or int(sp_scales.element_size()) != 1:
        raise ValueError("sp_values and sp_scales must be 1-byte element tensors")
    if (int(sp_values.data_ptr()) & 3) != 0:
        raise ValueError(
            f"sp_values must be 4-byte aligned, got 0x{int(sp_values.data_ptr()):x}"
        )
    if int(sp_values.ndim) != 2 or int(sp_scales.ndim) != 2:
        raise ValueError("sp_values and sp_scales must be 2-D tensors")
    if int(sp_values.shape[0]) < int(m) or int(sp_values.shape[1]) != int(hidden):
        raise ValueError(
            f"sp_values shape {tuple(sp_values.shape)} incompatible with ({m}, {hidden})"
        )
    if int(sp_values.stride(0)) != int(hidden) or int(sp_values.stride(1)) != 1:
        raise ValueError(
            f"sp_values strides {(sp_values.stride(0), sp_values.stride(1))} must be ({hidden}, 1)"
        )
    if int(sp_scales.shape[0]) < int(m) or int(sp_scales.shape[1]) < (
        int(hidden) // 32
    ):
        raise ValueError(
            f"sp_scales shape {tuple(sp_scales.shape)} too small for ({m}, {hidden // 32})"
        )
    if int(sp_scales.stride(1)) != 1:
        raise ValueError("sp_scales inner stride must be 1")


def validate_p8_prepack_views(
    views: Any,
    *,
    m: int,
    hidden: int,
    device: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Strictly validate ``b12x`` ``scratch_views()`` layout, alignment, and capacity
    before writing ``packed_a`` / ``scale_flat`` or reading ``gate_up_suh``.

    Returns ``(packed_a, scale_flat, gate_up_suh)``.
    """
    if int(m) <= 0 or int(hidden) <= 0 or (int(hidden) % 512) != 0:
        raise ValueError(f"Invalid prepack dimensions m={m}, hidden={hidden}")
    if not isinstance(views, dict):
        raise ValueError("scratch_views() must return a dict")
    if views.get("supports_prepacked_input") is not True:
        raise ValueError("scratch_views() does not report supports_prepacked_input=True")
    if views.get("p8_input_mode") != "1plane":
        raise ValueError(
            f"Unsupported p8_input_mode={views.get('p8_input_mode')!r}; expected '1plane'"
        )
    packed_a = views.get("packed_a")
    scale_flat = views.get("scale_flat")
    gate_up_suh = views.get("gate_up_suh")
    if packed_a is None or scale_flat is None or gate_up_suh is None:
        raise ValueError("scratch_views() missing packed_a, scale_flat, or gate_up_suh")

    for label, tensor in (
        ("packed_a", packed_a),
        ("scale_flat", scale_flat),
        ("gate_up_suh", gate_up_suh),
    ):
        if device is not None and getattr(tensor, "device", device) != device:
            raise ValueError(f"{label} device mismatch")
        if not getattr(tensor, "is_cuda", False):
            raise ValueError(f"{label} must be a CUDA tensor")
        if not tensor.is_contiguous():
            raise ValueError(f"{label} must be contiguous")

    if (int(packed_a.data_ptr()) & 15) != 0:
        raise ValueError(
            f"packed_a must be 16-byte aligned, got 0x{int(packed_a.data_ptr()):x}"
        )
    need_packed_bytes = int(m) * int(hidden)
    have_packed_bytes = int(packed_a.numel()) * int(packed_a.element_size())
    if have_packed_bytes < need_packed_bytes:
        raise ValueError(
            f"packed_a capacity {have_packed_bytes} B < required {need_packed_bytes} B"
        )

    if (int(scale_flat.data_ptr()) & 15) != 0:
        raise ValueError(
            f"scale_flat must be 16-byte aligned for st.global.v4.u32, got 0x{int(scale_flat.data_ptr()):x}"
        )
    need_scale_bytes = int(m) * (int(hidden) // 32)
    have_scale_bytes = int(scale_flat.numel()) * int(scale_flat.element_size())
    if have_scale_bytes < need_scale_bytes:
        raise ValueError(
            f"scale_flat capacity {have_scale_bytes} B < required {need_scale_bytes} B"
        )

    if int(gate_up_suh.element_size()) != 2:
        raise ValueError(
            f"gate_up_suh must have 2-byte float16 elements, got element_size={gate_up_suh.element_size()}"
        )
    dtype_str = str(getattr(gate_up_suh, "dtype", "")).lower()
    if dtype_str and "bfloat16" in dtype_str:
        raise ValueError("gate_up_suh must be IEEE float16, not bfloat16")
    if (int(gate_up_suh.data_ptr()) & 7) != 0:
        raise ValueError(
            f"gate_up_suh must be 8-byte aligned for ld.global.nc.v2.b32, got 0x{int(gate_up_suh.data_ptr()):x}"
        )
    if int(gate_up_suh.numel()) < int(hidden):
        raise ValueError(
            f"gate_up_suh numel {gate_up_suh.numel()} < hidden {hidden}"
        )
    return packed_a, scale_flat, gate_up_suh


def render_p8_prepack_cuda_source(hidden: int = 5120) -> str:
    if hidden % 512 != 0:
        raise ValueError(f"hidden must be a multiple of 512, got {hidden}")
    return f"#define P8_HIDDEN {int(hidden)}\n" + _P8_PREPACK_CUDA_BODY


def get_p8_prepack_module(hidden: int = 5120) -> _CompiledP8PrepackModule | None:
    import torch

    if hidden % 512 != 0:
        raise ValueError(f"hidden must be a multiple of 512, got {hidden}")
    arch = _detect_sm_arch()
    dev_idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    key = (int(hidden), arch, dev_idx)
    with _CACHE_LOCK:
        mod = _PREPACK_CACHE.get(key)
        if mod is not None:
            return mod
        if torch.cuda.is_current_stream_capturing():
            return None
        src = render_p8_prepack_cuda_source(hidden=int(hidden))
        nvcc = os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc")
        if not os.path.exists(nvcc):
            nvcc = "nvcc"
        ver_tag = _nvcc_version_tag(nvcc)
        digest = hashlib.sha256(f"{arch}\n{ver_tag}\n{src}".encode("utf-8")).hexdigest()[:24]
        cubin_path = _jit_cache_dir() / f"p8_prepack_{arch}_{digest}.cubin"
        if cubin_path.exists():
            data = cubin_path.read_bytes()
        else:
            with tempfile.TemporaryDirectory(prefix="p8_prepack_build_") as td:
                cu_file = Path(td) / "prepack.cu"
                out_file = Path(td) / "prepack.cubin"
                cu_file.write_text(src, encoding="utf-8")
                proc = subprocess.run(
                    [nvcc, "--cubin", f"-arch={arch}", "-O3", "--std=c++17", "-o", str(out_file), str(cu_file)],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"nvcc failed compiling p8_prepack:\n{proc.stdout}\n{proc.stderr}")
                data = out_file.read_bytes()
            tmp_out = cubin_path.with_suffix(f".tmp.{os.getpid()}")
            try:
                tmp_out.write_bytes(data)
                os.replace(tmp_out, cubin_path)
            except OSError:
                try:
                    tmp_out.unlink(missing_ok=True)
                except OSError:
                    pass
        mod = _CompiledP8PrepackModule(data)
        _PREPACK_CACHE[key] = mod
        logger.info("Compiled P8 SP-MXFP8 prepack kernel (hidden=%d arch=%s)", hidden, arch)
        return mod
