# SPDX-License-Identifier: Apache-2.0
"""DirectMesh RoCE & Banded-SP P8 Coupled Top-K Reducer for 2x DGX Spark (v0.6.0).

Replaces the standalone ``P8CoupledTopKSumKernel`` + ``p8_out.add_(shared)`` +
``tensor_model_parallel_all_reduce`` chain on ``TrellisMXTileLangHybridExperts``
by consuming ``P8NativeTPMoE.run_routed_fc1_fc2(..., mode_flags=2)``'s raw
``route_output`` via SM120/SM121 PDL and writing BF16x4 vectors directly into:

  1. **DirectMesh Decode Producer** (``M <= DIRECT_ROCE_MAX_ROWS``):
     - Writes aligned 8-byte ``BF16x4`` packs (``st.global.v2.u32``, 256 B/warp)
       directly into SparkNet's pinned ``send[seq & 1]`` slot.
     - Executes the exact SparkNet ``tl_roce_stage_epilogue_last`` helper
       rendered verbatim from ``spark_ds41.tilelang.roce_direct.render_direct_source(spec)``
       (GPU-scope arrival counter + final-CTA ``fence.acq_rel.sys`` + multi-lane
       NIC doorbell + ``griddepcontrol.launch_dependents``).
     - Allows ``spark_ds41.model.moe`` to return ``DirectRocePending`` so
       ``next_layer.mhc.project_streams_roce`` consumes the reduced output with
       zero intermediate staging buffer and overlapped RDMA.

  2. **Banded SP Prefill Producer** (``M > max_cg`` with ``sp_prefill``):
     - Reduces a caller-specified ``(row_start, num_rows, col_block_start, num_col_blocks)``
       owner slice directly into SparkNet's UMA slab send buffer for
       ``sp_prefill.project_exchange_banded()``, eliminating the full-width
       ``[M, 5120]`` BF16 staging write/read and ``_deferred_copy`` pass.

Bit-Exact Arithmetic Parity Contract (0-ULP vs ``b12x`` ``P8CoupledTopKSumKernel``):
  - ``fp16_routes=False`` (Small-M RP2): ``ld.global.cs.v4.f32`` router-order
    weighted FP32 accumulation -> final H512 (inner H128 + outer H4 butterfly).
  - ``fp16_routes=True`` (Grouped compact FP16): ``ld.global.cs.v2.b32`` unpack
    to FP32 -> router-order weighted FP32 accumulation -> inner H128 -> exact
    IEEE-754 ``mul.rn.f32`` with ``down_svh`` -> final H512.
  - ``shared_mode=0``: no shared addend.
  - ``shared_mode=1`` (eager shared): ``BF16(r_fp32 + s_bf16)`` — bit-identical
    to ``P8CoupledTopKSumKernel(accumulate_output=True)``.
  - ``shared_mode=2`` (deferred shared): ``BF16(BF16(r_fp32) + s_bf16)`` —
    bit-identical to ``p8_out.add_(shared_out)`` after BF16 reducer output.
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

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_MODULE_CACHE: dict[tuple[Any, ...], "_CompiledP8RoceModule"] = {}
_DRIVER_INIT_DONE = False


def _ensure_cuda_driver():
    import torch
    from cuda.bindings import driver as cuda

    global _DRIVER_INIT_DONE
    if not _DRIVER_INIT_DONE:
        err = cuda.cuInit(0)[0]
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuInit failed: {err}")
        _DRIVER_INIT_DONE = True
    # Ensure PyTorch's primary CUDA context is bound on the calling thread
    err, ctx = cuda.cuCtxGetCurrent()
    if err != cuda.CUresult.CUDA_SUCCESS or ctx is None or int(ctx) == 0:
        torch.cuda.init()
        _ = torch.empty(0, device="cuda")
    return cuda


def _check_cu(res: Any, op: str) -> Any:
    from cuda.bindings import driver as cuda

    if isinstance(res, tuple):
        err = res[0]
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA driver {op} failed: {err}")
        return res[1] if len(res) == 2 else res[1:]
    if res != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver {op} failed: {res}")
    return None


def _detect_sm_arch() -> str:
    import torch

    major, minor = torch.cuda.get_device_capability()
    if major >= 12:
        return f"sm_{major}{minor}a"
    if major == 9 and minor == 0:
        return "sm_90a"
    return f"sm_{major}{minor}"


def _jit_cache_dir() -> Path:
    for env_key in ("SPARK_P8_ROCE_CACHE_DIR", "TILELANG_CACHE_DIR", "VLLM_CACHE_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            d = Path(val) / "p8_roce_cubins"
            d.mkdir(parents=True, exist_ok=True)
            return d
    d = Path("/cache/jit/p8_roce_cubins")
    try:
        d.mkdir(parents=True, exist_ok=True)
        return d
    except OSError:
        d = Path(tempfile.gettempdir()) / "spark_p8_roce_cubins"
        d.mkdir(parents=True, exist_ok=True)
        return d


# Core CUDA device source — bit-exact mirror of b12x P8CoupledTopKSumKernel
# with DirectMesh RoCE epilogue (using SparkNet's rendered header verbatim)
# and Banded SP Prefill slice writer.
_P8_ROCE_KERNEL_BODY = r"""
#include <stdint.h>
#include <cuda_bf16.h>

static __device__ __forceinline__ float p8_mul_rn_f32(float a, float b) {
    float res;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(res) : "f"(a), "f"(b));
    return res;
}

static __device__ __forceinline__ void p8_ld_global_cs_v4_f32(
    uint64_t ptr, float& r0, float& r1, float& r2, float& r3) {
    asm volatile(
        "ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3)
        : "l"(ptr)
        : "memory");
}

static __device__ __forceinline__ void p8_ld_global_cs_v2_u32(
    uint64_t ptr, uint32_t& p0, uint32_t& p1) {
    asm volatile(
        "ld.global.cs.v2.b32 {%0, %1}, [%2];"
        : "=r"(p0), "=r"(p1)
        : "l"(ptr)
        : "memory");
}

static __device__ __forceinline__ void p8_ld_global_nc_f16x4_to_f32x4(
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

static __device__ __forceinline__ void p8_unpack_f16x4_to_f32x4(
    uint32_t p0, uint32_t p1, float& f0, float& f1, float& f2, float& f3) {
    asm(
        "{\n"
        "  .reg .b16 h0, h1, h2, h3;\n"
        "  mov.b32 {h0, h1}, %4;\n"
        "  mov.b32 {h2, h3}, %5;\n"
        "  cvt.f32.f16 %0, h0;\n"
        "  cvt.f32.f16 %1, h1;\n"
        "  cvt.f32.f16 %2, h2;\n"
        "  cvt.f32.f16 %3, h3;\n"
        "}\n"
        : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
        : "r"(p0), "r"(p1));
}

static __device__ __forceinline__ void p8_ld_global_bf16x4_to_f32x4(
    uint64_t ptr, float& f0, float& f1, float& f2, float& f3) {
    asm volatile(
        "{\n"
        "  .reg .b32 p0, p1;\n"
        "  .reg .b32 b0, b1, b2, b3;\n"
        "  ld.global.cs.v2.b32 {p0, p1}, [%4];\n"
        "  shl.b32 b0, p0, 16;\n"
        "  and.b32 b1, p0, 0xffff0000;\n"
        "  shl.b32 b2, p1, 16;\n"
        "  and.b32 b3, p1, 0xffff0000;\n"
        "  mov.b32 %0, b0;\n"
        "  mov.b32 %1, b1;\n"
        "  mov.b32 %2, b2;\n"
        "  mov.b32 %3, b3;\n"
        "}\n"
        : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
        : "l"(ptr)
        : "memory");
}

static __device__ __forceinline__ uint32_t p8_pack_f32x2_to_bf16x2(float a, float b) {
    uint32_t res;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(a), "f"(b));
    return res;
}

static __device__ __forceinline__ void p8_unpack_bf16x2_to_f32x2(
    uint32_t p, float& a, float& b) {
    uint32_t b0 = p << 16;
    uint32_t b1 = p & 0xffff0000u;
    a = __uint_as_float(b0);
    b = __uint_as_float(b1);
}

static __device__ __forceinline__ void p8_st_global_v2_u32(
    uint64_t ptr, uint32_t u0, uint32_t u1) {
    asm volatile("st.global.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(u0), "r"(u1) : "memory");
}

static __device__ __forceinline__ void p8_had128_quad(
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
    const float scale = 0.088388347648f;
    v0 = h0 * scale;
    v1 = h1 * scale;
    v2 = h2 * scale;
    v3 = h3 * scale;
}

template <int TOPK, int HIDDEN, int EXPERTS, int INTERMEDIATE, bool FP16_ROUTES, int SHARED_MODE, bool USE_PDL_WAIT>
static __device__ __forceinline__ void p8_compute_h512_bf16x4(
    const void* __restrict__ routes_ptr,
    const float* __restrict__ weights,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* __restrict__ scale_component_packed,
    const void* __restrict__ shared_ptr,
    float* __restrict__ smem,
    int token,
    int out_block_col,
    int warp,
    int lane,
    uint32_t& out_u01,
    uint32_t& out_u23,
    int route_row_stride_elems = HIDDEN,
    int route_col_offset_elems = -1) {
    const int in_block_col = warp * 128 + (lane << 2);
    const int col = out_block_col + in_block_col;
    const int route_col =
        (route_col_offset_elems >= 0) ? (route_col_offset_elems + in_block_col) : col;
    const int64_t row0 = (int64_t)token * (int64_t)TOPK;

    // Hoist ONLY FC2- and stream-independent loads (topk_ids, weights, down_svh)
    // ABOVE griddepcontrol.wait. shared_ptr MUST be loaded strictly BELOW
    // griddepcontrol.wait so PDL overlap never speculatively reads shared_out
    // before prior stream events / side-stream shared_experts producers drain.
    float w_arr[TOPK];
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        int eid = topk_ids[row0 + k];
        w_arr[k] = (eid < 0 || eid >= EXPERTS) ? 0.0f : weights[row0 + k];
    }
    float svh0 = 0.0f, svh1 = 0.0f, svh2 = 0.0f, svh3 = 0.0f;
    if constexpr (FP16_ROUTES) {
        const int64_t svh_elem =
            (int64_t)HIDDEN + (int64_t)(EXPERTS * 3) * (int64_t)INTERMEDIATE + (int64_t)col;
        p8_ld_global_nc_f16x4_to_f32x4(
            (uint64_t)(scale_component_packed + svh_elem), svh0, svh1, svh2, svh3);
    }

    if constexpr (USE_PDL_WAIT) {
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.wait;");
#endif
    }

    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    if constexpr (SHARED_MODE == 1 || SHARED_MODE == 2) {
        const uint64_t sh_ptr =
            (uint64_t)shared_ptr + 2ULL * ((uint64_t)token * (uint64_t)HIDDEN + (uint64_t)col);
        p8_ld_global_bf16x4_to_f32x4(sh_ptr, e0, e1, e2, e3);
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if constexpr (!FP16_ROUTES) {
        const int64_t r_stride_bytes = (int64_t)route_row_stride_elems * 4LL;
        const uint64_t r_ptr0 =
            (uint64_t)routes_ptr
            + (row0 * (int64_t)route_row_stride_elems + (int64_t)route_col) * 4ULL;
        float r0_arr[TOPK], r1_arr[TOPK], r2_arr[TOPK], r3_arr[TOPK];
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            r0_arr[k] = 0.0f; r1_arr[k] = 0.0f; r2_arr[k] = 0.0f; r3_arr[k] = 0.0f;
            if (w_arr[k] != 0.0f) {
                p8_ld_global_cs_v4_f32(
                    r_ptr0 + (uint64_t)k * (uint64_t)r_stride_bytes,
                    r0_arr[k], r1_arr[k], r2_arr[k], r3_arr[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            float wk = w_arr[k];
            if (wk != 0.0f) {
                a0 += wk * r0_arr[k];
                a1 += wk * r1_arr[k];
                a2 += wk * r2_arr[k];
                a3 += wk * r3_arr[k];
            }
        }
    } else {
        const int64_t r_stride_bytes = (int64_t)route_row_stride_elems * 2LL;
        const uint64_t r_ptr0 =
            (uint64_t)routes_ptr
            + (row0 * (int64_t)route_row_stride_elems + (int64_t)route_col) * 2ULL;
        uint32_t p0_arr[TOPK], p1_arr[TOPK];
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            p0_arr[k] = 0u; p1_arr[k] = 0u;
            if (w_arr[k] != 0.0f) {
                p8_ld_global_cs_v2_u32(
                    r_ptr0 + (uint64_t)k * (uint64_t)r_stride_bytes,
                    p0_arr[k], p1_arr[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            float wk = w_arr[k];
            if (wk != 0.0f) {
                float x0, x1, x2, x3;
                p8_unpack_f16x4_to_f32x4(p0_arr[k], p1_arr[k], x0, x1, x2, x3);
                a0 += wk * x0;
                a1 += wk * x1;
                a2 += wk * x2;
                a3 += wk * x3;
            }
        }
        p8_had128_quad(a0, a1, a2, a3, lane);
        a0 = p8_mul_rn_f32(a0, svh0);
        a1 = p8_mul_rn_f32(a1, svh1);
        a2 = p8_mul_rn_f32(a2, svh2);
        a3 = p8_mul_rn_f32(a3, svh3);
    }

    // Final H512: inner H128 -> shared memory -> cross-warp outer H4 butterfly
    p8_had128_quad(a0, a1, a2, a3, lane);
    const int local = warp * 128 + (lane << 2);
    *reinterpret_cast<float4*>(smem + local) = make_float4(a0, a1, a2, a3);
    __syncthreads();

    const int l4 = lane << 2;
    const float4 v0 = *reinterpret_cast<const float4*>(smem + l4);
    const float4 v1 = *reinterpret_cast<const float4*>(smem + 128 + l4);
    const float4 v2 = *reinterpret_cast<const float4*>(smem + 256 + l4);
    const float4 v3 = *reinterpret_cast<const float4*>(smem + 384 + l4);

    float y0, y1, y2, y3;
    const float half = 0.5f;
    if (warp == 0) {
        y0 = half * (v0.x + v1.x + v2.x + v3.x);
        y1 = half * (v0.y + v1.y + v2.y + v3.y);
        y2 = half * (v0.z + v1.z + v2.z + v3.z);
        y3 = half * (v0.w + v1.w + v2.w + v3.w);
    } else if (warp == 1) {
        y0 = half * (v0.x - v1.x + v2.x - v3.x);
        y1 = half * (v0.y - v1.y + v2.y - v3.y);
        y2 = half * (v0.z - v1.z + v2.z - v3.z);
        y3 = half * (v0.w - v1.w + v2.w - v3.w);
    } else if (warp == 2) {
        y0 = half * (v0.x + v1.x - v2.x - v3.x);
        y1 = half * (v0.y + v1.y - v2.y - v3.y);
        y2 = half * (v0.z + v1.z - v2.z - v3.z);
        y3 = half * (v0.w + v1.w - v2.w - v3.w);
    } else {
        y0 = half * (v0.x - v1.x - v2.x + v3.x);
        y1 = half * (v0.y - v1.y - v2.y + v3.y);
        y2 = half * (v0.z - v1.z - v2.z + v3.z);
        y3 = half * (v0.w - v1.w - v2.w + v3.w);
    }

    if constexpr (SHARED_MODE == 1) {
        // Eager shared: BF16(r_fp32 + s_bf16)
        y0 += e0; y1 += e1; y2 += e2; y3 += e3;
        out_u01 = p8_pack_f32x2_to_bf16x2(y0, y1);
        out_u23 = p8_pack_f32x2_to_bf16x2(y2, y3);
    } else if constexpr (SHARED_MODE == 2) {
        // Deferred shared: BF16(BF16(r_fp32) + s_bf16)
        uint32_t r01 = p8_pack_f32x2_to_bf16x2(y0, y1);
        uint32_t r23 = p8_pack_f32x2_to_bf16x2(y2, y3);
        float ry0, ry1, ry2, ry3;
        p8_unpack_bf16x2_to_f32x2(r01, ry0, ry1);
        p8_unpack_bf16x2_to_f32x2(r23, ry2, ry3);
        out_u01 = p8_pack_f32x2_to_bf16x2(ry0 + e0, ry1 + e1);
        out_u23 = p8_pack_f32x2_to_bf16x2(ry2 + e2, ry3 + e3);
    } else {
        out_u01 = p8_pack_f32x2_to_bf16x2(y0, y1);
        out_u23 = p8_pack_f32x2_to_bf16x2(y2, y3);
    }
}

#if ENABLE_DIRECT_ROCE
template <int TOPK, int HIDDEN, int EXPERTS, int INTERMEDIATE, bool FP16_ROUTES, int SHARED_MODE>
__device__ __forceinline__ void p8_roce_combine_impl(
    const void* __restrict__ routes_ptr,
    const float* __restrict__ weights,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* __restrict__ scale_component_packed,
    const void* __restrict__ shared_ptr,
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t send_off,
    int32_t ctrl_off,
    int32_t slot_bytes,
    int32_t stage_index,
    int32_t rung_index,
    int32_t active_m) {
    __shared__ __align__(16) float smem[512];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int BLOCKS_PER_TOKEN = HIDDEN / 512;
    const int unit = (int)blockIdx.x;
    const int token = unit / BLOCKS_PER_TOKEN;
    if (token >= active_m) return;
    const int blk = unit - token * BLOCKS_PER_TOKEN;
    const int out_block_col = blk * 512;
    const int col = out_block_col + warp * 128 + (lane << 2);

    // Preload DirectMesh seq counter before griddepcontrol.wait inside p8_compute_h512_bf16x4
    const uint32_t seq = roce_ld_relaxed_gpu_u32(reinterpret_cast<const uint32_t*>(counters)) + 1u;
    const int64_t send_slot_off =
        (int64_t)send_off + (int64_t)(seq & 1u) * (int64_t)slot_bytes;

    uint32_t u01, u23;
    p8_compute_h512_bf16x4<TOPK, HIDDEN, EXPERTS, INTERMEDIATE, FP16_ROUTES, SHARED_MODE, true>(
        routes_ptr, weights, topk_ids, scale_component_packed, shared_ptr,
        smem, token, out_block_col, warp, lane, u01, u23);
    const int64_t out_elem = (int64_t)token * (int64_t)HIDDEN + (int64_t)col;
    const uint64_t dst = (uint64_t)(region_base + send_slot_off + out_elem * 2LL);
    p8_st_global_v2_u32(dst, u01, u23);

    __syncthreads();
    if (tid == 0) {
        const uint32_t total_ctas = (uint32_t)(active_m * BLOCKS_PER_TOKEN);
        const uint32_t nbytes = (uint32_t)((int64_t)active_m * (int64_t)HIDDEN * 2LL);
        if (tl_roce_stage_epilogue_last(
                counters, stage_index, rung_index, total_ctas,
                region_base + (int64_t)ctrl_off, nbytes, seq) != 0u) {
#if __CUDA_ARCH__ >= 900
            asm volatile("griddepcontrol.launch_dependents;");
#endif
        }
    }
}
#endif

template <int TOPK, int HIDDEN, int EXPERTS, int INTERMEDIATE, bool FP16_ROUTES, int SHARED_MODE>
__device__ __forceinline__ void p8_banded_combine_impl(
    const void* __restrict__ routes_ptr,
    const float* __restrict__ weights,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* __restrict__ scale_component_packed,
    const void* __restrict__ shared_ptr,
    void* __restrict__ dst_ptr,
    int32_t row_start,
    int32_t num_rows,
    int32_t col_block_start,
    int32_t num_col_blocks,
    int32_t dst_row_stride_elems,
    int32_t route_row_stride_elems,
    int32_t route_col_offset_elems) {
    __shared__ __align__(16) float smem[512];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int unit = (int)blockIdx.x;
    const int local_row = unit / num_col_blocks;
    const int local_blk = unit - local_row * num_col_blocks;
    if (local_row >= num_rows) return;

    const int token = row_start + local_row;
    const int out_block_col = (col_block_start + local_blk) * 512;
    const int local_col = local_blk * 512 + warp * 128 + (lane << 2);
    const int r_col_off =
        (route_col_offset_elems >= 0) ? (route_col_offset_elems + local_blk * 512) : -1;

    uint32_t u01, u23;
    p8_compute_h512_bf16x4<TOPK, HIDDEN, EXPERTS, INTERMEDIATE, FP16_ROUTES, SHARED_MODE, false>(
        routes_ptr, weights, topk_ids, scale_component_packed, shared_ptr,
        smem, token, out_block_col, warp, lane, u01, u23,
        route_row_stride_elems, r_col_off);
    const int64_t dst_elem =
        (int64_t)local_row * (int64_t)dst_row_stride_elems + (int64_t)local_col;
    p8_st_global_v2_u32((uint64_t)dst_ptr + (uint64_t)dst_elem * 2ULL, u01, u23);
}

template <int TOPK, int HIDDEN, int EXPERTS, int INTERMEDIATE, bool FP16_ROUTES, int SHARED_MODE>
__device__ __forceinline__ void p8_banded_direct_impl(
    const void* __restrict__ routes_ptr,
    const float* __restrict__ weights,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* __restrict__ scale_component_packed,
    const void* __restrict__ shared_ptr,
    void* __restrict__ send_ptr,
    void* __restrict__ recv_self_ptr,
    int32_t num_tokens_m,
    int32_t self_rank,
    int32_t world_size,
    int32_t local_rows,
    int32_t ab_remap,
    int32_t col_block_start,
    int32_t num_col_blocks,
    int32_t route_row_stride_elems,
    int32_t route_col_offset_elems) {
    __shared__ __align__(16) float smem[512];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int unit = (int)blockIdx.x;
    const int logical_row = unit / num_col_blocks;
    const int local_blk = unit - logical_row * num_col_blocks;
    const int total_padded = world_size * local_rows;
    if (logical_row >= total_padded) return;

    const int owner = logical_row / local_rows;
    const int in_owner_row = logical_row - owner * local_rows;
    const int band_width = num_col_blocks * 512;
    const int local_col = local_blk * 512 + warp * 128 + (lane << 2);
    uint64_t dst_base = (owner == self_rank)
        ? (uint64_t)recv_self_ptr
        : ((uint64_t)send_ptr + (uint64_t)owner * (uint64_t)local_rows * (uint64_t)band_width * 2ULL);
    const int64_t dst_elem =
        (int64_t)in_owner_row * (int64_t)band_width + (int64_t)local_col;

    const int orig_pos = owner * local_rows + in_owner_row;
    if (orig_pos >= num_tokens_m) {
        p8_st_global_v2_u32(dst_base + (uint64_t)dst_elem * 2ULL, 0u, 0u);
        return;
    }

    int token = orig_pos;
    if (ab_remap != 0) {
        const int qa = (ab_remap > 1) ? ab_remap : (local_rows >> 1);
        const int qb = local_rows - qa;
        const int ma = world_size * qa;
        if (in_owner_row < qa) {
            token = owner * qa + in_owner_row;
        } else {
            token = ma + owner * qb + (in_owner_row - qa);
        }
    }

    const int out_block_col = (col_block_start + local_blk) * 512;
    const int r_col_off =
        (route_col_offset_elems >= 0) ? (route_col_offset_elems + local_blk * 512) : -1;

    uint32_t u01, u23;
    p8_compute_h512_bf16x4<TOPK, HIDDEN, EXPERTS, INTERMEDIATE, FP16_ROUTES, SHARED_MODE, false>(
        routes_ptr, weights, topk_ids, scale_component_packed, shared_ptr,
        smem, token, out_block_col, warp, lane, u01, u23,
        route_row_stride_elems, r_col_off);
    p8_st_global_v2_u32(dst_base + (uint64_t)dst_elem * 2ULL, u01, u23);
}

#define DEFINE_P8_BANDED_ENTRY(NAME, FP16_FLAG, SH_MODE) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    const void* routes_ptr, const float* weights, const int32_t* topk_ids, \
    const uint16_t* scale_component_packed, const void* shared_ptr, \
    void* dst_ptr, int32_t row_start, int32_t num_rows, \
    int32_t col_block_start, int32_t num_col_blocks, int32_t dst_row_stride_elems, \
    int32_t route_row_stride_elems, int32_t route_col_offset_elems) { \
    p8_banded_combine_impl<P8_TOPK, P8_HIDDEN, P8_EXPERTS, P8_INTERMEDIATE, FP16_FLAG, SH_MODE>( \
        routes_ptr, weights, topk_ids, scale_component_packed, shared_ptr, \
        dst_ptr, row_start, num_rows, col_block_start, num_col_blocks, dst_row_stride_elems, \
        route_row_stride_elems, route_col_offset_elems); \
}

#define DEFINE_P8_BANDED_DIRECT_ENTRY(NAME, FP16_FLAG, SH_MODE) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    const void* routes_ptr, const float* weights, const int32_t* topk_ids, \
    const uint16_t* scale_component_packed, const void* shared_ptr, \
    void* send_ptr, void* recv_self_ptr, int32_t num_tokens_m, \
    int32_t self_rank, int32_t world_size, int32_t local_rows, int32_t ab_remap, \
    int32_t col_block_start, int32_t num_col_blocks, \
    int32_t route_row_stride_elems, int32_t route_col_offset_elems) { \
    p8_banded_direct_impl<P8_TOPK, P8_HIDDEN, P8_EXPERTS, P8_INTERMEDIATE, FP16_FLAG, SH_MODE>( \
        routes_ptr, weights, topk_ids, scale_component_packed, shared_ptr, \
        send_ptr, recv_self_ptr, num_tokens_m, self_rank, world_size, local_rows, ab_remap, \
        col_block_start, num_col_blocks, route_row_stride_elems, route_col_offset_elems); \
}

DEFINE_P8_BANDED_ENTRY(p8_banded_fp32_sh0, false, 0)
DEFINE_P8_BANDED_ENTRY(p8_banded_fp32_sh1, false, 1)
DEFINE_P8_BANDED_ENTRY(p8_banded_fp32_sh2, false, 2)
DEFINE_P8_BANDED_ENTRY(p8_banded_fp16_sh0, true, 0)
DEFINE_P8_BANDED_ENTRY(p8_banded_fp16_sh1, true, 1)
DEFINE_P8_BANDED_ENTRY(p8_banded_fp16_sh2, true, 2)

DEFINE_P8_BANDED_DIRECT_ENTRY(p8_banded_direct_fp32_sh0, false, 0)
DEFINE_P8_BANDED_DIRECT_ENTRY(p8_banded_direct_fp32_sh1, false, 1)
DEFINE_P8_BANDED_DIRECT_ENTRY(p8_banded_direct_fp32_sh2, false, 2)
DEFINE_P8_BANDED_DIRECT_ENTRY(p8_banded_direct_fp16_sh0, true, 0)
DEFINE_P8_BANDED_DIRECT_ENTRY(p8_banded_direct_fp16_sh1, true, 1)
DEFINE_P8_BANDED_DIRECT_ENTRY(p8_banded_direct_fp16_sh2, true, 2)

#if ENABLE_DIRECT_ROCE
#define DEFINE_P8_ROCE_ENTRY(NAME, FP16_FLAG, SH_MODE) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
    const void* routes_ptr, const float* weights, const int32_t* topk_ids, \
    const uint16_t* scale_component_packed, const void* shared_ptr, \
    int32_t* counters, int64_t region_base, int32_t send_off, int32_t ctrl_off, \
    int32_t slot_bytes, int32_t stage_index, int32_t rung_index, int32_t active_m) { \
    p8_roce_combine_impl<P8_TOPK, P8_HIDDEN, P8_EXPERTS, P8_INTERMEDIATE, FP16_FLAG, SH_MODE>( \
        routes_ptr, weights, topk_ids, scale_component_packed, shared_ptr, \
        counters, region_base, send_off, ctrl_off, slot_bytes, \
        stage_index, rung_index, active_m); \
}

DEFINE_P8_ROCE_ENTRY(p8_roce_fp32_sh0, false, 0)
DEFINE_P8_ROCE_ENTRY(p8_roce_fp32_sh1, false, 1)
DEFINE_P8_ROCE_ENTRY(p8_roce_fp32_sh2, false, 2)
DEFINE_P8_ROCE_ENTRY(p8_roce_fp16_sh0, true, 0)
DEFINE_P8_ROCE_ENTRY(p8_roce_fp16_sh1, true, 1)
DEFINE_P8_ROCE_ENTRY(p8_roce_fp16_sh2, true, 2)
#endif
"""


def render_p8_roce_cuda_source(
    *,
    topk: int,
    hidden: int,
    experts: int,
    intermediate: int,
    direct_roce_header: str | None = None,
) -> str:
    """Render the complete CUDA C++ translation unit for ``nvcc --cubin``."""
    if hidden % 512 != 0:
        raise ValueError(f"hidden must be a multiple of 512, got {hidden}")
    header_lines = [
        "#include <stdint.h>",
        f"#define P8_TOPK {int(topk)}",
        f"#define P8_HIDDEN {int(hidden)}",
        f"#define P8_EXPERTS {int(experts)}",
        f"#define P8_INTERMEDIATE {int(intermediate)}",
        f"#define ENABLE_DIRECT_ROCE {1 if direct_roce_header else 0}",
        "",
    ]
    if direct_roce_header:
        header_lines.append(direct_roce_header)
        header_lines.append("")
    header_lines.append(_P8_ROCE_KERNEL_BODY)
    return "\n".join(header_lines)


_NVCC_VERSION_TAG: str | None = None


def _nvcc_version_tag(nvcc: str) -> str:
    """Return a cached compiler-version string so CUDA 13.3 vs 13.5 cubins never collide."""
    global _NVCC_VERSION_TAG
    if _NVCC_VERSION_TAG is not None:
        return _NVCC_VERSION_TAG
    tag = "unknown"
    try:
        proc = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0 and proc.stdout:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            tag = "|".join(lines[-2:]) if len(lines) >= 2 else lines[0]
    except Exception:
        pass
    try:
        import torch

        tag = f"{tag}|torch_cuda={getattr(torch.version, 'cuda', 'none')}"
    except Exception:
        pass
    _NVCC_VERSION_TAG = tag
    return tag


def _compile_cubin(source: str, arch: str) -> bytes:
    nvcc = os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc")
    if not os.path.exists(nvcc):
        nvcc = "nvcc"
    ver_tag = _nvcc_version_tag(nvcc)
    digest = hashlib.sha256(f"{arch}\n{ver_tag}\n{source}".encode("utf-8")).hexdigest()[:24]
    cache_dir = _jit_cache_dir()
    cubin_path = cache_dir / f"p8_roce_{arch}_{digest}.cubin"
    if cubin_path.exists():
        return cubin_path.read_bytes()

    with tempfile.TemporaryDirectory(prefix="p8_roce_build_") as td:
        cu_file = Path(td) / "kernel.cu"
        out_file = Path(td) / "kernel.cubin"
        cu_file.write_text(source, encoding="utf-8")
        cmd = [
            nvcc,
            "--cubin",
            f"-arch={arch}",
            "-O3",
            "--std=c++17",
            "--expt-relaxed-constexpr",
            "-o",
            str(out_file),
            str(cu_file),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"nvcc failed compiling P8 DirectMesh reducer ({arch}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        data = out_file.read_bytes()
    # Atomic write to shared cache
    tmp_out = cubin_path.with_suffix(f".tmp.{os.getpid()}")
    try:
        tmp_out.write_bytes(data)
        os.replace(tmp_out, cubin_path)
    except OSError:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
    return data


class _CompiledP8RoceModule:
    """Loaded CUDA driver module holding all 6 banded + 6 banded-direct + 6 DirectMesh entries."""

    def __init__(self, cubin_bytes: bytes, has_roce: bool, hidden: int = 5120) -> None:
        cuda = _ensure_cuda_driver()
        self._cuda = cuda
        self._hidden = int(hidden)
        self._module = _check_cu(cuda.cuModuleLoadData(cubin_bytes), "cuModuleLoadData")
        self._funcs: dict[str, Any] = {}
        names = [
            f"p8_banded_{dt}_sh{sh}"
            for dt in ("fp32", "fp16")
            for sh in (0, 1, 2)
        ]
        names.extend(
            f"p8_banded_direct_{dt}_sh{sh}"
            for dt in ("fp32", "fp16")
            for sh in (0, 1, 2)
        )
        if has_roce:
            names.extend(
                f"p8_roce_{dt}_sh{sh}"
                for dt in ("fp32", "fp16")
                for sh in (0, 1, 2)
            )
        for name in names:
            self._funcs[name] = _check_cu(
                cuda.cuModuleGetFunction(self._module, name.encode("utf-8")),
                f"cuModuleGetFunction({name})",
            )

    def _launch(
        self,
        func_name: str,
        grid_x: int,
        c_args: tuple[Any, ...],
        stream_ptr: int,
        *,
        use_pdl: bool = True,
    ) -> None:
        cuda = self._cuda
        func = self._funcs[func_name]
        arg_ptrs = (ctypes.c_void_p * len(c_args))(
            *(ctypes.addressof(a) for a in c_args)
        )
        stream = cuda.CUstream(int(stream_ptr))
        if use_pdl:
            cfg = cuda.CUlaunchConfig()
            cfg.gridDimX = int(grid_x)
            cfg.gridDimY = 1
            cfg.gridDimZ = 1
            cfg.blockDimX = 128
            cfg.blockDimY = 1
            cfg.blockDimZ = 1
            cfg.sharedMemBytes = 0
            cfg.hStream = stream
            attr = cuda.CUlaunchAttribute()
            attr.id = (
                cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            )
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
            _check_cu(
                cuda.cuLaunchKernelEx(cfg, func, ctypes.addressof(arg_ptrs), 0),
                f"cuLaunchKernelEx({func_name})",
            )
        else:
            _check_cu(
                cuda.cuLaunchKernel(
                    func,
                    int(grid_x),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    ctypes.addressof(arg_ptrs),
                    0,
                ),
                f"cuLaunchKernel({func_name})",
            )

    def launch_roce(
        self,
        *,
        route_output: Any,
        fp16_routes: bool,
        weights: Any,
        topk_ids: Any,
        scale_component_packed: Any,
        shared: Any | None,
        shared_mode: int,
        direct_handle: Any,
        active_m: int,
        hidden: int,
        stream_ptr: int,
        use_pdl: bool = True,
    ) -> None:
        if active_m <= 0:
            return
        if (
            shared is not None
            and int(shared_mode) in (1, 2)
            and (int(shared.data_ptr()) & 7) != 0
        ):
            raise ValueError(
                f"p8_roce shared tensor must be 8-byte aligned, got 0x{int(shared.data_ptr()):x}"
            )
        dt = "fp16" if fp16_routes else "fp32"
        fn = f"p8_roce_{dt}_sh{int(shared_mode)}"
        grid_x = int(active_m) * (int(hidden) // 512)
        c_args = (
            ctypes.c_uint64(int(route_output.data_ptr())),
            ctypes.c_uint64(int(weights.data_ptr())),
            ctypes.c_uint64(int(topk_ids.data_ptr())),
            ctypes.c_uint64(int(scale_component_packed.data_ptr())),
            ctypes.c_uint64(int(shared.data_ptr()) if shared is not None else 0),
            ctypes.c_uint64(int(direct_handle.counters.data_ptr())),
            ctypes.c_int64(int(direct_handle.region_base)),
            ctypes.c_int32(int(direct_handle.send_off)),
            ctypes.c_int32(int(direct_handle.ctrl_off)),
            ctypes.c_int32(int(direct_handle.slot_bytes)),
            ctypes.c_int32(int(direct_handle.stage_idx)),
            ctypes.c_int32(int(direct_handle.rung_idx)),
            ctypes.c_int32(int(active_m)),
        )
        self._launch(fn, grid_x, c_args, stream_ptr, use_pdl=use_pdl)

    def launch_banded(
        self,
        *,
        route_output: Any,
        fp16_routes: bool,
        weights: Any,
        topk_ids: Any,
        scale_component_packed: Any,
        shared: Any | None,
        shared_mode: int,
        dst: Any,
        row_start: int,
        num_rows: int,
        col_block_start: int,
        num_col_blocks: int,
        dst_row_stride_elems: int,
        stream_ptr: int,
        use_pdl: bool = False,
        route_row_stride_elems: int | None = None,
        route_col_offset_elems: int | None = None,
    ) -> None:
        if num_rows <= 0 or num_col_blocks <= 0:
            return
        if (
            shared is not None
            and int(shared_mode) in (1, 2)
            and (int(shared.data_ptr()) & 7) != 0
        ):
            raise ValueError(
                f"p8_banded shared tensor must be 8-byte aligned, got 0x{int(shared.data_ptr()):x}"
            )
        if (int(dst.data_ptr()) & 7) != 0:
            raise ValueError(
                f"p8_banded dst tensor must be 8-byte aligned, got 0x{int(dst.data_ptr()):x}"
            )
        default_hidden = int(getattr(self, "_hidden", 5120))
        r_stride = int(
            default_hidden if route_row_stride_elems is None else route_row_stride_elems
        )
        r_col_off = int(-1 if route_col_offset_elems is None else route_col_offset_elems)
        dt = "fp16" if fp16_routes else "fp32"
        fn = f"p8_banded_{dt}_sh{int(shared_mode)}"
        grid_x = int(num_rows) * int(num_col_blocks)
        c_args = (
            ctypes.c_uint64(int(route_output.data_ptr())),
            ctypes.c_uint64(int(weights.data_ptr())),
            ctypes.c_uint64(int(topk_ids.data_ptr())),
            ctypes.c_uint64(int(scale_component_packed.data_ptr())),
            ctypes.c_uint64(int(shared.data_ptr()) if shared is not None else 0),
            ctypes.c_uint64(int(dst.data_ptr())),
            ctypes.c_int32(int(row_start)),
            ctypes.c_int32(int(num_rows)),
            ctypes.c_int32(int(col_block_start)),
            ctypes.c_int32(int(num_col_blocks)),
            ctypes.c_int32(int(dst_row_stride_elems)),
            ctypes.c_int32(r_stride),
            ctypes.c_int32(r_col_off),
        )
        # Banded combine launches non-PDL (USE_PDL_WAIT=false).
        _ = use_pdl
        self._launch(fn, grid_x, c_args, stream_ptr, use_pdl=False)

    def launch_banded_direct(
        self,
        *,
        route_output: Any,
        fp16_routes: bool,
        weights: Any,
        topk_ids: Any,
        scale_component_packed: Any,
        shared: Any | None,
        shared_mode: int,
        send_buf: Any,
        recv_self_buf: Any,
        num_tokens_m: int,
        self_rank: int,
        world_size: int,
        local_rows: int,
        ab_remap: int,
        col_block_start: int,
        num_col_blocks: int,
        stream_ptr: int,
        route_row_stride_elems: int | None = None,
        route_col_offset_elems: int | None = None,
    ) -> None:
        total_padded = int(world_size) * int(local_rows)
        if total_padded <= 0 or num_col_blocks <= 0:
            return
        if (
            shared is not None
            and int(shared_mode) in (1, 2)
            and (int(shared.data_ptr()) & 7) != 0
        ):
            raise ValueError(
                f"p8_banded_direct shared tensor must be 8-byte aligned, got 0x{int(shared.data_ptr()):x}"
            )
        if (int(send_buf.data_ptr()) & 7) != 0 or (int(recv_self_buf.data_ptr()) & 7) != 0:
            raise ValueError(
                "p8_banded_direct send_buf and recv_self_buf must be 8-byte aligned"
            )
        default_hidden = int(getattr(self, "_hidden", 5120))
        r_stride = int(
            default_hidden if route_row_stride_elems is None else route_row_stride_elems
        )
        r_col_off = int(-1 if route_col_offset_elems is None else route_col_offset_elems)
        dt = "fp16" if fp16_routes else "fp32"
        fn = f"p8_banded_direct_{dt}_sh{int(shared_mode)}"
        grid_x = total_padded * int(num_col_blocks)
        c_args = (
            ctypes.c_uint64(int(route_output.data_ptr())),
            ctypes.c_uint64(int(weights.data_ptr())),
            ctypes.c_uint64(int(topk_ids.data_ptr())),
            ctypes.c_uint64(int(scale_component_packed.data_ptr())),
            ctypes.c_uint64(int(shared.data_ptr()) if shared is not None else 0),
            ctypes.c_uint64(int(send_buf.data_ptr())),
            ctypes.c_uint64(int(recv_self_buf.data_ptr())),
            ctypes.c_int32(int(num_tokens_m)),
            ctypes.c_int32(int(self_rank)),
            ctypes.c_int32(int(world_size)),
            ctypes.c_int32(int(local_rows)),
            ctypes.c_int32(int(ab_remap)),
            ctypes.c_int32(int(col_block_start)),
            ctypes.c_int32(int(num_col_blocks)),
            ctypes.c_int32(r_stride),
            ctypes.c_int32(r_col_off),
        )
        # Banded direct combine ALWAYS launches non-PDL (USE_PDL_WAIT=false).
        self._launch(fn, grid_x, c_args, stream_ptr, use_pdl=False)


def get_p8_roce_module(
    *,
    topk: int,
    hidden: int,
    experts: int,
    intermediate: int,
    direct_roce_spec: Any | None = None,
    allow_compile: bool = True,
) -> _CompiledP8RoceModule | None:
    """Compile (or fetch cached) CUDA module for the given P8 + DirectRoceSpec.

    Never invokes ``nvcc`` or ``cuModuleLoadData`` while a CUDA stream is actively
    capturing a CUDA graph; returns ``None`` if uncached during capture so callers
    can safely fall back.
    """
    import torch

    arch = _detect_sm_arch()
    dev_idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    key = (int(topk), int(hidden), int(experts), int(intermediate), direct_roce_spec, arch, dev_idx)
    with _CACHE_LOCK:
        mod = _MODULE_CACHE.get(key)
        if mod is not None:
            return mod
        if not allow_compile or torch.cuda.is_current_stream_capturing():
            return None
        roce_header = None
        if direct_roce_spec is not None:
            from spark_ds41.tilelang.roce_direct import render_direct_source

            roce_header = render_direct_source(direct_roce_spec)
        src = render_p8_roce_cuda_source(
            topk=topk,
            hidden=hidden,
            experts=experts,
            intermediate=intermediate,
            direct_roce_header=roce_header,
        )
        cubin = _compile_cubin(src, arch)
        mod = _CompiledP8RoceModule(
            cubin, has_roce=(roce_header is not None), hidden=int(hidden)
        )
        _MODULE_CACHE[key] = mod
        logger.info(
            "Compiled P8 DirectMesh/Banded reducer (topk=%d hidden=%d experts=%d inter=%d roce=%s arch=%s)",
            topk,
            hidden,
            experts,
            intermediate,
            direct_roce_spec is not None,
            arch,
        )
        return mod
