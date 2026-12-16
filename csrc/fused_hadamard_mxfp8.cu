// SPDX-License-Identifier: Apache-2.0
// Production sm_121a (NVIDIA GB10 Blackwell) Fused SwiGLU(±10) * route_weight -> H128 -> MXFP8 kernels.
//
// Zero-SMEM, single-pass register architecture:
//   - 1 warp (32 threads) processes 1 exact 128-column Hadamard block (4 contiguous elements/thread).
//   - Coalesced 64-bit (4 x BF16) loads per thread (256 B = 2 exact 128B cache lines per warp).
//   - Stages 0..1 (strides 1, 2): pure in-register butterfly (0 shuffles).
//   - Stages 2..6 (strides 4, 8, 16, 32, 64): 5 branchless FMA warp-shuffle butterfly rounds.
//   - Block-32 MXFP8 reduction: each 32-col group sits cleanly inside 1 contiguous 8-lane sub-warp!
//     Only 3 sub-warp XOR shuffles -> power-of-2 UE8M0 -> 2x __nv_cvt_float2_to_fp8x2 ->
//     1 coalesced 32-bit FP8 store (128B/warp) + 1 coalesced 32-bit UE8M0 store (4 scales/warp)
//     in either Row-Major OR pre-swizzled Blackwell 128x4 SfAtom layout!

#include "fused_hadamard_mxfp8.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;  // 1.0f / sqrtf(128.0f)
constexpr float kInvSqrt512 = 0.04419417382415922f;  // 1.0f / sqrtf(512.0f)
constexpr float kFp8E4M3MaxInv = 1.0f / 448.0f;

__device__ __forceinline__ void load_fp16x4(const __half* ptr, float& f0, float& f1, float& f2, float& f3) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
    const __half2 lo = *reinterpret_cast<const __half2*>(&raw.x);
    const __half2 hi = *reinterpret_cast<const __half2*>(&raw.y);
    const float2 a = __half22float2(lo);
    const float2 b = __half22float2(hi);
    f0 = a.x;
    f1 = a.y;
    f2 = b.x;
    f3 = b.y;
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* ptr, float& f0, float& f1, float& f2, float& f3) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 a = __bfloat1622float2(lo);
    const float2 b = __bfloat1622float2(hi);
    f0 = a.x;
    f1 = a.y;
    f2 = b.x;
    f3 = b.y;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* ptr, float f0, float f1, float f2, float f3) {
    const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(f0, f1));
    const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(f2, f3));
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&lo);
    raw.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(ptr) = raw;
}

// Unscaled 128-point Walsh-Hadamard transform across 1 warp (32 lanes x 4 elems/lane).
__device__ __forceinline__ void warp_hadamard128_unscaled(
    uint32_t lane,
    float& v0, float& v1, float& v2, float& v3)
{
    // Stage 0 (stride 1): pure in-register
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;

    // Stage 1 (stride 2): pure in-register
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;

    // Stages 2..6 (strides 4, 8, 16, 32, 64): 5 branchless FMA warp-butterfly rounds
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1u) {
        const float s = (lane & mask) ? -1.0f : 1.0f;
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = fmaf(s, v0, o0);
        v1 = fmaf(s, v1, o1);
        v2 = fmaf(s, v2, o2);
        v3 = fmaf(s, v3, o3);
    }
}

// Normalized H128 across 1 warp.
__device__ __forceinline__ void warp_hadamard128(
    uint32_t lane,
    float& v0, float& v1, float& v2, float& v3)
{
    warp_hadamard128_unscaled(lane, v0, v1, v2, v3);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

// Normalized H512 across 4 warps (128 threads/CTA) using 2 KiB bank-conflict-free float4 SMEM and ONE __syncthreads().
__device__ __forceinline__ void cta_hadamard512(
    uint32_t warp_id,
    uint32_t lane,
    float4 smem[4][32],
    float& v0, float& v1, float& v2, float& v3)
{
    warp_hadamard128_unscaled(lane, v0, v1, v2, v3);
    smem[warp_id][lane] = make_float4(v0, v1, v2, v3);
    __syncthreads();

    const float4 a = smem[0][lane];
    const float4 b = smem[1][lane];
    const float4 c = smem[2][lane];
    const float4 d = smem[3][lane];

    // Exact 4-point Hadamard H_4 across the 4 warps' 128-element chunks:
    //   w0 = a + b + c + d, w1 = a - b + c - d, w2 = a + b - c - d, w3 = a - b - c + d
    const float sb = (warp_id & 1u) ? -1.0f : 1.0f;
    const float sc = (warp_id & 2u) ? -1.0f : 1.0f;
    const float sd = sb * sc;

    v0 = (a.x + sb * b.x + sc * c.x + sd * d.x) * kInvSqrt512;
    v1 = (a.y + sb * b.y + sc * c.y + sd * d.y) * kInvSqrt512;
    v2 = (a.z + sb * b.z + sc * c.z + sd * d.z) * kInvSqrt512;
    v3 = (a.w + sb * b.w + sc * c.w + sd * d.w) * kInvSqrt512;
}

// Quantize 4 contiguous FP32 values per lane (32 values per 8-lane sub-warp) into MXFP8 (E4M3 + UE8M0/32)
// and store packed 4xFP8 + 4xUE8M0 (one uint32 store per warp) in Row-Major OR 128x4 SfAtom layout.
template <int SF_LAYOUT>
__device__ __forceinline__ void subwarp32_quant_store_mxfp8(
    uint32_t lane,
    uint32_t row,
    uint32_t blk128,
    uint32_t num_blk128,
    float v0, float v1, float v2, float v3,
    float clamp_min,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_ue8m0)
{
    // 1. Sub-warp (8 lanes = 32 elements) absmax reduction
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4u));

    // 2. Exact DeepSeek-V4.1 / spark-ds41f power-of-2 UE8M0 scale + inverse
    const float clamped = fmaxf(amax, clamp_min);
    const float sf = clamped * kFp8E4M3MaxInv;
    uint32_t ue8m0;
    if (sf <= 0.0f) {
        ue8m0 = 127u;
    } else {
        const uint32_t bits = __float_as_uint(sf);
        ue8m0 = ((bits - 1u) >> 23) + 1u;
        if (ue8m0 < 1u) ue8m0 = 1u;
        if (ue8m0 > 254u) ue8m0 = 254u;
    }
    const float sf_inv = __uint_as_float((254u - ue8m0) << 23);

    // 3. Hardware E4M3 conversion (2 elements per instruction) + coalesced 4-byte store (128 B/warp)
    const __nv_fp8x2_storage_t q01 = __nv_cvt_float2_to_fp8x2(
        make_float2(v0 * sf_inv, v1 * sf_inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t q23 = __nv_cvt_float2_to_fp8x2(
        make_float2(v2 * sf_inv, v3 * sf_inv), __NV_SATFINITE, __NV_E4M3);
    const uint32_t packed_fp8 = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);

    const size_t fp8_u32_idx = (static_cast<size_t>(row) * (static_cast<size_t>(num_blk128) * 32ull))
                             + static_cast<size_t>(blk128) * 32ull + lane;
    reinterpret_cast<uint32_t*>(out_fp8)[fp8_u32_idx] = packed_fp8;

    // 4. Pack all 4 sub-warp UE8M0 bytes (from lanes 0, 8, 16, 24) into ONE uint32 store from lane 0
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, ue8m0, 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, ue8m0, 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, ue8m0, 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, ue8m0, 24);
    if (lane == 0u) {
        const uint32_t sf_u32 = (s0 & 0xFFu)
                              | ((s1 & 0xFFu) << 8)
                              | ((s2 & 0xFFu) << 16)
                              | ((s3 & 0xFFu) << 24);
        if constexpr (SF_LAYOUT == DS41_SF_LAYOUT_ROW_MAJOR) {
            const size_t sf_u32_idx = static_cast<size_t>(row) * num_blk128 + blk128;
            reinterpret_cast<uint32_t*>(out_sf_ue8m0)[sf_u32_idx] = sf_u32;
        } else {
            // Exact Blackwell 128x4 SfAtom uint32 offset:
            //   tile_id = (row / 128) * num_blk128 + blk128
            //   u32_off = tile_id * 128 + (row % 32) * 4 + ((row % 128) / 32)
            const size_t tile_id = static_cast<size_t>(row >> 7) * num_blk128 + blk128;
            const uint32_t r = row & 127u;
            const size_t atom_u32_off = tile_id * 128ull + static_cast<size_t>((r & 31u) * 4u + (r >> 5));
            reinterpret_cast<uint32_t*>(out_sf_ue8m0)[atom_u32_off] = sf_u32;
        }
    }
}

__device__ __forceinline__ float deepseek_swiglu_elem(float gate, float up, float route_w, float limit, int round_bf16) {
    if (limit > 0.0f) {
        // Exact DeepSeek-V4.1 semantics (compare+select preserves NaN; gate clamped above only, up both sides)
        gate = (gate > limit) ? limit : gate;
        up = (up > limit) ? limit : up;
        up = (up < -limit) ? -limit : up;
    }
    float val = (gate / (1.0f + expf(-gate))) * up * route_w;
    if (round_bf16) {
        val = __bfloat162float(__float2bfloat16_rn(val));
    }
    return val;
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused H128 -> MXFP8 (w13 prologue)
// Grid: (ceil_div(num_blk128, W_PER_CTA), M), Block: (32 * W_PER_CTA)
// ---------------------------------------------------------------------------
template <int SF_LAYOUT>
__global__ void fused_hadamard128_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ suh_fp32,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ row_order,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_ue8m0,
    uint32_t K,
    uint32_t num_blk128,
    float clamp_min)
{
    const uint32_t row = blockIdx.y;
    if (row_order != nullptr && __ldg(row_order + row) < 0) return;

    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t blk128 = blockIdx.x * warps_per_cta + warp_in_cta;
    if (blk128 >= num_blk128) return;

    int32_t exp_id = 0;
    if (expert_ids != nullptr) {
        exp_id = __ldg(expert_ids + row);
        if (exp_id < 0) return;
    }

    const uint32_t col = blk128 * 128u + lane * 4u;
    float v0, v1, v2, v3;
    load_bf16x4(x_bf16 + static_cast<size_t>(row) * K + col, v0, v1, v2, v3);

    if (suh_fp32 != nullptr) {
        const float* suh_row = suh_fp32 + (expert_ids != nullptr ? static_cast<size_t>(exp_id) * K : 0ull) + col;
        const float4 s4 = __ldg(reinterpret_cast<const float4*>(suh_row));
        v0 *= s4.x;
        v1 *= s4.y;
        v2 *= s4.z;
        v3 *= s4.w;
    }

    warp_hadamard128(lane, v0, v1, v2, v3);
    subwarp32_quant_store_mxfp8<SF_LAYOUT>(
        lane, row, blk128, num_blk128, v0, v1, v2, v3, clamp_min, out_fp8, out_sf_ue8m0);
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused SwiGLU(±10) * route_weight -> H128 -> MXFP8 (w2 prologue)
// Grid: (ceil_div(num_blk128, W_PER_CTA), M), Block: (32 * W_PER_CTA)
// ---------------------------------------------------------------------------
template <int SF_LAYOUT>
__global__ void fused_swiglu_hadamard128_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16,
    const float* __restrict__ route_weights,
    const float* __restrict__ suh_fp32,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ row_order,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_ue8m0,
    uint32_t I,
    uint32_t num_blk128,
    float swiglu_limit,
    float clamp_min,
    int round_swiglu_bf16)
{
    const uint32_t row = blockIdx.y;
    if (row_order != nullptr && __ldg(row_order + row) < 0) return;

    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t blk128 = blockIdx.x * warps_per_cta + warp_in_cta;
    if (blk128 >= num_blk128) return;

    int32_t exp_id = 0;
    if (expert_ids != nullptr) {
        exp_id = __ldg(expert_ids + row);
        if (exp_id < 0) return;
    }

    const float rw = (route_weights != nullptr) ? __ldg(route_weights + row) : 1.0f;
    const uint32_t col = blk128 * 128u + lane * 4u;
    const size_t row_base = static_cast<size_t>(row) * (static_cast<size_t>(I) * 2ull);

    float g0, g1, g2, g3, u0, u1, u2, u3;
    load_bf16x4(gate_up_bf16 + row_base + col, g0, g1, g2, g3);
    load_bf16x4(gate_up_bf16 + row_base + I + col, u0, u1, u2, u3);

    float v0 = deepseek_swiglu_elem(g0, u0, rw, swiglu_limit, round_swiglu_bf16);
    float v1 = deepseek_swiglu_elem(g1, u1, rw, swiglu_limit, round_swiglu_bf16);
    float v2 = deepseek_swiglu_elem(g2, u2, rw, swiglu_limit, round_swiglu_bf16);
    float v3 = deepseek_swiglu_elem(g3, u3, rw, swiglu_limit, round_swiglu_bf16);

    if (suh_fp32 != nullptr) {
        const float* suh_row = suh_fp32 + (expert_ids != nullptr ? static_cast<size_t>(exp_id) * I : 0ull) + col;
        const float4 s4 = __ldg(reinterpret_cast<const float4*>(suh_row));
        v0 *= s4.x;
        v1 *= s4.y;
        v2 *= s4.z;
        v3 *= s4.w;
    }

    warp_hadamard128(lane, v0, v1, v2, v3);
    subwarp32_quant_store_mxfp8<SF_LAYOUT>(
        lane, row, blk128, num_blk128, v0, v1, v2, v3, clamp_min, out_fp8, out_sf_ue8m0);
}

// ---------------------------------------------------------------------------
// Kernel 1b: Fused H512 -> MXFP8 (b12x P8 outer prologue, K=5120 = 10 x 512)
// Grid: (K / 512, M), Block: (128 = 4 warps)
// ---------------------------------------------------------------------------
template <int SF_LAYOUT>
__global__ void fused_hadamard512_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ suh_fp32,
    const __half* __restrict__ suh_fp16,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ row_order,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_ue8m0,
    uint32_t K,
    uint32_t num_blk128,
    float clamp_min)
{
    const uint32_t row = blockIdx.y;
    if (row_order != nullptr && __ldg(row_order + row) < 0) return;

    int32_t exp_id = 0;
    if (expert_ids != nullptr) {
        exp_id = __ldg(expert_ids + row);
        if (exp_id < 0) return;
    }

    __shared__ float4 smem[4][32];
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk128 = blockIdx.x * 4u + warp_id;
    const uint32_t col = blk128 * 128u + lane * 4u;

    float v0, v1, v2, v3;
    load_bf16x4(x_bf16 + static_cast<size_t>(row) * K + col, v0, v1, v2, v3);

    const size_t suh_row_off = (expert_ids != nullptr ? static_cast<size_t>(exp_id) * K : 0ull) + col;
    if (suh_fp16 != nullptr) {
        float s0, s1, s2, s3;
        load_fp16x4(suh_fp16 + suh_row_off, s0, s1, s2, s3);
        v0 *= s0;
        v1 *= s1;
        v2 *= s2;
        v3 *= s3;
    } else if (suh_fp32 != nullptr) {
        const float4 s4 = __ldg(reinterpret_cast<const float4*>(suh_fp32 + suh_row_off));
        v0 *= s4.x;
        v1 *= s4.y;
        v2 *= s4.z;
        v3 *= s4.w;
    }

    cta_hadamard512(warp_id, lane, smem, v0, v1, v2, v3);
    subwarp32_quant_store_mxfp8<SF_LAYOUT>(
        lane, row, blk128, num_blk128, v0, v1, v2, v3, clamp_min, out_fp8, out_sf_ue8m0);
}

// ---------------------------------------------------------------------------
// Kernel 2b: Fused b12x P8 Coupled-Sandwich SwiGLU(±10) * rw -> H128 -> MXFP8
//   inter_scales_fp16[E, 3*I] = [gate_svh(I) | up_svh(I) | down_suh(I)]
// ---------------------------------------------------------------------------
template <int SF_LAYOUT>
__global__ void fused_p8_swiglu_h128_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16,
    const float* __restrict__ route_weights,
    const __half* __restrict__ inter_scales_fp16,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ row_order,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_ue8m0,
    uint32_t I,
    uint32_t num_blk128,
    float swiglu_limit,
    float clamp_min,
    int round_swiglu_bf16)
{
    const uint32_t row = blockIdx.y;
    if (row_order != nullptr && __ldg(row_order + row) < 0) return;

    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk128 = blockIdx.x * (blockDim.x >> 5) + warp_in_cta;
    if (blk128 >= num_blk128) return;

    int32_t exp_id = 0;
    if (expert_ids != nullptr) {
        exp_id = __ldg(expert_ids + row);
        if (exp_id < 0) return;
    }

    const float rw = (route_weights != nullptr) ? __ldg(route_weights + row) : 1.0f;
    const uint32_t col = blk128 * 128u + lane * 4u;
    const size_t row_base = static_cast<size_t>(row) * (static_cast<size_t>(I) * 2ull);

    float g0, g1, g2, g3, u0, u1, u2, u3;
    load_bf16x4(gate_up_bf16 + row_base + col, g0, g1, g2, g3);
    load_bf16x4(gate_up_bf16 + row_base + I + col, u0, u1, u2, u3);

    float d0 = 1.0f, d1 = 1.0f, d2 = 1.0f, d3 = 1.0f;
    if (inter_scales_fp16 != nullptr) {
        const __half* esc = inter_scales_fp16 + static_cast<size_t>(exp_id) * (static_cast<size_t>(I) * 3ull);
        float gs0, gs1, gs2, gs3, us0, us1, us2, us3;
        load_fp16x4(esc + col, gs0, gs1, gs2, gs3);
        load_fp16x4(esc + I + col, us0, us1, us2, us3);
        load_fp16x4(esc + 2ull * I + col, d0, d1, d2, d3);
        g0 *= gs0; g1 *= gs1; g2 *= gs2; g3 *= gs3;
        u0 *= us0; u1 *= us1; u2 *= us2; u3 *= us3;
    }

    float v0 = deepseek_swiglu_elem(g0, u0, rw, swiglu_limit, round_swiglu_bf16) * d0;
    float v1 = deepseek_swiglu_elem(g1, u1, rw, swiglu_limit, round_swiglu_bf16) * d1;
    float v2 = deepseek_swiglu_elem(g2, u2, rw, swiglu_limit, round_swiglu_bf16) * d2;
    float v3 = deepseek_swiglu_elem(g3, u3, rw, swiglu_limit, round_swiglu_bf16) * d3;

    warp_hadamard128(lane, v0, v1, v2, v3);
    subwarp32_quant_store_mxfp8<SF_LAYOUT>(
        lane, row, blk128, num_blk128, v0, v1, v2, v3, clamp_min, out_fp8, out_sf_ue8m0);
}

__global__ void unfused_hadamard512_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ suh_fp32,
    const __half* __restrict__ suh_fp16,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t K)
{
    __shared__ float4 smem[4][32];
    const uint32_t row = blockIdx.y;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = (blockIdx.x * 4u + warp_id) * 128u + lane * 4u;

    float v0, v1, v2, v3;
    load_bf16x4(x_bf16 + static_cast<size_t>(row) * K + col, v0, v1, v2, v3);
    if (suh_fp16 != nullptr) {
        float s0, s1, s2, s3;
        load_fp16x4(suh_fp16 + col, s0, s1, s2, s3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
    } else if (suh_fp32 != nullptr) {
        const float4 s4 = __ldg(reinterpret_cast<const float4*>(suh_fp32 + col));
        v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
    }
    cta_hadamard512(warp_id, lane, smem, v0, v1, v2, v3);
    store_bf16x4(out_bf16 + static_cast<size_t>(row) * K + col, v0, v1, v2, v3);
}

// ---------------------------------------------------------------------------
// Unfused Baseline Kernels (for apples-to-apples GB10 fusion speedup benchmark)
// ---------------------------------------------------------------------------

__global__ void unfused_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16,
    const float* __restrict__ route_weights,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t I,
    uint32_t num_blk128,
    float swiglu_limit)
{
    const uint32_t row = blockIdx.y;
    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk128 = blockIdx.x * (blockDim.x >> 5) + warp_in_cta;
    if (blk128 >= num_blk128) return;

    const float rw = (route_weights != nullptr) ? __ldg(route_weights + row) : 1.0f;
    const uint32_t col = blk128 * 128u + lane * 4u;
    const size_t in_base = static_cast<size_t>(row) * (static_cast<size_t>(I) * 2ull);

    float g0, g1, g2, g3, u0, u1, u2, u3;
    load_bf16x4(gate_up_bf16 + in_base + col, g0, g1, g2, g3);
    load_bf16x4(gate_up_bf16 + in_base + I + col, u0, u1, u2, u3);

    const float v0 = deepseek_swiglu_elem(g0, u0, rw, swiglu_limit, 0);
    const float v1 = deepseek_swiglu_elem(g1, u1, rw, swiglu_limit, 0);
    const float v2 = deepseek_swiglu_elem(g2, u2, rw, swiglu_limit, 0);
    const float v3 = deepseek_swiglu_elem(g3, u3, rw, swiglu_limit, 0);

    store_bf16x4(out_bf16 + static_cast<size_t>(row) * I + col, v0, v1, v2, v3);
}

__global__ void unfused_hadamard128_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const float* __restrict__ suh_fp32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t K,
    uint32_t num_blk128)
{
    const uint32_t row = blockIdx.y;
    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk128 = blockIdx.x * (blockDim.x >> 5) + warp_in_cta;
    if (blk128 >= num_blk128) return;

    const uint32_t col = blk128 * 128u + lane * 4u;
    float v0, v1, v2, v3;
    load_bf16x4(x_bf16 + static_cast<size_t>(row) * K + col, v0, v1, v2, v3);
    if (suh_fp32 != nullptr) {
        const float4 s4 = __ldg(reinterpret_cast<const float4*>(suh_fp32 + col));
        v0 *= s4.x;
        v1 *= s4.y;
        v2 *= s4.z;
        v3 *= s4.w;
    }
    warp_hadamard128(lane, v0, v1, v2, v3);
    store_bf16x4(out_bf16 + static_cast<size_t>(row) * K + col, v0, v1, v2, v3);
}

template <int SF_LAYOUT>
__global__ void unfused_mxfp8_cast_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_ue8m0,
    uint32_t K,
    uint32_t num_blk128,
    float clamp_min)
{
    const uint32_t row = blockIdx.y;
    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk128 = blockIdx.x * (blockDim.x >> 5) + warp_in_cta;
    if (blk128 >= num_blk128) return;

    const uint32_t col = blk128 * 128u + lane * 4u;
    float v0, v1, v2, v3;
    load_bf16x4(x_bf16 + static_cast<size_t>(row) * K + col, v0, v1, v2, v3);
    subwarp32_quant_store_mxfp8<SF_LAYOUT>(
        lane, row, blk128, num_blk128, v0, v1, v2, v3, clamp_min, out_fp8, out_sf_ue8m0);
}

inline uint32_t choose_warps_per_cta(uint32_t M, uint32_t num_blk128) {
    // Keep all 48 GB10 SMs saturated at small M (e.g. M=6, K=1152 -> 54 warps -> 54 CTAs @ 1 warp/CTA).
    if (static_cast<uint64_t>(M) * num_blk128 <= 384ull) return 1u;
    if (num_blk128 % 4u == 0u) return 4u;  // Exact divisor of K=5120 (40 blocks)
    if (num_blk128 % 3u == 0u) return 3u;  // Exact divisor of K=2304 (18) and K=1152 (9)
    return 4u;
}

}  // namespace

extern "C" {

int ds41_fused_hadamard128_mxfp8(
    const void* x_bf16,
    const float* suh_fp32,
    const int32_t* expert_ids,
    const int32_t* row_order,
    uint8_t* out_fp8,
    uint8_t* out_sf_ue8m0,
    uint32_t M,
    uint32_t K,
    float clamp_min,
    int sf_layout,
    void* cuda_stream)
{
    if (M == 0u || K == 0u) return static_cast<int>(cudaSuccess);
    if ((K & 127u) != 0u) return static_cast<int>(cudaErrorInvalidValue);

    const uint32_t num_blk128 = K >> 7;
    const uint32_t warps_per_cta = choose_warps_per_cta(M, num_blk128);
    dim3 grid((num_blk128 + warps_per_cta - 1u) / warps_per_cta, M);
    dim3 block(warps_per_cta * 32u);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    if (sf_layout == DS41_SF_LAYOUT_SFATOM) {
        fused_hadamard128_mxfp8_kernel<DS41_SF_LAYOUT_SFATOM><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), suh_fp32, expert_ids, row_order,
            out_fp8, out_sf_ue8m0, K, num_blk128, clamp_min);
    } else {
        fused_hadamard128_mxfp8_kernel<DS41_SF_LAYOUT_ROW_MAJOR><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), suh_fp32, expert_ids, row_order,
            out_fp8, out_sf_ue8m0, K, num_blk128, clamp_min);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds41_fused_swiglu_hadamard128_mxfp8(
    const void* gate_up_bf16,
    const float* route_weights,
    const float* suh_fp32,
    const int32_t* expert_ids,
    const int32_t* row_order,
    uint8_t* out_fp8,
    uint8_t* out_sf_ue8m0,
    uint32_t M,
    uint32_t I,
    float swiglu_limit,
    float clamp_min,
    int round_swiglu_bf16,
    int sf_layout,
    void* cuda_stream)
{
    if (M == 0u || I == 0u) return static_cast<int>(cudaSuccess);
    if ((I & 127u) != 0u) return static_cast<int>(cudaErrorInvalidValue);

    const uint32_t num_blk128 = I >> 7;
    const uint32_t warps_per_cta = choose_warps_per_cta(M, num_blk128);
    dim3 grid((num_blk128 + warps_per_cta - 1u) / warps_per_cta, M);
    dim3 block(warps_per_cta * 32u);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    if (sf_layout == DS41_SF_LAYOUT_SFATOM) {
        fused_swiglu_hadamard128_mxfp8_kernel<DS41_SF_LAYOUT_SFATOM><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gate_up_bf16), route_weights, suh_fp32, expert_ids, row_order,
            out_fp8, out_sf_ue8m0, I, num_blk128, swiglu_limit, clamp_min, round_swiglu_bf16);
    } else {
        fused_swiglu_hadamard128_mxfp8_kernel<DS41_SF_LAYOUT_ROW_MAJOR><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gate_up_bf16), route_weights, suh_fp32, expert_ids, row_order,
            out_fp8, out_sf_ue8m0, I, num_blk128, swiglu_limit, clamp_min, round_swiglu_bf16);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds41_fused_hadamard512_mxfp8(
    const void* x_bf16,
    const float* suh_fp32,
    const void* suh_fp16,
    const int32_t* expert_ids,
    const int32_t* row_order,
    uint8_t* out_fp8,
    uint8_t* out_sf_ue8m0,
    uint32_t M,
    uint32_t K,
    float clamp_min,
    int sf_layout,
    void* cuda_stream)
{
    if (M == 0u || K == 0u) return static_cast<int>(cudaSuccess);
    if ((K & 511u) != 0u) return static_cast<int>(cudaErrorInvalidValue);

    const uint32_t num_blk512 = K >> 9;
    const uint32_t num_blk128 = K >> 7;
    dim3 grid(num_blk512, M);
    dim3 block(128u);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    if (sf_layout == DS41_SF_LAYOUT_SFATOM) {
        fused_hadamard512_mxfp8_kernel<DS41_SF_LAYOUT_SFATOM><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), suh_fp32, static_cast<const __half*>(suh_fp16),
            expert_ids, row_order, out_fp8, out_sf_ue8m0, K, num_blk128, clamp_min);
    } else {
        fused_hadamard512_mxfp8_kernel<DS41_SF_LAYOUT_ROW_MAJOR><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), suh_fp32, static_cast<const __half*>(suh_fp16),
            expert_ids, row_order, out_fp8, out_sf_ue8m0, K, num_blk128, clamp_min);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds41_fused_p8_swiglu_h128_mxfp8(
    const void* gate_up_bf16,
    const float* route_weights,
    const void* inter_scales_fp16,
    const int32_t* expert_ids,
    const int32_t* row_order,
    uint8_t* out_fp8,
    uint8_t* out_sf_ue8m0,
    uint32_t M,
    uint32_t I,
    float swiglu_limit,
    float clamp_min,
    int round_swiglu_bf16,
    int sf_layout,
    void* cuda_stream)
{
    if (M == 0u || I == 0u) return static_cast<int>(cudaSuccess);
    if ((I & 127u) != 0u) return static_cast<int>(cudaErrorInvalidValue);

    const uint32_t num_blk128 = I >> 7;
    const uint32_t warps_per_cta = choose_warps_per_cta(M, num_blk128);
    dim3 grid((num_blk128 + warps_per_cta - 1u) / warps_per_cta, M);
    dim3 block(warps_per_cta * 32u);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    if (sf_layout == DS41_SF_LAYOUT_SFATOM) {
        fused_p8_swiglu_h128_mxfp8_kernel<DS41_SF_LAYOUT_SFATOM><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gate_up_bf16), route_weights,
            static_cast<const __half*>(inter_scales_fp16), expert_ids, row_order,
            out_fp8, out_sf_ue8m0, I, num_blk128, swiglu_limit, clamp_min, round_swiglu_bf16);
    } else {
        fused_p8_swiglu_h128_mxfp8_kernel<DS41_SF_LAYOUT_ROW_MAJOR><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gate_up_bf16), route_weights,
            static_cast<const __half*>(inter_scales_fp16), expert_ids, row_order,
            out_fp8, out_sf_ue8m0, I, num_blk128, swiglu_limit, clamp_min, round_swiglu_bf16);
    }
    return static_cast<int>(cudaGetLastError());
}

int ds41_unfused_hadamard512_bf16(
    const void* x_bf16,
    const float* suh_fp32,
    const void* suh_fp16,
    void* out_bf16,
    uint32_t M,
    uint32_t K,
    void* cuda_stream)
{
    if (M == 0u || K == 0u) return static_cast<int>(cudaSuccess);
    if ((K & 511u) != 0u) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(K >> 9, M);
    dim3 block(128u);
    unfused_hadamard512_bf16_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), suh_fp32, static_cast<const __half*>(suh_fp16),
        static_cast<__nv_bfloat16*>(out_bf16), K);
    return static_cast<int>(cudaGetLastError());
}

int ds41_unfused_swiglu_bf16(
    const void* gate_up_bf16,
    const float* route_weights,
    void* out_bf16,
    uint32_t M,
    uint32_t I,
    float swiglu_limit,
    void* cuda_stream)
{
    if (M == 0u || I == 0u) return static_cast<int>(cudaSuccess);
    if ((I & 127u) != 0u) return static_cast<int>(cudaErrorInvalidValue);
    const uint32_t num_blk128 = I >> 7;
    const uint32_t warps_per_cta = choose_warps_per_cta(M, num_blk128);
    dim3 grid((num_blk128 + warps_per_cta - 1u) / warps_per_cta, M);
    dim3 block(warps_per_cta * 32u);
    unfused_swiglu_bf16_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        static_cast<const __nv_bfloat16*>(gate_up_bf16), route_weights,
        static_cast<__nv_bfloat16*>(out_bf16), I, num_blk128, swiglu_limit);
    return static_cast<int>(cudaGetLastError());
}

int ds41_unfused_hadamard128_bf16(
    const void* x_bf16,
    const float* suh_fp32,
    void* out_bf16,
    uint32_t M,
    uint32_t K,
    void* cuda_stream)
{
    if (M == 0u || K == 0u) return static_cast<int>(cudaSuccess);
    if ((K & 127u) != 0u) return static_cast<int>(cudaErrorInvalidValue);
    const uint32_t num_blk128 = K >> 7;
    const uint32_t warps_per_cta = choose_warps_per_cta(M, num_blk128);
    dim3 grid((num_blk128 + warps_per_cta - 1u) / warps_per_cta, M);
    dim3 block(warps_per_cta * 32u);
    unfused_hadamard128_bf16_kernel<<<grid, block, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), suh_fp32,
        static_cast<__nv_bfloat16*>(out_bf16), K, num_blk128);
    return static_cast<int>(cudaGetLastError());
}

int ds41_unfused_mxfp8_cast(
    const void* x_bf16,
    uint8_t* out_fp8,
    uint8_t* out_sf_ue8m0,
    uint32_t M,
    uint32_t K,
    float clamp_min,
    int sf_layout,
    void* cuda_stream)
{
    if (M == 0u || K == 0u) return static_cast<int>(cudaSuccess);
    if ((K & 127u) != 0u) return static_cast<int>(cudaErrorInvalidValue);
    const uint32_t num_blk128 = K >> 7;
    const uint32_t warps_per_cta = choose_warps_per_cta(M, num_blk128);
    dim3 grid((num_blk128 + warps_per_cta - 1u) / warps_per_cta, M);
    dim3 block(warps_per_cta * 32u);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    if (sf_layout == DS41_SF_LAYOUT_SFATOM) {
        unfused_mxfp8_cast_kernel<DS41_SF_LAYOUT_SFATOM><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), out_fp8, out_sf_ue8m0, K, num_blk128, clamp_min);
    } else {
        unfused_mxfp8_cast_kernel<DS41_SF_LAYOUT_ROW_MAJOR><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), out_fp8, out_sf_ue8m0, K, num_blk128, clamp_min);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"

namespace {

__device__ __forceinline__ __nv_bfloat162 e4m3x2_to_bf16x2_scaled(
    uint16_t packed_fp8x2,
    __nv_bfloat162 scale2)
{
    const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed_fp8x2), __NV_E4M3);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&hraw);
    const float2 f2 = __half22float2(h2);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
    return __hmul2(b2, scale2);
}

// Each thread converts 16 contiguous E4M3 elements (one half of a 32-element
// MXFP8 scale block) using a single 128-bit load and two 128-bit BF16 stores.
__global__ void mxfp8_dequant_bf16_kernel(
    const uint8_t* __restrict__ values_fp8,
    const uint8_t* __restrict__ scales_ue8m0,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t M,
    uint32_t K,
    uint32_t vecs_per_row,
    uint32_t values_stride,
    uint32_t scales_stride)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total_vecs = static_cast<uint64_t>(M) * vecs_per_row;
    if (tid >= total_vecs) return;

    const uint32_t row = static_cast<uint32_t>(tid / vecs_per_row);
    const uint32_t vec_col = static_cast<uint32_t>(tid - static_cast<uint64_t>(row) * vecs_per_row);
    const uint32_t col = vec_col << 4;         // * 16 elements
    const uint32_t sf_blk = vec_col >> 1;      // / 2 -> 32-element block

    const uint8_t* row_v = values_fp8 + static_cast<uint64_t>(row) * values_stride + col;
    const uint8_t e = __ldg(scales_ue8m0 + static_cast<uint64_t>(row) * scales_stride + sf_blk);
    const __nv_bfloat16 s_bf16 = __ushort_as_bfloat16(static_cast<uint16_t>(e) << 7);
    const __nv_bfloat162 s2 = __bfloat162bfloat162(s_bf16);

    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row_v));

    __nv_bfloat162 b0 = e4m3x2_to_bf16x2_scaled(static_cast<uint16_t>(raw.x & 0xFFFFu), s2);
    __nv_bfloat162 b1 = e4m3x2_to_bf16x2_scaled(static_cast<uint16_t>(raw.x >> 16), s2);
    __nv_bfloat162 b2 = e4m3x2_to_bf16x2_scaled(static_cast<uint16_t>(raw.y & 0xFFFFu), s2);
    __nv_bfloat162 b3 = e4m3x2_to_bf16x2_scaled(static_cast<uint16_t>(raw.y >> 16), s2);
    __nv_bfloat162 b4 = e4m3x2_to_bf16x2_scaled(static_cast<uint16_t>(raw.z & 0xFFFFu), s2);
    __nv_bfloat162 b5 = e4m3x2_to_bf16x2_scaled(static_cast<uint16_t>(raw.z >> 16), s2);
    __nv_bfloat162 b6 = e4m3x2_to_bf16x2_scaled(static_cast<uint16_t>(raw.w & 0xFFFFu), s2);
    __nv_bfloat162 b7 = e4m3x2_to_bf16x2_scaled(static_cast<uint16_t>(raw.w >> 16), s2);

    uint4 out0, out1;
    out0.x = *reinterpret_cast<const uint32_t*>(&b0);
    out0.y = *reinterpret_cast<const uint32_t*>(&b1);
    out0.z = *reinterpret_cast<const uint32_t*>(&b2);
    out0.w = *reinterpret_cast<const uint32_t*>(&b3);
    out1.x = *reinterpret_cast<const uint32_t*>(&b4);
    out1.y = *reinterpret_cast<const uint32_t*>(&b5);
    out1.z = *reinterpret_cast<const uint32_t*>(&b6);
    out1.w = *reinterpret_cast<const uint32_t*>(&b7);

    uint4* dst = reinterpret_cast<uint4*>(
        out_bf16 + static_cast<uint64_t>(row) * K + col);
    dst[0] = out0;
    dst[1] = out1;
}

}  // namespace

extern "C" {

int ds41_mxfp8_dequant_bf16(
    const uint8_t* values_fp8,
    const uint8_t* scales_ue8m0,
    void* out_bf16,
    uint32_t M,
    uint32_t K,
    uint32_t values_stride,
    uint32_t scales_stride,
    void* cuda_stream)
{
    if (M == 0u || K == 0u) return static_cast<int>(cudaSuccess);
    if ((K & 31u) != 0u) return static_cast<int>(cudaErrorInvalidValue);
    if (!values_fp8 || !scales_ue8m0 || !out_bf16) return static_cast<int>(cudaErrorInvalidValue);
    // Vectorized uint4 loads/stores require 16-byte base-pointer alignment.
    if ((reinterpret_cast<uintptr_t>(values_fp8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const uint32_t v_stride = values_stride ? values_stride : K;
    const uint32_t s_stride = scales_stride ? scales_stride : (K >> 5);
    if (v_stride < K || (v_stride & 15u) != 0u || s_stride < (K >> 5)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const uint32_t vecs_per_row = K >> 4;
    const uint64_t total_vecs = static_cast<uint64_t>(M) * vecs_per_row;
    constexpr uint32_t kThreads = 256u;
    const uint32_t blocks = static_cast<uint32_t>((total_vecs + kThreads - 1u) / kThreads);
    mxfp8_dequant_bf16_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        values_fp8,
        scales_ue8m0,
        static_cast<__nv_bfloat16*>(out_bf16),
        M,
        K,
        vecs_per_row,
        v_stride,
        s_stride);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
