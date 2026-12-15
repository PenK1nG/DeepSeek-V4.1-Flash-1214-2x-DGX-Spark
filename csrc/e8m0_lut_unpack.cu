// SPDX-License-Identifier: Apache-2.0
// Production sm_121a (Blackwell GB10) CUDA kernels for Mode-2 2-bit E8M0 LUT -> 128x4 SfAtom unpack.
//
// Why this is fast and 100% race-free:
//   - Scales are pre-swizzled into Blackwell 128x4 SfAtom order inside DS41EPK2 records, so Pass 1
//     is a pure 1D coalesced read (uint32 / uint2) -> __byte_perm(prmt.b32) -> 16B uint4 store
//     with ZERO swizzle index arithmetic.
//   - Pass 2 (exception scatter) runs as a tiny 1-block-per-expert kernel on the SAME CUDA stream
//     immediately after Pass 1, providing a hardware-enforced barrier with zero cross-block race
//     conditions for both inline (<=1,264) and optional tail-overflow exceptions, while remaining
//     100% CUDA-Graph capture safe.

#include "e8m0_lut_unpack.h"
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t ds41_unpack4_e8m0(uint32_t lut_u32, uint32_t b) {
    // Each 8-bit group `b` holds 4 x 2-bit LUT selectors [c3:c2:c1:c0].
    // Map them into the 4 nibble positions required by PTX prmt.b32 (__byte_perm).
    const uint32_t sel = (b & 0x3u)
                       | ((b & 0xCu) << 2)
                       | ((b & 0x30u) << 4)
                       | ((b & 0xC0u) << 6);
    return __byte_perm(lut_u32, 0u, sel);
}

__device__ __forceinline__ uint4 ds41_unpack16_e8m0(uint32_t lut_u32, uint32_t w) {
    uint4 out;
    out.x = ds41_unpack4_e8m0(lut_u32, w & 0xFFu);
    out.y = ds41_unpack4_e8m0(lut_u32, (w >> 8) & 0xFFu);
    out.z = ds41_unpack4_e8m0(lut_u32, (w >> 16) & 0xFFu);
    out.w = ds41_unpack4_e8m0(lut_u32, (w >> 24) & 0xFFu);
    return out;
}

__device__ __forceinline__ void ds41_scatter_exc_list(
    uint8_t* __restrict__ dst_e,
    const uint32_t* __restrict__ exc_ptr,
    uint32_t count)
{
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t e = __ldg(exc_ptr + i);
        dst_e[e >> 8] = static_cast<uint8_t>(e & 0xFFu);
    }
}

// ---------------------------------------------------------------------------
// 1. Single-matrix Pass 1 + Pass 2 kernels (pointer-array interface)
// ---------------------------------------------------------------------------

__global__ void unpack_e8m0_mode2_sfatom_pass1_kernel(
    const uint8_t* const* __restrict__ expert_record_ptrs,
    uint8_t* __restrict__ dst_scratch,
    uint32_t sf_byte_offset,
    uint32_t n_u32,
    int is_w2)
{
    const uint32_t e_idx = blockIdx.y;
    const uint32_t tid   = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_u32) return;

    const uint8_t* rec = expert_record_ptrs[e_idx];
    if (rec == nullptr) return;

    const auto* footer = reinterpret_cast<const DS41ExpertScaleFooter*>(rec + DS41EPK2_OFF_FOOTER);
    const uint32_t lut = is_w2 ? __ldg(&footer->w2_lut_u32) : __ldg(&footer->w13_lut_u32);
    const uint32_t w   = __ldg(reinterpret_cast<const uint32_t*>(rec + sf_byte_offset) + tid);

    uint8_t* dst_e = dst_scratch + static_cast<size_t>(e_idx) * (static_cast<size_t>(n_u32) * 16ull);
    reinterpret_cast<uint4*>(dst_e)[tid] = ds41_unpack16_e8m0(lut, w);
}

__global__ void scatter_e8m0_mode2_exceptions_kernel(
    const uint8_t* const* __restrict__ expert_record_ptrs,
    uint8_t* __restrict__ dst_scratch,
    uint32_t n_u32,
    int is_w2,
    const uint32_t* __restrict__ overflow_exc_table,
    const uint32_t* __restrict__ overflow_exc_offsets)
{
    const uint32_t e_idx = blockIdx.x;
    const uint8_t* rec = expert_record_ptrs[e_idx];
    if (rec == nullptr) return;

    const auto* footer = reinterpret_cast<const DS41ExpertScaleFooter*>(rec + DS41EPK2_OFF_FOOTER);
    const uint32_t w13_n     = __ldg(&footer->w13_n_exc);
    const uint32_t w2_n      = __ldg(&footer->w2_n_exc);
    const uint32_t n_inline  = is_w2 ? w2_n : w13_n;
    const uint32_t ovf_w13_n = __ldg(&footer->w13_overflow_n_exc);
    const uint32_t ovf_w2_n  = __ldg(&footer->w2_overflow_n_exc);
    const uint32_t n_ovf     = is_w2 ? ovf_w2_n : ovf_w13_n;

    if (n_inline == 0u && n_ovf == 0u) return;

    uint8_t* dst_e = dst_scratch + static_cast<size_t>(e_idx) * (static_cast<size_t>(n_u32) * 16ull);
    if (n_inline > 0u) {
        const uint32_t exc_start = is_w2 ? w13_n : 0u;
        const auto* exc_ptr = reinterpret_cast<const uint32_t*>(rec + DS41EPK2_OFF_INLINE_EXC) + exc_start;
        ds41_scatter_exc_list(dst_e, exc_ptr, n_inline);
    }
    if (n_ovf > 0u && overflow_exc_table != nullptr && overflow_exc_offsets != nullptr) {
        const uint32_t base_off = __ldg(overflow_exc_offsets + e_idx) + (is_w2 ? ovf_w13_n : 0u);
        ds41_scatter_exc_list(dst_e, overflow_exc_table + base_off, n_ovf);
    }
}

// ---------------------------------------------------------------------------
// 2. Fused w13 + w2 Pass 1 + Pass 2 kernels (pointer-array interface)
//    w13 = 23,040 u32 = 90 blocks of 256 threads (zero tail divergence)
//    w2  = 11,520 u32 = 45 blocks of 256 threads (zero tail divergence)
// ---------------------------------------------------------------------------

constexpr uint32_t kW13Blocks256 = DS41EPK2_W13_SF2B_U32 / 256u;  // 90
constexpr uint32_t kW2Blocks256  = DS41EPK2_W2_SF2B_U32  / 256u;  // 45
constexpr uint32_t kTotalBlocks256 = kW13Blocks256 + kW2Blocks256; // 135

__global__ void unpack_e8m0_mode2_w13_w2_pass1_kernel(
    const uint8_t* const* __restrict__ expert_record_ptrs,
    uint8_t* __restrict__ dst_w13_scratch,
    uint8_t* __restrict__ dst_w2_scratch)
{
    const uint32_t e_idx = blockIdx.y;
    const uint8_t* rec = expert_record_ptrs[e_idx];
    if (rec == nullptr) return;

    const auto* footer = reinterpret_cast<const DS41ExpertScaleFooter*>(rec + DS41EPK2_OFF_FOOTER);

    if (blockIdx.x < kW13Blocks256) {
        const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
        const uint32_t lut = __ldg(&footer->w13_lut_u32);
        const uint32_t w   = __ldg(reinterpret_cast<const uint32_t*>(rec + DS41EPK2_OFF_W13_SF2B) + tid);
        uint8_t* dst_e     = dst_w13_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W13_SF_ELEMS;
        reinterpret_cast<uint4*>(dst_e)[tid] = ds41_unpack16_e8m0(lut, w);
    } else {
        const uint32_t tid = (blockIdx.x - kW13Blocks256) * 256u + threadIdx.x;
        const uint32_t lut = __ldg(&footer->w2_lut_u32);
        const uint32_t w   = __ldg(reinterpret_cast<const uint32_t*>(rec + DS41EPK2_OFF_W2_SF2B) + tid);
        uint8_t* dst_e     = dst_w2_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W2_SF_ELEMS;
        reinterpret_cast<uint4*>(dst_e)[tid] = ds41_unpack16_e8m0(lut, w);
    }
}

__global__ void scatter_e8m0_mode2_w13_w2_exceptions_kernel(
    const uint8_t* const* __restrict__ expert_record_ptrs,
    uint8_t* __restrict__ dst_w13_scratch,
    uint8_t* __restrict__ dst_w2_scratch,
    const uint32_t* __restrict__ overflow_exc_table,
    const uint32_t* __restrict__ overflow_exc_offsets)
{
    const uint32_t e_idx = blockIdx.x;
    const uint8_t* rec = expert_record_ptrs[e_idx];
    if (rec == nullptr) return;

    const auto* footer       = reinterpret_cast<const DS41ExpertScaleFooter*>(rec + DS41EPK2_OFF_FOOTER);
    const uint32_t w13_n     = __ldg(&footer->w13_n_exc);
    const uint32_t w2_n      = __ldg(&footer->w2_n_exc);
    const uint32_t ovf_w13_n = __ldg(&footer->w13_overflow_n_exc);
    const uint32_t ovf_w2_n  = __ldg(&footer->w2_overflow_n_exc);

    if ((w13_n | w2_n | ovf_w13_n | ovf_w2_n) == 0u) return;

    const auto* inline_ptr = reinterpret_cast<const uint32_t*>(rec + DS41EPK2_OFF_INLINE_EXC);
    if (w13_n > 0u) {
        uint8_t* dst_w13 = dst_w13_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W13_SF_ELEMS;
        ds41_scatter_exc_list(dst_w13, inline_ptr, w13_n);
    }
    if (w2_n > 0u) {
        uint8_t* dst_w2 = dst_w2_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W2_SF_ELEMS;
        ds41_scatter_exc_list(dst_w2, inline_ptr + w13_n, w2_n);
    }
    if ((ovf_w13_n | ovf_w2_n) > 0u && overflow_exc_table != nullptr && overflow_exc_offsets != nullptr) {
        const uint32_t base_off = __ldg(overflow_exc_offsets + e_idx);
        if (ovf_w13_n > 0u) {
            uint8_t* dst_w13 = dst_w13_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W13_SF_ELEMS;
            ds41_scatter_exc_list(dst_w13, overflow_exc_table + base_off, ovf_w13_n);
        }
        if (ovf_w2_n > 0u) {
            uint8_t* dst_w2 = dst_w2_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W2_SF_ELEMS;
            ds41_scatter_exc_list(dst_w2, overflow_exc_table + base_off + ovf_w13_n, ovf_w2_n);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Vectorized 2x (uint2 -> 2x uint4 = 32B/thread) fused w13 + w2 Pass 1
//    w13: 11,520 uint2 = 45 blocks of 256 threads
//    w2:   5,760 uint2 = 23 blocks of 256 threads (last block checks < 5760)
// ---------------------------------------------------------------------------

constexpr uint32_t kW13Vec2Pairs  = DS41EPK2_W13_SF2B_U32 / 2u;       // 11,520
constexpr uint32_t kW2Vec2Pairs   = DS41EPK2_W2_SF2B_U32  / 2u;       //  5,760
constexpr uint32_t kW13Vec2Blocks = (kW13Vec2Pairs + 255u) / 256u;    // 45
constexpr uint32_t kW2Vec2Blocks  = (kW2Vec2Pairs  + 255u) / 256u;    // 23
constexpr uint32_t kTotalVec2Blocks = kW13Vec2Blocks + kW2Vec2Blocks; // 68

__global__ void unpack_e8m0_mode2_w13_w2_vec2_pass1_kernel(
    const uint8_t* const* __restrict__ expert_record_ptrs,
    uint8_t* __restrict__ dst_w13_scratch,
    uint8_t* __restrict__ dst_w2_scratch)
{
    const uint32_t e_idx = blockIdx.y;
    const uint8_t* rec = expert_record_ptrs[e_idx];
    if (rec == nullptr) return;

    const auto* footer = reinterpret_cast<const DS41ExpertScaleFooter*>(rec + DS41EPK2_OFF_FOOTER);

    if (blockIdx.x < kW13Vec2Blocks) {
        const uint32_t pair_id = blockIdx.x * 256u + threadIdx.x;
        const uint32_t lut     = __ldg(&footer->w13_lut_u32);
        const uint2 w2         = __ldg(reinterpret_cast<const uint2*>(rec + DS41EPK2_OFF_W13_SF2B) + pair_id);
        uint4* dst_vec         = reinterpret_cast<uint4*>(
            dst_w13_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W13_SF_ELEMS);
        dst_vec[pair_id * 2u]      = ds41_unpack16_e8m0(lut, w2.x);
        dst_vec[pair_id * 2u + 1u] = ds41_unpack16_e8m0(lut, w2.y);
    } else {
        const uint32_t pair_id = (blockIdx.x - kW13Vec2Blocks) * 256u + threadIdx.x;
        if (pair_id >= kW2Vec2Pairs) return;
        const uint32_t lut     = __ldg(&footer->w2_lut_u32);
        const uint2 w2         = __ldg(reinterpret_cast<const uint2*>(rec + DS41EPK2_OFF_W2_SF2B) + pair_id);
        uint4* dst_vec         = reinterpret_cast<uint4*>(
            dst_w2_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W2_SF_ELEMS);
        dst_vec[pair_id * 2u]      = ds41_unpack16_e8m0(lut, w2.x);
        dst_vec[pair_id * 2u + 1u] = ds41_unpack16_e8m0(lut, w2.y);
    }
}

// ---------------------------------------------------------------------------
// 4. CUDA-Graph-friendly Slot-ID Indexed Fused w13 + w2 Pass 1 + Pass 2
// ---------------------------------------------------------------------------

__global__ void unpack_e8m0_mode2_slots_w13_w2_pass1_kernel(
    const uint8_t* __restrict__ slot_pool_base,
    size_t slot_stride_bytes,
    const int32_t* __restrict__ active_slot_ids,
    uint8_t* __restrict__ dst_w13_scratch,
    uint8_t* __restrict__ dst_w2_scratch)
{
    const uint32_t e_idx = blockIdx.y;
    const int32_t slot_id = __ldg(active_slot_ids + e_idx);
    if (slot_id < 0) return;

    const uint8_t* rec = slot_pool_base + static_cast<size_t>(slot_id) * slot_stride_bytes;
    const auto* footer = reinterpret_cast<const DS41ExpertScaleFooter*>(rec + DS41EPK2_OFF_FOOTER);

    if (blockIdx.x < kW13Blocks256) {
        const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
        const uint32_t lut = __ldg(&footer->w13_lut_u32);
        const uint32_t w   = __ldg(reinterpret_cast<const uint32_t*>(rec + DS41EPK2_OFF_W13_SF2B) + tid);
        uint8_t* dst_e     = dst_w13_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W13_SF_ELEMS;
        reinterpret_cast<uint4*>(dst_e)[tid] = ds41_unpack16_e8m0(lut, w);
    } else {
        const uint32_t tid = (blockIdx.x - kW13Blocks256) * 256u + threadIdx.x;
        const uint32_t lut = __ldg(&footer->w2_lut_u32);
        const uint32_t w   = __ldg(reinterpret_cast<const uint32_t*>(rec + DS41EPK2_OFF_W2_SF2B) + tid);
        uint8_t* dst_e     = dst_w2_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W2_SF_ELEMS;
        reinterpret_cast<uint4*>(dst_e)[tid] = ds41_unpack16_e8m0(lut, w);
    }
}

__global__ void scatter_e8m0_mode2_slots_w13_w2_exceptions_kernel(
    const uint8_t* __restrict__ slot_pool_base,
    size_t slot_stride_bytes,
    const int32_t* __restrict__ active_slot_ids,
    uint8_t* __restrict__ dst_w13_scratch,
    uint8_t* __restrict__ dst_w2_scratch,
    const uint32_t* __restrict__ overflow_exc_table,
    const uint32_t* __restrict__ overflow_exc_offsets)
{
    const uint32_t e_idx = blockIdx.x;
    const int32_t slot_id = __ldg(active_slot_ids + e_idx);
    if (slot_id < 0) return;

    const uint8_t* rec       = slot_pool_base + static_cast<size_t>(slot_id) * slot_stride_bytes;
    const auto* footer       = reinterpret_cast<const DS41ExpertScaleFooter*>(rec + DS41EPK2_OFF_FOOTER);
    const uint32_t w13_n     = __ldg(&footer->w13_n_exc);
    const uint32_t w2_n      = __ldg(&footer->w2_n_exc);
    const uint32_t ovf_w13_n = __ldg(&footer->w13_overflow_n_exc);
    const uint32_t ovf_w2_n  = __ldg(&footer->w2_overflow_n_exc);

    if ((w13_n | w2_n | ovf_w13_n | ovf_w2_n) == 0u) return;

    const auto* inline_ptr = reinterpret_cast<const uint32_t*>(rec + DS41EPK2_OFF_INLINE_EXC);
    if (w13_n > 0u) {
        uint8_t* dst_w13 = dst_w13_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W13_SF_ELEMS;
        ds41_scatter_exc_list(dst_w13, inline_ptr, w13_n);
    }
    if (w2_n > 0u) {
        uint8_t* dst_w2 = dst_w2_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W2_SF_ELEMS;
        ds41_scatter_exc_list(dst_w2, inline_ptr + w13_n, w2_n);
    }
    if ((ovf_w13_n | ovf_w2_n) > 0u && overflow_exc_table != nullptr && overflow_exc_offsets != nullptr) {
        const uint32_t base_off = __ldg(overflow_exc_offsets + e_idx);
        if (ovf_w13_n > 0u) {
            uint8_t* dst_w13 = dst_w13_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W13_SF_ELEMS;
            ds41_scatter_exc_list(dst_w13, overflow_exc_table + base_off, ovf_w13_n);
        }
        if (ovf_w2_n > 0u) {
            uint8_t* dst_w2 = dst_w2_scratch + static_cast<size_t>(e_idx) * DS41EPK2_W2_SF_ELEMS;
            ds41_scatter_exc_list(dst_w2, overflow_exc_table + base_off + ovf_w13_n, ovf_w2_n);
        }
    }
}

}  // namespace

extern "C" {

int ds41_unpack_e8m0_mode2_sfatom(
    const uint8_t* const* expert_record_ptrs,
    uint8_t* dst_scratch,
    uint32_t num_active,
    uint32_t sf_byte_offset,
    uint32_t n_u32,
    int is_w2,
    const uint32_t* overflow_exc_table,
    const uint32_t* overflow_exc_offsets,
    void* cuda_stream)
{
    if (num_active == 0u || n_u32 == 0u) return static_cast<int>(cudaSuccess);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid1((n_u32 + 255u) / 256u, num_active);
    dim3 block1(256u);
    unpack_e8m0_mode2_sfatom_pass1_kernel<<<grid1, block1, 0, stream>>>(
        expert_record_ptrs, dst_scratch, sf_byte_offset, n_u32, is_w2);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    scatter_e8m0_mode2_exceptions_kernel<<<num_active, 128u, 0, stream>>>(
        expert_record_ptrs, dst_scratch, n_u32, is_w2, overflow_exc_table, overflow_exc_offsets);
    return static_cast<int>(cudaGetLastError());
}

int ds41_unpack_e8m0_mode2_w13_w2(
    const uint8_t* const* expert_record_ptrs,
    uint8_t* dst_w13_scratch,
    uint8_t* dst_w2_scratch,
    uint32_t num_active,
    const uint32_t* overflow_exc_table,
    const uint32_t* overflow_exc_offsets,
    void* cuda_stream)
{
    if (num_active == 0u) return static_cast<int>(cudaSuccess);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid1(kTotalBlocks256, num_active);
    unpack_e8m0_mode2_w13_w2_pass1_kernel<<<grid1, 256u, 0, stream>>>(
        expert_record_ptrs, dst_w13_scratch, dst_w2_scratch);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    scatter_e8m0_mode2_w13_w2_exceptions_kernel<<<num_active, 128u, 0, stream>>>(
        expert_record_ptrs, dst_w13_scratch, dst_w2_scratch, overflow_exc_table, overflow_exc_offsets);
    return static_cast<int>(cudaGetLastError());
}

int ds41_unpack_e8m0_mode2_w13_w2_vec2(
    const uint8_t* const* expert_record_ptrs,
    uint8_t* dst_w13_scratch,
    uint8_t* dst_w2_scratch,
    uint32_t num_active,
    const uint32_t* overflow_exc_table,
    const uint32_t* overflow_exc_offsets,
    void* cuda_stream)
{
    if (num_active == 0u) return static_cast<int>(cudaSuccess);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid1(kTotalVec2Blocks, num_active);
    unpack_e8m0_mode2_w13_w2_vec2_pass1_kernel<<<grid1, 256u, 0, stream>>>(
        expert_record_ptrs, dst_w13_scratch, dst_w2_scratch);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    scatter_e8m0_mode2_w13_w2_exceptions_kernel<<<num_active, 128u, 0, stream>>>(
        expert_record_ptrs, dst_w13_scratch, dst_w2_scratch, overflow_exc_table, overflow_exc_offsets);
    return static_cast<int>(cudaGetLastError());
}

int ds41_unpack_e8m0_mode2_slots_w13_w2(
    const uint8_t* slot_pool_base,
    size_t slot_stride_bytes,
    const int32_t* active_slot_ids,
    uint8_t* dst_w13_scratch,
    uint8_t* dst_w2_scratch,
    uint32_t num_active,
    const uint32_t* overflow_exc_table,
    const uint32_t* overflow_exc_offsets,
    void* cuda_stream)
{
    if (num_active == 0u) return static_cast<int>(cudaSuccess);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    dim3 grid1(kTotalBlocks256, num_active);
    unpack_e8m0_mode2_slots_w13_w2_pass1_kernel<<<grid1, 256u, 0, stream>>>(
        slot_pool_base, slot_stride_bytes, active_slot_ids, dst_w13_scratch, dst_w2_scratch);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    scatter_e8m0_mode2_slots_w13_w2_exceptions_kernel<<<num_active, 128u, 0, stream>>>(
        slot_pool_base, slot_stride_bytes, active_slot_ids,
        dst_w13_scratch, dst_w2_scratch, overflow_exc_table, overflow_exc_offsets);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
