// SPDX-License-Identifier: Apache-2.0
// Public C/C++ API for sm_121a Mode-2 2-bit E8M0 -> 128x4 SfAtom CUDA unpack kernels.

#pragma once

#include <stddef.h>
#include <stdint.h>
#include "ds41epk2_format.h"

#ifdef __cplusplus
extern "C" {
#endif

// Unpack a single matrix's Mode-2 2-bit SfAtom E8M0 scales (w13 or w2) for `num_active`
// active experts given an array of device-accessible record pointers (UMA hot or staged cold slots).
//
// Parameters:
//   expert_record_ptrs   Device array of `num_active` pointers to DS41EPK2 records (nullptr entries skipped)
//   dst_scratch          Device output [num_active, n_u32 * 16] uint8 in 128x4 SfAtom order
//   num_active           Number of active experts
//   sf_byte_offset       DS41EPK2_OFF_W13_SF2B (0x870000) or DS41EPK2_OFF_W2_SF2B (0x886800)
//   n_u32                DS41EPK2_W13_SF2B_U32 (23040) or DS41EPK2_W2_SF2B_U32 (11520)
//   is_w2                0 for w13, 1 for w2
//   overflow_exc_table   Optional device pointer to file's overflow uint32 table (may be NULL)
//   overflow_exc_offsets Optional device array [num_active] of uint32 start indices into overflow_exc_table (may be NULL)
//   cuda_stream          Opaque cudaStream_t cast to void* (NULL = default stream)
// Returns:
//   0 (cudaSuccess) on success, or CUDA error code.
int ds41_unpack_e8m0_mode2_sfatom(
    const uint8_t* const* expert_record_ptrs,
    uint8_t* dst_scratch,
    uint32_t num_active,
    uint32_t sf_byte_offset,
    uint32_t n_u32,
    int is_w2,
    const uint32_t* overflow_exc_table,
    const uint32_t* overflow_exc_offsets,
    void* cuda_stream);

// Fused w13 + w2 unpack for `num_active` experts (halves kernel launch overhead at small E_act).
//   dst_w13_scratch: [num_active, 368640] uint8 (128x4 SfAtom)
//   dst_w2_scratch:  [num_active, 184320] uint8 (128x4 SfAtom)
int ds41_unpack_e8m0_mode2_w13_w2(
    const uint8_t* const* expert_record_ptrs,
    uint8_t* dst_w13_scratch,
    uint8_t* dst_w2_scratch,
    uint32_t num_active,
    const uint32_t* overflow_exc_table,
    const uint32_t* overflow_exc_offsets,
    void* cuda_stream);

// CUDA-Graph-friendly slot-ID indexed fused w13 + w2 unpack.
//   slot_pool_base:    Base device/UMA pointer of contiguous expert slot pool
//   slot_stride_bytes: Byte stride between slots (typically DS41EPK2_RECORD_BYTES = 8,990,720)
//   active_slot_ids:   Device array [num_active] of int32 slot indices (< 0 entries skipped safely)
int ds41_unpack_e8m0_mode2_slots_w13_w2(
    const uint8_t* slot_pool_base,
    size_t slot_stride_bytes,
    const int32_t* active_slot_ids,
    uint8_t* dst_w13_scratch,
    uint8_t* dst_w2_scratch,
    uint32_t num_active,
    const uint32_t* overflow_exc_table,
    const uint32_t* overflow_exc_offsets,
    void* cuda_stream);

// Vectorized 2x (uint2 -> 2x uint4, 32B/thread) fused w13 + w2 variant for microbenchmark comparison.
int ds41_unpack_e8m0_mode2_w13_w2_vec2(
    const uint8_t* const* expert_record_ptrs,
    uint8_t* dst_w13_scratch,
    uint8_t* dst_w2_scratch,
    uint32_t num_active,
    const uint32_t* overflow_exc_table,
    const uint32_t* overflow_exc_offsets,
    void* cuda_stream);

#ifdef __cplusplus
}  // extern "C"
#endif
