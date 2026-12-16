#pragma once
// SPDX-License-Identifier: MIT
// sm_121a (NVIDIA DGX Spark GB10) half2-vectorized tail-biting 16-bit TrellisMX K=3
// procedural-NPK Viterbi quantizer & bit-exact decoder (100% compatible with b12x TrellisMX P8).

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Populate 65,536-entry procedural-NPK E4M3 lookup tables on the active CUDA device.
// lut_fp16_dev: [65536] __half (stored as uint16_t raw IEEE-754 half bits)
// lut_e4m3_dev: optional [65536] uint8_t E4M3FN raw bytes (may be NULL)
// Returns 0 on success, non-zero cudaError_t otherwise.
int trellismx_init_npk_lut(
    uint16_t* lut_fp16_dev,
    uint8_t* lut_e4m3_dev,
    void* cuda_stream
);

// Return recommended scratchpad size in bytes for `edge_hist_dev` given `grid_blocks` CTAs
// (pass grid_blocks <= 0 to auto-query active GPU SM count).
size_t trellismx_viterbi_k3_scratch_bytes(int grid_blocks);

// Query active GPU SM count (default persistent grid size).
int trellismx_device_sm_count(void);

// Tail-biting circular-ring 16-bit Viterbi K=3 encoder for TrellisMX procedural-NPK (E4M3).
//
// Parameters:
//   tiles_in_dev   : [n_tiles, 256] float32 targets in b12x `_tile_position_map()` order
//                    (already divided by per-32 UE8M0 block scale).
//   lut_fp16_dev   : [65536] uint16_t (FP16) LUT from `trellismx_init_npk_lut`.
//   edge_hist_dev  : caller-owned GPU scratchpad >= trellismx_viterbi_k3_scratch_bytes(grid_blocks).
//   out_packed_dev : [n_tiles, 48] int16_t packed in exact b12x `_pack_native_tiles(edges, 3)` layout
//                    (MSB-first 16-symbol spans + consecutive int16 pair-swap).
//   out_recon_dev  : optional [n_tiles, 256] float32 reconstructed E4M3 values in tile_position_map
//                    order (pass NULL to skip writing reconstruction).
//   n_tiles        : number of 16x16 (=256) tiles to encode.
//   grid_blocks    : persistent CTA count (<= 0 uses active GPU SM count, e.g. 48 on GB10).
//   warmup_steps   : tail-biting warmup steps before pinning cyclic boundary edge e_0 (default 16).
//   cuda_stream    : cudaStream_t (NULL for default stream).
//
// Returns 0 on success, non-zero cudaError_t on failure.
int trellismx_viterbi_k3_encode(
    const float* tiles_in_dev,
    const uint16_t* lut_fp16_dev,
    uint8_t* edge_hist_dev,
    int16_t* out_packed_dev,
    float* out_recon_dev,
    int n_tiles,
    int grid_blocks,
    int warmup_steps,
    void* cuda_stream
);

// Bit-exact GPU reference decoder: unpacks b12x `_pack_native_tiles` [n_tiles, 48] int16 ->
// cyclic 16-bit states -> procedural-NPK E4M3 float32 [n_tiles, 256] (in `_tile_position_map` order).
int trellismx_viterbi_k3_decode(
    const int16_t* packed_in_dev,
    const uint16_t* lut_fp16_dev,
    float* out_vals_dev,
    int n_tiles,
    void* cuda_stream
);

// Return recommended scratchpad size in bytes for K=4 `edge_hist_dev` given `grid_blocks` CTAs.
size_t trellismx_viterbi_k4_scratch_bytes(int grid_blocks);

// Tail-biting circular-ring 16-bit Viterbi K=4 encoder for TrellisMX procedural-NPK (E4M3).
// out_packed_dev: [n_tiles, 64] int16_t in exact b12x `_pack_native_tiles(edges, 4)` layout.
int trellismx_viterbi_k4_encode(
    const float* tiles_in_dev,
    const uint16_t* lut_fp16_dev,
    uint8_t* edge_hist_dev,
    int16_t* out_packed_dev,
    float* out_recon_dev,
    int n_tiles,
    int grid_blocks,
    int warmup_steps,
    void* cuda_stream
);

// Bit-exact GPU reference K=4 decoder: [n_tiles, 64] int16 -> [n_tiles, 256] float32.
int trellismx_viterbi_k4_decode(
    const int16_t* packed_in_dev,
    const uint16_t* lut_fp16_dev,
    float* out_vals_dev,
    int n_tiles,
    void* cuda_stream
);

#ifdef __cplusplus
}
#endif
