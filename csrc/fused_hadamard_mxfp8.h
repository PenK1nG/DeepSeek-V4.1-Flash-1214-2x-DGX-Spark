// SPDX-License-Identifier: Apache-2.0
// Public C/C++ API for sm_121a Fused Hadamard-128 + SwiGLU(±10) + MXFP8 (E4M3 + UE8M0/32) kernels.
//
// Designed for DeepSeek-V4.1-Flash-1214 TrellisMX P8 MoE layers on NVIDIA GB10 (sm_121a):
//   1. w13 prologue: x[M, K=5120] BF16 -> optional suh -> H128 (in-register warp butterfly)
//                    -> MXFP8 (E4M3 + UE8M0/32 in row-major OR Blackwell 128x4 SfAtom layout).
//   2. w2  prologue: gate_up[M, 2*I] BF16 (I=1152 TP=2 or I=2304 full)
//                    -> SwiGLU(gate <= 10, up in [-10, 10]) * route_weight[row]
//                    -> optional BF16 round -> optional suh -> H128 (in-register warp butterfly)
//                    -> MXFP8 (E4M3 + UE8M0/32 in row-major OR Blackwell 128x4 SfAtom layout).
//   Plus unfused reference baselines (separate SwiGLU->BF16 and separate H128->BF16 + MXFP8 cast)
//   for apples-to-apples GB10 fusion speedup microbenchmarking.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Scale-factor output layout modes
#define DS41_SF_LAYOUT_ROW_MAJOR 0  // [M, K/32] uint8 UE8M0 (spark-ds41f / TileLang packed int32 compatible)
#define DS41_SF_LAYOUT_SFATOM    1  // [ceil_div(M,128), K/128, 512] uint8 Blackwell 128x4 SfAtom (b12x/CUTLASS)

// ---------------------------------------------------------------------------
// 1. Fused H128 -> MXFP8 (w13 gate_up prologue: K=5120, or any multiple of 128)
// ---------------------------------------------------------------------------
// Parameters:
//   x_bf16         [M, K] input activations in BF16 (uint16_t raw storage)
//   suh_fp32       Optional pre-Hadamard sign/scale vector (NULL = none; [K] if expert_ids==NULL,
//                  or [E, K] if expert_ids!=NULL)
//   expert_ids     Optional [M] int32 expert ID per row (only used if suh_fp32!=NULL; <0 skips row)
//   row_order      Optional [M] int32 row mask matching spark-ds41f (<0 skips padding row, NULL = all active)
//   out_fp8        [M, K] output in FP8 E4M3 (uint8_t storage)
//   out_sf_ue8m0   Output UE8M0 scales:
//                    sf_layout==0: [M, K/32] uint8 (4-byte aligned per row)
//                    sf_layout==1: [ceil_div(M,128) * (K/128) * 512] uint8 (128x4 SfAtom)
//   M, K           Tensor dims (K must be a positive multiple of 128)
//   clamp_min      Amax floor before power-of-2 scale rounding (DeepSeek-V4.1 default: 1e-4f)
//   sf_layout      DS41_SF_LAYOUT_ROW_MAJOR (0) or DS41_SF_LAYOUT_SFATOM (1)
//   cuda_stream    Opaque cudaStream_t (NULL = default stream)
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
    void* cuda_stream);

// ---------------------------------------------------------------------------
// 2. Fused SwiGLU(±10) * route_weight -> H128 -> MXFP8 (w2 down_proj prologue)
// ---------------------------------------------------------------------------
// Parameters:
//   gate_up_bf16     [M, 2*I] BF16 input (gate in cols [0..I-1], up in cols [I..2*I-1])
//   route_weights    Optional [M] FP32 routing weights (NULL = weight 1.0)
//   suh_fp32         Optional pre-Hadamard sign/scale vector (NULL = none; [I] or [E, I])
//   expert_ids       Optional [M] int32 expert ID per row (used if suh_fp32!=NULL; <0 skips row)
//   row_order        Optional [M] int32 spark-ds41f padding mask (<0 skips row, NULL = all active)
//   out_fp8          [M, I] FP8 E4M3 output
//   out_sf_ue8m0     Output UE8M0 scales (row-major [M, I/32] or 128x4 SfAtom)
//   M, I             Rows and intermediate width (I must be a positive multiple of 128: e.g. 1152 or 2304)
//   swiglu_limit     DeepSeek SwiGLU clamp limit (default 10.0f; <=0 disables clamp)
//   clamp_min        MXFP8 amax floor (default 1e-4f)
//   round_swiglu_bf16 1 = round SwiGLU*weight to BF16 before H128 (matches Expert.forward); 0 = stay FP32
//   sf_layout        DS41_SF_LAYOUT_ROW_MAJOR (0) or DS41_SF_LAYOUT_SFATOM (1)
//   cuda_stream      Opaque cudaStream_t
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
    void* cuda_stream);

// ---------------------------------------------------------------------------
// 1b. Fused H512 -> MXFP8 (b12x TrellisMX P8 outer transform: K=5120 = 10 x 512)
//     Supports optional FP16 or FP32 pre-Hadamard `suh` (set at most one).
// ---------------------------------------------------------------------------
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
    void* cuda_stream);

// ---------------------------------------------------------------------------
// 2b. Fused b12x P8 Coupled-Sandwich SwiGLU(±10) * rw -> H128 -> MXFP8
//     Applies per-expert FP16 `intermediate_scales_fp16[E, 3*I]` = [gate_svh | up_svh | down_suh]
//     in-register before SwiGLU clamp (`gate_svh`, `up_svh`) and before H128 (`down_suh`).
// ---------------------------------------------------------------------------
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
    void* cuda_stream);

// ---------------------------------------------------------------------------
// 3. Unfused Baselines (for apples-to-apples fusion speedup benchmarking)
// ---------------------------------------------------------------------------

// Separate Step A: SwiGLU(±10) * route_weight -> BF16 [M, I]
int ds41_unfused_swiglu_bf16(
    const void* gate_up_bf16,
    const float* route_weights,
    void* out_bf16,
    uint32_t M,
    uint32_t I,
    float swiglu_limit,
    void* cuda_stream);

// Separate Step B: H128(BF16) -> BF16 [M, K]
int ds41_unfused_hadamard128_bf16(
    const void* x_bf16,
    const float* suh_fp32,
    void* out_bf16,
    uint32_t M,
    uint32_t K,
    void* cuda_stream);

// Separate Step B2: H512(BF16) -> BF16 [M, K]
int ds41_unfused_hadamard512_bf16(
    const void* x_bf16,
    const float* suh_fp32,
    const void* suh_fp16,
    void* out_bf16,
    uint32_t M,
    uint32_t K,
    void* cuda_stream);

// Separate Step C: BF16 [M, K] -> MXFP8 (E4M3 + UE8M0/32)
int ds41_unfused_mxfp8_cast(
    const void* x_bf16,
    uint8_t* out_fp8,
    uint8_t* out_sf_ue8m0,
    uint32_t M,
    uint32_t K,
    float clamp_min,
    int sf_layout,
    void* cuda_stream);

// ---------------------------------------------------------------------------
// 4. Fused SP-Prefill MXFP8 (E4M3 + UE8M0/32) -> BF16 Dequantizer
//    Single-pass vectorized sm_121a kernel replacing 4-launch PyTorch eager
//    dequant in SP prefill (2.31x less LPDDR5X traffic, 0 transient allocations,
//    bit-exact to vals.to(bf16) * ((scales.to(int16) << 7).view(bf16))).
// ---------------------------------------------------------------------------
// Parameters:
//   values_fp8     [M, >=K] uint8/float8_e4m3fn input (row stride = values_stride)
//   scales_ue8m0   [M, >=K/32] uint8 UE8M0 scales (row stride = scales_stride)
//   out_bf16       [M, K] contiguous BF16 output
//   M, K           Rows and hidden width (K must be a positive multiple of 32)
//   values_stride  Row stride of values_fp8 in elements (0 -> K)
//   scales_stride  Row stride of scales_ue8m0 in bytes (0 -> K / 32)
//   cuda_stream    Opaque cudaStream_t (NULL = default stream)
int ds41_mxfp8_dequant_bf16(
    const uint8_t* values_fp8,
    const uint8_t* scales_ue8m0,
    void* out_bf16,
    uint32_t M,
    uint32_t K,
    uint32_t values_stride,
    uint32_t scales_stride,
    void* cuda_stream);

#ifdef __cplusplus
}  // extern "C"
#endif
