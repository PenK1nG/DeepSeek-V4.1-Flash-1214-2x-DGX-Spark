// SPDX-License-Identifier: MIT
// sm_121a (NVIDIA DGX Spark GB10) half2-vectorized tail-biting 16-bit TrellisMX K=3
// procedural-NPK Viterbi quantizer & bit-exact decoder.
//
// Exact bit-compatibility with local-inference-lab/flashinfer (b12x):
//   - Codebook law: procedural-npk (w = s*0xCBAC1FED; x = (w & 0x8FFF8FFF) ^ 0x3B603B60;
//       h = fp16(x & 0xffff) + fp16(x >> 16); h = h + h; cvt.rn.satfinite.e4m3fn(h))
//   - Cyclic states: states[t] = ((states[(t-1)&255] << 3) | edges[t]) & 0xFFFF
//   - Tile packing: `_pack_native_tiles(edges, 3)` -> 16 spans x 48b MSB-first + int16 pair-swap
//   - Guaranteed tail-biting cyclic consistency across all 256 positions (t = 0..255).

#include "trellismx_viterbi.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

static constexpr uint32_t kNpkMultiplier = 0xCBAC1FEDu;
static constexpr uint32_t kNpkMask       = 0x8FFF8FFFu;
static constexpr uint32_t kNpkXor        = 0x3B603B60u;

static constexpr int kTileWeights = 256;
static constexpr int kEdgesK3     = 8192;  // 65536 >> 3
static constexpr int kPackedI16K3 = 48;    // 16 * 3 int16 words
static constexpr int kEdgesK4     = 4096;  // 65536 >> 4
static constexpr int kPackedI16K4 = 64;    // 16 * 4 int16 words

// Bit-exact procedural-NPK state -> E4M3FN byte & exact FP16 value.
__device__ __forceinline__ uint8_t npk_state_to_e4m3_byte(uint32_t s) {
    const uint32_t w = (s & 0xFFFFu) * kNpkMultiplier;
    const uint32_t x = (w & kNpkMask) ^ kNpkXor;
    const __half lo = __ushort_as_half(static_cast<uint16_t>(x & 0xFFFFu));
    const __half hi = __ushort_as_half(static_cast<uint16_t>(x >> 16));
    __half h = __hadd(lo, hi);
    h = __hadd(h, h);  // alpha-2 compander
    // Round-to-nearest-even finite E4M3FN (identical to b12x cvt.rn.satfinite.e4m3x2.f16x2).
    const __nv_fp8_storage_t fp8_bits =
        __nv_cvt_halfraw_to_fp8(__half_raw(h), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(fp8_bits);
}

__device__ __forceinline__ __half e4m3_byte_to_half(uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half(hr);
}

__global__ void init_npk_lut_kernel(uint16_t* __restrict__ lut_fp16, uint8_t* __restrict__ lut_e4m3) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < 65536) {
        const uint8_t e8 = npk_state_to_e4m3_byte(static_cast<uint32_t>(s));
        const __half hv = e4m3_byte_to_half(e8);
        lut_fp16[s] = __half_as_ushort(hv);
        if (lut_e4m3 != nullptr) {
            lut_e4m3[s] = e8;
        }
    }
}

// Block-wide argmin over 8192 half values in `s_cost` using 1024 threads (32 warps).
// Returns winning edge index (0..8191) and min cost in `*out_min_val` on all threads via smem.
__device__ __forceinline__ void block_argmin_8192(
    const __half* __restrict__ s_cost,
    float* __restrict__ s_red_val,
    int* __restrict__ s_red_idx,
    int tid,
    int* out_best_edge,
    float* out_min_val
) {
    float best_v = 1e30f;
    int best_e = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = (tid << 3) | i;
        const float v = __half2float(s_cost[e]);
        if (v < best_v) {
            best_v = v;
            best_e = e;
        }
    }
    // Warp reduce
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        const int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, offset);
        if (ov < best_v || (ov == best_v && oe < best_e)) {
            best_v = ov;
            best_e = oe;
        }
    }
    if (lane == 0) {
        s_red_val[warp] = best_v;
        s_red_idx[warp] = best_e;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = s_red_val[lane];
        int we = s_red_idx[lane];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            const int oe = __shfl_down_sync(0xFFFFFFFFu, we, offset);
            if (ov < wv || (ov == wv && oe < we)) {
                wv = ov;
                we = oe;
            }
        }
        if (lane == 0) {
            s_red_val[0] = wv;
            s_red_idx[0] = we;
        }
    }
    __syncthreads();
    *out_min_val = s_red_val[0];
    *out_best_edge = s_red_idx[0];
}

// Single Viterbi forward step (half2-vectorized over pairs of u = 0..7 for fixed mid = tid).
template <bool WRITE_HIST>
__device__ __forceinline__ void viterbi_k3_step(
    const __half* __restrict__ s_cost_cur,
    __half* __restrict__ s_cost_nxt,
    const __half2* __restrict__ lut2,
    uint8_t* __restrict__ hist_row,
    __half tgt_h,
    int tid
) {
    const __half2 tgt2 = __half2half2(tgt_h);
    const __half2 pc01 = __halves2half2(s_cost_cur[tid],        s_cost_cur[1024 + tid]);
    const __half2 pc23 = __halves2half2(s_cost_cur[2048 + tid], s_cost_cur[3072 + tid]);
    const __half2 pc45 = __halves2half2(s_cost_cur[4096 + tid], s_cost_cur[5120 + tid]);
    const __half2 pc67 = __halves2half2(s_cost_cur[6144 + tid], s_cost_cur[7168 + tid]);

    const float p0 = __low2float(pc01), p1 = __high2float(pc01);
    const float p2 = __low2float(pc23), p3 = __high2float(pc23);
    const float p4 = __low2float(pc45), p5 = __high2float(pc45);
    const float p6 = __low2float(pc67), p7 = __high2float(pc67);

    #pragma unroll
    for (int u = 0; u < 8; u += 2) {
        const int e0 = (tid << 3) | u;
        const int idx2 = e0 >> 1;
        float b0 = 1e30f, b1 = 1e30f;
        uint32_t bp0 = 0u, bp1 = 0u;

        #define EVAL_PRED(P_IDX, PREV_COST) {                                       \
            const __half2 lv = __ldg(lut2 + ((P_IDX) << 12) + idx2);                \
            const __half2 d = __hsub2(tgt2, lv);                                    \
            const __half2 d2 = __hmul2(d, d);                                       \
            const float c0 = (PREV_COST) + __low2float(d2);                         \
            const float c1 = (PREV_COST) + __high2float(d2);                        \
            if (c0 < b0) { b0 = c0; bp0 = (P_IDX); }                                \
            if (c1 < b1) { b1 = c1; bp1 = (P_IDX); }                                \
        }

        EVAL_PRED(0u, p0);
        EVAL_PRED(1u, p1);
        EVAL_PRED(2u, p2);
        EVAL_PRED(3u, p3);
        EVAL_PRED(4u, p4);
        EVAL_PRED(5u, p5);
        EVAL_PRED(6u, p6);
        EVAL_PRED(7u, p7);
        #undef EVAL_PRED

        // Clamp to finite fp16 ceiling so unreachable sentinel paths never produce Inf/NaN.
        b0 = fminf(b0, 60000.0f);
        b1 = fminf(b1, 60000.0f);
        *reinterpret_cast<__half2*>(&s_cost_nxt[e0]) = __floats2half2_rn(b0, b1);
        if constexpr (WRITE_HIST) {
            *reinterpret_cast<uint16_t*>(&hist_row[e0]) = static_cast<uint16_t>(bp0 | (bp1 << 8));
        }
    }
}

__global__ void __launch_bounds__(1024, 1)
trellismx_viterbi_k3_kernel(
    const float* __restrict__ tiles_in,
    const uint16_t* __restrict__ lut_fp16_raw,
    uint8_t* __restrict__ edge_hist,
    int16_t* __restrict__ out_packed,
    float* __restrict__ out_recon,
    int n_tiles,
    int warmup_steps
) {
    // 2 * 8192 halfs = 32 KiB + tiny scratch (< 1.5 KiB) -> fits cleanly in 48 KiB default SMEM.
    __shared__ __half s_cost[2][kEdgesK3];
    __shared__ __half s_tile[kTileWeights];
    __shared__ uint8_t s_edges[kTileWeights];
    __shared__ uint16_t s_raw_words[kPackedI16K3];
    __shared__ float s_red_val[32];
    __shared__ int s_red_idx[32];

    const int tid = threadIdx.x;  // 0..1023 (== kMidsK3)
    const __half* lut_h = reinterpret_cast<const __half*>(lut_fp16_raw);
    const __half2* lut2 = reinterpret_cast<const __half2*>(lut_fp16_raw);
    uint8_t* my_hist = edge_hist + static_cast<size_t>(blockIdx.x) * kTileWeights * kEdgesK3;

    const int wsteps = (warmup_steps < 0) ? 0 : ((warmup_steps > 256) ? 256 : warmup_steps);

    for (int tile_idx = blockIdx.x; tile_idx < n_tiles; tile_idx += gridDim.x) {
        const float* src = tiles_in + static_cast<size_t>(tile_idx) * kTileWeights;
        if (tid < kTileWeights) {
            // Clamp normalized target to [-16, 16] so (tgt - lut)^2 never overflows fp16 (max 576).
            const float v = fmaxf(-16.0f, fminf(16.0f, src[tid]));
            s_tile[tid] = __float2half_rn(v);
        }

        // ------------------------------------------------------------------
        // Phase 1: Tail-biting warmup over last `wsteps` steps -> optimal cyclic e_0
        // ------------------------------------------------------------------
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_cost[0][(tid << 3) | i] = __float2half(0.0f);
        }
        __syncthreads();

        int cur = 0;
        const int t_start = kTileWeights - wsteps;
        for (int t = t_start; t < kTileWeights; ++t) {
            const int nxt = cur ^ 1;
            viterbi_k3_step<false>(s_cost[cur], s_cost[nxt], lut2, nullptr, s_tile[t], tid);
            cur = nxt;
            __syncthreads();
            if (((t - t_start) & 31) == 31 && t + 1 < kTileWeights) {
                int dummy_e = 0;
                float min_v = 0.0f;
                block_argmin_8192(s_cost[cur], s_red_val, s_red_idx, tid, &dummy_e, &min_v);
                const __half2 mv2 = __float2half2_rn(min_v);
                #pragma unroll
                for (int u = 0; u < 8; u += 2) {
                    const int e0 = (tid << 3) | u;
                    __half2 c2 = *reinterpret_cast<__half2*>(&s_cost[cur][e0]);
                    *reinterpret_cast<__half2*>(&s_cost[cur][e0]) = __hsub2(c2, mv2);
                }
                __syncthreads();
            }
        }

        int e_pin = 0;
        float warm_min = 0.0f;
        block_argmin_8192(s_cost[cur], s_red_val, s_red_idx, tid, &e_pin, &warm_min);

        // ------------------------------------------------------------------
        // Phase 2: Exact cyclic forward pass pinned at start/end edge `e_pin`
        // ------------------------------------------------------------------
        cur = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = (tid << 3) | i;
            s_cost[0][e] = (e == e_pin) ? __float2half(0.0f) : __float2half(20000.0f);
        }
        __syncthreads();

        for (int t = 0; t < kTileWeights; ++t) {
            const int nxt = cur ^ 1;
            viterbi_k3_step<true>(
                s_cost[cur],
                s_cost[nxt],
                lut2,
                my_hist + static_cast<size_t>(t) * kEdgesK3,
                s_tile[t],
                tid
            );
            cur = nxt;
            __syncthreads();
            // Periodic baseline shift keeps fp16 cost dynamic range tight (every 32 steps after t>=5).
            if ((t & 31) == 31 && t + 1 < kTileWeights) {
                int dummy_e = 0;
                float min_v = 0.0f;
                block_argmin_8192(s_cost[cur], s_red_val, s_red_idx, tid, &dummy_e, &min_v);
                const __half2 mv2 = __float2half2_rn(min_v);
                #pragma unroll
                for (int u = 0; u < 8; u += 2) {
                    const int e0 = (tid << 3) | u;
                    __half2 c2 = *reinterpret_cast<__half2*>(&s_cost[cur][e0]);
                    *reinterpret_cast<__half2*>(&s_cost[cur][e0]) = __hsub2(c2, mv2);
                }
                __syncthreads();
            }
        }

        // ------------------------------------------------------------------
        // Phase 3: Exact cyclic backtrack from `e_pin` (guarantees s[0] wraps from s[255]!)
        // ------------------------------------------------------------------
        if (tid == 0) {
            int e = e_pin;
            float* recon_dst = (out_recon != nullptr)
                ? (out_recon + static_cast<size_t>(tile_idx) * kTileWeights)
                : nullptr;
            for (int t = kTileWeights - 1; t >= 0; --t) {
                const uint8_t p = my_hist[static_cast<size_t>(t) * kEdgesK3 + e];
                const uint32_t state = (static_cast<uint32_t>(p) << 13) | static_cast<uint32_t>(e);
                s_edges[t] = static_cast<uint8_t>(e & 7);
                if (recon_dst != nullptr) {
                    recon_dst[t] = __half2float(__ldg(lut_h + state));
                }
                e = (static_cast<int>(p) << 10) | (e >> 3);
            }
        }
        __syncthreads();

        // ------------------------------------------------------------------
        // Phase 4: Bit-exact b12x `_pack_native_tiles(edges, 3)` packing
        // 16 spans x 16 3-bit symbols MSB-first -> 48 uint16 words -> consecutive pair swap!
        // ------------------------------------------------------------------
        if (tid < 16) {
            const int g = tid;
            uint64_t bits48 = 0ULL;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                bits48 = (bits48 << 3) | static_cast<uint64_t>(s_edges[g * 16 + i] & 7u);
            }
            s_raw_words[g * 3 + 0] = static_cast<uint16_t>((bits48 >> 32) & 0xFFFFu);
            s_raw_words[g * 3 + 1] = static_cast<uint16_t>((bits48 >> 16) & 0xFFFFu);
            s_raw_words[g * 3 + 2] = static_cast<uint16_t>(bits48 & 0xFFFFu);
        }
        __syncthreads();
        if (tid < kPackedI16K3) {
            // Pair swap: (0<->1), (2<->3), ..., (46<->47)
            const uint16_t swapped = s_raw_words[tid ^ 1];
            out_packed[static_cast<size_t>(tile_idx) * kPackedI16K3 + tid] =
                static_cast<int16_t>(swapped);
        }
        __syncthreads();
    }
}

__global__ void trellismx_viterbi_k3_decode_kernel(
    const int16_t* __restrict__ packed_in,
    const uint16_t* __restrict__ lut_fp16_raw,
    float* __restrict__ out_vals,
    int n_tiles
) {
    __shared__ uint16_t s_words[kPackedI16K3];
    __shared__ uint8_t s_edges[kTileWeights];
    const int tid = threadIdx.x;
    const __half* lut_h = reinterpret_cast<const __half*>(lut_fp16_raw);

    for (int tile_idx = blockIdx.x; tile_idx < n_tiles; tile_idx += gridDim.x) {
        if (tid < kPackedI16K3) {
            // Undo int16 pair swap
            const uint16_t w = static_cast<uint16_t>(
                packed_in[static_cast<size_t>(tile_idx) * kPackedI16K3 + (tid ^ 1)]
            );
            s_words[tid] = w;
        }
        __syncthreads();
        if (tid < 16) {
            const int g = tid;
            const uint64_t bits48 =
                (static_cast<uint64_t>(s_words[g * 3 + 0]) << 32) |
                (static_cast<uint64_t>(s_words[g * 3 + 1]) << 16) |
                static_cast<uint64_t>(s_words[g * 3 + 2]);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int shift = (15 - i) * 3;
                s_edges[g * 16 + i] = static_cast<uint8_t>((bits48 >> shift) & 7ULL);
            }
        }
        __syncthreads();
        if (tid < kTileWeights) {
            // Exact b12x `_cyclic_states(edges, 3)`:
            // states[t] = sum_{lag=0..5} (edges[(t - lag) & 255] << (3*lag)) & 0xFFFF
            uint32_t state = 0u;
            #pragma unroll
            for (int lag = 0; lag < 6; ++lag) {
                const uint32_t sym = static_cast<uint32_t>(s_edges[(tid - lag) & 255]);
                state |= (sym << (lag * 3));
            }
            state &= 0xFFFFu;
            out_vals[static_cast<size_t>(tile_idx) * kTileWeights + tid] =
                __half2float(__ldg(lut_h + state));
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Tail-biting 16-bit Viterbi K=4 (4096 states x 16 predecessors = 65536 LUT)
// Uses 512 threads (16 warps) and only 16 KiB ping-pong SMEM -> 2 CTAs/SM!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void block_argmin_4096(
    const __half* __restrict__ s_cost,
    float* __restrict__ s_red_val,
    int* __restrict__ s_red_idx,
    int tid,
    int* out_best_edge,
    float* out_min_val
) {
    float best_v = 1e30f;
    int best_e = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = (tid << 3) | i;
        const float v = __half2float(s_cost[e]);
        if (v < best_v) {
            best_v = v;
            best_e = e;
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        const int oe = __shfl_down_sync(0xFFFFFFFFu, best_e, offset);
        if (ov < best_v || (ov == best_v && oe < best_e)) {
            best_v = ov;
            best_e = oe;
        }
    }
    if (lane == 0) {
        s_red_val[warp] = best_v;
        s_red_idx[warp] = best_e;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 16) ? s_red_val[lane] : 1e30f;
        int we = (lane < 16) ? s_red_idx[lane] : 0;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            const int oe = __shfl_down_sync(0xFFFFFFFFu, we, offset);
            if (ov < wv || (ov == wv && oe < we)) {
                wv = ov;
                we = oe;
            }
        }
        if (lane == 0) {
            s_red_val[0] = wv;
            s_red_idx[0] = we;
        }
    }
    __syncthreads();
    *out_min_val = s_red_val[0];
    *out_best_edge = s_red_idx[0];
}

template <bool WRITE_HIST>
__device__ __forceinline__ void viterbi_k4_step(
    const __half* __restrict__ s_cost_cur,
    __half* __restrict__ s_cost_nxt,
    const __half2* __restrict__ lut2,
    uint8_t* __restrict__ hist_row,
    __half tgt_h,
    int tid
) {
    const __half2 tgt2 = __half2half2(tgt_h);
    const int mid = tid >> 1;            // 0..255
    const int u_base = (tid & 1) << 3;   // 0 or 8

    float pc[16];
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        pc[p] = __half2float(s_cost_cur[(p << 8) | mid]);
    }

    #pragma unroll
    for (int du = 0; du < 8; du += 2) {
        const int u = u_base + du;
        const int e0 = (mid << 4) | u;
        const int idx2 = e0 >> 1;
        float b0 = 1e30f, b1 = 1e30f;
        uint32_t bp0 = 0u, bp1 = 0u;

        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            const __half2 lv = __ldg(lut2 + (p << 11) + idx2);
            const __half2 d = __hsub2(tgt2, lv);
            const __half2 d2 = __hmul2(d, d);
            const float c0 = pc[p] + __low2float(d2);
            const float c1 = pc[p] + __high2float(d2);
            if (c0 < b0) { b0 = c0; bp0 = p; }
            if (c1 < b1) { b1 = c1; bp1 = p; }
        }

        b0 = fminf(b0, 60000.0f);
        b1 = fminf(b1, 60000.0f);
        *reinterpret_cast<__half2*>(&s_cost_nxt[e0]) = __floats2half2_rn(b0, b1);
        if constexpr (WRITE_HIST) {
            *reinterpret_cast<uint16_t*>(&hist_row[e0]) = static_cast<uint16_t>(bp0 | (bp1 << 8));
        }
    }
}

__global__ void __launch_bounds__(512, 2)
trellismx_viterbi_k4_kernel(
    const float* __restrict__ tiles_in,
    const uint16_t* __restrict__ lut_fp16_raw,
    uint8_t* __restrict__ edge_hist,
    int16_t* __restrict__ out_packed,
    float* __restrict__ out_recon,
    int n_tiles,
    int warmup_steps
) {
    __shared__ __half s_cost[2][kEdgesK4];
    __shared__ __half s_tile[kTileWeights];
    __shared__ uint8_t s_edges[kTileWeights];
    __shared__ uint16_t s_raw_words[kPackedI16K4];
    __shared__ float s_red_val[16];
    __shared__ int s_red_idx[16];

    const int tid = threadIdx.x;  // 0..511
    const __half* lut_h = reinterpret_cast<const __half*>(lut_fp16_raw);
    const __half2* lut2 = reinterpret_cast<const __half2*>(lut_fp16_raw);
    uint8_t* my_hist = edge_hist + static_cast<size_t>(blockIdx.x) * kTileWeights * kEdgesK4;
    const int wsteps = (warmup_steps < 0) ? 0 : ((warmup_steps > 256) ? 256 : warmup_steps);

    for (int tile_idx = blockIdx.x; tile_idx < n_tiles; tile_idx += gridDim.x) {
        const float* src = tiles_in + static_cast<size_t>(tile_idx) * kTileWeights;
        if (tid < kTileWeights) {
            const float v = fmaxf(-16.0f, fminf(16.0f, src[tid]));
            s_tile[tid] = __float2half_rn(v);
        }

        // Phase 1: Tail-biting warmup
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_cost[0][(tid << 3) | i] = __float2half(0.0f);
        }
        __syncthreads();

        int cur = 0;
        const int t_start = kTileWeights - wsteps;
        for (int t = t_start; t < kTileWeights; ++t) {
            const int nxt = cur ^ 1;
            viterbi_k4_step<false>(s_cost[cur], s_cost[nxt], lut2, nullptr, s_tile[t], tid);
            cur = nxt;
            __syncthreads();
            if (((t - t_start) & 31) == 31 && t + 1 < kTileWeights) {
                int dummy_e = 0;
                float min_v = 0.0f;
                block_argmin_4096(s_cost[cur], s_red_val, s_red_idx, tid, &dummy_e, &min_v);
                const __half2 mv2 = __float2half2_rn(min_v);
                #pragma unroll
                for (int u = 0; u < 8; u += 2) {
                    const int e0 = (tid << 3) | u;
                    __half2 c2 = *reinterpret_cast<__half2*>(&s_cost[cur][e0]);
                    *reinterpret_cast<__half2*>(&s_cost[cur][e0]) = __hsub2(c2, mv2);
                }
                __syncthreads();
            }
        }

        int e_pin = 0;
        float warm_min = 0.0f;
        block_argmin_4096(s_cost[cur], s_red_val, s_red_idx, tid, &e_pin, &warm_min);

        // Phase 2: Exact cyclic forward pass pinned at `e_pin`
        cur = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = (tid << 3) | i;
            s_cost[0][e] = (e == e_pin) ? __float2half(0.0f) : __float2half(20000.0f);
        }
        __syncthreads();

        for (int t = 0; t < kTileWeights; ++t) {
            const int nxt = cur ^ 1;
            viterbi_k4_step<true>(
                s_cost[cur],
                s_cost[nxt],
                lut2,
                my_hist + static_cast<size_t>(t) * kEdgesK4,
                s_tile[t],
                tid
            );
            cur = nxt;
            __syncthreads();
            if ((t & 31) == 31 && t + 1 < kTileWeights) {
                int dummy_e = 0;
                float min_v = 0.0f;
                block_argmin_4096(s_cost[cur], s_red_val, s_red_idx, tid, &dummy_e, &min_v);
                const __half2 mv2 = __float2half2_rn(min_v);
                #pragma unroll
                for (int u = 0; u < 8; u += 2) {
                    const int e0 = (tid << 3) | u;
                    __half2 c2 = *reinterpret_cast<__half2*>(&s_cost[cur][e0]);
                    *reinterpret_cast<__half2*>(&s_cost[cur][e0]) = __hsub2(c2, mv2);
                }
                __syncthreads();
            }
        }

        // Phase 3: Exact cyclic backtrack from `e_pin`
        if (tid == 0) {
            int e = e_pin;
            float* recon_dst = (out_recon != nullptr)
                ? (out_recon + static_cast<size_t>(tile_idx) * kTileWeights)
                : nullptr;
            for (int t = kTileWeights - 1; t >= 0; --t) {
                const uint8_t p = my_hist[static_cast<size_t>(t) * kEdgesK4 + e];
                const uint32_t state = (static_cast<uint32_t>(p) << 12) | static_cast<uint32_t>(e);
                s_edges[t] = static_cast<uint8_t>(e & 15);
                if (recon_dst != nullptr) {
                    recon_dst[t] = __half2float(__ldg(lut_h + state));
                }
                e = (static_cast<int>(p) << 8) | (e >> 4);
            }
        }
        __syncthreads();

        // Phase 4: Bit-exact b12x `_pack_native_tiles(edges, 4)` packing
        if (tid < 16) {
            const int g = tid;
            uint64_t bits64 = 0ULL;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                bits64 = (bits64 << 4) | static_cast<uint64_t>(s_edges[g * 16 + i] & 15u);
            }
            s_raw_words[g * 4 + 0] = static_cast<uint16_t>((bits64 >> 48) & 0xFFFFu);
            s_raw_words[g * 4 + 1] = static_cast<uint16_t>((bits64 >> 32) & 0xFFFFu);
            s_raw_words[g * 4 + 2] = static_cast<uint16_t>((bits64 >> 16) & 0xFFFFu);
            s_raw_words[g * 4 + 3] = static_cast<uint16_t>(bits64 & 0xFFFFu);
        }
        __syncthreads();
        if (tid < kPackedI16K4) {
            const uint16_t swapped = s_raw_words[tid ^ 1];
            out_packed[static_cast<size_t>(tile_idx) * kPackedI16K4 + tid] =
                static_cast<int16_t>(swapped);
        }
        __syncthreads();
    }
}

__global__ void trellismx_viterbi_k4_decode_kernel(
    const int16_t* __restrict__ packed_in,
    const uint16_t* __restrict__ lut_fp16_raw,
    float* __restrict__ out_vals,
    int n_tiles
) {
    __shared__ uint16_t s_words[kPackedI16K4];
    __shared__ uint8_t s_edges[kTileWeights];
    const int tid = threadIdx.x;
    const __half* lut_h = reinterpret_cast<const __half*>(lut_fp16_raw);

    for (int tile_idx = blockIdx.x; tile_idx < n_tiles; tile_idx += gridDim.x) {
        if (tid < kPackedI16K4) {
            const uint16_t w = static_cast<uint16_t>(
                packed_in[static_cast<size_t>(tile_idx) * kPackedI16K4 + (tid ^ 1)]
            );
            s_words[tid] = w;
        }
        __syncthreads();
        if (tid < 16) {
            const int g = tid;
            const uint64_t bits64 =
                (static_cast<uint64_t>(s_words[g * 4 + 0]) << 48) |
                (static_cast<uint64_t>(s_words[g * 4 + 1]) << 32) |
                (static_cast<uint64_t>(s_words[g * 4 + 2]) << 16) |
                static_cast<uint64_t>(s_words[g * 4 + 3]);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int shift = (15 - i) * 4;
                s_edges[g * 16 + i] = static_cast<uint8_t>((bits64 >> shift) & 15ULL);
            }
        }
        __syncthreads();
        if (tid < kTileWeights) {
            uint32_t state = 0u;
            #pragma unroll
            for (int lag = 0; lag < 4; ++lag) {
                const uint32_t sym = static_cast<uint32_t>(s_edges[(tid - lag) & 255]);
                state |= (sym << (lag * 4));
            }
            state &= 0xFFFFu;
            out_vals[static_cast<size_t>(tile_idx) * kTileWeights + tid] =
                __half2float(__ldg(lut_h + state));
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" {

int trellismx_device_sm_count(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 48;
    int sms = 48;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 48;
    return sms > 0 ? sms : 48;
}

size_t trellismx_viterbi_k3_scratch_bytes(int grid_blocks) {
    const int gb = (grid_blocks > 0) ? grid_blocks : trellismx_device_sm_count();
    return static_cast<size_t>(gb) * static_cast<size_t>(kTileWeights) * static_cast<size_t>(kEdgesK3);
}

int trellismx_init_npk_lut(
    uint16_t* lut_fp16_dev,
    uint8_t* lut_e4m3_dev,
    void* cuda_stream
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    init_npk_lut_kernel<<<256, 256, 0, stream>>>(lut_fp16_dev, lut_e4m3_dev);
    return static_cast<int>(cudaGetLastError());
}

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
) {
    if (n_tiles <= 0) return 0;
    const int gb = (grid_blocks > 0) ? grid_blocks : trellismx_device_sm_count();
    const int launch_blocks = (n_tiles < gb) ? n_tiles : gb;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    trellismx_viterbi_k3_kernel<<<launch_blocks, 1024, 0, stream>>>(
        tiles_in_dev,
        lut_fp16_dev,
        edge_hist_dev,
        out_packed_dev,
        out_recon_dev,
        n_tiles,
        warmup_steps
    );
    return static_cast<int>(cudaGetLastError());
}

int trellismx_viterbi_k3_decode(
    const int16_t* packed_in_dev,
    const uint16_t* lut_fp16_dev,
    float* out_vals_dev,
    int n_tiles,
    void* cuda_stream
) {
    if (n_tiles <= 0) return 0;
    const int sms = trellismx_device_sm_count();
    const int blocks = (n_tiles < sms * 8) ? n_tiles : (sms * 8);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    trellismx_viterbi_k3_decode_kernel<<<blocks, 256, 0, stream>>>(
        packed_in_dev,
        lut_fp16_dev,
        out_vals_dev,
        n_tiles
    );
    return static_cast<int>(cudaGetLastError());
}

size_t trellismx_viterbi_k4_scratch_bytes(int grid_blocks) {
    const int gb = (grid_blocks > 0) ? grid_blocks : (trellismx_device_sm_count() * 2);
    return static_cast<size_t>(gb) * static_cast<size_t>(kTileWeights) * static_cast<size_t>(kEdgesK4);
}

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
) {
    if (n_tiles <= 0) return 0;
    const int gb = (grid_blocks > 0) ? grid_blocks : (trellismx_device_sm_count() * 2);
    const int launch_blocks = (n_tiles < gb) ? n_tiles : gb;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    trellismx_viterbi_k4_kernel<<<launch_blocks, 512, 0, stream>>>(
        tiles_in_dev,
        lut_fp16_dev,
        edge_hist_dev,
        out_packed_dev,
        out_recon_dev,
        n_tiles,
        warmup_steps
    );
    return static_cast<int>(cudaGetLastError());
}

int trellismx_viterbi_k4_decode(
    const int16_t* packed_in_dev,
    const uint16_t* lut_fp16_dev,
    float* out_vals_dev,
    int n_tiles,
    void* cuda_stream
) {
    if (n_tiles <= 0) return 0;
    const int sms = trellismx_device_sm_count();
    const int blocks = (n_tiles < sms * 8) ? n_tiles : (sms * 8);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    trellismx_viterbi_k4_decode_kernel<<<blocks, 256, 0, stream>>>(
        packed_in_dev,
        lut_fp16_dev,
        out_vals_dev,
        n_tiles
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
