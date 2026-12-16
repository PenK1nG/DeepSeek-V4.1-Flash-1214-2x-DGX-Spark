// SPDX-License-Identifier: Apache-2.0
// Clean-room sm_121a Single-CTA Batch Hot-Expert Budget CUDA Kernel.
//
// Zero host sync, zero dynamic allocation, 100% FULL CUDA Graph capture safe.
// Uses exact IEEE-754 round-to-nearest-even intrinsics (__fadd_rn, __fmul_rn,
// __fdiv_rn, __float2int_rn) so GPU output matches the CPU reference bit-for-bit
// even when compiled with --use_fast_math.

#include "expert_budget_kernel.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kNumWarps = kBlockThreads / 32u;
constexpr uint32_t kRescuedMaskWords = (DS41_EXPERT_BUDGET_MAX_EXPERTS + 31u) / 32u;
constexpr float kMaxSlotWeightClamp = 16384.0f;

__device__ __forceinline__ int32_t ldcg_i32(const int32_t* ptr) {
    return __ldcg(ptr);
}

__device__ __forceinline__ int64_t ldcg_i64(const int64_t* ptr) {
    return static_cast<int64_t>(__ldcg(reinterpret_cast<const long long*>(ptr)));
}

__device__ __forceinline__ void stcg_i32(int32_t* ptr, int32_t val) {
    __stcg(ptr, val);
}

__device__ __forceinline__ void stcg_i64(int64_t* ptr, int64_t val) {
    __stcg(reinterpret_cast<long long*>(ptr), static_cast<long long>(val));
}

__device__ __forceinline__ int m_bucket_index(uint32_t m) {
    if (m <= 1u) return 1;
    if (m == 2u) return 2;
    if (m <= 4u) return 3;
    if (m <= 6u) return 4;
    if (m <= 8u) return 5;
    if (m <= 12u) return 6;
    if (m <= 16u) return 7;
    if (m <= 24u) return 8;
    if (m <= 32u) return 9;
    if (m <= 48u) return 10;
    if (m <= 64u) return 11;
    if (m <= 96u) return 12;
    if (m <= 128u) return 13;
    if (m <= 256u) return 14;
    if (m <= 512u) return 15;
    return 16;
}

__device__ __forceinline__ unsigned long long warp_reduce_sum_u64(unsigned long long v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ unsigned long long warp_reduce_max_u64(unsigned long long v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_down_sync(0xffffffffu, v, offset);
        if (other > v) {
            v = other;
        }
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void atomic_add_i64(int64_t* dst, uint64_t val) {
    if (val != 0ULL) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(dst),
            static_cast<unsigned long long>(val));
    }
}

__device__ __forceinline__ void record_passthrough_stats(int64_t* stats_dev, uint32_t M) {
    const int b = m_bucket_index(M);
    const uint64_t m_u64 = static_cast<uint64_t>(M);
    const int buckets[2] = {0, b};
#pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
        int64_t* row = &stats_dev[buckets[bi] * DS41_EXPERT_BUDGET_STAT_COLS];
        atomic_add_i64(&row[DS41_EB_STAT_CALLS], 1ULL);
        atomic_add_i64(&row[DS41_EB_STAT_TOKENS], m_u64);
    }
}

template <typename IndexT>
__global__ void __launch_bounds__(kBlockThreads, 1)
expert_budget_single_cta_kernel(
    IndexT* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t M,
    uint32_t K,
    uint32_t E,
    int32_t* __restrict__ ctrl_dev,
    int64_t* __restrict__ sched_dev,
    int64_t* __restrict__ stats_dev) {
    __shared__ unsigned long long s_mass[DS41_EXPERT_BUDGET_MAX_EXPERTS];
    __shared__ uint8_t s_keep[DS41_EXPERT_BUDGET_MAX_EXPERTS];
    __shared__ uint32_t s_rescued_mask[kRescuedMaskWords];
    __shared__ unsigned long long s_warp_sum[kNumWarps];
    __shared__ unsigned long long s_warp_max[kNumWarps];
    __shared__ uint32_t s_warp_cnt[kNumWarps];

    __shared__ int32_t s_pass_through;
    __shared__ int32_t s_kcap;
    __shared__ int32_t s_flags;
    __shared__ float s_p;
    __shared__ uint64_t s_total_mass;
    __shared__ uint64_t s_target_mass;
    __shared__ uint64_t s_lo;
    __shared__ uint64_t s_hi;
    __shared__ uint32_t s_active_before;
    __shared__ int32_t s_first_kept;
    __shared__ uint32_t s_slots_dropped;
    __shared__ uint32_t s_rows_rescued;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    // -----------------------------------------------------------------------
    // Phase 0: Synchronized schedule commit + control decode + pass-through
    //   Uses L2-coherent __ldcg/__stcg so concurrent updates from a dedicated
    //   control stream are immediately visible inside live FULL CUDA Graphs.
    // -----------------------------------------------------------------------
    if (tid == 0u) {
        if (sched_dev != nullptr) {
            const unsigned long long prev = atomicAdd(
                reinterpret_cast<unsigned long long*>(&sched_dev[DS41_EB_SCHED_CALL_COUNT]),
                1ULL);
            const int64_t cur_calls = static_cast<int64_t>(prev + 1ULL);
            if (ldcg_i64(&sched_dev[DS41_EB_SCHED_PENDING]) != 0 &&
                cur_calls >= ldcg_i64(&sched_dev[DS41_EB_SCHED_AT_CALLS])) {
                const int32_t next_armed =
                    static_cast<int32_t>(ldcg_i64(&sched_dev[DS41_EB_SCHED_NEXT_ARMED]));
                const int32_t next_p_bits = static_cast<int32_t>(
                    static_cast<uint32_t>(ldcg_i64(&sched_dev[DS41_EB_SCHED_NEXT_P_BITS])));
                const int32_t next_kcap =
                    static_cast<int32_t>(ldcg_i64(&sched_dev[DS41_EB_SCHED_NEXT_KCAP]));
                const int32_t next_max_m =
                    static_cast<int32_t>(ldcg_i64(&sched_dev[DS41_EB_SCHED_NEXT_MAX_M]));
                const int32_t next_min_m =
                    static_cast<int32_t>(ldcg_i64(&sched_dev[DS41_EB_SCHED_NEXT_MIN_M]));
                const int32_t cur_gen = ldcg_i32(&ctrl_dev[DS41_EB_CTRL_GENERATION]);

                stcg_i32(&ctrl_dev[DS41_EB_CTRL_ARMED], next_armed);
                stcg_i32(&ctrl_dev[DS41_EB_CTRL_P_BITS], next_p_bits);
                stcg_i32(&ctrl_dev[DS41_EB_CTRL_KCAP], next_kcap);
                stcg_i32(&ctrl_dev[DS41_EB_CTRL_MAX_M], next_max_m);
                stcg_i32(&ctrl_dev[DS41_EB_CTRL_MIN_M], next_min_m);
                stcg_i32(&ctrl_dev[DS41_EB_CTRL_GENERATION], cur_gen + 1);
                stcg_i64(&sched_dev[DS41_EB_SCHED_PENDING], 0);
            }
        }

        const int32_t armed = ldcg_i32(&ctrl_dev[DS41_EB_CTRL_ARMED]);
        const int32_t p_bits = ldcg_i32(&ctrl_dev[DS41_EB_CTRL_P_BITS]);
        const int32_t kcap = ldcg_i32(&ctrl_dev[DS41_EB_CTRL_KCAP]);
        const int32_t raw_max = ldcg_i32(&ctrl_dev[DS41_EB_CTRL_MAX_M]);
        const int32_t raw_min = ldcg_i32(&ctrl_dev[DS41_EB_CTRL_MIN_M]);
        const int32_t flags = ldcg_i32(&ctrl_dev[DS41_EB_CTRL_FLAGS]);

        float p_val = __int_as_float(p_bits);
        const uint32_t eff_max_m =
            (raw_max > 0) ? static_cast<uint32_t>(raw_max) : DS41_EXPERT_BUDGET_DEFAULT_MAXM;
        const uint32_t eff_min_m =
            (raw_min > 0) ? static_cast<uint32_t>(raw_min) : 1u;

        const bool pass =
            (armed == 0) ||
            (!isfinite(p_val)) ||
            (p_val >= 1.0f && kcap <= 0) ||
            (M < eff_min_m) ||
            (M > eff_max_m);

        s_pass_through = pass ? 1 : 0;
        s_kcap = kcap;
        s_flags = flags;
        if (!pass) {
            if (p_val < 0.0f) {
                p_val = 0.0f;
            }
            if (p_val > 1.0f) {
                p_val = 1.0f;
            }
            s_p = p_val;
        } else {
            s_p = 1.0f;
            if (stats_dev != nullptr && (flags & DS41_EB_FLAG_DISABLE_STATS) == 0) {
                record_passthrough_stats(stats_dev, M);
            }
        }
        s_slots_dropped = 0u;
        s_rows_rescued = 0u;
    }
    __syncthreads();

    if (s_pass_through != 0) {
        return;
    }

    // -----------------------------------------------------------------------
    // Phase 1: Clear SMEM histograms and accumulate quantized expert mass
    // -----------------------------------------------------------------------
    for (uint32_t e = tid; e < E; e += kBlockThreads) {
        s_mass[e] = 0ULL;
        s_keep[e] = 0u;
    }
    if (tid < kRescuedMaskWords) {
        s_rescued_mask[tid] = 0u;
    }
    __syncthreads();

    const size_t total_slots = static_cast<size_t>(M) * static_cast<size_t>(K);
    for (size_t idx = static_cast<size_t>(tid); idx < total_slots; idx += kBlockThreads) {
        const IndexT eid_raw = topk_ids[idx];
        if (eid_raw >= static_cast<IndexT>(0) && eid_raw < static_cast<IndexT>(E)) {
            const float w = topk_weights[idx];
            if (isfinite(w) && w > 0.0f) {
                const float clamped = fminf(w, kMaxSlotWeightClamp);
                unsigned int q = static_cast<unsigned int>(
                    __float2int_rn(__fmul_rn(clamped, DS41_EXPERT_BUDGET_QSCALE)));
                if (q == 0u) {
                    q = 1u;
                }
                atomicAdd(
                    &s_mass[static_cast<uint32_t>(eid_raw)],
                    static_cast<unsigned long long>(q));
            }
        }
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Phase 2: Parallel reduction for total_mass, max_mass, unique_before
    // -----------------------------------------------------------------------
    unsigned long long local_sum = 0ULL;
    unsigned long long local_max = 0ULL;
    uint32_t local_cnt = 0u;
    for (uint32_t e = tid; e < E; e += kBlockThreads) {
        const unsigned long long m = s_mass[e];
        if (m > 0ULL) {
            local_sum += m;
            if (m > local_max) {
                local_max = m;
            }
            local_cnt += 1u;
        }
    }
    local_sum = warp_reduce_sum_u64(local_sum);
    local_max = warp_reduce_max_u64(local_max);
    local_cnt = warp_reduce_sum_u32(local_cnt);
    if (lane == 0u) {
        s_warp_sum[warp] = local_sum;
        s_warp_max[warp] = local_max;
        s_warp_cnt[warp] = local_cnt;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t tot = 0ULL;
        uint64_t mx = 0ULL;
        uint32_t cnt = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kNumWarps; ++w) {
            tot += static_cast<uint64_t>(s_warp_sum[w]);
            if (static_cast<uint64_t>(s_warp_max[w]) > mx) {
                mx = static_cast<uint64_t>(s_warp_max[w]);
            }
            cnt += s_warp_cnt[w];
        }
        s_total_mass = tot;
        s_active_before = cnt;
        if (tot == 0ULL) {
            if (stats_dev != nullptr && (s_flags & DS41_EB_FLAG_DISABLE_STATS) == 0) {
                record_passthrough_stats(stats_dev, M);
            }
        } else {
            const double raw_target = static_cast<double>(tot) * static_cast<double>(s_p);
            uint64_t tgt = static_cast<uint64_t>(ceil(raw_target));
            if (tgt < 1ULL) {
                tgt = 1ULL;
            }
            if (tgt > tot) {
                tgt = tot;
            }
            s_target_mass = tgt;
            s_lo = 1ULL;
            s_hi = mx + 1ULL;
        }
    }
    __syncthreads();

    if (s_total_mass == 0ULL) {
        return;
    }

    // -----------------------------------------------------------------------
    // Phase 3: Unified monotonic binary search for threshold tau* = s_lo
    //   P(mid) = (sum_{m >= mid} m >= target_mass) || (kcap > 0 && cnt_{m >= mid} >= kcap)
    // -----------------------------------------------------------------------
    const uint64_t target_mass = s_target_mass;
    const int32_t kcap = s_kcap;
    uint64_t lo = s_lo;
    uint64_t hi = s_hi;

    while (lo + 1ULL < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1);
        unsigned long long ge_sum = 0ULL;
        uint32_t ge_cnt = 0u;
        for (uint32_t e = tid; e < E; e += kBlockThreads) {
            const unsigned long long m = s_mass[e];
            if (m >= mid) {
                ge_sum += m;
                ge_cnt += 1u;
            }
        }
        ge_sum = warp_reduce_sum_u64(ge_sum);
        ge_cnt = warp_reduce_sum_u32(ge_cnt);
        if (lane == 0u) {
            s_warp_sum[warp] = ge_sum;
            s_warp_cnt[warp] = ge_cnt;
        }
        __syncthreads();

        if (tid == 0u) {
            uint64_t tot_sum = 0ULL;
            uint32_t tot_cnt = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < kNumWarps; ++w) {
                tot_sum += static_cast<uint64_t>(s_warp_sum[w]);
                tot_cnt += s_warp_cnt[w];
            }
            const bool pred =
                (tot_sum >= target_mass) ||
                (kcap > 0 && tot_cnt >= static_cast<uint32_t>(kcap));
            if (pred) {
                s_lo = mid;
            } else {
                s_hi = mid;
            }
        }
        __syncthreads();
        lo = s_lo;
        hi = s_hi;
    }

    // -----------------------------------------------------------------------
    // Phase 4: Exact deterministic tie-break at s_mass[e] == tau (ascending e)
    // -----------------------------------------------------------------------
    const uint64_t tau = lo;
    unsigned long long gt_sum = 0ULL;
    uint32_t gt_cnt = 0u;
    for (uint32_t e = tid; e < E; e += kBlockThreads) {
        const unsigned long long m = s_mass[e];
        if (m > tau) {
            gt_sum += m;
            gt_cnt += 1u;
        }
    }
    gt_sum = warp_reduce_sum_u64(gt_sum);
    gt_cnt = warp_reduce_sum_u32(gt_cnt);
    if (lane == 0u) {
        s_warp_sum[warp] = gt_sum;
        s_warp_cnt[warp] = gt_cnt;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t tot_gt_sum = 0ULL;
        uint32_t tot_gt_cnt = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kNumWarps; ++w) {
            tot_gt_sum += static_cast<uint64_t>(s_warp_sum[w]);
            tot_gt_cnt += s_warp_cnt[w];
        }
        const uint64_t rem_mass = (target_mass > tot_gt_sum) ? (target_mass - tot_gt_sum) : 0ULL;
        const uint64_t need_p = (rem_mass > 0ULL) ? ((rem_mass + tau - 1ULL) / tau) : 0ULL;
        uint64_t ties_take = need_p;
        if (kcap > 0) {
            const uint64_t cap_rem =
                (static_cast<uint32_t>(kcap) > tot_gt_cnt)
                    ? static_cast<uint64_t>(static_cast<uint32_t>(kcap) - tot_gt_cnt)
                    : 0ULL;
            if (cap_rem < ties_take) {
                ties_take = cap_rem;
            }
        }
        uint32_t ties_left = static_cast<uint32_t>(ties_take);
        int32_t first_kept = -1;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint64_t m = static_cast<uint64_t>(s_mass[e]);
            uint8_t keep = 0u;
            if (m > tau) {
                keep = 1u;
            } else if (m == tau && ties_left > 0u) {
                keep = 1u;
                --ties_left;
            }
            s_keep[e] = keep;
            if (keep != 0u && first_kept < 0) {
                first_kept = static_cast<int32_t>(e);
            }
        }
        s_first_kept = first_kept;
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Phase 5: Row-parallel remap, exact row-sum rescaling, and argmax rescue
    // -----------------------------------------------------------------------
    const IndexT first_kept_eid = static_cast<IndexT>(s_first_kept);
    uint32_t local_dropped = 0u;
    uint32_t local_rescued = 0u;

    for (uint32_t r = tid; r < M; r += kBlockThreads) {
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(K);

        uint32_t n_valid = 0u;
        uint32_t n_kept = 0u;
        float row_sum = 0.0f;
        float kept_sum = 0.0f;

        int best_k = -1;
        float best_w = -1.0f;
        IndexT best_eid = static_cast<IndexT>(0);
        int donor_k = -1;
        float donor_w = -1.0f;
        IndexT donor_eid = static_cast<IndexT>(0);

        for (uint32_t k = 0u; k < K; ++k) {
            const IndexT eid = topk_ids[base + k];
            const float w = topk_weights[base + k];
            if (eid < static_cast<IndexT>(0) || eid >= static_cast<IndexT>(E)) {
                continue;
            }
            ++n_valid;
            const bool pos = (isfinite(w) && w > 0.0f);
            const float w_pos = pos ? w : 0.0f;
            row_sum = __fadd_rn(row_sum, w_pos);
            if (best_k < 0 || (pos && w > best_w)) {
                best_k = static_cast<int>(k);
                best_eid = eid;
                if (pos) {
                    best_w = w;
                }
            }
            if (s_keep[static_cast<uint32_t>(eid)] != 0u) {
                ++n_kept;
                kept_sum = __fadd_rn(kept_sum, w_pos);
                if (donor_k < 0 || (pos && w > donor_w)) {
                    donor_k = static_cast<int>(k);
                    donor_eid = eid;
                    if (pos) {
                        donor_w = w;
                    }
                }
            }
        }

        if (n_valid == 0u || n_kept == n_valid) {
            continue;
        }

        if (row_sum <= 0.0f) {
            const IndexT target_donor = (donor_k >= 0) ? donor_eid : first_kept_eid;
            for (uint32_t k = 0u; k < K; ++k) {
                const IndexT eid = topk_ids[base + k];
                if (eid >= static_cast<IndexT>(0) && eid < static_cast<IndexT>(E) &&
                    s_keep[static_cast<uint32_t>(eid)] == 0u) {
                    topk_ids[base + k] = target_donor;
                    topk_weights[base + k] = 0.0f;
                    ++local_dropped;
                }
            }
            continue;
        }

        if (n_kept == 0u || kept_sum <= 0.0f) {
            const uint32_t re = static_cast<uint32_t>(best_eid);
            atomicOr(&s_rescued_mask[re >> 5], 1u << (re & 31u));
            ++local_rescued;
            for (uint32_t k = 0u; k < K; ++k) {
                const IndexT eid = topk_ids[base + k];
                if (eid < static_cast<IndexT>(0) || eid >= static_cast<IndexT>(E)) {
                    continue;
                }
                if (static_cast<int>(k) == best_k) {
                    topk_weights[base + k] = row_sum;
                } else {
                    topk_ids[base + k] = best_eid;
                    topk_weights[base + k] = 0.0f;
                    ++local_dropped;
                }
            }
            continue;
        }

        const float scale = __fdiv_rn(row_sum, kept_sum);
        for (uint32_t k = 0u; k < K; ++k) {
            const IndexT eid = topk_ids[base + k];
            if (eid < static_cast<IndexT>(0) || eid >= static_cast<IndexT>(E)) {
                continue;
            }
            if (s_keep[static_cast<uint32_t>(eid)] != 0u) {
                const float w = topk_weights[base + k];
                topk_weights[base + k] =
                    (isfinite(w) && w > 0.0f) ? __fmul_rn(w, scale) : 0.0f;
            } else {
                topk_ids[base + k] = donor_eid;
                topk_weights[base + k] = 0.0f;
                ++local_dropped;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Phase 6: Finalize telemetry stats (bucket 0 + M-bucket 1..16)
    // -----------------------------------------------------------------------
    if (local_dropped > 0u) {
        atomicAdd(&s_slots_dropped, local_dropped);
    }
    if (local_rescued > 0u) {
        atomicAdd(&s_rows_rescued, local_rescued);
    }
    __syncthreads();

    if (stats_dev == nullptr || (s_flags & DS41_EB_FLAG_DISABLE_STATS) != 0) {
        return;
    }

    uint32_t after_cnt = 0u;
    unsigned long long final_mass = 0ULL;
    for (uint32_t e = tid; e < E; e += kBlockThreads) {
        const bool is_rescued = ((s_rescued_mask[e >> 5] >> (e & 31u)) & 1u) != 0u;
        if (s_keep[e] != 0u || is_rescued) {
            after_cnt += 1u;
            final_mass += s_mass[e];
        }
    }
    after_cnt = warp_reduce_sum_u32(after_cnt);
    final_mass = warp_reduce_sum_u64(final_mass);
    if (lane == 0u) {
        s_warp_cnt[warp] = after_cnt;
        s_warp_sum[warp] = final_mass;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t tot_after = 0u;
        uint64_t tot_final_mass = 0ULL;
#pragma unroll
        for (uint32_t w = 0u; w < kNumWarps; ++w) {
            tot_after += s_warp_cnt[w];
            tot_final_mass += static_cast<uint64_t>(s_warp_sum[w]);
        }
        const uint64_t tot_mass = s_total_mass;
        const uint64_t bps =
            (tot_final_mass >= tot_mass)
                ? 10000ULL
                : ((tot_final_mass * 10000ULL + (tot_mass >> 1)) / tot_mass);

        const int b = m_bucket_index(M);
        const uint64_t m_u64 = static_cast<uint64_t>(M);
        const uint64_t before_u64 = static_cast<uint64_t>(s_active_before);
        const uint64_t after_u64 = static_cast<uint64_t>(tot_after);
        const uint64_t dropped_u64 = static_cast<uint64_t>(s_slots_dropped);
        const uint64_t rescued_u64 = static_cast<uint64_t>(s_rows_rescued);

        const int buckets[2] = {0, b};
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            int64_t* row = &stats_dev[buckets[bi] * DS41_EXPERT_BUDGET_STAT_COLS];
            atomic_add_i64(&row[DS41_EB_STAT_CALLS], 1ULL);
            atomic_add_i64(&row[DS41_EB_STAT_ACTIVE_CALLS], 1ULL);
            atomic_add_i64(&row[DS41_EB_STAT_TOKENS], m_u64);
            atomic_add_i64(&row[DS41_EB_STAT_EXPERTS_BEFORE], before_u64);
            atomic_add_i64(&row[DS41_EB_STAT_EXPERTS_AFTER], after_u64);
            atomic_add_i64(&row[DS41_EB_STAT_SLOTS_DROPPED], dropped_u64);
            atomic_add_i64(&row[DS41_EB_STAT_ROWS_RESCUED], rescued_u64);
            atomic_add_i64(&row[DS41_EB_STAT_MASS_KEPT_BPS], bps);
        }
    }
}

template <typename IndexT>
int launch_expert_budget(
    IndexT* topk_ids,
    float* topk_weights,
    uint32_t M,
    uint32_t K,
    uint32_t E,
    int32_t* ctrl_dev,
    int64_t* sched_dev,
    int64_t* stats_dev,
    void* cuda_stream) {
    if (topk_ids == nullptr || topk_weights == nullptr || ctrl_dev == nullptr) {
        return -1;
    }
    if (K == 0u || K > DS41_EXPERT_BUDGET_MAX_K ||
        E == 0u || E > DS41_EXPERT_BUDGET_MAX_EXPERTS) {
        return -2;
    }
    if (M == 0u) {
        return 0;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    expert_budget_single_cta_kernel<IndexT><<<1, kBlockThreads, 0, stream>>>(
        topk_ids,
        topk_weights,
        M,
        K,
        E,
        ctrl_dev,
        sched_dev,
        stats_dev);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

}  // namespace

extern "C" {

int ds41_expert_budget_abi_version(void) {
    return DS41_EXPERT_BUDGET_ABI_VERSION;
}

int ds41_expert_budget_apply_i32(
    int32_t* topk_ids,
    float* topk_weights,
    uint32_t M,
    uint32_t K,
    uint32_t E,
    int32_t* ctrl_dev,
    int64_t* sched_dev,
    int64_t* stats_dev,
    void* cuda_stream) {
    return launch_expert_budget<int32_t>(
        topk_ids, topk_weights, M, K, E, ctrl_dev, sched_dev, stats_dev, cuda_stream);
}

int ds41_expert_budget_apply_i64(
    int64_t* topk_ids,
    float* topk_weights,
    uint32_t M,
    uint32_t K,
    uint32_t E,
    int32_t* ctrl_dev,
    int64_t* sched_dev,
    int64_t* stats_dev,
    void* cuda_stream) {
    return launch_expert_budget<int64_t>(
        topk_ids, topk_weights, M, K, E, ctrl_dev, sched_dev, stats_dev, cuda_stream);
}

}  // extern "C"
