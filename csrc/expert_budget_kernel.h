// SPDX-License-Identifier: Apache-2.0
// Public C/C++ ABI for sm_121a Single-CTA Batch Hot-Expert Budget CUDA Kernel.
//
// Designed for DeepSeek-V4.1-Flash-1214 MoE layers (E=384, K=6) on NVIDIA GB10 (sm_121a):
//   - Single-CTA launch: grid=(1,1,1), block=(256,1,1), <= 6 KiB SMEM.
//   - Zero host synchronization, zero dynamic allocations -> 100% FULL CUDA Graph safe.
//   - Operates in-place on contiguous (topk_ids [M, K], topk_weights [M, K]):
//       1. Accumulates deterministic quantized (QSCALE=4096) per-expert batch mass.
//       2. Finds exact minimal hottest expert set covering fraction `p` of batch mass
//          and at most `kcap` experts (when kcap > 0) via deterministic binary search
//          with ascending expert-ID tie-breaking.
//       3. Remaps dropped (m, k) slots to a kept expert of row m with weight 0.0f,
//          rescales kept weights to preserve exact row sum, and rescues the argmax
//          slot on any active row that had 0 kept experts.
//   - Device-resident control (`ctrl`), synchronized TP-lockstep schedule (`sched`),
//     and 17x8 M-bucketed telemetry (`stats`).
//   - Bit-identical pass-through when armed==0, (p>=1.0 && kcap<=0), M<min_m, or M>max_m.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ABI version & compile-time bounds
#define DS41_EXPERT_BUDGET_ABI_VERSION  1
#define DS41_EXPERT_BUDGET_MAX_EXPERTS  512u
#define DS41_EXPERT_BUDGET_MAX_K        16u
#define DS41_EXPERT_BUDGET_QSCALE       4096.0f
#define DS41_EXPERT_BUDGET_DEFAULT_MAXM 512u

// Device-resident control buffer: int32_t ctrl_dev[8] (32 B)
#define DS41_EXPERT_BUDGET_CTRL_WORDS   8
#define DS41_EB_CTRL_ARMED              0  // 0 = disabled (pass-through), non-zero = active
#define DS41_EB_CTRL_P_BITS             1  // IEEE-754 float32 bit pattern of mass budget p in (0, 1]
#define DS41_EB_CTRL_KCAP               2  // Hard expert cap (>0 caps kept experts; <=0 unlimited)
#define DS41_EB_CTRL_MAX_M              3  // Max token batch M to budget (<=0 defaults to 512)
#define DS41_EB_CTRL_MIN_M              4  // Min token batch M to budget (<=0 defaults to 1)
#define DS41_EB_CTRL_FLAGS              5  // Bitfield (see DS41_EB_FLAG_*)
#define DS41_EB_CTRL_GENERATION         6  // Generation counter (incremented when sched switch commits)
#define DS41_EB_CTRL_RESERVED           7  // Reserved (0)

// Control flags (ctrl_dev[DS41_EB_CTRL_FLAGS])
#define DS41_EB_FLAG_DISABLE_STATS      1  // Bit 0: suppress stats_dev updates even if non-NULL

// Device-resident synchronized schedule buffer: int64_t sched_dev[8] (64 B, optional)
// Enables lockstep config switching across TP ranks inside FULL CUDA Graphs without
// host sync or graph recapture: host stages [2..7] and sets pending=1; on the exact
// launch where call_count reaches at_calls, thread 0 commits next_* into ctrl[0..4].
#define DS41_EXPERT_BUDGET_SCHED_WORDS  8
#define DS41_EB_SCHED_CALL_COUNT        0  // Monotonic launch counter (+1 every call, even pass-through)
#define DS41_EB_SCHED_PENDING           1  // 0 = idle, non-zero = armed switch waiting for at_calls
#define DS41_EB_SCHED_AT_CALLS          2  // Target call_count at which switch commits (inclusive)
#define DS41_EB_SCHED_NEXT_ARMED        3  // Next ctrl[ARMED]
#define DS41_EB_SCHED_NEXT_P_BITS       4  // Next ctrl[P_BITS] (sign/zero-extended int32 bits)
#define DS41_EB_SCHED_NEXT_KCAP         5  // Next ctrl[KCAP]
#define DS41_EB_SCHED_NEXT_MAX_M        6  // Next ctrl[MAX_M]
#define DS41_EB_SCHED_NEXT_MIN_M        7  // Next ctrl[MIN_M]

// Device-resident telemetry buffer: int64_t stats_dev[17 * 8] (1,088 B, optional)
// Row 0: global aggregate across all M.
// Rows 1..16: M buckets:
//   1: M==1        2: M==2        3: 3..4        4: 5..6
//   5: 7..8        6: 9..12       7: 13..16      8: 17..24
//   9: 25..32     10: 33..48     11: 49..64     12: 65..96
//  13: 97..128    14: 129..256   15: 257..512   16: M>512
#define DS41_EXPERT_BUDGET_STAT_BUCKETS 17
#define DS41_EXPERT_BUDGET_STAT_COLS    8
#define DS41_EB_STAT_CALLS              0  // Total kernel calls (pass-through + active)
#define DS41_EB_STAT_ACTIVE_CALLS       1  // Calls where budgeting ran (active & total_mass > 0)
#define DS41_EB_STAT_TOKENS             2  // Cumulative token count M across all calls
#define DS41_EB_STAT_EXPERTS_BEFORE     3  // Cumulative unique positive-mass experts before budget
#define DS41_EB_STAT_EXPERTS_AFTER      4  // Cumulative unique kept+rescued experts after budget
#define DS41_EB_STAT_SLOTS_DROPPED      5  // Cumulative (m, k) routing slots dropped to weight 0.0f
#define DS41_EB_STAT_ROWS_RESCUED       6  // Cumulative active rows requiring argmax rescue
#define DS41_EB_STAT_MASS_KEPT_BPS      7  // Cumulative kept+rescued mass in basis points (0..10000)

// Return ABI version (DS41_EXPERT_BUDGET_ABI_VERSION).
int ds41_expert_budget_abi_version(void);

// In-place single-CTA batch hot-expert budget for int32 topk_ids [M, K] and fp32 topk_weights [M, K].
// Parameters:
//   topk_ids      Contiguous device [M, K] int32_t expert IDs (modified in-place when active)
//   topk_weights  Contiguous device [M, K] float routing weights (modified in-place when active)
//   M             Token batch rows (0 -> immediate no-op returning 0)
//   K             Top-k slots per token (1 <= K <= 16)
//   E             Total number of experts (1 <= E <= 512)
//   ctrl_dev      Device int32_t[8] control block (non-NULL)
//   sched_dev     Optional device int64_t[8] synchronized schedule block (may be NULL)
//   stats_dev     Optional device int64_t[17 * 8] telemetry table (may be NULL)
//   cuda_stream   Opaque cudaStream_t (NULL = default stream)
// Returns 0 on success, negative on argument validation failure, or cudaError_t on launch error.
int ds41_expert_budget_apply_i32(
    int32_t* topk_ids,
    float* topk_weights,
    uint32_t M,
    uint32_t K,
    uint32_t E,
    int32_t* ctrl_dev,
    int64_t* sched_dev,
    int64_t* stats_dev,
    void* cuda_stream);

// Identical to ds41_expert_budget_apply_i32, for int64_t topk_ids [M, K].
int ds41_expert_budget_apply_i64(
    int64_t* topk_ids,
    float* topk_weights,
    uint32_t M,
    uint32_t K,
    uint32_t E,
    int32_t* ctrl_dev,
    int64_t* sched_dev,
    int64_t* stats_dev,
    void* cuda_stream);

#ifdef __cplusplus
}
#endif
