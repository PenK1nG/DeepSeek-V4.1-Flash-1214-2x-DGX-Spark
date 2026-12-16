// SPDX-License-Identifier: Apache-2.0
// Fixed-memory, zero-malloc-churn C++17 L1 RAM SLRU hot cache for
// DeepSeek-V4.1-Flash-1214 196B disk-backed Engram embedding tables.
//
// Exact Engram row format (matching spark_ds41/engram_rows):
//   - Weight payload: 256 bytes (F8_E4M3)
//   - Scale payload:    8 bytes (F8_E8M0)
//   - Total per row:  264 bytes (stored in 64-byte-aligned split planes for
//                     zero-deinterleave memcpy directly into GPU-mapped buffers).
//
// Design highlights:
//   - Segmented LRU (SLRU: Probationary + Protected, default 25% / 75%):
//     Hot decode n-grams promoted to Protected are NEVER evicted by cold 500K
//     prefill streaming scans (is_prefill=1).
//   - Optional 2-hash Bloom Doorkeeper for prefill admission: 1-hit cold
//     prefill rows bypass RAM completely; only rows seen >= 2x enter Probationary.
//   - Open-addressed hash index with backward-shift deletion (tombstone-free,
//     load factor <= 0.5) — eliminates 4-way set-associative conflict misses.
//   - Power-of-2 lock sharding (1..64 shards; num_shards=1 takes a single lock
//     per batch for zero per-row synchronization on single-worker io_uring).

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS41_ENGRAM_WEIGHT_BYTES 256u
#define DS41_ENGRAM_SCALE_BYTES  8u
#define DS41_ENGRAM_ROW_BYTES    264u
#define DS41_ENGRAM_MAX_LAYER_ID 254u

typedef struct Ds41EngramLruCache Ds41EngramLruCache;

typedef struct Ds41EngramCacheConfig {
    // Total row capacity across all shards.
    // 1,048,576 rows = 264 MiB payload (~320 MiB total incl. hash index & doorkeeper).
    // 2,097,152 rows = 528 MiB payload (~640 MiB total).
    uint64_t capacity_rows;

    // Number of independent shards (power of 2 in [1, 64]; 0 -> default 16).
    // Use 1 for single-threaded io_uring workers (one lock per batch);
    // use 16 for concurrent multi-threaded lookups/inserts.
    uint32_t num_shards;

    // Fraction of capacity reserved for the Protected SLRU segment in [0.10, 0.90].
    // <= 0.0 selects the default 0.75 (75% Protected, 25% Probationary).
    float protected_fraction;

    // When non-zero, cold prefill inserts (is_prefill != 0) pass through a
    // lightweight 2-hash Bloom Doorkeeper so 1-hit-wonder rows never churn RAM.
    uint32_t prefill_doorkeeper;
} Ds41EngramCacheConfig;

typedef struct Ds41EngramCacheStats {
    uint64_t capacity_rows;
    uint64_t resident_rows;
    uint64_t probationary_rows;
    uint64_t protected_rows;
    uint64_t num_shards;
    uint64_t memory_bytes;          // Exact heap allocation (slabs + index + doorkeeper)
    uint64_t lookups;               // Total valid (row_id >= 0) lookups
    uint64_t hits;                  // Total cache hits (probationary + protected)
    uint64_t misses;                // Total cache misses
    uint64_t probationary_hits;     // Hits in Probationary (triggered promotion)
    uint64_t protected_hits;        // Hits in Protected
    uint64_t promotions;            // Probationary -> Protected promotions
    uint64_t demotions;             // Protected -> Probationary demotions
    uint64_t inserts;               // Rows admitted into RAM slabs
    uint64_t evictions;             // Rows evicted to make space
    uint64_t prefill_bypasses;      // 1-hit prefill rows filtered by doorkeeper
    uint64_t skipped_invalid;       // Sentinel (<0) or out-of-range row IDs ignored
} Ds41EngramCacheStats;

// Create a fixed-slab Engram L1 RAM SLRU cache. Returns NULL on invalid config or OOM.
Ds41EngramLruCache* ds41_engram_cache_create(const Ds41EngramCacheConfig* cfg);

// Destroy the cache and release all slab memory. Safe on NULL.
void ds41_engram_cache_destroy(Ds41EngramLruCache* cache);

// Clear all cached rows and reset resident counts (preserves slabs, zero realloc).
// If reset_stats != 0, also zeroes all telemetry counters.
void ds41_engram_cache_clear(Ds41EngramLruCache* cache, int reset_stats);

// Batched lookup matching EngramDiskRows buffers:
//   - row_ids[n_lookups]: logical Engram row IDs (<0 are treated as dead/other-rank
//     slots: left untouched and NOT appended to miss lists).
//   - dst_weights: [n_lookups * 256] uint8 output buffer (may be NULL for probe-only).
//   - dst_scales:  [n_lookups * 8]   uint8 output buffer (may be NULL for probe-only).
//   - miss_indices: optional [n_lookups] uint32 receiving lookup indices of misses.
//   - miss_row_ids: optional [n_lookups] int64  receiving row IDs of misses.
//   - out_n_misses: required output pointer receiving number of misses.
// Returns 0 on success, negative errno on invalid arguments.
int ds41_engram_cache_lookup_batch(
    Ds41EngramLruCache* cache,
    uint8_t layer_id,
    uint32_t n_lookups,
    const int64_t* row_ids,
    uint8_t* dst_weights,
    uint8_t* dst_scales,
    uint32_t* miss_indices,
    int64_t* miss_row_ids,
    uint32_t* out_n_misses);

// Batched contiguous insert (row k has weight at src_weights + k*256, scale at src_scales + k*8).
// src_scales may be NULL (e.g. when scales are pinned externally); the 8B scale slot is zeroed.
// Set is_prefill=1 for prefill/streaming reads so Protected decode rows are never evicted.
// Returns number of rows newly admitted (or negative errno on error).
int64_t ds41_engram_cache_insert_batch(
    Ds41EngramLruCache* cache,
    uint8_t layer_id,
    uint32_t n_rows,
    const int64_t* row_ids,
    const uint8_t* src_weights,
    const uint8_t* src_scales,
    int is_prefill);

// Zero-copy scattered insert directly from EngramDiskRows dst buffers after io_uring finishes:
// For k in [0, n_misses): reads slot idx = miss_indices[k] at
//   src_weights + idx * 256 and src_scales + idx * 8 for miss_row_ids[k].
// Avoids any intermediate bounce copy between io_uring scatter and cache fill.
int64_t ds41_engram_cache_insert_scattered(
    Ds41EngramLruCache* cache,
    uint8_t layer_id,
    uint32_t n_misses,
    const uint32_t* miss_indices,
    const int64_t* miss_row_ids,
    const uint8_t* src_weights,
    const uint8_t* src_scales,
    int is_prefill);

// Snapshot aggregate statistics across all shards.
int ds41_engram_cache_get_stats(
    Ds41EngramLruCache* cache,
    Ds41EngramCacheStats* out_stats);

// Export up to max_keys hottest Protected (then Probationary) row IDs for a given layer
// (or layer_id == 0xFF for all layers), ordered MRU-first per shard, for warm-start
// persistence across restarts.
// Writes layer IDs to out_layers (optional) and row IDs to out_row_ids.
// Returns number of exported keys (or negative errno).
int64_t ds41_engram_cache_export_hot_keys(
    Ds41EngramLruCache* cache,
    uint8_t filter_layer_id,
    uint64_t max_keys,
    uint8_t* out_layers,
    int64_t* out_row_ids);

#ifdef __cplusplus
}  // extern "C"
#endif
