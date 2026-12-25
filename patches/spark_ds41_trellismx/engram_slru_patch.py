# SPDX-License-Identifier: Apache-2.0
"""Build-time patcher wiring ``libengram_lru_cache.so`` (SLRU + Bloom Doorkeeper)
and ``v0.7.0`` Wave-1 Engram right-sizing into ``spark_ds41/engram_rows/{_row_plan.h,_reader.c}``.

Why C-level integration:
    ``EngramDiskRows`` runs a dedicated C99 ``io_uring`` worker thread
    (``_reader.c`` / ``_row_plan.h``) that never acquires the Python GIL.
    Stock ``_row_plan.h`` uses a small 65,536-row (~17 MiB/table) 4-way
    set-associative clock cache whose prefill scans evict decode rows
    (``usage == 1``).

    Patching ``_row_plan.h`` to ``dlopen("libengram_lru_cache.so")`` (enabled by
    default whenever ``SPARK_ENGRAM_SLRU`` is unset or truthy, matching
    ``EngramSlruConfig.from_env()``) gives:
      - ``~19.6 ns/row`` RAM lookup (``num_shards=1`` on the single io_uring
        worker thread) with zero Python GIL or mutex contention,
      - 75% Protected / 25% Probationary SLRU + 2-hash Bloom Doorkeeper
        (``100%`` Protected decode survival across 500K prefill scans!),
      - Fixed ``SPARK_ENGRAM_SLRU_BUDGET_MIB`` slab (default ``64 MiB`` total
        = ``32 MiB`` per L01/L14 table -> ~209K cached rows across Protected +
        Probationary segments with zero GB10 UMA pressure),
      - ``v0.7.0`` Wave-1 ``SPARK_V070_ENGRAM_RIGHTSIZE=1`` (default ``0``):
          * Bounds TP=2 ``miss_cap`` to ``reader->max_owned_lookups`` (``+56.1 MiB/rank``)
            with safe direct-read bypass on pathological skew,
          * Enables ``omit_scales_slab=1`` via ``ds41_engram_cache_create_v2`` when
            ``!reader->packed && reader->pin_scales`` (restoring ``dst_scales`` from
            ``pinned_scales`` on SLRU hit and auto-upgrading if ``add_packed_source``
            is invoked later),
      - ``v0.7.0`` Wave-1 ``SPARK_V070_ENGRAM_PAR_QD`` in ``_reader.c`` (default ``0``
        = unchanged upstream ``256``, power-of-2 clamped ``[16, 256]``; ``64`` saves
        ``+48.0 MiB/rank``),
      - 100% graceful fallback to the stock 4-way cache whenever
        ``SPARK_ENGRAM_SLRU=0`` or ``libengram_lru_cache.so`` is absent.
"""

from __future__ import annotations

from pathlib import Path
import sys

PATCH_MARKER = "SPARK_DS41_SLRU_PATCHED"
READER_PATCH_MARKER = "SPARK_DS41_READER_PAR_QD_PATCHED"

_HEADER_ANCHOR = "#include <time.h>\n"
_HEADER_INSERT_TEMPLATE = """#include <time.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <strings.h>
/* SPARK_DS41_SLRU_PATCHED */
#define PLE_SLRU_HAS_COMPACT_SLOTS {has_compact_slots}
#define PLE_SLRU_HAS_PINNED_SCALES {has_pinned_scales}
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define PLE_SLRU_ALIGNOF_I64 _Alignof(int64_t)
#elif defined(__GNUC__) || defined(__clang__)
#define PLE_SLRU_ALIGNOF_I64 __alignof__(int64_t)
#else
#define PLE_SLRU_ALIGNOF_I64 sizeof(int64_t)
#endif
typedef struct {{
    uint64_t capacity_rows;
    uint32_t num_shards;
    float protected_fraction;
    uint32_t prefill_doorkeeper;
}} ple_slru_cfg_t;

typedef struct {{
    uint64_t capacity_rows;
    uint32_t num_shards;
    float protected_fraction;
    uint32_t prefill_doorkeeper;
    uint32_t omit_scales_slab;
    uint32_t flags;
}} ple_slru_cfg_v2_t;

typedef void *(*ple_slru_create_fn)(const ple_slru_cfg_t *);
typedef void *(*ple_slru_create_v2_fn)(const ple_slru_cfg_v2_t *);
typedef void (*ple_slru_destroy_fn)(void *);
typedef int (*ple_slru_lookup_fn)(
    void *, uint8_t, uint32_t, const int64_t *,
    uint8_t *, uint8_t *, uint32_t *, int64_t *, uint32_t *);
typedef int64_t (*ple_slru_insert_batch_fn)(
    void *, uint8_t, uint32_t, const int64_t *,
    const uint8_t *, const uint8_t *, int);
typedef int64_t (*ple_slru_insert_scat_fn)(
    void *, uint8_t, uint32_t, const uint32_t *, const int64_t *,
    const uint8_t *, const uint8_t *, int);
"""

_STRUCT_ANCHOR = "    uint64_t cache_hits, cache_misses;\n} ple_plan_t;\n"
_STRUCT_INSERT = """    uint64_t cache_hits, cache_misses;
    uint64_t slru_skew_bypasses;
    size_t miss_cap;
    bool slru_v070_rightsize;
    bool slru_omit_scales;
    uint32_t *slru_miss_idx;
    uint8_t *slru_hit_flags;
    void *slru_lib;
    void *slru_cache;
    ple_slru_create_fn slru_create_v1;
    ple_slru_create_v2_fn slru_create_v2;
    uint64_t slru_cap_rows;
    float slru_prot_frac;
    uint32_t slru_doorkeeper;
    ple_slru_lookup_fn slru_lookup;
    ple_slru_insert_batch_fn slru_insert_batch;
    ple_slru_insert_scat_fn slru_insert_scat;
    ple_slru_destroy_fn slru_destroy;
} ple_plan_t;

static inline bool ple_env_flag_on(const char *name, bool default_val) {
    const char *v = getenv(name);
    if (!v || !*v) return default_val;
    if (strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0 ||
        strcasecmp(v, "no") == 0 || strcasecmp(v, "off") == 0) {
        return false;
    }
    return true;
}

#if PLE_SLRU_HAS_PINNED_SCALES
static inline bool ple_env_nonempty(const char *name) {
    const char *v = getenv(name);
    return (v != NULL && *v != '\\0');
}
#endif

static inline void ple_slru_try_init(ple_plan_t *reader) {
    reader->slru_v070_rightsize = ple_env_flag_on("SPARK_V070_ENGRAM_RIGHTSIZE", false);
    reader->slru_omit_scales = false;
    reader->slru_skew_bypasses = 0u;
    if (!ple_env_flag_on("SPARK_ENGRAM_SLRU", true)) return;
    const char *env_lib = getenv("DS41_ENGRAM_LRU_LIB");
    const char *candidates[5] = {
        env_lib,
        "/opt/deepseek-v41-1214/csrc/build/libengram_lru_cache.so",
        "/opt/deepseek-v41-1214/csrc/libengram_lru_cache.so",
        "/usr/local/lib/libengram_lru_cache.so",
        "libengram_lru_cache.so"
    };
    void *handle = NULL;
    for (size_t idx = 0; idx < 5; idx++) {
        if (!candidates[idx] || !*candidates[idx]) continue;
        handle = dlopen(candidates[idx], RTLD_LAZY | RTLD_LOCAL);
        if (handle) break;
    }
    if (!handle) return;

    union { void *obj; ple_slru_create_fn fn; } u_create;
    union { void *obj; ple_slru_create_v2_fn fn; } u_create_v2;
    union { void *obj; ple_slru_destroy_fn fn; } u_destroy;
    union { void *obj; ple_slru_lookup_fn fn; } u_lookup;
    union { void *obj; ple_slru_insert_batch_fn fn; } u_ins_batch;
    union { void *obj; ple_slru_insert_scat_fn fn; } u_ins_scat;

    u_create.obj = dlsym(handle, "ds41_engram_cache_create");
    u_create_v2.obj = dlsym(handle, "ds41_engram_cache_create_v2");
    u_destroy.obj = dlsym(handle, "ds41_engram_cache_destroy");
    u_lookup.obj = dlsym(handle, "ds41_engram_cache_lookup_batch");
    u_ins_batch.obj = dlsym(handle, "ds41_engram_cache_insert_batch");
    u_ins_scat.obj = dlsym(handle, "ds41_engram_cache_insert_scattered");

    if (!u_create.fn || !u_destroy.fn || !u_lookup.fn ||
        !u_ins_batch.fn || !u_ins_scat.fn) {
        dlclose(handle);
        return;
    }

    double total_mib = 64.0;
    const char *env_mib = getenv("SPARK_ENGRAM_SLRU_BUDGET_MIB");
    if (env_mib && *env_mib) {
        double parsed = strtod(env_mib, NULL);
        if (parsed >= 32.0 && parsed <= 4096.0) total_mib = parsed;
    }
    /* Two Engram tables per rank (L01 + L14): split total node budget evenly. */
    double per_table_mib = total_mib * 0.5;
    uint64_t cap_rows = (uint64_t)((per_table_mib * 1048576.0) / 321.0);
    cap_rows = (cap_rows / 64u) * 64u;
    if (cap_rows < 1024u) cap_rows = 1024u;

    float prot_frac = 0.75f;
    const char *env_pf = getenv("SPARK_ENGRAM_SLRU_PROTECTED_FRAC");
    if (env_pf && *env_pf) {
        float parsed = strtof(env_pf, NULL);
        if (parsed >= 0.10f && parsed <= 0.90f) prot_frac = parsed;
    }
    uint32_t doorkeeper = ple_env_flag_on("SPARK_ENGRAM_SLRU_DOORKEEPER", true) ? 1u : 0u;

    bool want_omit_scales = false;
#if PLE_SLRU_HAS_PINNED_SCALES
    if (reader->slru_v070_rightsize && !reader->packed && reader->pin_scales &&
        !ple_env_nonempty("SPARK_DS41F_ENGRAM_PACKED_DIR")) {
        want_omit_scales = true;
    }
#endif

    void *cache = NULL;
    bool omitted = false;
    if (want_omit_scales && u_create_v2.fn != NULL) {
        ple_slru_cfg_v2_t cfg2;
        cfg2.capacity_rows = cap_rows;
        cfg2.num_shards = 1u;
        cfg2.protected_fraction = prot_frac;
        cfg2.prefill_doorkeeper = doorkeeper;
        cfg2.omit_scales_slab = 1u;
        cfg2.flags = 0u;
        cache = u_create_v2.fn(&cfg2);
        if (cache != NULL) {
            omitted = true;
        }
    }
    if (cache == NULL) {
        ple_slru_cfg_t cfg;
        cfg.capacity_rows = cap_rows;
        /* Single io_uring worker thread per Engram table: num_shards=1 gives ~19.6 ns/row. */
        cfg.num_shards = 1u;
        cfg.protected_fraction = prot_frac;
        cfg.prefill_doorkeeper = doorkeeper;
        cache = u_create.fn(&cfg);
    }
    if (!cache) {
        dlclose(handle);
        return;
    }
    reader->slru_lib = handle;
    reader->slru_cache = cache;
    reader->slru_omit_scales = omitted;
    reader->slru_create_v1 = u_create.fn;
    reader->slru_create_v2 = u_create_v2.fn;
    reader->slru_cap_rows = cap_rows;
    reader->slru_prot_frac = prot_frac;
    reader->slru_doorkeeper = doorkeeper;
    reader->slru_lookup = u_lookup.fn;
    reader->slru_insert_batch = u_ins_batch.fn;
    reader->slru_insert_scat = u_ins_scat.fn;
    reader->slru_destroy = u_destroy.fn;
}

static inline void ple_slru_ensure_packed_compat(ple_plan_t *reader) {
#if PLE_SLRU_HAS_PINNED_SCALES
    if (reader->packed && reader->slru_omit_scales &&
        reader->slru_cache != NULL && reader->slru_create_v1 != NULL &&
        reader->slru_destroy != NULL) {
        ple_slru_cfg_t cfg;
        cfg.capacity_rows = reader->slru_cap_rows;
        cfg.num_shards = 1u;
        cfg.protected_fraction = reader->slru_prot_frac;
        cfg.prefill_doorkeeper = reader->slru_doorkeeper;
        void *with_scales = reader->slru_create_v1(&cfg);
        if (with_scales != NULL) {
            reader->slru_destroy(reader->slru_cache);
            reader->slru_cache = with_scales;
            reader->slru_omit_scales = false;
        } else {
            /* Fail closed to uncached direct read rather than omitting packed scales. */
            reader->slru_destroy(reader->slru_cache);
            reader->slru_cache = NULL;
            reader->slru_omit_scales = false;
        }
    }
#else
    (void)reader;
#endif
}
"""

_RELEASE_ANCHOR = "    free(reader->miss_scales);\n}\n"
_RELEASE_INSERT = """    free(reader->miss_scales);
    free(reader->slru_miss_idx);
    reader->slru_miss_idx = NULL;
    free(reader->slru_hit_flags);
    reader->slru_hit_flags = NULL;
    if (reader->slru_cache && reader->slru_destroy) {
        reader->slru_destroy(reader->slru_cache);
        reader->slru_cache = NULL;
    }
    if (reader->slru_lib) {
        dlclose(reader->slru_lib);
        reader->slru_lib = NULL;
    }
}
"""

_INIT_ANCHOR = "    if (cache_rows > 0) {\n"
_INIT_INSERT = """    ple_slru_try_init(reader);
#if PLE_SLRU_HAS_COMPACT_SLOTS
    size_t ple_base_lookups =
        (reader->slru_v070_rightsize && reader->max_owned_lookups > 0u)
            ? reader->max_owned_lookups
            : (size_t)max_lookups;
#else
    size_t ple_base_lookups = (size_t)max_lookups;
#endif
    if (reader->slru_cache) {
        size_t miss_cap = ple_base_lookups > (size_t)PLE_CACHE_MAX_LOOKUPS
                              ? ple_base_lookups
                              : (size_t)PLE_CACHE_MAX_LOOKUPS;
        void *miss_w_ptr = NULL;
        if (posix_memalign(&miss_w_ptr, 64u, miss_cap * 256u) != 0) {
            return ENOMEM;
        }
        reader->miss_cap = miss_cap;
        reader->miss_weights = miss_w_ptr;
        reader->miss_lookups = malloc(miss_cap * sizeof(*reader->miss_lookups));
        reader->miss_ids = malloc(miss_cap * sizeof(*reader->miss_ids));
        reader->miss_scales = malloc(miss_cap * 8u);
        reader->slru_miss_idx = malloc(miss_cap * sizeof(*reader->slru_miss_idx));
        reader->slru_hit_flags = malloc(miss_cap);
        if (!reader->miss_lookups || !reader->miss_ids || !reader->miss_scales ||
            !reader->slru_miss_idx || !reader->slru_hit_flags)
            return ENOMEM;
        memset(reader->miss_weights, 0, miss_cap * 256u);
        memset(reader->miss_scales, 0, miss_cap * 8u);
        memset(reader->slru_hit_flags, 0, miss_cap);
        return 0;
    }
    if (cache_rows > 0) {
        reader->miss_cap = ple_base_lookups > (size_t)PLE_CACHE_MAX_LOOKUPS
                               ? ple_base_lookups
                               : (size_t)PLE_CACHE_MAX_LOOKUPS;
"""

_COMMIT_ANCHOR = """static inline void ple_cache_commit(ple_plan_t *reader) {
    if (!reader->miss_count) return;
    const char *w_base = reader->miss_src_weights;
    const char *s_base = reader->miss_src_scales;
    bool is_prefill = reader->miss_is_prefill;
"""
_COMMIT_INSERT = """static inline void ple_cache_commit(ple_plan_t *reader) {
    if (!reader->miss_count) return;
    const char *w_base = reader->miss_src_weights;
    const char *s_base = reader->miss_src_scales;
    bool is_prefill = reader->miss_is_prefill;
    if (reader->slru_cache) {
        const uint8_t *scat_s = reader->slru_omit_scales ? NULL : (const uint8_t *)s_base;
        const uint8_t *batch_s = reader->slru_omit_scales ? NULL : (const uint8_t *)reader->miss_scales;
        if (w_base) {
            (void)reader->slru_insert_scat(
                reader->slru_cache, 0u, (uint32_t)reader->miss_count,
                reader->miss_lookups, reader->miss_ids,
                (const uint8_t *)w_base, scat_s,
                is_prefill ? 1 : 0);
        } else {
            for (size_t j = 0; j < reader->job_count; j++) {
                ple_stash_job(reader, j);
            }
            if (reader->has_staged_misses) {
                (void)reader->slru_insert_batch(
                    reader->slru_cache, 0u, (uint32_t)reader->miss_count,
                    reader->miss_ids,
                    (const uint8_t *)reader->miss_weights,
                    batch_s,
                    is_prefill ? 1 : 0);
            }
        }
        reader->miss_count = 0;
        reader->has_staged_misses = false;
        return;
    }
"""

_PLAN_USE_ANCHOR = """    bool use_cache = reader->cache_sets > 0 && (count <= reader->max_lookups || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_cache;
"""
_PLAN_USE_INSERT = """    ple_slru_ensure_packed_compat(reader);
    bool use_slru = reader->slru_cache != NULL && (count <= reader->max_lookups || dst_is_cached);
    bool use_cache = !use_slru && reader->cache_sets > 0 && (count <= reader->max_lookups || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_slru || use_cache;
    bool slru_batched = false;
    if (use_slru && count > 0u && count <= reader->miss_cap &&
        ids != NULL &&
        (((uintptr_t)ids & (PLE_SLRU_ALIGNOF_I64 - 1u)) == 0u) &&
        reader->weight_bytes == 256u &&
        (reader->scale_bytes == 0u || reader->scale_bytes == 8u) &&
        reader->slru_miss_idx != NULL && reader->slru_hit_flags != NULL) {
        uint32_t slru_batch_misses = 0u;
        uint8_t *s_batch_dst =
            (!reader->slru_omit_scales && reader->scale_bytes == 8u)
                ? (uint8_t *)dst_scales
                : NULL;
        memset(reader->slru_hit_flags, 1, count);
        if (reader->slru_lookup(
                reader->slru_cache, 0u, (uint32_t)count,
                (const int64_t *)(const void *)ids,
                (uint8_t *)dst_weights, s_batch_dst,
                reader->slru_miss_idx, NULL, &slru_batch_misses) == 0) {
            for (uint32_t k = 0u; k < slru_batch_misses; k++) {
                uint32_t mi = reader->slru_miss_idx[k];
                if (mi < count) reader->slru_hit_flags[mi] = 0u;
            }
            slru_batched = true;
        }
    }
"""

_PLAN_USE_ANCHOR_1221 = """    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;
    bool use_cache = reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_cache;
"""
_PLAN_USE_INSERT_1221 = """    ple_slru_ensure_packed_compat(reader);
    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;
    bool use_slru = reader->slru_cache != NULL && (count <= count_limit || dst_is_cached);
    bool use_cache = !use_slru && reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_slru || use_cache;
    bool slru_batched = false;
    if (use_slru && ids_compact && count > 0u && count <= reader->miss_cap &&
        ids != NULL &&
        (((uintptr_t)ids & (PLE_SLRU_ALIGNOF_I64 - 1u)) == 0u) &&
        reader->weight_bytes == 256u &&
        (reader->scale_bytes == 0u || reader->scale_bytes == 8u) &&
        reader->slru_miss_idx != NULL && reader->slru_hit_flags != NULL) {
        uint32_t slru_batch_misses = 0u;
        uint8_t *s_batch_dst =
            (!reader->slru_omit_scales && reader->scale_bytes == 8u)
                ? (uint8_t *)dst_scales
                : NULL;
        memset(reader->slru_hit_flags, 1, count);
        if (reader->slru_lookup(
                reader->slru_cache, 0u, (uint32_t)count,
                (const int64_t *)(const void *)ids,
                (uint8_t *)dst_weights, s_batch_dst,
                reader->slru_miss_idx, NULL, &slru_batch_misses) == 0) {
            for (uint32_t k = 0u; k < slru_batch_misses; k++) {
                uint32_t mi = reader->slru_miss_idx[k];
                if (mi < count) reader->slru_hit_flags[mi] = 0u;
            }
            slru_batched = true;
        }
    }
"""

_PLAN_LOOKUP_ANCHOR = """        uint32_t frag_miss = PLE_NO_MISS;
        if (use_cache) {
"""
_PLAN_LOOKUP_INSERT_TEMPLATE = """        uint32_t frag_miss = PLE_NO_MISS;
        if (use_slru) {{
            bool slru_is_hit = false;
            if (slru_batched) {{
                slru_is_hit = (reader->slru_hit_flags[{idx_expr}] != 0u);
            }} else {{
                uint32_t slru_misses = 0u;
                uint8_t *w_dst = dst_weights ? (uint8_t *)(dst_weights + {idx_expr} * 256u) : NULL;
                uint8_t *s_dst = (!reader->slru_omit_scales && dst_scales && reader->scale_bytes == 8u)
                                     ? (uint8_t *)(dst_scales + {idx_expr} * 8u)
                                     : NULL;
                slru_is_hit = (reader->slru_lookup(
                        reader->slru_cache, 0u, 1u, &id, w_dst, s_dst,
                        NULL, NULL, &slru_misses) == 0 && slru_misses == 0u);
            }}
            if (slru_is_hit && reader->slru_omit_scales &&
                dst_scales != NULL && reader->scale_bytes > 0u) {{
                bool slru_scales_restored = false;
#if PLE_SLRU_HAS_PINNED_SCALES
                const ple_source_t *sc_src = NULL;
                int64_t sc_rel = 0;
                if (fast_shard0 && (uint64_t)phys_id < (uint64_t)reader->shard_rows) {{
                    sc_src = &reader->sources[1];
                    sc_rel = phys_id;
                }} else if (reader->source_count > 0u && reader->shard_rows > 0) {{
                    ple_source_t skey = {{.shard = phys_id / reader->shard_rows, .scale = true}};
                    sc_src = (const ple_source_t *)bsearch(
                        &skey, reader->sources, reader->source_count,
                        sizeof(ple_source_t), ple_source_compare);
                    sc_rel = phys_id % reader->shard_rows;
                }}
                if (sc_src != NULL && sc_src->pinned_scales != NULL) {{
                    memcpy(dst_scales + {idx_expr} * reader->scale_bytes,
                           sc_src->pinned_scales + (size_t)sc_rel * reader->scale_bytes,
                           reader->scale_bytes);
                    slru_scales_restored = true;
                }}
#endif
                if (!slru_scales_restored) {{
                    /* P0-5 fail-closed invariant: NEVER accept an SLRU weight hit
                     * without positively restoring its matching scale bytes; fall
                     * through to full disk miss read / missing-source error. */
                    slru_is_hit = false;
                }}
            }}
            if (slru_is_hit) {{
                reader->cache_hits++;
                continue;
            }}
            reader->cache_misses++;
            if (fill_cache) {{
                if (reader->miss_count < reader->miss_cap &&
                    (uint64_t){idx_expr} <= (uint64_t)UINT32_MAX) {{
                    size_t dedup_slot = ple_cache_set_index(id, PLE_STEP_DEDUP_SLOTS - 1u);
                    if (step_seen_id[dedup_slot] != id) {{
                        step_seen_id[dedup_slot] = id;
                        size_t m = reader->miss_count++;
                        reader->miss_lookups[m] = (uint32_t){idx_expr};
                        reader->miss_ids[m] = id;
                        if (!dst_is_cached) frag_miss = (uint32_t)m;
                    }}
                }} else {{
                    /* Safe pathological shard-skew / oversized-step bypass: row is read
                     * directly from O_DIRECT NVMe into dst_weights/dst_scales without
                     * indexing into miss_* staging buffers. */
                    reader->slru_skew_bypasses++;
                }}
            }}
        }} else if (use_cache) {{
"""
_PLAN_LOOKUP_INSERT = _PLAN_LOOKUP_INSERT_TEMPLATE.format(idx_expr="i")
_PLAN_LOOKUP_INSERT_1221 = _PLAN_LOOKUP_INSERT_TEMPLATE.format(idx_expr="slot")

# ---------------------------------------------------------------------------
# Sibling `_reader.c` runtime `SPARK_V070_ENGRAM_PAR_QD` patch anchors
# ---------------------------------------------------------------------------
_READER_STRUCT_ANCHOR = """    slot_t slots[PLE_PAR_QD];
    struct iovec iovecs[PLE_PAR_QD];
    unsigned free_slots[PLE_PAR_QD];
"""
_READER_STRUCT_INSERT = """    /* SPARK_DS41_READER_PAR_QD_PATCHED */
    unsigned eff_qd;
    slot_t slots[PLE_PAR_QD];
    struct iovec iovecs[PLE_PAR_QD];
    unsigned free_slots[PLE_PAR_QD];
"""

_READER_INIT_ANCHOR = """static bool ple_lane_init(ple_lane_t *lane) {
    if (lane->ring_ready) return true;
    if (lane->failed_init) return false;
    if (posix_memalign((void **)&lane->buffers, PLE_BLOCK,
                       (size_t)PLE_PAR_QD * PLE_READ_MAX) != 0) {
        lane->failed_init = true;
        return false;
    }
    for (unsigned i = 0; i < PLE_PAR_QD; i++) {
        lane->slots[i].buffer = lane->buffers + (size_t)i * PLE_READ_MAX;
        lane->iovecs[i].iov_base = lane->slots[i].buffer;
        lane->iovecs[i].iov_len = PLE_READ_MAX;
    }
"""
_READER_INIT_INSERT = """static inline unsigned ple_resolve_par_qd(void) {
    const char *env_qd = getenv("SPARK_V070_ENGRAM_PAR_QD");
    if (!env_qd || !*env_qd) return PLE_PAR_QD;
    long parsed = strtol(env_qd, NULL, 10);
    if (parsed <= 0) return PLE_PAR_QD;
    unsigned qd = (parsed < 16L) ? 16u : ((parsed > (long)PLE_PAR_QD) ? PLE_PAR_QD : (unsigned)parsed);
    /* Round down to highest power-of-2 in [16, PLE_PAR_QD] for io_uring SQ sizing. */
    unsigned p2 = 16u;
    while ((p2 << 1u) <= qd && (p2 << 1u) <= PLE_PAR_QD) {
        p2 <<= 1u;
    }
    return p2;
}

static bool ple_lane_init(ple_lane_t *lane) {
    if (lane->ring_ready) return true;
    if (lane->failed_init) return false;
    const unsigned qd = ple_resolve_par_qd();
    lane->eff_qd = qd;
    if (posix_memalign((void **)&lane->buffers, PLE_BLOCK,
                       (size_t)qd * PLE_READ_MAX) != 0) {
        lane->failed_init = true;
        return false;
    }
    for (unsigned i = 0; i < qd; i++) {
        lane->slots[i].buffer = lane->buffers + (size_t)i * PLE_READ_MAX;
        lane->iovecs[i].iov_base = lane->slots[i].buffer;
        lane->iovecs[i].iov_len = PLE_READ_MAX;
    }
"""

_READER_QUEUE_ANCHOR = "        err = io_uring_queue_init_params(PLE_PAR_QD, &lane->ring, &params);\n"
_READER_QUEUE_INSERT = "        err = io_uring_queue_init_params(qd, &lane->ring, &params);\n"

_READER_REGBUF_ANCHOR = "    if (io_uring_register_buffers(&lane->ring, lane->iovecs, PLE_PAR_QD) < 0) {\n"
_READER_REGBUF_INSERT = "    if (io_uring_register_buffers(&lane->ring, lane->iovecs, qd) < 0) {\n"

_READER_RUN_ANCHOR = """    for (unsigned i = 0; i < PLE_PAR_QD; i++) lane->free_slots[i] = i;

    size_t rem = end - next;
    unsigned init_n = rem < PLE_PAR_QD ? (unsigned)rem : PLE_PAR_QD;
"""
_READER_RUN_INSERT = """    const unsigned lane_qd = (lane->eff_qd >= 16u && lane->eff_qd <= PLE_PAR_QD)
                                 ? lane->eff_qd
                                 : PLE_PAR_QD;
    for (unsigned i = 0; i < lane_qd; i++) lane->free_slots[i] = i;

    size_t rem = end - next;
    unsigned init_n = rem < lane_qd ? (unsigned)rem : lane_qd;
"""


def resolve_engram_par_qd(raw_val: str | int | None, *, default_qd: int = 256) -> int:
    """Mirror ``ple_resolve_par_qd()`` in Python for config validation & offline tests."""
    if raw_val is None:
        return default_qd
    s = str(raw_val).strip()
    if not s:
        return default_qd
    try:
        parsed = int(s, 10)
    except ValueError:
        return default_qd
    if parsed <= 0:
        return default_qd
    clamped = max(16, min(default_qd, parsed))
    p2 = 16
    while (p2 << 1) <= clamped and (p2 << 1) <= default_qd:
        p2 <<= 1
    return p2


def patch_row_plan_source(src: str) -> str:
    """Return patched ``_row_plan.h`` source wiring ``libengram_lru_cache.so`` + ``v0.7.0`` rightsize.

    Supports both spark-ds41f-1209 (flat lookup index ``i`` and ``max_lookups``)
    and spark-ds41f-1221+ (column-owned compact index ``slot`` and ``count_limit``).
    """
    if PATCH_MARKER in src:
        return src
    is_1221_compact = _PLAN_USE_ANCHOR_1221 in src
    has_pinned_scales = (
        "pinned_scales" in src
        and "fast_shard0" in src
        and "phys_id" in src
        and "ple_source_compare" in src
    )
    header_insert = _HEADER_INSERT_TEMPLATE.format(
        has_compact_slots=1 if is_1221_compact else 0,
        has_pinned_scales=1 if has_pinned_scales else 0,
    )
    plan_use_anchor = _PLAN_USE_ANCHOR_1221 if is_1221_compact else _PLAN_USE_ANCHOR
    plan_use_insert = _PLAN_USE_INSERT_1221 if is_1221_compact else _PLAN_USE_INSERT
    plan_lookup_insert = (
        _PLAN_LOOKUP_INSERT_1221 if is_1221_compact else _PLAN_LOOKUP_INSERT
    )
    replacements = [
        ("header include", _HEADER_ANCHOR, header_insert),
        ("ple_plan_t struct", _STRUCT_ANCHOR, _STRUCT_INSERT),
        ("ple_plan_release", _RELEASE_ANCHOR, _RELEASE_INSERT),
        ("ple_plan_init", _INIT_ANCHOR, _INIT_INSERT),
        ("ple_cache_commit", _COMMIT_ANCHOR, _COMMIT_INSERT),
        ("ple_plan flags", plan_use_anchor, plan_use_insert),
        ("ple_plan lookup", _PLAN_LOOKUP_ANCHOR, plan_lookup_insert),
    ]
    out = src
    for label, anchor, replacement in replacements:
        count = out.count(anchor)
        if count != 1:
            raise ValueError(
                f"Expected exactly 1 occurrence of {label} anchor in _row_plan.h, found {count}"
            )
        out = out.replace(anchor, replacement, 1)
    return out


def patch_reader_source(src: str) -> str:
    """Return patched ``_reader.c`` source wiring ``SPARK_V070_ENGRAM_PAR_QD`` (default ``0`` -> ``256``)."""
    if READER_PATCH_MARKER in src:
        return src
    replacements = [
        ("ple_lane_t struct", _READER_STRUCT_ANCHOR, _READER_STRUCT_INSERT),
        ("ple_lane_init alloc", _READER_INIT_ANCHOR, _READER_INIT_INSERT),
        ("ple_lane_init queue_init", _READER_QUEUE_ANCHOR, _READER_QUEUE_INSERT),
        ("ple_lane_init register_buffers", _READER_REGBUF_ANCHOR, _READER_REGBUF_INSERT),
        ("ple_lane_run init_n", _READER_RUN_ANCHOR, _READER_RUN_INSERT),
    ]
    out = src
    for label, anchor, replacement in replacements:
        count = out.count(anchor)
        if count != 1:
            raise ValueError(
                f"Expected exactly 1 occurrence of {label} anchor in _reader.c, found {count}"
            )
        out = out.replace(anchor, replacement, 1)
    return out


def apply_engram_slru_patch_file(path: str | Path) -> bool:
    """Idempotently patch ``_row_plan.h`` on disk. Returns True if modified."""
    target = Path(path)
    orig = target.read_text(encoding="utf-8")
    if PATCH_MARKER in orig:
        return False
    patched = patch_row_plan_source(orig)
    target.write_text(patched, encoding="utf-8")
    return True


def apply_engram_reader_patch_file(path: str | Path) -> bool:
    """Idempotently patch ``_reader.c`` on disk. Returns True if modified."""
    target = Path(path)
    orig = target.read_text(encoding="utf-8")
    if READER_PATCH_MARKER in orig:
        return False
    patched = patch_reader_source(orig)
    target.write_text(patched, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if args:
        target = Path(args[0])
    else:
        import spark_ds41.engram_rows._native as _nat

        target = Path(_nat.__file__).with_name("_row_plan.h")

    if target.name == "_reader.c":
        changed_reader = apply_engram_reader_patch_file(target)
        print(f"{'Patched' if changed_reader else 'Already patched'} {target}")
        return 0

    changed = apply_engram_slru_patch_file(target)
    print(f"{'Patched' if changed else 'Already patched'} {target}")
    sibling_reader = target.with_name("_reader.c")
    if sibling_reader.is_file():
        changed_reader = apply_engram_reader_patch_file(sibling_reader)
        print(f"{'Patched' if changed_reader else 'Already patched'} {sibling_reader}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
