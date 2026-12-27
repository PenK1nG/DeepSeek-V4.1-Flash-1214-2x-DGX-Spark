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

import os
from pathlib import Path
import re
import sys

PATCH_MARKER = "SPARK_DS41_SLRU_PATCHED"
PACKED_SCALES_V080_MARKER = "PLE_SLRU_PACKED_SCALES_V080"
READER_PATCH_MARKER = "SPARK_DS41_READER_PAR_QD_PATCHED"


def is_v071_slru_exact_budget_enabled() -> bool:
    """Return True iff ``SPARK_V071_SLRU_EXACT_BUDGET=1`` is enabled (default ``0``)."""
    raw = os.environ.get("SPARK_V071_SLRU_EXACT_BUDGET", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def is_v080_nvme_qos_enabled() -> bool:
    """Return True iff ``SPARK_V080_NVME_QOS=1`` is enabled (default ``0``)."""
    raw = os.environ.get("SPARK_V080_NVME_QOS", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _pow2_ceil_int(v: int) -> int:
    if v <= 1:
        return 1
    return 1 << (v - 1).bit_length()


def compute_slru_exact_memory_bytes(
    rows: int,
    *,
    omit_scales: bool = False,
    packed: bool = False,
    prefill_doorkeeper: bool = True,
) -> int:
    """Exact byte footprint allocated by ``CacheShard::init`` (`csrc/engram_lru_cache.cpp:71-83,155-185`).

    ``bytes = N * (280 + scale_bytes) + 16 * pow2ceil(2*N) + (max(1024, pow2ceil(8*N))/8 if dk else 0)``
    where ``280 = 256 (weights) + 24 (sizeof(SlotNode))``, ``scale_bytes = 0 if (omit_scales and not packed) else 8``,
    and ``16 = sizeof(HashBucket)``. Packed ``264-v1`` tables ALWAYS store ``8B`` scales (`#528`).
    """
    n = max(0, int(rows))
    if n == 0:
        return 0
    eff_omit = bool(omit_scales and not packed)
    scale_bytes = 0 if eff_omit else 8
    base = n * (280 + scale_bytes)
    tab = 16 * _pow2_ceil_int(2 * n)
    dk = (max(1024, _pow2_ceil_int(8 * n)) // 8) if prefill_doorkeeper else 0
    return base + tab + dk


def compute_slru_exact_capacity_rows(
    per_table_bytes: int,
    *,
    omit_scales: bool = False,
    packed: bool = False,
    prefill_doorkeeper: bool = True,
) -> int:
    """Maximum 64-aligned ``N`` whose exact ``CacheShard`` footprint is ``<= per_table_bytes``.

    For ``32 MiB`` (`33,554,432 B`) with ``prefill_doorkeeper=True``:
      - ``omit_scales=True, packed=False`` -> ``104,384`` rows (`33,552,896 B <= 33,554,432 B`)
      - ``omit_scales=False`` or ``packed=True`` -> ``101,440`` rows (`33,540,096 B <= 33,554,432 B`)
    """
    budget = max(0, int(per_table_bytes))
    eff_omit = bool(omit_scales and not packed)
    scale_bytes = 0 if eff_omit else 8
    if compute_slru_exact_memory_bytes(
        64,
        omit_scales=eff_omit,
        packed=packed,
        prefill_doorkeeper=prefill_doorkeeper,
    ) > budget:
        for r in range(64, 3, -1):
            if (
                compute_slru_exact_memory_bytes(
                    r,
                    omit_scales=eff_omit,
                    packed=packed,
                    prefill_doorkeeper=prefill_doorkeeper,
                )
                <= budget
            ):
                return r
        return 4
    lo = 1
    hi = max(1, budget // (280 + scale_bytes) // 64)
    best = 64
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = mid * 64
        if (
            compute_slru_exact_memory_bytes(
                cand,
                omit_scales=eff_omit,
                packed=packed,
                prefill_doorkeeper=prefill_doorkeeper,
            )
            <= budget
        ):
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best

_HEADER_ANCHOR = "#include <time.h>\n"
_HEADER_INSERT_TEMPLATE = """#include <time.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <strings.h>
/* SPARK_DS41_SLRU_PATCHED */
#define PLE_SLRU_PACKED_SCALES_V080 1
#if defined(__GNUC__) || defined(__clang__)
static const char ple_slru_packed_scales_v080_marker[] __attribute__((used)) =
    "PLE_SLRU_PACKED_SCALES_V080";
#endif
#define PLE_SLRU_HAS_COMPACT_SLOTS {has_compact_slots}
#define PLE_SLRU_HAS_PACKED {has_packed}
#define PLE_SLRU_HAS_PINNED_SCALES {has_pinned_scales}
#define PLE_SLRU_HAS_COL_TO_SLOT {has_col_to_slot}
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
typedef void *(*ple_qos_open_fn)(const char *, uint32_t, uint32_t);
typedef void (*ple_qos_close_fn)(void *);
typedef int (*ple_qos_enter_fn)(void *, uint32_t);
typedef void (*ple_qos_exit_fn)(void *, uint32_t);
"""

_STRUCT_ANCHOR = "    uint64_t cache_hits, cache_misses;\n} ple_plan_t;\n"
_STRUCT_INSERT = """    uint64_t cache_hits, cache_misses;
    uint64_t slru_skew_bypasses;
    size_t miss_cap;
    bool slru_v070_rightsize;
    bool slru_v071_exact_budget;
    bool slru_omit_scales;
    uint32_t *slru_miss_idx;
    uint8_t *slru_hit_flags;
    void *slru_lib;
    void *slru_cache;
    ple_slru_create_fn slru_create_v1;
    ple_slru_create_v2_fn slru_create_v2;
    uint64_t slru_budget_bytes;
    uint64_t slru_cap_rows;
    float slru_prot_frac;
    uint32_t slru_doorkeeper;
    ple_slru_lookup_fn slru_lookup;
    ple_slru_insert_batch_fn slru_insert_batch;
    ple_slru_insert_scat_fn slru_insert_scat;
    ple_slru_destroy_fn slru_destroy;
    void *qos_lib;
    void *qos_handle;
    uint32_t qos_active_ops;
    ple_qos_enter_fn qos_enter;
    ple_qos_exit_fn qos_exit;
    ple_qos_close_fn qos_close;
} ple_plan_t;

static inline bool ple_slru_is_packed(const ple_plan_t *reader) {
#if PLE_SLRU_HAS_PACKED
    return reader->packed;
#else
    (void)reader;
    return false;
#endif
}

static inline uint64_t ple_pow2_ceil_u64(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    v--;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    v |= v >> 32u;
    return v + 1ULL;
}

static inline uint64_t ple_slru_exact_bytes(
    uint64_t rows, uint32_t scale_bytes, uint32_t doorkeeper) {
    if (rows == 0ULL) return 0ULL;
    uint64_t base = rows * (uint64_t)(280u + scale_bytes);
    uint64_t tab = 16ULL * ple_pow2_ceil_u64(rows * 2ULL);
    uint64_t dk = 0ULL;
    if (doorkeeper != 0u) {
        uint64_t dk_bits = ple_pow2_ceil_u64(rows * 8ULL);
        if (dk_bits < 1024ULL) dk_bits = 1024ULL;
        dk = dk_bits / 8ULL;
    }
    return base + tab + dk;
}

static inline uint64_t ple_slru_exact_max_rows(
    uint64_t budget_bytes, uint32_t scale_bytes, uint32_t doorkeeper) {
    if (ple_slru_exact_bytes(64ULL, scale_bytes, doorkeeper) > budget_bytes) {
        uint64_t r;
        for (r = 64ULL; r >= 4ULL; r--) {
            if (ple_slru_exact_bytes(r, scale_bytes, doorkeeper) <= budget_bytes) {
                return r;
            }
        }
        return 4ULL;
    }
    uint64_t lo = 1ULL;
    uint64_t hi = budget_bytes / (uint64_t)(280u + scale_bytes) / 64ULL;
    uint64_t best = 64ULL;
    while (lo <= hi) {
        uint64_t mid = lo + ((hi - lo) >> 1u);
        uint64_t cand = mid * 64ULL;
        if (ple_slru_exact_bytes(cand, scale_bytes, doorkeeper) <= budget_bytes) {
            best = cand;
            lo = mid + 1ULL;
        } else {
            hi = mid - 1ULL;
        }
    }
    return best;
}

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

static inline void ple_qos_try_init(ple_plan_t *reader) {
    reader->qos_lib = NULL;
    reader->qos_handle = NULL;
    reader->qos_active_ops = 0u;
    reader->qos_enter = NULL;
    reader->qos_exit = NULL;
    reader->qos_close = NULL;
    if (!ple_env_flag_on("SPARK_V080_NVME_QOS", false)) return;
    char qos_path_buf[1024];
    const char *explicit_qp = getenv("SPARK_V080_NVME_QOS_PATH");
    const char *ring_p = getenv("SPARK_KV_NVME_RING_PATH");
    if (!ring_p || !*ring_p) ring_p = getenv("SPARK_NVME_KV_RING_PATH");
    if (!ring_p || !*ring_p) ring_p = getenv("SPARK_KV_NVME_PATH");
    const char *qos_path = NULL;
    if (explicit_qp && *explicit_qp) {
        qos_path = explicit_qp;
    } else if (ring_p && *ring_p) {
        size_t rlen = strlen(ring_p);
        if (rlen + 5u < sizeof(qos_path_buf)) {
            memcpy(qos_path_buf, ring_p, rlen);
            memcpy(qos_path_buf + rlen, ".qos", 5u);
            qos_path = qos_path_buf;
        }
    }
    if (!qos_path || !*qos_path) return;
    const char *env_kv_lib = getenv("DS41_KV_NVME_LIB");
    const char *kv_cands[5] = {
        env_kv_lib,
        "/opt/deepseek-v41-1214/csrc/build/libkv_nvme_store.so",
        "/opt/deepseek-v41-1214/csrc/libkv_nvme_store.so",
        "/usr/local/lib/libkv_nvme_store.so",
        "libkv_nvme_store.so"
    };
    void *qlib = NULL;
    for (size_t idx = 0; idx < 5u; idx++) {
        if (!kv_cands[idx] || !*kv_cands[idx]) continue;
        qlib = dlopen(kv_cands[idx], RTLD_LAZY | RTLD_LOCAL);
        if (qlib) break;
    }
    if (!qlib) return;
    union { void *obj; ple_qos_open_fn fn; } u_qopen;
    union { void *obj; ple_qos_close_fn fn; } u_qclose;
    union { void *obj; ple_qos_enter_fn fn; } u_qenter;
    union { void *obj; ple_qos_exit_fn fn; } u_qexit;
    u_qopen.obj = dlsym(qlib, "ds41_nvme_qos_open");
    u_qclose.obj = dlsym(qlib, "ds41_nvme_qos_close");
    u_qenter.obj = dlsym(qlib, "ds41_nvme_qos_enter");
    u_qexit.obj = dlsym(qlib, "ds41_nvme_qos_exit");
    if (!u_qopen.fn || !u_qclose.fn || !u_qenter.fn || !u_qexit.fn) {
        dlclose(qlib);
        return;
    }
    uint32_t lease_ms = 2000u;
    const char *env_lm = getenv("SPARK_V080_NVME_QOS_LEASE_MS");
    if (env_lm && *env_lm) {
        long parsed_lm = strtol(env_lm, NULL, 10);
        if (parsed_lm >= 50L && parsed_lm <= 60000L) lease_ms = (uint32_t)parsed_lm;
    }
    void *qh = u_qopen.fn(qos_path, 0u /* Tier 0 Critical Read */, lease_ms);
    if (!qh) {
        dlclose(qlib);
        return;
    }
    reader->qos_lib = qlib;
    reader->qos_handle = qh;
    reader->qos_enter = u_qenter.fn;
    reader->qos_exit = u_qexit.fn;
    reader->qos_close = u_qclose.fn;
}

static inline void ple_qos_mark_miss_enter(ple_plan_t *reader) {
    if (reader->qos_handle != NULL && reader->qos_enter != NULL) {
        if (reader->qos_active_ops == 0u) {
            if (reader->qos_enter(reader->qos_handle, 1u) > 0) {
                reader->qos_active_ops = 1u;
            }
        }
    }
}

static inline void ple_qos_mark_commit_exit(ple_plan_t *reader) {
    if (reader->qos_handle != NULL && reader->qos_exit != NULL &&
        reader->qos_active_ops > 0u) {
        reader->qos_exit(reader->qos_handle, reader->qos_active_ops);
        reader->qos_active_ops = 0u;
    }
}

static inline void ple_slru_try_init(ple_plan_t *reader) {
    ple_qos_try_init(reader);
    reader->slru_v070_rightsize = ple_env_flag_on("SPARK_V070_ENGRAM_RIGHTSIZE", false);
    reader->slru_v071_exact_budget = ple_env_flag_on("SPARK_V071_SLRU_EXACT_BUDGET", false);
    reader->slru_omit_scales = false;
    reader->slru_skew_bypasses = 0u;
    reader->slru_budget_bytes = 0u;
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
    uint64_t per_table_bytes = (uint64_t)(per_table_mib * 1048576.0);
    reader->slru_budget_bytes = per_table_bytes;
    uint64_t legacy_cap_rows = (uint64_t)((per_table_mib * 1048576.0) / 321.0);
    legacy_cap_rows = (legacy_cap_rows / 64u) * 64u;
    if (legacy_cap_rows < 1024u) legacy_cap_rows = 1024u;

    float prot_frac = 0.75f;
    const char *env_pf = getenv("SPARK_ENGRAM_SLRU_PROTECTED_FRAC");
    if (env_pf && *env_pf) {
        float parsed = strtof(env_pf, NULL);
        if (parsed >= 0.10f && parsed <= 0.90f) prot_frac = parsed;
    }
    uint32_t doorkeeper = ple_env_flag_on("SPARK_ENGRAM_SLRU_DOORKEEPER", true) ? 1u : 0u;

    bool want_omit_scales = false;
#if PLE_SLRU_HAS_PINNED_SCALES
    if (reader->slru_v070_rightsize && !ple_slru_is_packed(reader) && reader->pin_scales &&
        !ple_env_nonempty("SPARK_DS41F_ENGRAM_PACKED_DIR")) {
        want_omit_scales = true;
    }
#endif

    void *cache = NULL;
    bool omitted = false;
    uint64_t exact_omit_max = ple_slru_exact_max_rows(per_table_bytes, 0u, doorkeeper);
    uint64_t exact_norm_max = ple_slru_exact_max_rows(per_table_bytes, 8u, doorkeeper);
    uint64_t cap_rows = legacy_cap_rows <= exact_norm_max ? legacy_cap_rows : exact_norm_max;
    if (want_omit_scales && u_create_v2.fn != NULL) {
        uint64_t v2_rows = reader->slru_v071_exact_budget
                               ? exact_omit_max
                               : (legacy_cap_rows <= exact_omit_max ? legacy_cap_rows : exact_omit_max);
        ple_slru_cfg_v2_t cfg2;
        cfg2.capacity_rows = v2_rows;
        cfg2.num_shards = 1u;
        cfg2.protected_fraction = prot_frac;
        cfg2.prefill_doorkeeper = doorkeeper;
        cfg2.omit_scales_slab = 1u;
        cfg2.flags = 0u;
        cache = u_create_v2.fn(&cfg2);
        if (cache != NULL) {
            omitted = true;
            cap_rows = v2_rows;
        }
    }
    if (cache == NULL) {
        uint64_t v1_rows = reader->slru_v071_exact_budget
                               ? exact_norm_max
                               : (legacy_cap_rows <= exact_norm_max ? legacy_cap_rows : exact_norm_max);
        ple_slru_cfg_t cfg;
        cfg.capacity_rows = v1_rows;
        /* Single io_uring worker thread per Engram table: num_shards=1 gives ~19.6 ns/row. */
        cfg.num_shards = 1u;
        cfg.protected_fraction = prot_frac;
        cfg.prefill_doorkeeper = doorkeeper;
        cache = u_create.fn(&cfg);
        if (cache != NULL) {
            cap_rows = v1_rows;
        }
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
    if (ple_slru_is_packed(reader) && reader->slru_omit_scales) {
        /* Unconditional P0 invariant (#528 / #521): packed 264-v1 tables set
         * reader->packed = true, reader->weight_bytes = 264, reader->scale_bytes = 0
         * and have NO pinned_scales plane, so SLRU MUST never omit scales!
         * Destroy the omitted-scale slab FIRST (zero dual-32MiB peak) and recreate
         * with full 8B scale storage (101,440 rows at 32 MiB/table). */
        if (reader->slru_cache != NULL && reader->slru_destroy != NULL) {
            reader->slru_destroy(reader->slru_cache);
        }
        reader->slru_cache = NULL;
        reader->slru_omit_scales = false;
        if (reader->slru_create_v1 != NULL) {
            uint64_t packed_rows = reader->slru_cap_rows;
            if (reader->slru_budget_bytes > 0u) {
                uint64_t exact_packed_max = ple_slru_exact_max_rows(
                    reader->slru_budget_bytes, 8u, reader->slru_doorkeeper);
                if (reader->slru_v071_exact_budget || packed_rows > exact_packed_max) {
                    packed_rows = exact_packed_max;
                }
            }
            ple_slru_cfg_t cfg;
            cfg.capacity_rows = packed_rows;
            cfg.num_shards = 1u;
            cfg.protected_fraction = reader->slru_prot_frac;
            cfg.prefill_doorkeeper = reader->slru_doorkeeper;
            void *with_scales = reader->slru_create_v1(&cfg);
            if (with_scales != NULL) {
                reader->slru_cache = with_scales;
                reader->slru_cap_rows = packed_rows;
            }
        }
    }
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
    ple_qos_mark_commit_exit(reader);
    if (reader->qos_handle && reader->qos_close) {
        reader->qos_close(reader->qos_handle);
        reader->qos_handle = NULL;
    }
    if (reader->qos_lib) {
        dlclose(reader->qos_lib);
        reader->qos_lib = NULL;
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
    ple_qos_mark_commit_exit(reader);
    if (!reader->miss_count) return;
    const char *w_base = reader->miss_src_weights;
    const char *s_base = reader->miss_src_scales;
    bool is_prefill = reader->miss_is_prefill;
    if (reader->slru_cache) {
        if (ple_slru_is_packed(reader) && reader->slru_omit_scales) {
            /* Fail-closed P0 guard (#528): packed tables MUST never admit without scales. */
            reader->miss_count = 0;
            reader->has_staged_misses = false;
            return;
        }
        const uint8_t *scat_s = reader->slru_omit_scales ? NULL : (const uint8_t *)s_base;
        const uint8_t *batch_s = reader->slru_omit_scales ? NULL : (const uint8_t *)reader->miss_scales;
        if (w_base) {
            if (!ple_slru_is_packed(reader) || scat_s != NULL) {
                (void)reader->slru_insert_scat(
                    reader->slru_cache, 0u, (uint32_t)reader->miss_count,
                    reader->miss_lookups, reader->miss_ids,
                    (const uint8_t *)w_base, scat_s,
                    is_prefill ? 1 : 0);
            }
        } else {
            for (size_t j = 0; j < reader->job_count; j++) {
                ple_stash_job(reader, j);
            }
            if (reader->has_staged_misses && (!ple_slru_is_packed(reader) || batch_s != NULL)) {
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
    const bool slru_has_scales = (reader->scale_bytes == 8u) || ple_slru_is_packed(reader);
    bool use_slru = reader->slru_cache != NULL && (count <= reader->max_lookups || dst_is_cached);
    bool use_cache = !use_slru && reader->cache_sets > 0 && (count <= reader->max_lookups || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_slru || use_cache;
    bool slru_batched = false;
    if (use_slru && count > 0u && count <= reader->miss_cap &&
        ids != NULL &&
        (((uintptr_t)ids & (PLE_SLRU_ALIGNOF_I64 - 1u)) == 0u) &&
        (reader->weight_bytes == 256u || ple_slru_is_packed(reader)) &&
        (reader->scale_bytes == 0u || reader->scale_bytes == 8u) &&
        reader->slru_miss_idx != NULL && reader->slru_hit_flags != NULL) {
        uint32_t slru_batch_misses = 0u;
        uint8_t *s_batch_dst =
            (!reader->slru_omit_scales && dst_scales != NULL && slru_has_scales)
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
    const bool slru_has_scales = (reader->scale_bytes == 8u) || ple_slru_is_packed(reader);
    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;
    bool use_slru = reader->slru_cache != NULL && (count <= count_limit || dst_is_cached);
    bool use_cache = !use_slru && reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_slru || use_cache;
    bool slru_batched = false;
    if (use_slru && ids_compact && count > 0u && count <= reader->miss_cap &&
        ids != NULL &&
        (((uintptr_t)ids & (PLE_SLRU_ALIGNOF_I64 - 1u)) == 0u) &&
        (reader->weight_bytes == 256u || ple_slru_is_packed(reader)) &&
        (reader->scale_bytes == 0u || reader->scale_bytes == 8u) &&
        reader->slru_miss_idx != NULL && reader->slru_hit_flags != NULL) {
        uint32_t slru_batch_misses = 0u;
        uint8_t *s_batch_dst =
            (!reader->slru_omit_scales && dst_scales != NULL && slru_has_scales)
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
#if PLE_SLRU_HAS_COL_TO_SLOT
    else if (use_slru && !ids_compact && count > 0u && ids != NULL &&
             (reader->weight_bytes == 256u || ple_slru_is_packed(reader)) &&
             (reader->scale_bytes == 0u || reader->scale_bytes == 8u) &&
             reader->slru_miss_idx != NULL && reader->slru_hit_flags != NULL &&
             reader->owned_cols > 0u) {
        size_t max_est_owned = ((count - 1u) / PLE_COLUMNS + 1u) * (size_t)reader->owned_cols;
        if (max_est_owned > 0u && max_est_owned <= 1536u && max_est_owned <= reader->miss_cap) {
            int64_t slru_compact_ids[1536];
            unsigned b_col = 0u;
            size_t b_slots = 0u;
            for (size_t bi = 0u; bi < count; bi++) {
                unsigned c = b_col;
                if (++b_col == PLE_COLUMNS) b_col = 0u;
                if (reader->col_to_slot[c] < 0) continue;
                int64_t bid;
                memcpy(&bid, ids + bi * sizeof(bid), sizeof(bid));
                if (bid < reader->tp_start || bid >= reader->tp_end ||
                    (reader->has_col_map && (bid < reader->col_start[c] || bid >= reader->col_end[c]))) {
                    bid = -1;
                }
                slru_compact_ids[b_slots++] = bid;
            }
            if (b_slots > 0u && b_slots <= reader->miss_cap) {
                uint32_t slru_batch_misses = 0u;
                uint8_t *s_batch_dst =
                    (!reader->slru_omit_scales && dst_scales != NULL && slru_has_scales)
                        ? (uint8_t *)dst_scales
                        : NULL;
                memset(reader->slru_hit_flags, 1, b_slots);
                if (reader->slru_lookup(
                        reader->slru_cache, 0u, (uint32_t)b_slots,
                        slru_compact_ids,
                        (uint8_t *)dst_weights, s_batch_dst,
                        reader->slru_miss_idx, NULL, &slru_batch_misses) == 0) {
                    for (uint32_t k = 0u; k < slru_batch_misses; k++) {
                        uint32_t mi = reader->slru_miss_idx[k];
                        if (mi < b_slots) reader->slru_hit_flags[mi] = 0u;
                    }
                    slru_batched = true;
                }
            }
        }
    }
#endif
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
                uint8_t *s_dst = (!reader->slru_omit_scales && dst_scales != NULL && slru_has_scales)
                                     ? (uint8_t *)(dst_scales + {idx_expr} * 8u)
                                     : NULL;
                slru_is_hit = (reader->slru_lookup(
                        reader->slru_cache, 0u, 1u, &id, w_dst, s_dst,
                        NULL, NULL, &slru_misses) == 0 && slru_misses == 0u);
            }}
            if (slru_is_hit && reader->slru_omit_scales &&
                dst_scales != NULL && slru_has_scales) {{
                bool slru_scales_restored = false;
#if PLE_SLRU_HAS_PINNED_SCALES
                if (!ple_slru_is_packed(reader) && reader->scale_bytes > 0u) {{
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
            ple_qos_mark_miss_enter(reader);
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


def unpatch_legacy_row_plan_source(src: str) -> str:
    """Deterministically unpatch a v0.6.2/v0.7.0 ``SPARK_DS41_SLRU_PATCHED`` ``_row_plan.h`` back to pristine source.

    Fails closed with ``ValueError`` if any legacy hunk cannot be cleanly removed or if any
    residual SLRU patch token remains (#538 P0-8 contract).
    """
    out = src

    # 1. Header include + typedef block (ends right after ple_slru_insert_scat_fn + optional ple_qos_*_fn)
    out, n1 = re.subn(
        r"#include <time\.h>\n#include <dlfcn\.h>\n.*?/\* SPARK_DS41_SLRU_PATCHED \*/.*?"
        r"typedef [^\n]*\(\*ple_slru_insert_scat_fn\)\([^;]*\);\n"
        r"(?:typedef [^\n]*\(\*ple_qos_[a-z_]+_fn\)\([^;]*\);\n)*",
        _HEADER_ANCHOR,
        out,
        count=1,
        flags=re.S,
    )
    if n1 != 1:
        raise ValueError("Cannot unpatch obsolete _row_plan.h header block; restore pristine _row_plan.h")

    # 2. ple_plan_t struct extension + injected ple_slru_* / ple_qos_* helpers
    if "ple_slru_ensure_packed_compat(" in out:
        out, n2 = re.subn(
            r"    uint64_t cache_hits, cache_misses;\n"
            r"    (?:uint64_t slru_skew_bypasses;|uint32_t \*slru_miss_idx;|void \*slru_lib;).*?"
            r"static inline void ple_slru_ensure_packed_compat\(ple_plan_t \*reader\) \{\n"
            r".*?\n\}\n",
            _STRUCT_ANCHOR,
            out,
            count=1,
            flags=re.S,
        )
    else:
        out, n2 = re.subn(
            r"    uint64_t cache_hits, cache_misses;\n"
            r"    (?:uint64_t slru_skew_bypasses;|uint32_t \*slru_miss_idx;|void \*slru_lib;).*?"
            r"static inline void ple_slru_try_init\(ple_plan_t \*reader\) \{\n"
            r".*?\n    reader->slru_destroy = u_destroy\.fn;\n\}\n",
            _STRUCT_ANCHOR,
            out,
            count=1,
            flags=re.S,
        )
    if n2 != 1:
        raise ValueError("Cannot unpatch obsolete _row_plan.h struct/init helpers; restore pristine _row_plan.h")

    # 3. ple_plan_release cleanup tail (ends at qos_lib if present, else slru_lib)
    if "if (reader->qos_lib)" in out:
        out, n3 = re.subn(
            r"    free\(reader->miss_scales\);\n"
            r"    free\(reader->slru_miss_idx\);.*?"
            r"    if \(reader->qos_lib\) \{\n"
            r"        dlclose\(reader->qos_lib\);\n"
            r"        reader->qos_lib = NULL;\n"
            r"    \}\n"
            r"\}\n",
            _RELEASE_ANCHOR,
            out,
            count=1,
            flags=re.S,
        )
    else:
        out, n3 = re.subn(
            r"    free\(reader->miss_scales\);\n"
            r"    free\(reader->slru_miss_idx\);.*?"
            r"    if \(reader->slru_lib\) \{\n"
            r"        dlclose\(reader->slru_lib\);\n"
            r"        reader->slru_lib = NULL;\n"
            r"    \}\n"
            r"\}\n",
            _RELEASE_ANCHOR,
            out,
            count=1,
            flags=re.S,
        )
    if n3 != 1:
        raise ValueError("Cannot unpatch obsolete _row_plan.h ple_plan_release block; restore pristine _row_plan.h")

    # 4. ple_plan_init SLRU allocation block
    out, n4 = re.subn(
        r"    ple_slru_try_init\(reader\);\n"
        r".*?"
        r"    if \(cache_rows > 0\) \{\n"
        r"(?:        reader->miss_cap = [^\n]+;\n(?:\s+\? [^\n]+\n\s+: [^\n]+;\n)?)?",
        _INIT_ANCHOR,
        out,
        count=1,
        flags=re.S,
    )
    if n4 != 1:
        raise ValueError("Cannot unpatch obsolete _row_plan.h ple_plan_init block; restore pristine _row_plan.h")

    # 5. ple_cache_commit SLRU commit block
    out, n5 = re.subn(
        r"static inline void ple_cache_commit\(ple_plan_t \*reader\) \{\n"
        r"(?:    ple_qos_mark_commit_exit\(reader\);\n)?"
        r"    if \(!reader->miss_count\) return;\n"
        r"    const char \*w_base = reader->miss_src_weights;\n"
        r"    const char \*s_base = reader->miss_src_scales;\n"
        r"    bool is_prefill = reader->miss_is_prefill;\n"
        r"    if \(reader->slru_cache\) \{.*?"
        r"        reader->miss_count = 0;\n"
        r"        reader->has_staged_misses = false;\n"
        r"        return;\n"
        r"    \}\n",
        _COMMIT_ANCHOR,
        out,
        count=1,
        flags=re.S,
    )
    if n5 != 1:
        raise ValueError("Cannot unpatch obsolete _row_plan.h ple_cache_commit block; restore pristine _row_plan.h")

    # 6. ple_plan flags + batched lookup block (1221 vs 1209)
    if "size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;" in out:
        out, n6 = re.subn(
            r"(?:    ple_slru_ensure_packed_compat\(reader\);\n)?"
            r"(?:    const bool slru_has_scales = [^\n]+;\n)?"
            r"    size_t count_limit = ids_compact \? reader->max_owned_lookups : reader->max_lookups;\n"
            r"    bool use_slru = .*?"
            r"            slru_batched = true;\n"
            r"        \}\n"
            r"    \}\n"
            r"(?:#if PLE_SLRU_HAS_COL_TO_SLOT\n.*?#endif\n)?",
            _PLAN_USE_ANCHOR_1221,
            out,
            count=1,
            flags=re.S,
        )
    else:
        out, n6 = re.subn(
            r"(?:    ple_slru_ensure_packed_compat\(reader\);\n)?"
            r"(?:    const bool slru_has_scales = [^\n]+;\n)?"
            r"    bool use_slru = reader->slru_cache != NULL.*?"
            r"            slru_batched = true;\n"
            r"        \}\n"
            r"    \}\n",
            _PLAN_USE_ANCHOR,
            out,
            count=1,
            flags=re.S,
        )
    if n6 != 1:
        raise ValueError("Cannot unpatch obsolete _row_plan.h ple_plan flags block; restore pristine _row_plan.h")

    # 7. ple_plan per-slot lookup block
    out, n7 = re.subn(
        r"        uint32_t frag_miss = PLE_NO_MISS;\n"
        r"        if \(use_slru\) \{.*?"
        r"        \} else if \(use_cache\) \{\n",
        _PLAN_LOOKUP_ANCHOR,
        out,
        count=1,
        flags=re.S,
    )
    if n7 != 1:
        raise ValueError("Cannot unpatch obsolete _row_plan.h ple_plan lookup block; restore pristine _row_plan.h")

    for forbidden in (PATCH_MARKER, "slru_cache", "ple_slru_", "slru_omit_scales", "ple_qos_"):
        if forbidden in out:
            raise ValueError(
                f"Residual token {forbidden!r} remained after unpatching obsolete _row_plan.h"
            )
    return out


def is_v080_packed_scales_patched(src: str) -> bool:
    """Return True iff ``src`` carries the complete v0.8.0 ``#528`` packed-scale SLRU patch."""
    return (
        PACKED_SCALES_V080_MARKER in src
        and "slru_has_scales" in src
        and "ple_slru_is_packed" in src
    )


def patch_row_plan_source(src: str) -> str:
    """Return patched ``_row_plan.h`` source wiring ``libengram_lru_cache.so`` + ``#528`` packed scales.

    Supports both spark-ds41f-1209 (flat lookup index ``i`` and ``max_lookups``)
    and spark-ds41f-1221+ (column-owned compact index ``slot`` and ``count_limit``).
    Deterministically upgrades obsolete v0.6.2/v0.7.0 ``SPARK_DS41_SLRU_PATCHED`` inputs
    to ``PLE_SLRU_PACKED_SCALES_V080``, failing closed if the input is corrupted (#538 P0-8).
    """
    if PACKED_SCALES_V080_MARKER in src:
        if not is_v080_packed_scales_patched(src):
            raise ValueError(
                "Corrupted _row_plan.h: PLE_SLRU_PACKED_SCALES_V080 marker present without slru_has_scales"
            )
        return src
    if PATCH_MARKER in src or "ple_slru_try_init" in src:
        src = unpatch_legacy_row_plan_source(src)
    is_1221_compact = _PLAN_USE_ANCHOR_1221 in src
    has_packed = (
        "bool packed" in src
        or "->packed" in src
        or "PLE_PACKED_ROW_BYTES" in src
    )
    has_pinned_scales = (
        "pinned_scales" in src
        and "fast_shard0" in src
        and "phys_id" in src
        and "ple_source_compare" in src
    )
    has_col_to_slot = (
        is_1221_compact
        and "col_to_slot" in src
        and "owned_cols" in src
        and "tp_start" in src
        and "tp_end" in src
        and "has_col_map" in src
        and "col_start" in src
        and "col_end" in src
        and "PLE_COLUMNS" in src
    )
    header_insert = _HEADER_INSERT_TEMPLATE.format(
        has_compact_slots=1 if is_1221_compact else 0,
        has_packed=1 if has_packed else 0,
        has_pinned_scales=1 if has_pinned_scales else 0,
        has_col_to_slot=1 if has_col_to_slot else 0,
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
    """Idempotently patch (or upgrade v0.6.2/v0.7.0 -> v0.8.0 `#528`) ``_row_plan.h`` on disk."""
    target = Path(path)
    orig = target.read_text(encoding="utf-8")
    if PACKED_SCALES_V080_MARKER in orig:
        if not is_v080_packed_scales_patched(orig):
            raise ValueError(
                f"Corrupted {target}: {PACKED_SCALES_V080_MARKER} present without slru_has_scales"
            )
        return False
    patched = patch_row_plan_source(orig)
    if not is_v080_packed_scales_patched(patched):
        raise RuntimeError(f"Failed to verify {PACKED_SCALES_V080_MARKER} in {target}")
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
