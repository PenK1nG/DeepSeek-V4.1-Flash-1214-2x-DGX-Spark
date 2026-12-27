# SPDX-License-Identifier: Apache-2.0
"""Offline & native C99/C++17 verification suite for v0.7.1 + v0.8.0 KV/Memory Track (#521/#525).

Covers every locked Codex Astra 6.3 XHigh contract under both normal Python and
strict pure-stdlib CPU CI (`sys.modules["numpy"] = None; sys.modules["torch"] = None`):
  1. All new `SPARK_V071_*` & `SPARK_V080_*` flags default strictly to `0`; zero eager
     `numpy`/`torch` imports; zero import-time background threads.
  2. `KV1` Chained 64-bit BLAKE2b LPM Prefix Router (`scripts/prefix_router.py`):
     `<= 24` hierarchical checkpoints, `< 4 MiB` (`2.00 MiB` exact) 65,536-entry packed
     2-tier directory, zero Turn-1 system-prompt hotspot collapse, Turn-2+ deep-prefix
     stickiness, prompt-refactor immunity, canonical `tools[]` sorting, UMA/thermal/bypass
     TTFT cost model, and exact-once `RouteReservation` release.
  3. `KV1` Prompt-Agnostic 4-Lane Gateway (`scripts/api_gateway_v071.py`):
     complete removal of short-request & workload-name heuristics, explicit `-10/0/+5/+10`
     priority mapping, `Authorization` & `X-Session-Id` propagation, stateless per-request
     `503` overflow + recovery, and zero-buffer SSE streaming.
  4. `KV1` Exact Engram SLRU Byte-Budget Math (`patches/spark_ds41_trellismx/engram_slru_patch.py`
     + `csrc/engram_lru_cache.cpp`): `32 MiB/table` -> exact `104,384` omitted-scale rows
     (`33,552,896 B`) / `101,440` normal rows (`33,539,840 B`), destroy-before-recreate on
     packed fallback (`0` simultaneous dual-slab allocation), and missing-scale miss downgrade.
  5. `KV2` High-Throughput `kvpeer_v080` (`csrc/kv_nvme_store.cpp` + `scripts/kvpeer_v080.py`
     + `patches/spark_ds41_trellismx/nvme_kv_connector.py`): `6.00 MiB` (`24 x 256 KiB`) slab,
     ARM64 `__crc32cd` negotiated `crc32c` + legacy `ieee` fallback, `MSG_ZEROCOPY`
     completion-lifetime fencing + `MAP_FIXED` physical-page detach on timeout, single-owner
     FD close, 4-stripe parallel `129 x 256 KiB` end-to-end streaming load, and `RssAnon < 25 MiB`.
  6. `KV3` Shared `<ring_path>.qos` 3-Tier Lock-Free NVMe I/O QoS (`csrc/kv_nvme_store.cpp`
     + `engram_slru_patch.py`): same-PIDns `0 ms` crashed-PID reclamation, cross-PIDns
     heartbeat-lease reclamation, Tier-0 Engram read pacing (`QD<=2` background KV writes),
     and hysteretic drained sub-wave step-up.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import importlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_csrc_built() -> Path:
    build_lib = REPO_ROOT / "csrc" / "build" / "libkv_nvme_store.so"
    engram_lib = REPO_ROOT / "csrc" / "build" / "libengram_lru_cache.so"
    if build_lib.is_file() and engram_lib.is_file():
        return build_lib
    subprocess.run(
        [
            "make",
            "-C",
            str(REPO_ROOT / "csrc"),
            "io-only",
            "CXXFLAGS=-O3 -std=c++17 -fPIC -Wall -Wextra -Werror -pthread",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return build_lib


class _CKvStreamV2Stats(ctypes.Structure):
    _fields_ = [
        ("requested_keys", ctypes.c_uint32),
        ("emitted_keys", ctypes.c_uint32),
        ("found_blocks", ctypes.c_uint32),
        ("missing_blocks", ctypes.c_uint32),
        ("crc_failures", ctypes.c_uint32),
        ("truncated_by_budget", ctypes.c_uint32),
        ("payload_bytes_sent", ctypes.c_uint64),
        ("wire_bytes_sent", ctypes.c_uint64),
        ("uring_waves", ctypes.c_uint32),
        ("sync_pread_fallbacks", ctypes.c_uint32),
        ("zc_sends", ctypes.c_uint32),
        ("zc_completions", ctypes.c_uint32),
        ("zc_copy_fallbacks", ctypes.c_uint32),
        ("zc_detached_slots", ctypes.c_uint32),
        ("crc32c_wire_active", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _CKvRecvItem(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_uint8 * 32),
        ("dst_ptr", ctypes.c_uint64),
        ("dst_cap", ctypes.c_uint32),
        ("actual_len", ctypes.c_uint32),
        ("found", ctypes.c_uint8),
        ("verified", ctypes.c_uint8),
        ("crc_error", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
    ]


class _CNvmeQosStats(ctypes.Structure):
    _fields_ = [
        ("active_slots", ctypes.c_uint32),
        ("tier0_inflight_ops", ctypes.c_uint32),
        ("tier1_inflight_ops", ctypes.c_uint32),
        ("tier2_inflight_ops", ctypes.c_uint32),
        ("recommended_write_qd", ctypes.c_uint32),
        ("last_tier2_write_qd", ctypes.c_uint32),
        ("stale_reclaims_total", ctypes.c_uint64),
        ("tier2_throttled_waves", ctypes.c_uint64),
    ]


class TestV080KVMemoryTrack(unittest.TestCase):
    def test_01_all_v071_v080_flags_default_zero_and_pure_stdlib_imports(self) -> None:
        """[R] All v0.7.1/v0.8.0 KV flags default to 0; stdlib-only imports; 0 import threads."""
        flag_names = (
            "SPARK_V071_PREFIX_ROUTER",
            "SPARK_V071_SLRU_EXACT_BUDGET",
            "SPARK_V080_KVPEER_V2",
            "SPARK_V080_KV_ZEROCOPY",
            "SPARK_V080_NVME_QOS",
            "SPARK_V080_KVPEER_STRIPES",
        )
        clean_env = {k: v for k, v in os.environ.items() if k not in flag_names}
        target_mods = (
            "scripts.prefix_router",
            "scripts.api_gateway_v071",
            "scripts.kvpeer_v080",
            "patches.spark_ds41_trellismx.engram_slru_patch",
            "patches.spark_ds41_trellismx.nvme_kv_connector",
            "patches.spark_ds41_trellismx.kv_prewarm_hook",
        )
        saved_mods = {m: sys.modules.get(m) for m in target_mods}
        saved_np = sys.modules.get("numpy", "__absent__")
        saved_th = sys.modules.get("torch", "__absent__")

        try:
            with mock.patch.dict(os.environ, clean_env, clear=True):
                for m in target_mods:
                    sys.modules.pop(m, None)
                sys.modules["numpy"] = None  # type: ignore[assignment]
                sys.modules["torch"] = None  # type: ignore[assignment]

                threads_before = threading.active_count()
                pr = importlib.import_module("scripts.prefix_router")
                gw = importlib.import_module("scripts.api_gateway_v071")
                kp = importlib.import_module("scripts.kvpeer_v080")
                slru = importlib.import_module("patches.spark_ds41_trellismx.engram_slru_patch")
                nvc = importlib.import_module("patches.spark_ds41_trellismx.nvme_kv_connector")
                importlib.import_module("patches.spark_ds41_trellismx.kv_prewarm_hook")
                threads_after = threading.active_count()

                self.assertEqual(threads_after, threads_before)
                self.assertFalse(pr.is_v071_prefix_router_enabled())
                self.assertFalse(slru.is_v071_slru_exact_budget_enabled())
                self.assertFalse(slru.is_v080_nvme_qos_enabled())
                self.assertFalse(kp.is_v080_kvpeer_v2_enabled())
                self.assertFalse(kp.is_v080_kv_zerocopy_enabled())
                self.assertFalse(kp.is_v080_nvme_qos_enabled())
                self.assertFalse(nvc.is_v080_kvpeer_v2_enabled())
                self.assertFalse(nvc.is_v080_kv_zerocopy_enabled())
                self.assertFalse(nvc.is_v080_nvme_qos_enabled())
                self.assertEqual(nvc.get_v080_kvpeer_stripes(), 1)
                self.assertEqual(gw.GATEWAY_VERSION, "v0.7.1")
        finally:
            if saved_np == "__absent__":
                sys.modules.pop("numpy", None)
            else:
                sys.modules["numpy"] = saved_np  # type: ignore[assignment]
            if saved_th == "__absent__":
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = saved_th  # type: ignore[assignment]
            for m, orig in saved_mods.items():
                if orig is None:
                    sys.modules.pop(m, None)
                else:
                    sys.modules[m] = orig
                    if "." in m:
                        pkg_name, attr_name = m.rsplit(".", 1)
                        pkg_obj = sys.modules.get(pkg_name)
                        if pkg_obj is not None:
                            setattr(pkg_obj, attr_name, orig)

    def test_02_kv1_chained_blake2b_lpm_zero_hotspot_refactor_immunity_and_packed_2mib_dir(
        self,
    ) -> None:
        """[R] KV1 LPM router: <=24 checkpoints, 2.00 MiB packed 65,536-entry dir, 0 Turn-1 hotspot."""
        from scripts.prefix_router import (
            MAX_HIERARCHICAL_CHECKPOINTS,
            PACKED_DIR_TOTAL_ENTRIES,
            PackedPrefixDirectory,
            PrefixAffinityRouter,
            extract_chained_prefix_checkpoints,
            parse_backend_urls,
        )

        pdir = PackedPrefixDirectory()
        self.assertEqual(pdir.max_entries, PACKED_DIR_TOTAL_ENTRIES)
        self.assertEqual(pdir.max_entries, 65_536)
        self.assertEqual(pdir.arena_bytes, 2 * 1024 * 1024)
        self.assertLess(pdir.arena_bytes, 4 * 1024 * 1024)

        # 1. 500K-token (~2.0 MiB) prompt caps strictly at <= 24 hierarchical checkpoints
        huge_body = {
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [
                {"role": "system", "content": "SYS_HEAD_" * 2048},
                {"role": "user", "content": "REPO_CTX_" * 220_000},
            ],
        }
        huge_plan = extract_chained_prefix_checkpoints(
            {"Authorization": "Bearer tenant-a"}, huge_body
        )
        self.assertLessEqual(len(huge_plan.checkpoints), MAX_HIERARCHICAL_CHECKPOINTS)
        self.assertEqual(len(huge_plan.checkpoints), 24)

        # 2. Order-preserving tools[] & schema fingerprint (#546 P1-12) + tenant isolation + prompt-refactor sensitivity
        tools_order_1 = [
            {"type": "function", "function": {"name": "write_f", "parameters": {"z": 1, "a": 2}}},
            {"type": "function", "function": {"name": "read_f", "parameters": {"k": 9, "b": 3}}},
        ]
        tools_order_2 = [
            {"type": "function", "function": {"parameters": {"b": 3, "k": 9}, "name": "read_f"}},
            {"type": "function", "function": {"parameters": {"a": 2, "z": 1}, "name": "write_f"}},
        ]
        shared_sys = "SHARED_SYSTEM_PROMPT_V1_" * 600  # ~14.4 KiB (~3.6K tok)
        plan_t1 = extract_chained_prefix_checkpoints(
            {"Authorization": "Bearer tenant-a"},
            {"model": "m1", "tools": tools_order_1, "messages": [{"role": "system", "content": shared_sys}]},
        )
        plan_t1_same = extract_chained_prefix_checkpoints(
            {"Authorization": "Bearer tenant-a"},
            {"model": "m1", "tools": list(tools_order_1), "messages": [{"role": "system", "content": shared_sys}]},
        )
        plan_t2 = extract_chained_prefix_checkpoints(
            {"Authorization": "Bearer tenant-a"},
            {"model": "m1", "tools": tools_order_2, "messages": [{"role": "system", "content": shared_sys}]},
        )
        self.assertEqual(plan_t1.checkpoints, plan_t1_same.checkpoints)
        self.assertNotEqual(plan_t1.checkpoints, plan_t2.checkpoints)

        # Different tenant MUST NOT share prefix digests
        plan_other_tenant = extract_chained_prefix_checkpoints(
            {"Authorization": "Bearer tenant-b"},
            {"model": "m1", "tools": tools_order_1, "messages": [{"role": "system", "content": shared_sys}]},
        )
        self.assertNotEqual(plan_t1.checkpoints[0][0], plan_other_tenant.checkpoints[0][0])

        # Refactored system prompt shifts checkpoint 0 immediately on request 1
        plan_refactored = extract_chained_prefix_checkpoints(
            {"Authorization": "Bearer tenant-a"},
            {
                "model": "m1",
                "tools": tools_order_1,
                "messages": [{"role": "system", "content": "REFACTORED_SYSTEM_PROMPT_V2_" * 600}],
            },
        )
        self.assertNotEqual(plan_t1.checkpoints[0][0], plan_refactored.checkpoints[0][0])

        # 3. Zero Turn-1 System-Prompt Hotspot Collapse + Turn-2+ Deep-Prefix LPM Stickiness
        backends = parse_backend_urls(
            ["http://127.0.0.1:18001", "http://127.0.0.1:18002", "http://127.0.0.1:18003"]
        )
        for b in backends:
            b.record_dual_node_uma(3850.0, 3800.0)
        router = PrefixAffinityRouter(backends, enable_v071_lpm=True, max_inflight_skew=2)
        # Prewarm shared system prompt across ALL 3 backends (fanout=all equivalent)
        for b in backends:
            router.record_warm_plan(plan_t1, b)

        turn1_counts = {b.backend_id: 0 for b in backends}
        session_owners: dict[str, str] = {}
        for s_idx in range(60):
            sess_id = f"conv_session_{s_idx:03d}"
            t1_body = {
                "model": "m1",
                "tools": tools_order_1,
                "session": sess_id,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"Unique user task #{s_idx} " + ("x" * 200)},
                ],
            }
            p_turn1 = extract_chained_prefix_checkpoints(
                {"Authorization": "Bearer tenant-a", "X-Session-Id": sess_id}, t1_body
            )
            chosen_b, mode, _, _ = router.select_backend_lpm(p_turn1)
            self.assertEqual(mode, "affinity")
            turn1_counts[chosen_b.backend_id] += 1
            session_owners[sess_id] = chosen_b.backend_id

        # Every set must receive a healthy share (no 60/0/0 single-set hotspot!)
        for bid, cnt in turn1_counts.items():
            self.assertGreaterEqual(cnt, 10, f"Hotspot skew detected on {bid}: {turn1_counts}")
            self.assertLessEqual(cnt, 32, f"Hotspot skew detected on {bid}: {turn1_counts}")

        # Simulate Turn 1 completing with 32 KiB (~8K tok) assistant history on conv_session_007's owner
        owner_id = session_owners["conv_session_007"]
        owner_b = router.by_id[owner_id]
        turn1_completed_body = {
            "model": "m1",
            "tools": tools_order_1,
            "session": "conv_session_007",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "Unique user task #7 " + ("x" * 200)},
                {"role": "assistant", "content": "ASSISTANT_CODE_CONTEXT_" * 1600},
            ],
        }
        router.record_warm_plan(
            extract_chained_prefix_checkpoints(
                {"Authorization": "Bearer tenant-a"}, turn1_completed_body
            ),
            owner_b,
        )

        # Turn 2 (EVEN IF X-Session-Id is omitted — #514's 96% missing-session case!) MUST
        # route deterministically to `owner_b` via Longest-Prefix-Match when tool order matches!
        turn2_no_sess_body = {
            "model": "m1",
            "tools": tools_order_1,
            "messages": turn1_completed_body["messages"]
            + [{"role": "user", "content": "Follow-up turn 2 question"}],
        }
        p_turn2 = extract_chained_prefix_checkpoints(
            {"Authorization": "Bearer tenant-a"}, turn2_no_sess_body
        )
        chosen_t2, mode_t2, _, _ = router.select_backend_lpm(p_turn2)
        self.assertEqual(chosen_t2.backend_id, owner_id)
        self.assertEqual(mode_t2, "affinity")

        # 4. UMA ineligibility + bypass congestion overflow + exact-once RouteReservation release
        owner_b.record_dual_node_uma(3850.0, 1100.0)  # Worker < 1536 MiB floor -> ineligible!
        chosen_uma, _, _, _ = router.select_backend_lpm(p_turn2)
        self.assertNotEqual(chosen_uma.backend_id, owner_id)
        owner_b.record_dual_node_uma(3850.0, 3800.0)

        owner_b.scraped_running = 8.0
        owner_b.scraped_waiting = 4.0
        chosen_ov, mode_ov, est_unc, _ = router.select_backend_lpm(p_turn2)
        self.assertNotEqual(chosen_ov.backend_id, owner_id)
        self.assertEqual(mode_ov, "overflow")
        owner_b.scraped_running = 0.0
        owner_b.scraped_waiting = 0.0

        res = router.reserve_route(owner_b, est_unc, priority=-10)
        self.assertEqual(owner_b.inflight, 1)
        self.assertEqual(owner_b.control_inflight, 1)
        self.assertEqual(owner_b.pending_reserved_tokens, est_unc)
        self.assertTrue(res.release_once())
        self.assertFalse(res.release_once())  # Idempotent exact-once release!
        self.assertEqual(owner_b.inflight, 0)
        self.assertEqual(owner_b.control_inflight, 0)
        self.assertEqual(owner_b.pending_reserved_tokens, 0)

    def test_03_kv1_api_gateway_v071_zero_heuristics_4lane_isolation_auth_and_sse(self) -> None:
        """[R]/[S] api_gateway_v071 removes prompt/workload heuristics & passes loopback suite."""
        import scripts.api_gateway_v071 as gw

        self.assertFalse(hasattr(gw, "_estimate_prompt_tokens"))
        self.assertFalse(hasattr(gw, "_is_thinking_explicitly_disabled"))

        # Short non-thinking prompt without explicit priority MUST stay (0, 'foreground')
        self.assertEqual(
            gw.classify_request_priority(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking": {"type": "disabled"},
                    "max_tokens": 16,
                }
            ),
            (0, "foreground"),
        )
        # Legacy workload names without canonical lane/integer stay (0, 'foreground')
        for legacy_name in ("task.skill_pick", "task.skill_suggestion", "task.memory_extract"):
            self.assertEqual(
                gw.classify_request_priority({"metadata": {"task": legacy_name}}),
                (0, "foreground"),
            )

        self.assertEqual(gw.run_offline_self_test(), 0)

    def test_04_kv1_engram_slru_exact_104384_101440_c99_and_cpp_packed_fallback_no_double_alloc(
        self,
    ) -> None:
        """[C]/[R] Exact 32 MiB/table SLRU math (104,384 / 101,440) + destroy-first packed fallback."""
        from patches.spark_ds41_trellismx.engram_slru_patch import (
            compute_slru_exact_capacity_rows,
            compute_slru_exact_memory_bytes,
            patch_row_plan_source,
        )

        _ensure_csrc_built()
        engram_so = REPO_ROOT / "csrc" / "build" / "libengram_lru_cache.so"
        self.assertTrue(engram_so.is_file())

        budget_32m = 32 * 1024 * 1024  # 33,554,432 B
        rows_omit = compute_slru_exact_capacity_rows(
            budget_32m, omit_scales=True, prefill_doorkeeper=True
        )
        rows_norm = compute_slru_exact_capacity_rows(
            budget_32m, omit_scales=False, prefill_doorkeeper=True
        )
        self.assertEqual(rows_omit, 104_384)
        self.assertEqual(rows_norm, 101_440)
        self.assertEqual(
            compute_slru_exact_memory_bytes(rows_omit, omit_scales=True, prefill_doorkeeper=True),
            33_552_896,
        )
        self.assertGreater(
            compute_slru_exact_memory_bytes(
                rows_omit + 64, omit_scales=True, prefill_doorkeeper=True
            ),
            budget_32m,
        )
        self.assertEqual(
            compute_slru_exact_memory_bytes(rows_norm, omit_scales=False, prefill_doorkeeper=True),
            33_540_096,
        )
        self.assertGreater(
            compute_slru_exact_memory_bytes(
                rows_norm + 64, omit_scales=False, prefill_doorkeeper=True
            ),
            budget_32m,
        )

        cc_bin = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc_bin)
        assert cc_bin is not None

        with tempfile.TemporaryDirectory() as tmp:
            row_plan_1221 = """#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PLE_CACHE_MAX_LOOKUPS 16u
#define PLE_STEP_DEDUP_SLOTS 64u
#define PLE_NO_MISS 0xFFFFFFFFu

typedef struct { int64_t shard; bool scale; char *pinned_scales; } ple_source_t;
static inline int ple_source_compare(const void *lhs, const void *rhs) {
    const ple_source_t *a = (const ple_source_t *)lhs;
    const ple_source_t *b = (const ple_source_t *)rhs;
    if (a->shard != b->shard) return a->shard < b->shard ? -1 : 1;
    return (int)a->scale - (int)b->scale;
}
static inline size_t ple_cache_set_index(int64_t id, size_t mask) { return ((size_t)id) & mask; }

typedef struct {
    int64_t shard_rows;
    size_t max_lookups;
    size_t max_owned_lookups;
    size_t weight_bytes;
    size_t scale_bytes;
    bool packed;
    bool pin_scales;
    ple_source_t *sources;
    size_t source_count;
    size_t cache_sets;
    size_t cache_populated;
    size_t miss_count;
    size_t job_count;
    bool has_staged_misses;
    bool miss_is_prefill;
    const char *miss_src_weights;
    const char *miss_src_scales;
    char *miss_weights;
    char *miss_scales;
    uint32_t *miss_lookups;
    int64_t *miss_ids;
    uint64_t cache_hits, cache_misses;
} ple_plan_t;

static inline void ple_stash_job(ple_plan_t *r, size_t j) { (void)r; (void)j; }

int ple_plan_init(ple_plan_t *reader, size_t max_lookups, size_t cache_rows) {
    memset(reader, 0, sizeof(*reader));
    reader->max_lookups = max_lookups;
    reader->max_owned_lookups = max_lookups / 2u;
    reader->weight_bytes = 256u;
    reader->scale_bytes = 8u;
    reader->pin_scales = true;
    if (cache_rows > 0) {
        return 0;
    }
    return 0;
}

void ple_plan_release(ple_plan_t *reader) {
    free(reader->miss_weights);
    free(reader->miss_lookups);
    free(reader->miss_ids);
    free(reader->miss_scales);
}

static inline void ple_cache_commit(ple_plan_t *reader) {
    if (!reader->miss_count) return;
    const char *w_base = reader->miss_src_weights;
    const char *s_base = reader->miss_src_scales;
    bool is_prefill = reader->miss_is_prefill;
    (void)w_base; (void)s_base; (void)is_prefill;
    reader->miss_count = 0;
}

void ple_run_lookup(ple_plan_t *reader, const int64_t *ids, size_t count,
                    bool ids_compact, bool dst_is_cached,
                    char *dst_weights, char *dst_scales) {
    int64_t step_seen_id[PLE_STEP_DEDUP_SLOTS];
    for (size_t z = 0; z < PLE_STEP_DEDUP_SLOTS; z++) step_seen_id[z] = -1;
    bool fast_shard0 = (reader->source_count >= 2u);
    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;
    bool use_cache = reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_cache;
    (void)check_cache;
    for (size_t slot = 0; slot < count; slot++) {
        int64_t id = ids[slot];
        int64_t phys_id = id;
        uint32_t frag_miss = PLE_NO_MISS;
        if (use_cache) {
            (void)frag_miss;
        }
    }
}
"""
            patched_hdr = patch_row_plan_source(row_plan_1221)
            hdr_p = Path(tmp) / "_row_plan.h"
            hdr_p.write_text(patched_hdr, encoding="utf-8")

            harness_c = Path(tmp) / "verify_slru_v071.c"
            harness_c.write_text(
                """#include "_row_plan.h"
#include "engram_lru_cache.h"
#include <assert.h>

typedef void (*get_stats_fn)(void *, Ds41EngramCacheStats *);

static int g_live_caches = 0;
static int g_peak_live_caches = 0;
static ple_slru_create_fn g_real_create_v1 = NULL;
static ple_slru_destroy_fn g_real_destroy = NULL;

static void *wrapped_create_v1(const ple_slru_cfg_t *cfg) {
    void *p = g_real_create_v1(cfg);
    if (p) {
        g_live_caches++;
        if (g_live_caches > g_peak_live_caches) g_peak_live_caches = g_live_caches;
    }
    return p;
}

static void wrapped_destroy(void *c) {
    if (c) g_live_caches--;
    g_real_destroy(c);
}

int main(void) {
    ple_plan_t r;
    assert(ple_plan_init(&r, 512u, 1024u) == 0);
    assert(r.slru_cache != NULL);
    assert(r.slru_v071_exact_budget == true);
    assert(r.slru_omit_scales == true);
    assert(r.slru_cap_rows == 104384ULL);

    union { void *obj; get_stats_fn fn; } u_st;
    u_st.obj = dlsym(r.slru_lib, "ds41_engram_cache_get_stats");
    assert(u_st.fn != NULL);
    Ds41EngramCacheStats st;
    u_st.fn(r.slru_cache, &st);
    assert(st.memory_bytes == 33552896ULL);
    assert(st.memory_bytes <= 33554432ULL);

    /* Hook create_v1 & destroy to prove destroy runs BEFORE create_v1 on packed fallback! */
    g_live_caches = 1;
    g_peak_live_caches = 1;
    g_real_create_v1 = r.slru_create_v1;
    g_real_destroy = r.slru_destroy;
    r.slru_create_v1 = wrapped_create_v1;
    r.slru_destroy = wrapped_destroy;

    r.packed = true;
    ple_slru_ensure_packed_compat(&r);
    assert(g_peak_live_caches == 1);  /* ZERO simultaneous dual-32MiB allocation! */
    assert(g_live_caches == 1);
    assert(r.slru_cache != NULL);
    assert(r.slru_omit_scales == false);
    assert(r.slru_cap_rows == 101440ULL);

    u_st.fn(r.slru_cache, &st);
    assert(st.memory_bytes == 33540096ULL);
    assert(st.memory_bytes <= 33554432ULL);

    ple_plan_release(&r);
    assert(g_live_caches == 0);
    return 0;
}
""",
                encoding="utf-8",
            )
            bin_p = Path(tmp) / "verify_slru_v071"
            subprocess.run(
                [
                    cc_bin,
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{REPO_ROOT / 'csrc'}",
                    str(harness_c),
                    "-o",
                    str(bin_p),
                    "-ldl",
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            env_run = dict(os.environ)
            env_run.update(
                {
                    "DS41_ENGRAM_LRU_LIB": str(engram_so),
                    "SPARK_ENGRAM_SLRU": "1",
                    "SPARK_ENGRAM_SLRU_BUDGET_MIB": "64",
                    "SPARK_V070_ENGRAM_RIGHTSIZE": "1",
                    "SPARK_V071_SLRU_EXACT_BUDGET": "1",
                }
            )
            subprocess.run([str(bin_p)], env=env_run, check=True)

    def test_05_kv2_kvpeer_v080_6mib_slab_crc32c_negotiation_and_zerocopy_completion_lifetime(
        self,
    ) -> None:
        """[C]/[R]/[S] 6 MiB v2 streamer: `__crc32cd` CRC32C, legacy IEEE, MSG_ZEROCOPY lifetime & MAP_FIXED detach."""
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            offload_key_to_sha256,
            open_kv_nvme_store,
        )
        from scripts.kvpeer_v080 import (
            DS41_SKVB_V2_FLAG_CRC32C,
            DS41_SKVB_V2_FLAG_HTTP_CHUNKED,
            DS41_SKVB_V2_FLAG_ZEROCOPY,
        )

        lib_path = _ensure_csrc_built()
        lib = ctypes.CDLL(str(lib_path))
        lib.ds41_kv_ro_index_open.argtypes = [ctypes.c_char_p]
        lib.ds41_kv_ro_index_open.restype = ctypes.c_void_p
        lib.ds41_kv_ro_index_close.argtypes = [ctypes.c_void_p]
        lib.ds41_kv_ro_index_close.restype = None
        lib.ds41_kv_ro_index_stream_skvb_v2_to_fd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CKvStreamV2Stats),
        ]
        lib.ds41_kv_ro_index_stream_skvb_v2_to_fd.restype = ctypes.c_int
        lib.ds41_kv_recv_skvb_from_fd.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(_CKvRecvItem),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.ds41_kv_recv_skvb_from_fd.restype = ctypes.c_int
        lib.ds41_kv_stream_v2_busy_mask.argtypes = []
        lib.ds41_kv_stream_v2_busy_mask.restype = ctypes.c_uint32
        lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test.argtypes = [ctypes.c_int]
        lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test.restype = None

        with tempfile.TemporaryDirectory() as tmp:
            ring_p = Path(tmp) / "v2_ring.bin"
            store = open_kv_nvme_store(
                str(ring_p), 32 * 1024 * 1024, prefer_native=True, register_cuda=False
            )
            n_blks = 12
            blk_sz = 227_840  # Exact DS41_FULL_ATTN_BYTES_PER_BLOCK
            shas = [offload_key_to_sha256(f"v080-zc-{i}", namespace="ds41v2") for i in range(n_blks)]
            payloads: list[bytes] = []
            c_bufs: list[ctypes.Array[ctypes.c_ubyte]] = []
            ops: list[tuple[int, int]] = []
            for i in range(n_blks):
                p = f"V080_BLK_{i:02d}_".encode("ascii") + (bytes([(i * 19 + 7) & 0xFF]) * (blk_sz - 12))
                payloads.append(p)
                cb = (ctypes.c_ubyte * blk_sz).from_buffer_copy(p)
                c_bufs.append(cb)
                ops.append((ctypes.addressof(cb), blk_sz))
            wid = store.submit_write_batch(shas, ops)
            ok_w, _ = store.wait(wid)
            self.assertTrue(ok_w)
            store.sync_index()
            store.close()

            ro = lib.ds41_kv_ro_index_open(str(ring_p).encode("utf-8"))
            self.assertTrue(bool(ro))
            try:
                flat_keys = b"".join(shas)

                # 1. Test BOTH negotiated CRC32C (`sim_mode=1` MSG_ZEROCOPY completion drain!)
                #    AND legacy IEEE CRC32 over real connected socketpairs!
                for use_crc32c, zc_sim in ((1, 1), (0, 0)):
                    lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(zc_sim)
                    s_srv, s_cli = socket.socketpair()
                    try:
                        v2_st = _CKvStreamV2Stats()
                        flags = DS41_SKVB_V2_FLAG_HTTP_CHUNKED
                        if use_crc32c:
                            flags |= DS41_SKVB_V2_FLAG_CRC32C
                        if zc_sim > 0:
                            flags |= DS41_SKVB_V2_FLAG_ZEROCOPY

                        srv_rc = [0]

                        def _sender() -> None:
                            srv_rc[0] = int(
                                lib.ds41_kv_ro_index_stream_skvb_v2_to_fd(
                                    ctypes.c_void_p(ro),
                                    ctypes.c_int(s_srv.fileno()),
                                    ctypes.c_char_p(flat_keys),
                                    ctypes.c_uint32(n_blks),
                                    ctypes.c_uint32(64 * 1024 * 1024),
                                    ctypes.c_uint32(5000),
                                    ctypes.c_uint32(flags),
                                    ctypes.byref(v2_st),
                                )
                            )

                        th = threading.Thread(target=_sender, daemon=True)
                        th.start()

                        dst_bufs = [(ctypes.c_ubyte * blk_sz)() for _ in range(n_blks)]
                        recv_items = (_CKvRecvItem * n_blks)()
                        for i in range(n_blks):
                            for b_i in range(32):
                                recv_items[i].key[b_i] = shas[i][b_i]
                            recv_items[i].dst_ptr = ctypes.addressof(dst_bufs[i])
                            recv_items[i].dst_cap = blk_sz

                        emitted = ctypes.c_uint32(0)
                        crc_errs = ctypes.c_uint32(0)
                        rrc = int(
                            lib.ds41_kv_recv_skvb_from_fd(
                                ctypes.c_int(s_cli.fileno()),
                                recv_items,
                                ctypes.c_uint32(n_blks),
                                ctypes.c_uint32(use_crc32c),
                                ctypes.c_uint32(1),
                                ctypes.c_uint32(64 * 1024 * 1024),
                                ctypes.c_uint32(5000),
                                ctypes.byref(emitted),
                                ctypes.byref(crc_errs),
                            )
                        )
                        th.join(timeout=5.0)
                        self.assertEqual(srv_rc[0], 0)
                        self.assertEqual(rrc, 0)
                        self.assertEqual(emitted.value, n_blks)
                        self.assertEqual(crc_errs.value, 0)
                        self.assertEqual(v2_st.found_blocks, n_blks)
                        self.assertEqual(v2_st.crc32c_wire_active, use_crc32c)
                        if zc_sim == 1:
                            self.assertGreaterEqual(v2_st.zc_sends, 3)
                            self.assertEqual(v2_st.zc_completions, v2_st.zc_sends)
                            self.assertEqual(v2_st.zc_detached_slots, 0)
                        self.assertEqual(lib.ds41_kv_stream_v2_busy_mask(), 0)

                        # Single-owner FD invariant: both borrowed FDs MUST still be valid & open!
                        self.assertGreaterEqual(os.fstat(s_srv.fileno()).st_mode, 0)
                        self.assertGreaterEqual(os.fstat(s_cli.fileno()).st_mode, 0)

                        for i in range(n_blks):
                            self.assertEqual(recv_items[i].verified, 1)
                            self.assertEqual(bytes(dst_bufs[i]), payloads[i])
                    finally:
                        s_srv.close()
                        s_cli.close()

                # 2. Stalled MSG_ZEROCOPY completion (`sim_mode=2`) + deadline timeout:
                #    MUST detach unconfirmed physical pages via MAP_FIXED, keep `s_srv` FD open,
                #    and restore `busy_mask == 0`!
                lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(2)
                s_srv2, s_cli2 = socket.socketpair()
                try:
                    v2_st_abort = _CKvStreamV2Stats()
                    # Drain client socket asynchronously so sendmsg succeeds while errqueue stalls!
                    stop_drain = threading.Event()

                    def _bg_drain() -> None:
                        s_cli2.settimeout(0.05)
                        while not stop_drain.is_set():
                            try:
                                if not s_cli2.recv(65536):
                                    break
                            except OSError:
                                continue

                    td = threading.Thread(target=_bg_drain, daemon=True)
                    td.start()
                    rc_abort = int(
                        lib.ds41_kv_ro_index_stream_skvb_v2_to_fd(
                            ctypes.c_void_p(ro),
                            ctypes.c_int(s_srv2.fileno()),
                            ctypes.c_char_p(flat_keys),
                            ctypes.c_uint32(n_blks),
                            ctypes.c_uint32(64 * 1024 * 1024),
                            ctypes.c_uint32(80),  # 80 ms deadline
                            ctypes.c_uint32(
                                DS41_SKVB_V2_FLAG_HTTP_CHUNKED
                                | DS41_SKVB_V2_FLAG_CRC32C
                                | DS41_SKVB_V2_FLAG_ZEROCOPY
                            ),
                            ctypes.byref(v2_st_abort),
                        )
                    )
                    stop_drain.set()
                    td.join(timeout=2.0)
                    self.assertEqual(rc_abort, -errno.ETIMEDOUT)
                    self.assertGreaterEqual(v2_st_abort.zc_sends, 1)
                    self.assertGreaterEqual(v2_st_abort.zc_detached_slots, 4)
                    self.assertEqual(lib.ds41_kv_stream_v2_busy_mask(), 0)
                    # Borrowed socket FD MUST still be open!
                    self.assertGreaterEqual(os.fstat(s_srv2.fileno()).st_mode, 0)
                finally:
                    lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(0)
                    s_srv2.close()
                    s_cli2.close()
            finally:
                lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(0)
                lib.ds41_kv_ro_index_close(ctypes.c_void_p(ro))

    def test_06_kv2_connector_4stripe_e2e_129_block_load_and_rss_under_25mib(self) -> None:
        """[R] End-to-end 4-stripe negotiated CRC32C 129 x 256 KiB load via isolated kvpeer_v080 subprocess (<25 MiB RssAnon)."""
        import http.client

        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeLoadStoreSpec,
            SparkNVMeOffloadingWorker,
            offload_key_to_sha256,
            open_kv_nvme_store,
        )

        _ensure_csrc_built()
        with tempfile.TemporaryDirectory() as tmp:
            peer_ring = Path(tmp) / "peer_v080_129.bin"
            port_file = Path(tmp) / "kvpeer_port.txt"
            n_blocks = 129
            blk_bytes = 256 * 1024
            keys = [f"v080-4stripe-k-{i}" for i in range(n_blocks)]
            shas = [offload_key_to_sha256(k, namespace="ds41v2") for k in keys]
            payloads: list[bytes] = []
            c_srcs: list[ctypes.Array[ctypes.c_ubyte]] = []
            w_ops: list[tuple[int, int]] = []

            ps = open_kv_nvme_store(
                str(peer_ring), 64 * 1024 * 1024, prefer_native=True, register_cuda=False
            )
            for i in range(n_blocks):
                pat = ((i * 7 + 3) & 0xFF).to_bytes(1, "little") * blk_bytes
                payloads.append(pat)
                cb = (ctypes.c_ubyte * blk_bytes).from_buffer_copy(pat)
                c_srcs.append(cb)
                w_ops.append((ctypes.addressof(cb), blk_bytes))
            wid = ps.submit_write_batch(shas, w_ops)
            ok_w, _ = ps.wait(wid)
            self.assertTrue(ok_w)
            ps.sync_index()
            ps.close()

            # P1-17 (#538): Launch `kvpeer_v080.py` in an ISOLATED child subprocess so server
            # `RssAnon` / `peak_rss_anon_mib` is never contaminated by the 96.75 MiB client fixtures!
            srv_env = dict(os.environ)
            srv_env["SPARK_V080_KVPEER_V2"] = "1"
            peer_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "kvpeer_v080.py"),
                    "--ring-path",
                    str(peer_ring),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                    "--port-file",
                    str(port_file),
                    "--api-key",
                    "v080-secret",
                    "--enable-v2",
                ],
                env=srv_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            try:
                deadline = time.monotonic() + 10.0
                peer_port = 0
                while time.monotonic() < deadline:
                    if peer_proc.poll() is not None:
                        _, err_b = peer_proc.communicate(timeout=2.0)
                        self.fail(f"kvpeer_v080 subprocess exited early: {err_b.decode('utf-8', 'replace')}")
                    if port_file.is_file():
                        txt = port_file.read_text(encoding="utf-8").strip()
                        if txt.isdigit() and int(txt) > 0:
                            peer_port = int(txt)
                            break
                    time.sleep(0.02)
                self.assertGreater(peer_port, 0, "Timed out waiting for kvpeer_v080 subprocess port")

                # Wait for /health readiness
                ready = False
                while time.monotonic() < deadline:
                    try:
                        hc = http.client.HTTPConnection("127.0.0.1", peer_port, timeout=1.0)
                        hc.request("GET", "/health")
                        hr = hc.getresponse()
                        _ = hr.read()
                        hc.close()
                        if hr.status == 200:
                            ready = True
                            break
                    except OSError:
                        time.sleep(0.02)
                self.assertTrue(ready, "kvpeer_v080 subprocess /health not ready")

                loc_ring = Path(tmp) / "loc_v080_129.bin"
                loc_store = open_kv_nvme_store(
                    str(loc_ring), 64 * 1024 * 1024, prefer_native=False, register_cuda=False
                )
                with mock.patch.dict(
                    os.environ,
                    {
                        "SPARK_V080_KVPEER_V2": "1",
                        "SPARK_V080_KVPEER_STRIPES": "4",
                        "SPARK_V070_KVPEER_RING_MIB": "32",
                    },
                    clear=False,
                ):
                    shared = SharedTierKVClient(
                        peer_urls=[f"http://127.0.0.1:{peer_port}"],
                        peer_api_key="v080-secret",
                        verify_crc=True,
                    )
                    worker = SparkNVMeOffloadingWorker(store=loc_store, shared_tier=shared)
                    try:
                        dst_bufs = [(ctypes.c_ubyte * blk_bytes)() for _ in range(n_blocks)]
                        ptrs = [[(ctypes.addressof(b), blk_bytes)] for b in dst_bufs]
                        spec = SparkNVMeLoadStoreSpec(
                            keys,
                            peer_routes={s: (0,) for s in shas},
                            generation=0,
                            op_id=1,
                        )
                        self.assertTrue(worker.submit_load(801, spec, ptrs))
                        worker.wait({801})
                        fin = worker.get_finished()
                        ok_l = fin[0]["success"] if isinstance(fin[0], dict) else fin[0].success
                        self.assertTrue(ok_l)
                        for idx in range(n_blocks):
                            self.assertEqual(bytes(dst_bufs[idx]), payloads[idx])
                        worker.flush_promotions(timeout_s=5.0)

                        sc = http.client.HTTPConnection("127.0.0.1", peer_port, timeout=3.0)
                        sc.request(
                            "GET",
                            "/v1/kv/peer/stats",
                            headers={"Authorization": "Bearer v080-secret"},
                        )
                        sr = sc.getresponse()
                        self.assertEqual(sr.status, 200)
                        p_stats = json.loads(sr.read().decode("utf-8"))
                        sc.close()

                        # Waves [64, 64, 1] x 4 stripes on the two 64-block waves + 1 = 9 CRC32C streams!
                        self.assertGreaterEqual(p_stats["v2_crc32c_streams"], 8)
                        self.assertEqual(p_stats["v2_ieee_streams"], 0)
                        self.assertEqual(p_stats["crc_failures"], 0)
                        self.assertEqual(p_stats["stream_errors"], 0)
                        if sys.platform.startswith("linux"):
                            self.assertLess(p_stats["rss_anon_mib"], 25.0)
                            self.assertLess(p_stats["peak_rss_anon_mib"], 25.0)
                        assert worker._peer_staging_ring is not None
                        self.assertEqual(worker._peer_staging_ring.snapshot_stats()["pinned_slots"], 0)
                    finally:
                        worker.shutdown()
                        shared.close()
                        loc_store.close()
            finally:
                peer_proc.terminate()
                try:
                    peer_proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    peer_proc.kill()
                    peer_proc.wait(timeout=2.0)
                if peer_proc.stdout:
                    peer_proc.stdout.close()
                if peer_proc.stderr:
                    peer_proc.stderr.close()

    def test_07_kv3_ring_qos_stale_pid_reclaim_cross_pidns_lease_and_tier0_write_pacing(
        self,
    ) -> None:
        """[R]/[S] `<ring_path>.qos`: 0ms dead-PID reclaim, cross-PIDns heartbeat lease, & QD<=2 write pacing."""
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            offload_key_to_sha256,
            open_kv_nvme_store,
        )

        lib_path = _ensure_csrc_built()
        lib = ctypes.CDLL(str(lib_path))
        lib.ds41_nvme_qos_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32]
        lib.ds41_nvme_qos_open.restype = ctypes.c_void_p
        lib.ds41_nvme_qos_close.argtypes = [ctypes.c_void_p]
        lib.ds41_nvme_qos_close.restype = None
        lib.ds41_nvme_qos_enter.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.ds41_nvme_qos_enter.restype = ctypes.c_int
        lib.ds41_nvme_qos_heartbeat.argtypes = [ctypes.c_void_p]
        lib.ds41_nvme_qos_heartbeat.restype = None
        lib.ds41_nvme_qos_exit.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.ds41_nvme_qos_exit.restype = None
        lib.ds41_nvme_qos_recommend_write_qd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.ds41_nvme_qos_recommend_write_qd.restype = ctypes.c_uint32
        lib.ds41_nvme_qos_snapshot.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(_CNvmeQosStats),
        ]
        lib.ds41_nvme_qos_snapshot.restype = ctypes.c_int
        lib.ds41_nvme_qos_inject_slot_for_test.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_int64,
        ]
        lib.ds41_nvme_qos_inject_slot_for_test.restype = ctypes.c_int

        my_pid_ns = 0
        if Path("/proc/self/ns/pid").exists():
            my_pid_ns = os.stat("/proc/self/ns/pid").st_ino

        with tempfile.TemporaryDirectory() as tmp:
            ring_p = Path(tmp) / "qos_ring.bin"
            qos_p = Path(f"{ring_p}.qos")
            qos_bytes = str(qos_p).encode("utf-8")

            # 1. Inject crashed same-PID-namespace Tier-0 owner (`fake_pid = 99999991`, fresh heartbeat!)
            #    MUST be reclaimed in 0 ms via `kill(pid, 0) == -ESRCH`!
            self.assertEqual(
                lib.ds41_nvme_qos_inject_slot_for_test(
                    qos_bytes,
                    0,
                    0,  # Tier-0 Critical Read
                    99_999_991,
                    12345,
                    my_pid_ns,
                    8,  # stuck inflight_ops=8
                    5,  # only 5 ms old (< 2000 ms lease)
                ),
                0,
            )
            q_st = _CNvmeQosStats()
            self.assertEqual(lib.ds41_nvme_qos_snapshot(qos_bytes, 2000, ctypes.byref(q_st)), 0)
            self.assertEqual(q_st.stale_reclaims_total, 1)
            self.assertEqual(q_st.tier0_inflight_ops, 0)
            self.assertEqual(q_st.recommended_write_qd, 16)

            # 2. Inject cross-PID-namespace container Tier-0 owner (`fake_pid_ns = my_pid_ns ^ 0xABCDEF`):
            #    - While heartbeat is fresh (`10 ms < 150 ms lease`): MUST NOT be falsely killed!
            #    - Once heartbeat expires (`400 ms > 150 ms lease`): MUST be automatically reclaimed!
            foreign_ns = (my_pid_ns ^ 0xABCDEF01) or 0xABCDEF01
            self.assertEqual(
                lib.ds41_nvme_qos_inject_slot_for_test(
                    qos_bytes, 1, 0, 99_999_992, 54321, foreign_ns, 4, 10
                ),
                0,
            )
            self.assertEqual(lib.ds41_nvme_qos_snapshot(qos_bytes, 150, ctypes.byref(q_st)), 0)
            self.assertEqual(q_st.stale_reclaims_total, 1)  # NOT reclaimed while fresh!
            self.assertEqual(q_st.tier0_inflight_ops, 4)
            self.assertEqual(q_st.recommended_write_qd, 2)  # Paced to QD<=2!

            # Now simulate expired heartbeat (`400 ms > 150 ms`) -> reclaimed!
            self.assertEqual(
                lib.ds41_nvme_qos_inject_slot_for_test(
                    qos_bytes, 1, 0, 99_999_992, 54321, foreign_ns, 4, 400
                ),
                0,
            )
            time.sleep(0.003)  # Pass 1.0 ms holdover
            self.assertEqual(lib.ds41_nvme_qos_snapshot(qos_bytes, 150, ctypes.byref(q_st)), 0)
            self.assertEqual(q_st.stale_reclaims_total, 2)
            self.assertEqual(q_st.tier0_inflight_ops, 0)
            self.assertEqual(q_st.recommended_write_qd, 16)

            # 3. End-to-End DS41KvStore Tier-2 background write pacing during live Tier-0 Engram read
            with mock.patch.dict(
                os.environ,
                {"SPARK_V080_NVME_QOS": "1", "SPARK_V080_NVME_QOS_LEASE_MS": "2000"},
                clear=False,
            ):
                t0_h = lib.ds41_nvme_qos_open(qos_bytes, 0, 2000)
                self.assertTrue(bool(t0_h))
                store = open_kv_nvme_store(
                    str(ring_p), 32 * 1024 * 1024, prefer_native=True, register_cuda=False
                )
                try:
                    # Enter Tier-0 Engram critical read
                    self.assertGreater(lib.ds41_nvme_qos_enter(ctypes.c_void_p(t0_h), 4), 0)

                    blk_sz = 65536
                    shas = [
                        offload_key_to_sha256(f"qos-w-{i}", namespace="ds41v2") for i in range(12)
                    ]
                    cb = (ctypes.c_ubyte * blk_sz).from_buffer_copy(b"\x5a" * blk_sz)
                    ops = [(ctypes.addressof(cb), blk_sz)] * 12
                    jid1 = store.submit_write_batch(shas, ops)
                    ok1, _ = store.wait(jid1)
                    self.assertTrue(ok1)

                    self.assertEqual(
                        lib.ds41_nvme_qos_snapshot(qos_bytes, 2000, ctypes.byref(q_st)), 0
                    )
                    self.assertEqual(q_st.last_tier2_write_qd, 2)
                    self.assertGreaterEqual(q_st.tier2_throttled_waves, 6)

                    # Drain Tier-0 and verify hysteretic step-up (`2 -> 4 -> 16`) across drained sub-waves!
                    lib.ds41_nvme_qos_exit(ctypes.c_void_p(t0_h), 4)
                    time.sleep(0.003)  # Clear 1.0 ms post-drain holdover
                    shas2 = [
                        offload_key_to_sha256(f"qos-w2-{i}", namespace="ds41v2") for i in range(24)
                    ]
                    jid2 = store.submit_write_batch(shas2, [(ctypes.addressof(cb), blk_sz)] * 24)
                    ok2, _ = store.wait(jid2)
                    self.assertTrue(ok2)

                    self.assertEqual(
                        lib.ds41_nvme_qos_snapshot(qos_bytes, 2000, ctypes.byref(q_st)), 0
                    )
                    self.assertGreater(q_st.last_tier2_write_qd, 2)
                finally:
                    store.close()
                    lib.ds41_nvme_qos_close(ctypes.c_void_p(t0_h))

    def test_08_p0_packed_264v1_engram_slru_scale_restoration_and_batched_lookup_aba_fix(
        self,
    ) -> None:
        """[R] Unconditional P0 #527/#528 fix: packed 264-v1 SLRU restores 8B scales & batches lookups."""
        from patches.spark_ds41_trellismx.engram_slru_patch import (
            compute_slru_exact_capacity_rows,
            compute_slru_exact_memory_bytes,
            patch_row_plan_source,
        )

        _ensure_csrc_built()
        engram_so = REPO_ROOT / "csrc" / "build" / "libengram_lru_cache.so"
        self.assertTrue(engram_so.is_file())

        # Python exact row-cap helper MUST force scale_bytes=8 (101,440 rows) when packed=True
        budget_32m = 32 * 1024 * 1024
        self.assertEqual(
            compute_slru_exact_capacity_rows(
                budget_32m, omit_scales=True, packed=True, prefill_doorkeeper=True
            ),
            101_440,
        )
        self.assertEqual(
            compute_slru_exact_memory_bytes(
                101_440, omit_scales=True, packed=True, prefill_doorkeeper=True
            ),
            33_540_096,
        )

        cc_bin = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc_bin)
        assert cc_bin is not None

        with tempfile.TemporaryDirectory() as tmp:
            # Full-fidelity packed `264-v1` `_row_plan.h` matching production `ple_add_packed_source()`
            # (`reader->packed = true; reader->weight_bytes = 264u; reader->scale_bytes = 0u;`),
            # `ple_scatter_packed_row_part()`, `ple_stash_job()`, and TP=2 12-of-24 owned columns!
            packed_row_plan_hdr = """#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PLE_BLOCK 4096u
#define PLE_COLUMNS 24u
#define PLE_PACKED_ROW_BYTES 264u
#define PLE_PACKED_ROWS_PER_PAGE 15u
#define PLE_CACHE_MAX_LOOKUPS 1536u
#define PLE_STEP_DEDUP_SLOTS 64u
#define PLE_NO_MISS 0xFFFFFFFFu

typedef struct { int64_t shard; int64_t offset; size_t file; bool scale; char *pinned_scales; } ple_source_t;
typedef struct {
    size_t file;
    int64_t offset;
    unsigned length;
    uint32_t lookup;
    uint32_t miss_idx;
    uint16_t in_row;
    uint8_t scale;
} ple_fragment_t;
typedef struct {
    size_t file, begin, end;
    int64_t offset;
    unsigned length, expected;
    const char *saved_buffer;
} ple_job_t;

static inline int ple_source_compare(const void *lhs, const void *rhs) {
    const ple_source_t *a = (const ple_source_t *)lhs;
    const ple_source_t *b = (const ple_source_t *)rhs;
    if (a->shard != b->shard) return a->shard < b->shard ? -1 : 1;
    return (int)a->scale - (int)b->scale;
}
static inline size_t ple_cache_set_index(int64_t id, size_t mask) {
    uint64_t h = (uint64_t)id * 0x9E3779B97F4A7C15ULL;
    return (size_t)((h ^ (h >> 32)) & mask);
}

typedef struct {
    int64_t shard_rows, padded_rows, tp_start, tp_end;
    uint32_t columns;
    uint8_t owned_cols;
    int8_t col_to_slot[PLE_COLUMNS];
    uint8_t slot_to_col[PLE_COLUMNS];
    bool packed, has_col_map, has_staged_misses, pin_scales, is_prefetch, miss_is_prefill;
    int64_t col_start[PLE_COLUMNS], col_end[PLE_COLUMNS], col_delta[PLE_COLUMNS];
    size_t weight_bytes, scale_bytes, max_lookups, max_owned_lookups;
    ple_fragment_t *fragments;
    ple_job_t *jobs;
    size_t fragment_count, job_count;
    ple_source_t *sources;
    size_t source_count;
    size_t cache_sets, cache_populated;
    uint32_t *miss_lookups;
    int64_t *miss_ids;
    size_t miss_count;
    char *miss_weights, *miss_scales;
    const char *miss_src_weights, *miss_src_scales;
    uint64_t cache_hits, cache_misses;
} ple_plan_t;

static inline void ple_scatter_packed_row_part(size_t in_row, unsigned length,
        const char *src, char *dst_weight, char *dst_scale) {
    if (length == PLE_PACKED_ROW_BYTES) {
        memcpy(dst_weight, src, 256u);
        memcpy(dst_scale, src + 256u, 8u);
        return;
    }
    size_t end_in_row = in_row + length;
    if (in_row < 256u) {
        size_t w_len = (end_in_row <= 256u ? end_in_row : 256u) - in_row;
        memcpy(dst_weight + in_row, src, w_len);
    }
    if (end_in_row > 256u) {
        size_t s_start = in_row > 256u ? in_row - 256u : 0u;
        size_t s_len = (end_in_row - 256u) - s_start;
        size_t src_off = in_row < 256u ? 256u - in_row : 0u;
        memcpy(dst_scale + s_start, src + src_off, s_len);
    }
}

static inline void ple_stash_job(ple_plan_t *reader, size_t index) {
    ple_job_t *job = &reader->jobs[index];
    const char *buffer = job->saved_buffer;
    if (!buffer) return;
    for (size_t i = job->begin; i < job->end; i++) {
        ple_fragment_t *fragment = &reader->fragments[i];
        uint32_t m = fragment->miss_idx;
        if (m == PLE_NO_MISS) continue;
        const char *src = buffer + (fragment->offset - job->offset);
        ple_scatter_packed_row_part(fragment->in_row, fragment->length, src,
                                    reader->miss_weights + (size_t)m * 256u,
                                    reader->miss_scales + (size_t)m * 8u);
        reader->has_staged_misses = true;
    }
    job->saved_buffer = NULL;
}

int ple_plan_init(ple_plan_t *reader, size_t max_lookups, size_t cache_rows) {
    memset(reader, 0, sizeof(*reader));
    reader->shard_rows = 4096;
    reader->padded_rows = 4096;
    reader->tp_start = 0;
    reader->tp_end = 4096;
    /* TP=2 column ownership: rank 0 owns even columns (12 of 24 columns). */
    reader->owned_cols = 0u;
    for (unsigned c = 0u; c < PLE_COLUMNS; c++) {
        if ((c & 1u) == 0u) {
            reader->columns |= (1u << c);
            reader->col_to_slot[c] = (int8_t)reader->owned_cols;
            reader->slot_to_col[reader->owned_cols] = (uint8_t)c;
            reader->owned_cols++;
        } else {
            reader->col_to_slot[c] = -1;
        }
    }
    reader->max_lookups = max_lookups;
    reader->max_owned_lookups = ((max_lookups - 1u) / PLE_COLUMNS + 1u) * reader->owned_cols;
    reader->weight_bytes = 256u;
    reader->scale_bytes = 8u;
    reader->pin_scales = true;
    reader->fragments = calloc(max_lookups * 2u, sizeof(*reader->fragments));
    reader->jobs = calloc(max_lookups * 2u, sizeof(*reader->jobs));
    if (!reader->fragments || !reader->jobs) return ENOMEM;
    if (cache_rows > 0) {
        return 0;
    }
    return 0;
}

/* Exact production ple_add_packed_source() mutation (_row_plan.h:621-623) */
static inline void mock_ple_add_packed_source(ple_plan_t *reader) {
    reader->packed = true;
    reader->weight_bytes = PLE_PACKED_ROW_BYTES; /* 264u */
    reader->scale_bytes = 0u;
}

void ple_plan_release(ple_plan_t *reader) {
    free(reader->fragments);
    free(reader->jobs);
    free(reader->miss_lookups);
    free(reader->miss_ids);
    free(reader->miss_weights);
    free(reader->miss_scales);
}

static inline void ple_cache_commit(ple_plan_t *reader) {
    if (!reader->miss_count) return;
    const char *w_base = reader->miss_src_weights;
    const char *s_base = reader->miss_src_scales;
    bool is_prefill = reader->miss_is_prefill;
    (void)w_base; (void)s_base; (void)is_prefill;
    reader->miss_count = 0;
    reader->has_staged_misses = false;
}

/* Execute planning + simulated O_DIRECT 15x264B packed disk reads for any misses! */
void ple_exec_packed_step(
        ple_plan_t *reader, const char *ids, size_t count,
        bool ids_compact, char *dst_weights, char *dst_scales, bool dst_is_cached,
        const char *disk_packed_image) {
    reader->fragment_count = 0u;
    reader->job_count = 0u;
    reader->miss_count = 0u;
    reader->has_staged_misses = false;
    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;
    bool use_cache = reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_cache;
    (void)check_cache;
    reader->miss_src_weights = dst_is_cached ? dst_weights : NULL;
    reader->miss_src_scales = dst_is_cached ? dst_scales : NULL;
    int64_t step_seen_id[PLE_STEP_DEDUP_SLOTS];
    memset(step_seen_id, 0xFF, sizeof(step_seen_id));
    int planes = reader->scale_bytes ? 2 : 1;
    bool fast_shard0 = reader->source_count >= (size_t)planes;
    unsigned col_cursor = 0u;
    size_t slot_cursor = 0u;
    for (size_t i = 0u; i < count; i++) {
        unsigned col;
        size_t slot;
        if (ids_compact) {
            col = reader->slot_to_col[col_cursor];
            if (++col_cursor == reader->owned_cols) col_cursor = 0u;
            slot = i;
        } else {
            col = col_cursor;
            if (++col_cursor == PLE_COLUMNS) col_cursor = 0u;
            if (reader->col_to_slot[col] < 0) continue;
            slot = slot_cursor++;
        }
        int64_t id = 0;
        memcpy(&id, ids + i * sizeof(id), sizeof(id));
        if (id < reader->tp_start || id >= reader->tp_end) continue;
        int64_t phys_id = id;
        uint32_t frag_miss = PLE_NO_MISS;
        if (use_cache) {
            (void)frag_miss;
        }
        (void)fast_shard0;
        /* Simulated 4 KiB-page-aligned 15 x 264B packed NVMe read + ple_scatter on miss */
        int64_t page_off = (phys_id / (int64_t)PLE_PACKED_ROWS_PER_PAGE) * (int64_t)PLE_BLOCK;
        int64_t row_off = page_off +
            (phys_id % (int64_t)PLE_PACKED_ROWS_PER_PAGE) * (int64_t)PLE_PACKED_ROW_BYTES;
        ple_scatter_packed_row_part(
            0u, PLE_PACKED_ROW_BYTES, disk_packed_image + row_off,
            dst_weights + slot * 256u, dst_scales + slot * 8u);
        size_t f_idx = reader->fragment_count++;
        reader->fragments[f_idx] = (ple_fragment_t){
            .file = 0u,
            .offset = row_off,
            .length = PLE_PACKED_ROW_BYTES,
            .lookup = (uint32_t)slot,
            .miss_idx = frag_miss,
            .in_row = 0u,
            .scale = 0u
        };
        size_t j_idx = reader->job_count++;
        reader->jobs[j_idx] = (ple_job_t){
            .file = 0u,
            .begin = f_idx,
            .end = f_idx + 1u,
            .offset = page_off,
            .length = PLE_BLOCK,
            .expected = PLE_BLOCK,
            .saved_buffer = disk_packed_image + page_off
        };
    }
}
"""
            patched_hdr = patch_row_plan_source(packed_row_plan_hdr)
            hdr_p = Path(tmp) / "_row_plan.h"
            hdr_p.write_text(patched_hdr, encoding="utf-8")

            harness_c = Path(tmp) / "verify_p0_packed_aba.c"
            harness_c.write_text(
                """#include "_row_plan.h"
#include "engram_lru_cache.h"
#include <assert.h>

typedef void (*get_stats_fn)(void *, Ds41EngramCacheStats *);

static ple_slru_lookup_fn g_real_lookup = NULL;
static uint64_t g_batches_used = 0u;
static uint64_t g_single_lookups_used = 0u;

static int counting_slru_lookup(
        void *cache, uint8_t layer_id, uint32_t n_lookups, const int64_t *ids,
        uint8_t *dst_w, uint8_t *dst_s, uint32_t *miss_idx, int64_t *miss_ids,
        uint32_t *out_n_misses) {
    if (n_lookups > 1u) {
        g_batches_used++;
    } else if (n_lookups == 1u) {
        g_single_lookups_used++;
    }
    return g_real_lookup(cache, layer_id, n_lookups, ids, dst_w, dst_s,
                         miss_idx, miss_ids, out_n_misses);
}

int main(void) {
    /* Build an in-memory 4 KiB-aligned 15x264B packed Engram table (256 rows = 18 pages) */
    const size_t n_pages = 20u;
    char *disk_img = calloc(n_pages, PLE_BLOCK);
    assert(disk_img != NULL);
    for (int64_t r = 0; r < 256; r++) {
        size_t off = (size_t)(r / 15) * PLE_BLOCK + (size_t)(r % 15) * PLE_PACKED_ROW_BYTES;
        for (size_t wb = 0; wb < 256u; wb++) {
            disk_img[off + wb] = (char)((r * 13 + (int64_t)wb * 7 + 0x21) & 0xFF);
        }
        for (size_t sb = 0; sb < 8u; sb++) {
            /* Non-zero realistic E8M0 exponent scale bytes (0x78..0x87), distinct per row! */
            disk_img[off + 256u + sb] = (char)(0x70 + ((r * 5 + (int64_t)sb * 3) & 0x1F));
        }
    }

    ple_plan_t reader;
    assert(ple_plan_init(&reader, 768u, 1024u) == 0);
    assert(reader.slru_cache != NULL);

    /* Simulate ple_add_packed_source() setting packed=true, weight_bytes=264, scale_bytes=0 */
    mock_ple_add_packed_source(&reader);
    assert(reader.packed == true);
    assert(reader.weight_bytes == 264u);
    assert(reader.scale_bytes == 0u);

    /* Run one empty/noop compat check or hook lookup right after compat check:
     * Note: if SPARK_V070_ENGRAM_RIGHTSIZE=1 started with slru_omit_scales=true,
     * ple_slru_ensure_packed_compat(&reader) destroys & recreates slru_cache with scales_slab! */
    ple_slru_ensure_packed_compat(&reader);
    assert(reader.slru_cache != NULL);
    assert(reader.slru_omit_scales == false);
    if (reader.slru_v071_exact_budget) {
        assert(reader.slru_cap_rows == 101440ULL);
        union { void *obj; get_stats_fn fn; } u_st;
        u_st.obj = dlsym(reader.slru_lib, "ds41_engram_cache_get_stats");
        assert(u_st.fn != NULL);
        Ds41EngramCacheStats st;
        u_st.fn(reader.slru_cache, &st);
        assert(st.memory_bytes == 33540096ULL);
        assert(st.memory_bytes <= 33554432ULL);
    }

    g_real_lookup = reader.slru_lookup;
    reader.slru_lookup = counting_slru_lookup;
    g_batches_used = 0u;
    g_single_lookups_used = 0u;

    /* 3 tokens x 12 owned cols = 36 owned lookups for Request A, and 36 distinct rows for Request B */
    enum { OWNED_N = 36, GLOBAL_N = 72 };
    int64_t ids_A_compact[OWNED_N];
    int64_t ids_A_global[GLOBAL_N];
    int64_t ids_B_compact[OWNED_N];
    for (size_t s = 0; s < OWNED_N; s++) {
        ids_A_compact[s] = (int64_t)(10 + s * 2);
        ids_B_compact[s] = (int64_t)(120 + s * 2);
    }
    size_t g_owned_cur = 0u;
    for (size_t gi = 0; gi < GLOBAL_N; gi++) {
        unsigned col = (unsigned)(gi % PLE_COLUMNS);
        if (reader.col_to_slot[col] >= 0) {
            ids_A_global[gi] = ids_A_compact[g_owned_cur++];
        } else {
            ids_A_global[gi] = 999; /* Unowned column on peer TP rank */
        }
    }
    assert(g_owned_cur == OWNED_N);

    char w_ref[OWNED_N * 256], s_ref[OWNED_N * 8];
    char w_cur[OWNED_N * 256], s_cur[OWNED_N * 8];
    memset(w_ref, 0xAA, sizeof(w_ref));
    memset(s_ref, 0xBB, sizeof(s_ref));

    /* Step A1 (Cold Miss): read from packed 264-v1 disk image & commit to SLRU */
    ple_exec_packed_step(&reader, (const char *)ids_A_compact, OWNED_N, true,
                         w_ref, s_ref, false, disk_img);
    assert(reader.cache_hits == 0u);
    assert(reader.cache_misses == OWNED_N);
    assert(g_batches_used == 1u);
    ple_cache_commit(&reader);

    /* Step A2 (Warm Hit after 0x00 scale poisoning — #528 explicit check #1!) */
    memset(w_cur, 0x00, sizeof(w_cur));
    memset(s_cur, 0x00, sizeof(s_cur));
    uint64_t batches_before_a2 = g_batches_used;
    ple_exec_packed_step(&reader, (const char *)ids_A_compact, OWNED_N, true,
                         w_cur, s_cur, false, disk_img);
    assert(g_batches_used == batches_before_a2 + 1u);
    assert(g_single_lookups_used == 0u);
    assert(reader.cache_hits == OWNED_N);
    assert(reader.job_count == 0u); /* 100% served from SLRU, 0 disk jobs! */
    assert(memcmp(w_cur, w_ref, sizeof(w_ref)) == 0);
    assert(memcmp(s_cur, s_ref, sizeof(s_ref)) == 0);

    /* Step A3 (Warm Hit after 0x3D scale poisoning — exact #527 Arm E_poison repro!) */
    memset(w_cur, 0x3D, sizeof(w_cur));
    memset(s_cur, 0x3D, sizeof(s_cur));
    uint64_t batches_before_a3 = g_batches_used;
    ple_exec_packed_step(&reader, (const char *)ids_A_compact, OWNED_N, true,
                         w_cur, s_cur, false, disk_img);
    assert(g_batches_used == batches_before_a3 + 1u);
    assert(g_single_lookups_used == 0u);
    assert(reader.cache_hits == OWNED_N * 2u);
    assert(reader.job_count == 0u);
    assert(memcmp(w_cur, w_ref, sizeof(w_ref)) == 0);
    assert(memcmp(s_cur, s_ref, sizeof(s_ref)) == 0);

    /* Step B1 (Interleaved different request B overwriting w_cur & s_cur in-place!) */
    ple_exec_packed_step(&reader, (const char *)ids_B_compact, OWNED_N, true,
                         w_cur, s_cur, false, disk_img);
    ple_cache_commit(&reader);
    assert(memcmp(s_cur, s_ref, sizeof(s_ref)) != 0);

    /* Step A4 (A-B-A return on non-compact TP=2 read_early prefill path: ids_compact=false!) */
    uint64_t batches_before_a4 = g_batches_used;
    ple_exec_packed_step(&reader, (const char *)ids_A_global, GLOBAL_N, false,
                         w_cur, s_cur, false, disk_img);
    assert(g_batches_used == batches_before_a4 + 1u);
    assert(g_single_lookups_used == 0u);
    assert(reader.job_count == 0u);
    assert(memcmp(w_cur, w_ref, sizeof(w_ref)) == 0);
    assert(memcmp(s_cur, s_ref, sizeof(s_ref)) == 0);

    /* Step A5 (Unaligned ids pointer forcing per-slot single-row SLRU lookup fallback
     * after 0x3D scale poisoning: proves BOTH batched & single-row hit paths restore 8B scales!) */
    char unaligned_ids_buf[sizeof(ids_A_compact) + 8u];
    char *unaligned_ids = unaligned_ids_buf + 1u;
    memcpy(unaligned_ids, ids_A_compact, sizeof(ids_A_compact));
    memset(w_cur, 0x3D, sizeof(w_cur));
    memset(s_cur, 0x3D, sizeof(s_cur));
    ple_exec_packed_step(&reader, unaligned_ids, OWNED_N, true,
                         w_cur, s_cur, false, disk_img);
    assert(g_single_lookups_used == OWNED_N);
    assert(reader.job_count == 0u);
    assert(memcmp(w_cur, w_ref, sizeof(w_ref)) == 0);
    assert(memcmp(s_cur, s_ref, sizeof(s_ref)) == 0);

    /* Step C1 (dst_is_cached = true scattered insert path on packed 264-v1 rows!) */
    int64_t ids_C_compact[4] = {200, 202, 204, 206};
    char w_c_ref[4 * 256], s_c_ref[4 * 8];
    char w_c_hit[4 * 256], s_c_hit[4 * 8];
    ple_exec_packed_step(&reader, (const char *)ids_C_compact, 4u, true,
                         w_c_ref, s_c_ref, true, disk_img);
    ple_cache_commit(&reader);
    memset(w_c_hit, 0x3D, sizeof(w_c_hit));
    memset(s_c_hit, 0x3D, sizeof(s_c_hit));
    ple_exec_packed_step(&reader, (const char *)ids_C_compact, 4u, true,
                         w_c_hit, s_c_hit, false, disk_img);
    assert(reader.job_count == 0u);
    assert(memcmp(w_c_hit, w_c_ref, sizeof(w_c_ref)) == 0);
    assert(memcmp(s_c_hit, s_c_ref, sizeof(s_c_ref)) == 0);

    assert(g_batches_used >= 5u);
    ple_plan_release(&reader);
    free(disk_img);
    return 0;
}
""",
                encoding="utf-8",
            )
            bin_p = Path(tmp) / "verify_p0_packed_aba"
            subprocess.run(
                [
                    cc_bin,
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{REPO_ROOT / 'csrc'}",
                    str(harness_c),
                    "-o",
                    str(bin_p),
                    "-ldl",
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            # 1. Run with ALL SPARK_V070_* / SPARK_V071_* / SPARK_V080_* flags = 0!
            #    Proves #528 fix is 100% UNCONDITIONAL!
            base_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("SPARK_V070_", "SPARK_V071_", "SPARK_V080_"))
            }
            base_env.update(
                {
                    "DS41_ENGRAM_LRU_LIB": str(engram_so),
                    "SPARK_ENGRAM_SLRU": "1",
                    "SPARK_ENGRAM_SLRU_BUDGET_MIB": "64",
                    "SPARK_V070_ENGRAM_RIGHTSIZE": "0",
                    "SPARK_V071_SLRU_EXACT_BUDGET": "0",
                    "SPARK_V080_NVME_QOS": "0",
                }
            )
            subprocess.run([str(bin_p)], env=base_env, check=True)

            # 2. Also run with SPARK_V070_ENGRAM_RIGHTSIZE=1 + SPARK_V071_SLRU_EXACT_BUDGET=1
            #    (starts with omit_scales=true -> auto-upgrades to 101,440-row with-scales slab!)
            v071_env = dict(base_env)
            v071_env.update(
                {
                    "SPARK_V070_ENGRAM_RIGHTSIZE": "1",
                    "SPARK_V071_SLRU_EXACT_BUDGET": "1",
                }
            )
            subprocess.run([str(bin_p)], env=v071_env, check=True)

    def test_09_round1_p0_8_and_p2_engram_v070_upgrade_marker_and_legacy_32mib_cap(
        self,
    ) -> None:
        """[R] #538 P0-8 + P2: v0.7.0-patched _row_plan.h deterministically upgrades to PLE_SLRU_PACKED_SCALES_V080 & <=32MiB."""
        from patches.spark_ds41_trellismx.engram_slru_patch import (
            PACKED_SCALES_V080_MARKER,
            PATCH_MARKER,
            apply_engram_slru_patch_file,
            is_v080_packed_scales_patched,
            patch_row_plan_source,
        )

        _ensure_csrc_built()
        engram_so = REPO_ROOT / "csrc" / "build" / "libengram_lru_cache.so"
        cc_bin = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc_bin)
        assert cc_bin is not None

        pristine_hdr = """#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PLE_CACHE_MAX_LOOKUPS 16u
#define PLE_STEP_DEDUP_SLOTS 64u
#define PLE_NO_MISS 0xFFFFFFFFu

typedef struct { int64_t shard; bool scale; char *pinned_scales; } ple_source_t;
static inline int ple_source_compare(const void *lhs, const void *rhs) {
    const ple_source_t *a = (const ple_source_t *)lhs;
    const ple_source_t *b = (const ple_source_t *)rhs;
    if (a->shard != b->shard) return a->shard < b->shard ? -1 : 1;
    return (int)a->scale - (int)b->scale;
}
static inline size_t ple_cache_set_index(int64_t id, size_t mask) { return ((size_t)id) & mask; }

typedef struct {
    int64_t shard_rows;
    size_t max_lookups;
    size_t max_owned_lookups;
    size_t weight_bytes;
    size_t scale_bytes;
    bool packed;
    bool pin_scales;
    ple_source_t *sources;
    size_t source_count;
    size_t cache_sets;
    size_t cache_populated;
    size_t miss_count;
    size_t job_count;
    bool has_staged_misses;
    bool miss_is_prefill;
    const char *miss_src_weights;
    const char *miss_src_scales;
    char *miss_weights;
    char *miss_scales;
    uint32_t *miss_lookups;
    int64_t *miss_ids;
    uint64_t cache_hits, cache_misses;
} ple_plan_t;

static inline void ple_stash_job(ple_plan_t *r, size_t j) { (void)r; (void)j; }
int ple_plan_init(ple_plan_t *reader, size_t max_lookups, size_t cache_rows) {
    memset(reader, 0, sizeof(*reader));
    reader->max_lookups = max_lookups;
    reader->max_owned_lookups = max_lookups;
    reader->weight_bytes = 256u;
    reader->scale_bytes = 8u;
    reader->pin_scales = true;
    if (cache_rows > 0) {
        return 0;
    }
    return 0;
}
void ple_plan_release(ple_plan_t *reader) {
    free(reader->miss_weights);
    free(reader->miss_lookups);
    free(reader->miss_ids);
    free(reader->miss_scales);
}
static inline void ple_cache_commit(ple_plan_t *reader) {
    if (!reader->miss_count) return;
    const char *w_base = reader->miss_src_weights;
    const char *s_base = reader->miss_src_scales;
    bool is_prefill = reader->miss_is_prefill;
    (void)w_base; (void)s_base; (void)is_prefill;
    reader->miss_count = 0;
}
void ple_run_lookup(ple_plan_t *reader, const int64_t *ids, size_t count,
                    bool ids_compact, bool dst_is_cached,
                    char *dst_weights, char *dst_scales) {
    int64_t step_seen_id[PLE_STEP_DEDUP_SLOTS];
    for (size_t z = 0; z < PLE_STEP_DEDUP_SLOTS; z++) step_seen_id[z] = -1;
    bool fast_shard0 = (reader->source_count >= 2u);
    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;
    bool use_cache = reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_cache;
    (void)check_cache;
    for (size_t slot = 0; slot < count; slot++) {
        int64_t id = ids[slot];
        int64_t phys_id = id;
        uint32_t frag_miss = PLE_NO_MISS;
        if (use_cache) {
            (void)frag_miss;
        }
    }
}
"""
        # Simulate an obsolete v0.7.0-patched file: has SPARK_DS41_SLRU_PATCHED, lacks PLE_SLRU_PACKED_SCALES_V080 & slru_has_scales!
        v080_full = patch_row_plan_source(pristine_hdr)
        simulated_v070 = (
            v080_full.replace("#define PLE_SLRU_PACKED_SCALES_V080 1\n", "")
            .replace(
                '#if defined(__GNUC__) || defined(__clang__)\nstatic const char ple_slru_packed_scales_v080_marker[] __attribute__((used)) =\n    "PLE_SLRU_PACKED_SCALES_V080";\n#endif\n',
                "",
            )
            .replace(
                "    const bool slru_has_scales = (reader->scale_bytes == 8u) || ple_slru_is_packed(reader);\n",
                "",
            )
            .replace(
                "(reader->weight_bytes == 256u || ple_slru_is_packed(reader))",
                "reader->weight_bytes == 256u",
            )
            .replace("slru_has_scales", "reader->scale_bytes == 8u")
        )
        self.assertIn(PATCH_MARKER, simulated_v070)
        self.assertNotIn(PACKED_SCALES_V080_MARKER, simulated_v070)
        self.assertNotIn("slru_has_scales", simulated_v070)
        self.assertFalse(is_v080_packed_scales_patched(simulated_v070))

        with tempfile.TemporaryDirectory() as tmp:
            hdr_file = Path(tmp) / "_row_plan.h"
            hdr_file.write_text(simulated_v070, encoding="utf-8")

            # P0-8: apply_engram_slru_patch_file MUST upgrade v0.7.0 -> v0.8.0 (return True, NOT False!)
            self.assertTrue(apply_engram_slru_patch_file(hdr_file))
            upgraded_text = hdr_file.read_text(encoding="utf-8")
            self.assertTrue(is_v080_packed_scales_patched(upgraded_text))
            self.assertIn(PACKED_SCALES_V080_MARKER, upgraded_text)
            self.assertIn("slru_has_scales", upgraded_text)
            # Second call on v0.8.0 file is idempotent (returns False)
            self.assertFalse(apply_engram_slru_patch_file(hdr_file))

            # Fail-closed check: corrupted obsolete SPARK_DS41_SLRU_PATCHED file MUST raise ValueError!
            corrupt_hdr = Path(tmp) / "_corrupt_row_plan.h"
            corrupt_hdr.write_text("/* SPARK_DS41_SLRU_PATCHED */\nint broken_only;\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                apply_engram_slru_patch_file(corrupt_hdr)

            # Compile upgraded header with `-std=c99 -Wall -Wextra -Werror`, verify binary carries
            # `PLE_SLRU_PACKED_SCALES_V080`, AND verify P2: even with `SPARK_V071_SLRU_EXACT_BUDGET=0`,
            # packed/with-scales capacity stays <= 32 MiB (`33,540,096 B <= 33,554,432 B`)!
            c_drv = Path(tmp) / "p08_p2_verify.c"
            c_drv.write_text(
                """#include "_row_plan.h"
#include "engram_lru_cache.h"
#include <assert.h>

typedef void (*get_stats_fn)(void *, Ds41EngramCacheStats *);

int main(void) {
    ple_plan_t r;
    assert(ple_plan_init(&r, 64u, 128u) == 0);
    assert(r.slru_cache != NULL);
    r.packed = true;
    r.weight_bytes = 264u;
    r.scale_bytes = 0u;
    ple_slru_ensure_packed_compat(&r);
    assert(r.slru_omit_scales == false);
    assert(r.slru_cap_rows <= 101440ULL);

    union { void *obj; get_stats_fn fn; } u_st;
    u_st.obj = dlsym(r.slru_lib, "ds41_engram_cache_get_stats");
    assert(u_st.fn != NULL);
    Ds41EngramCacheStats st;
    u_st.fn(r.slru_cache, &st);
    assert(st.memory_bytes <= 33554432ULL);

    /* Commit 1 packed row via scattered w_base/s_base and prove 0x3D poison is overwritten! */
    int64_t id0 = 7;
    uint32_t lk0 = 0u;
    char w_src[256], s_src[8], w_dst[256], s_dst[8];
    memset(w_src, 0x42, sizeof(w_src));
    memset(s_src, 0x7D, sizeof(s_src));
    r.miss_count = 1u;
    r.miss_lookups[0] = lk0;
    r.miss_ids[0] = id0;
    r.miss_src_weights = w_src;
    r.miss_src_scales = s_src;
    ple_cache_commit(&r);

    memset(w_dst, 0x00, sizeof(w_dst));
    memset(s_dst, 0x3D, sizeof(s_dst));
    ple_run_lookup(&r, &id0, 1u, true, false, w_dst, s_dst);
    assert(r.cache_hits == 1u);
    assert(memcmp(w_dst, w_src, sizeof(w_src)) == 0);
    assert(memcmp(s_dst, s_src, sizeof(s_src)) == 0);
    ple_plan_release(&r);
    return 0;
}
""",
                encoding="utf-8",
            )
            bin_p = Path(tmp) / "p08_p2_verify"
            subprocess.run(
                [
                    cc_bin,
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{REPO_ROOT / 'csrc'}",
                    str(c_drv),
                    "-o",
                    str(bin_p),
                    "-ldl",
                ],
                check=True,
            )
            self.assertIn(b"PLE_SLRU_PACKED_SCALES_V080", bin_p.read_bytes())
            env_run = dict(os.environ)
            env_run.update(
                {
                    "DS41_ENGRAM_LRU_LIB": str(engram_so),
                    "SPARK_ENGRAM_SLRU": "1",
                    "SPARK_ENGRAM_SLRU_BUDGET_MIB": "64",
                    "SPARK_V070_ENGRAM_RIGHTSIZE": "0",
                    "SPARK_V071_SLRU_EXACT_BUDGET": "0",
                }
            )
            subprocess.run([str(bin_p)], env=env_run, check=True)

    def test_10_round1_p0_9_p1_11_p1_12_p1_13_and_p2_router_and_gateway_contracts(
        self,
    ) -> None:
        """[R] #538 P0-9, P1-11, P1-12, P1-13, P2: 0-ULP tool order, UMA/stale 503, affinity independence, leak-free gateway."""
        import asyncio
        import http.client
        import http.server

        import scripts.api_gateway_v071 as gw
        from scripts.prefix_router import (
            NoEligibleBackendError,
            PrefixAffinityRouter,
            extract_chained_prefix_checkpoints,
            parse_backend_urls,
        )

        # 1. P0-9 [R]: Tools `[z_tool, a_tool]` with schema keys `{"z": 1, "a": 2}` MUST NOT be reordered!
        orig_payload = {
            "model": "DeepSeek-V4.1-Flash-1214",
            "tools": [
                {"type": "function", "function": {"name": "z_tool", "parameters": {"z": 1, "a": 2}}},
                {"type": "function", "function": {"name": "a_tool", "parameters": {"y": 3, "b": 4}}},
            ],
            "messages": [{"role": "user", "content": "call tool"}],
        }
        raw_in = json.dumps(orig_payload).encode("utf-8")
        out_b, out_d, _, _ = gw.normalize_chat_request(raw_in, canonicalize_prefix_tools=True)
        assert out_d is not None
        self.assertEqual([t["function"]["name"] for t in out_d["tools"]], ["z_tool", "a_tool"])
        self.assertEqual(list(out_d["tools"][0]["function"]["parameters"].keys()), ["z", "a"])
        out_parsed = json.loads(out_b.decode("utf-8"))
        self.assertEqual([t["function"]["name"] for t in out_parsed["tools"]], ["z_tool", "a_tool"])
        self.assertEqual(list(out_parsed["tools"][0]["function"]["parameters"].keys()), ["z", "a"])

        # 2. P1-12 [R]: Shared `X-Affinity-Key` MUST keep content checkpoints independent!
        #    After a 10K-token (~40 KB) warm request, an unrelated 20K-token (~80 KB) request with
        #    the SAME `X-Affinity-Key` MUST reserve all ~20,000 uncached tokens (NEVER 0)!
        backends = parse_backend_urls(["http://127.0.0.1:19101", "http://127.0.0.1:19102"])
        for b in backends:
            b.record_dual_node_uma(3850.0, 3800.0)
        router = PrefixAffinityRouter(backends, enable_v071_lpm=True)
        hdr_aff = {"Authorization": "Bearer t1", "X-Affinity-Key": "shared-workspace-key"}
        plan_10k = extract_chained_prefix_checkpoints(
            hdr_aff,
            {"model": "m", "messages": [{"role": "user", "content": "ALPHA_CTX_" * 4000}]},  # ~10K tok
        )
        router.record_warm_plan(plan_10k, backends[0])
        plan_20k_unrelated = extract_chained_prefix_checkpoints(
            hdr_aff,
            {"model": "m", "messages": [{"role": "user", "content": "OMEGA_UNRELATED_" * 5000}]},  # ~20K tok
        )
        _, _, est_uncached_20k, _ = router.select_backend_lpm(plan_20k_unrelated)
        self.assertEqual(est_uncached_20k, plan_20k_unrelated.total_est_tokens)
        self.assertGreaterEqual(est_uncached_20k, 19_000)

        # 3. P1-11 + P1-12 + P1-13 + P2 [R] over live loopback HTTP servers!
        uma_mib_state = [3800.0, 3800.0]
        force_status = [200]
        received_tool_orders: list[list[str]] = []
        metrics_auth_seen: list[str] = []

        def _make_mock_up(idx: int) -> http.server.ThreadingHTTPServer:
            class _H(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, fmt: str, *args: object) -> None:
                    pass

                def do_GET(self) -> None:
                    if self.path == "/metrics":
                        auth = self.headers.get("Authorization", "")
                        metrics_auth_seen.append(auth)
                        if auth != "Bearer p11-secret":
                            self.send_response(401)
                            self.end_headers()
                            return
                        body_m = (
                            f"vllm:num_requests_running 0\n"
                            f"vllm:num_requests_waiting 0\n"
                            f"vllm:kv_cache_usage_perc 0.10\n"
                            f'spark:mem_available_mib{{node="head"}} {uma_mib_state[idx]}\n'
                            f'spark:mem_available_mib{{node="worker"}} {uma_mib_state[idx]}\n'
                        ).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/plain")
                        self.send_header("Content-Length", str(len(body_m)))
                        self.end_headers()
                        self.wfile.write(body_m)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{}")

                def do_POST(self) -> None:
                    cl = int(self.headers.get("Content-Length") or "0")
                    doc = json.loads(self.rfile.read(cl)) if cl > 0 else {}
                    if isinstance(doc.get("tools"), list):
                        received_tool_orders.append(
                            [t["function"]["name"] for t in doc["tools"]]
                        )
                    st = force_status[0]
                    out = json.dumps({"ok": st == 200}).encode("utf-8")
                    self.send_response(st)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)

            s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
            threading.Thread(target=s.serve_forever, daemon=True).start()
            return s

        u0 = _make_mock_up(0)
        u1 = _make_mock_up(1)
        cfg = gw.GatewayConfig(
            api_key="p11-secret",
            listen_hosts=["127.0.0.1"],
            port=0,
            upstream_backends=[
                f"http://127.0.0.1:{u0.server_address[1]}",
                f"http://127.0.0.1:{u1.server_address[1]}",
            ],
            enable_prefix_router=True,
            poll_metrics=True,
            poll_interval_s=0.2,
            telemetry_max_age_s=2.0,
        )
        lanes = gw.SplitLaneController(foreground_limit=2, foreground_timeout_s=0.2)
        gw_srv = gw.GatewayServer(("127.0.0.1", 0), gw.GatewayHandler, config=cfg, lanes=lanes)
        gw_port = gw_srv.server_address[1]
        gw_th = threading.Thread(target=gw_srv.serve_forever, daemon=True)
        gw_th.start()

        def _gw_post(payload_obj: dict[str, object]) -> int:
            c = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=3.0)
            raw = json.dumps(payload_obj).encode("utf-8")
            c.request(
                "POST",
                "/v1/chat/completions",
                raw,
                {
                    "Authorization": "Bearer p11-secret",
                    "Content-Type": "application/json",
                    "Content-Length": str(len(raw)),
                },
            )
            r = c.getresponse()
            _ = r.read()
            st = r.status
            c.close()
            return st

        try:
            # Authenticated polling ran automatically on GatewayServer startup!
            self.assertIn("Bearer p11-secret", metrics_auth_seen)
            self.assertTrue(all(b.mem_available_mib == 3800.0 for b in gw_srv.router.backends))

            # Failed 500 upstream response MUST NOT publish warmth into prefix_dir (P1-12)!
            force_status[0] = 500
            self.assertEqual(
                _gw_post(
                    {
                        "model": "DeepSeek-V4.1-Flash-1214",
                        "tools": orig_payload["tools"],
                        "messages": [{"role": "user", "content": "FAIL_REQ_" * 400}],
                    }
                ),
                500,
            )
            self.assertEqual(gw_srv.router.prefix_dir.live_entries, 0)
            self.assertEqual(received_tool_orders[-1], ["z_tool", "a_tool"])  # P0-9 verified on wire!

            # Also verify async PrefixAffinityRouter preserves `[z_tool, a_tool]` verbatim & skips warmth on 500!
            async def _check_async_router() -> None:
                ar = PrefixAffinityRouter(
                    parse_backend_urls(
                        [
                            f"http://127.0.0.1:{u0.server_address[1]}",
                            f"http://127.0.0.1:{u1.server_address[1]}",
                        ]
                    ),
                    api_key="p11-secret",
                    enable_v071_lpm=True,
                )
                await ar.poll_all_backends()
                asrv = await asyncio.start_server(ar.handle_client, "127.0.0.1", 0)
                aport = asrv.sockets[0].getsockname()[1]
                try:
                    reader, writer = await asyncio.open_connection("127.0.0.1", aport)
                    req_b = json.dumps(orig_payload).encode("utf-8")
                    writer.write(
                        (
                            f"POST /v1/chat/completions HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{aport}\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: {len(req_b)}\r\n"
                            f"Connection: close\r\n\r\n"
                        ).encode("latin-1")
                        + req_b
                    )
                    await writer.drain()
                    resp_all = await reader.read()
                    writer.close()
                    await writer.wait_closed()
                    self.assertIn(b"HTTP/1.1 500", resp_all)
                    self.assertEqual(ar.prefix_dir.live_entries, 0)
                finally:
                    asrv.close()
                    await asrv.wait_closed()

            asyncio.run(_check_async_router())
            self.assertEqual(received_tool_orders[-1], ["z_tool", "a_tool"])
            force_status[0] = 200

            # P1-11 [R]: Drop BOTH backends to 100 MiB (< 1,536 MiB floor) -> MUST reject with 503!
            uma_mib_state[0] = 100.0
            uma_mib_state[1] = 100.0
            gw_srv.router.poll_all_backends_sync()
            with self.assertRaises(NoEligibleBackendError):
                gw_srv.router.select_backend_lpm(plan_10k)
            self.assertEqual(_gw_post({"model": "m", "messages": [{"role": "user", "content": "x"}]}), 503)

            # Restore UMA, then simulate stale telemetry -> MUST reject with 503!
            gw_srv.router.stop_threaded_polling()
            uma_mib_state[0] = 3800.0
            uma_mib_state[1] = 3800.0
            gw_srv.router.poll_all_backends_sync()
            for b in gw_srv.router.backends:
                b.last_health_ts = time.time() - 60.0
                b.last_uma_ts = time.time() - 60.0
                b.last_check_ts = b.last_health_ts
            gw_srv.router.require_fresh_telemetry = True
            self.assertEqual(_gw_post({"model": "m", "messages": [{"role": "user", "content": "x"}]}), 503)
            gw_srv.router.poll_all_backends_sync()

            # P1-13 [R]: Fault injection in prefix extraction & HTTPConnection MUST release lane & reservation!
            with mock.patch.object(
                gw, "extract_chained_prefix_checkpoints", side_effect=RuntimeError("boom-extract")
            ):
                with contextlib.suppress(Exception):
                    _gw_post({"model": "m", "messages": [{"role": "user", "content": "x"}]})
            self.assertEqual(lanes.snapshot()["foreground"]["inflight"], 0)

            real_http_conn = http.client.HTTPConnection

            def _fail_upstream_conn(host: str, port: int | None = None, **kw: object) -> object:
                if port == gw_port:
                    return real_http_conn(host, port, **kw)  # type: ignore[arg-type]
                raise ValueError("bad-upstream-conn-ctor")

            with mock.patch.object(
                gw.http.client, "HTTPConnection", side_effect=_fail_upstream_conn
            ):
                self.assertEqual(
                    _gw_post({"model": "m", "messages": [{"role": "user", "content": "x"}]}),
                    503,
                )
            self.assertEqual(lanes.snapshot()["foreground"]["inflight"], 0)
            self.assertTrue(
                all(b.inflight == 0 and b.pending_reserved_tokens == 0 for b in gw_srv.router.backends)
            )

            # Re-poll healthy upstreams after injected connection failure, then verify P2 rollback!
            gw_srv.router.poll_all_backends_sync()
            gw_srv.router.enable_v071_lpm = False
            before_dir = gw_srv.router.prefix_dir.live_entries
            self.assertEqual(
                _gw_post({"model": "m", "messages": [{"role": "user", "content": "ROLLBACK_" * 400}]}),
                200,
            )
            self.assertEqual(gw_srv.router.prefix_dir.live_entries, before_dir)
            self.assertGreater(len(gw_srv.router._warm_prefixes), 0)
        finally:
            # P1-13 [R]: Asynchronous shutdown helper completes quickly with zero deadlock!
            sh_th = gw.dispatch_servers_shutdown_async([gw_srv], gw_srv.router)
            sh_th.join(timeout=3.0)
            self.assertFalse(sh_th.is_alive())
            gw_th.join(timeout=2.0)
            u0.shutdown()
            u0.server_close()
            u1.shutdown()
            u1.server_close()

    def test_11_round1_p0_10_p0_11_and_p1_16_zerocopy_out_of_order_quarantine_and_bounded_relay(
        self,
    ) -> None:
        """[R] #538 P0-10, P0-11, P1-16: Out-of-order ZC acks, keep-alive seq tracking, MAP_FIXED quarantine, & pre-alloc L3/relay cap."""
        import http.client
        import http.server
        import tracemalloc

        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            encode_skv3_block,
            offload_key_to_sha256,
            open_kv_nvme_store,
        )
        from scripts.kvpeer_v080 import (
            DS41_SKVB_V2_FLAG_CRC32C,
            DS41_SKVB_V2_FLAG_HTTP_CHUNKED,
            DS41_SKVB_V2_FLAG_ZEROCOPY,
            SKV3_HEADER_STRUCT,
            SKV3_MAGIC,
            ZeroDictKVPeerStoreV080,
            _KVPeerRequestHandler,
            _ThreadedKVPeerServer,
        )

        lib_path = _ensure_csrc_built()
        lib = ctypes.CDLL(str(lib_path))
        lib.ds41_kv_ro_index_open.argtypes = [ctypes.c_char_p]
        lib.ds41_kv_ro_index_open.restype = ctypes.c_void_p
        lib.ds41_kv_ro_index_close.argtypes = [ctypes.c_void_p]
        lib.ds41_kv_ro_index_close.restype = None
        lib.ds41_kv_ro_index_stream_skvb_v2_to_fd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CKvStreamV2Stats),
        ]
        lib.ds41_kv_ro_index_stream_skvb_v2_to_fd.restype = ctypes.c_int
        lib.ds41_kv_recv_skvb_from_fd.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(_CKvRecvItem),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.ds41_kv_recv_skvb_from_fd.restype = ctypes.c_int
        lib.ds41_kv_stream_v2_busy_mask.argtypes = []
        lib.ds41_kv_stream_v2_busy_mask.restype = ctypes.c_uint32
        lib.ds41_kv_stream_v2_quarantined_mask.argtypes = []
        lib.ds41_kv_stream_v2_quarantined_mask.restype = ctypes.c_uint32
        lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test.argtypes = [ctypes.c_int]
        lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test.restype = None
        lib.ds41_kv_stream_v2_set_fail_remap_mask_for_test.argtypes = [ctypes.c_uint32]
        lib.ds41_kv_stream_v2_set_fail_remap_mask_for_test.restype = None
        lib.ds41_kv_stream_v2_reset_quarantine_for_test.argtypes = []
        lib.ds41_kv_stream_v2_reset_quarantine_for_test.restype = None

        with tempfile.TemporaryDirectory() as tmp:
            ring_p = Path(tmp) / "p011_ring.bin"
            store = open_kv_nvme_store(
                str(ring_p), 32 * 1024 * 1024, prefer_native=True, register_cuda=False
            )
            n_blks = 10
            blk_sz = 131072
            shas = [offload_key_to_sha256(f"p011-k-{i}", namespace="ds41v2") for i in range(n_blks)]
            payloads: list[bytes] = []
            c_bufs: list[ctypes.Array[ctypes.c_ubyte]] = []
            ops: list[tuple[int, int]] = []
            for i in range(n_blks):
                p = bytes([(i * 29 + 11) & 0xFF]) * blk_sz
                payloads.append(p)
                cb = (ctypes.c_ubyte * blk_sz).from_buffer_copy(p)
                c_bufs.append(cb)
                ops.append((ctypes.addressof(cb), blk_sz))
            wid = store.submit_write_batch(shas, ops)
            ok_w, _ = store.wait(wid)
            self.assertTrue(ok_w)
            store.sync_index()
            store.close()

            ro = lib.ds41_kv_ro_index_open(str(ring_p).encode("utf-8"))
            self.assertTrue(bool(ro))
            try:
                flat_keys = b"".join(shas)

                # 1. P0-10 + P0-11 [R]: `sim_mode=3` delivers out-of-order + holey completions
                #    (e.g. [4..7] BEFORE [0..3], and ID 1 before ID 0) across TWO consecutive
                #    requests on the SAME keep-alive socketpair!
                lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(3)
                s_srv, s_cli = socket.socketpair()
                try:
                    for round_idx in range(2):
                        v2_st = _CKvStreamV2Stats()
                        srv_rc = [0]

                        def _send_round() -> None:
                            srv_rc[0] = int(
                                lib.ds41_kv_ro_index_stream_skvb_v2_to_fd(
                                    ctypes.c_void_p(ro),
                                    ctypes.c_int(s_srv.fileno()),
                                    ctypes.c_char_p(flat_keys),
                                    ctypes.c_uint32(n_blks),
                                    ctypes.c_uint32(64 * 1024 * 1024),
                                    ctypes.c_uint32(4000),
                                    ctypes.c_uint32(
                                        DS41_SKVB_V2_FLAG_HTTP_CHUNKED
                                        | DS41_SKVB_V2_FLAG_CRC32C
                                        | DS41_SKVB_V2_FLAG_ZEROCOPY
                                    ),
                                    ctypes.byref(v2_st),
                                )
                            )

                        th = threading.Thread(target=_send_round, daemon=True)
                        th.start()

                        dst_bufs = [(ctypes.c_ubyte * blk_sz)() for _ in range(n_blks)]
                        recv_items = (_CKvRecvItem * n_blks)()
                        for i in range(n_blks):
                            for b_i in range(32):
                                recv_items[i].key[b_i] = shas[i][b_i]
                            recv_items[i].dst_ptr = ctypes.addressof(dst_bufs[i])
                            recv_items[i].dst_cap = blk_sz
                        emitted = ctypes.c_uint32(0)
                        crc_errs = ctypes.c_uint32(0)
                        rrc = int(
                            lib.ds41_kv_recv_skvb_from_fd(
                                ctypes.c_int(s_cli.fileno()),
                                recv_items,
                                ctypes.c_uint32(n_blks),
                                ctypes.c_uint32(1),
                                ctypes.c_uint32(1),
                                ctypes.c_uint32(64 * 1024 * 1024),
                                ctypes.c_uint32(4000),
                                ctypes.byref(emitted),
                                ctypes.byref(crc_errs),
                            )
                        )
                        th.join(timeout=4.0)
                        self.assertFalse(th.is_alive(), f"Hang in round {round_idx}")
                        self.assertEqual(srv_rc[0], 0)
                        self.assertEqual(rrc, 0)
                        self.assertEqual(v2_st.zc_sends, n_blks)
                        self.assertEqual(v2_st.zc_completions, n_blks)
                        self.assertEqual(lib.ds41_kv_stream_v2_busy_mask(), 0)
                        for i in range(n_blks):
                            self.assertEqual(bytes(dst_bufs[i]), payloads[i])
                finally:
                    s_srv.close()
                    s_cli.close()

                # 2. P0-11 [R]: Simulated failed MAP_FIXED remap on slot bit 0 MUST quarantine bit 0!
                lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(2)
                lib.ds41_kv_stream_v2_set_fail_remap_mask_for_test(0x1)
                s_srv_q, s_cli_q = socket.socketpair()
                try:
                    stop_d = threading.Event()

                    def _drain_q() -> None:
                        s_cli_q.settimeout(0.05)
                        while not stop_d.is_set():
                            try:
                                if not s_cli_q.recv(65536):
                                    break
                            except OSError:
                                continue

                    td = threading.Thread(target=_drain_q, daemon=True)
                    td.start()
                    v2_q = _CKvStreamV2Stats()
                    rc_q = int(
                        lib.ds41_kv_ro_index_stream_skvb_v2_to_fd(
                            ctypes.c_void_p(ro),
                            ctypes.c_int(s_srv_q.fileno()),
                            ctypes.c_char_p(flat_keys),
                            ctypes.c_uint32(n_blks),
                            ctypes.c_uint32(64 * 1024 * 1024),
                            ctypes.c_uint32(80),
                            ctypes.c_uint32(
                                DS41_SKVB_V2_FLAG_HTTP_CHUNKED
                                | DS41_SKVB_V2_FLAG_CRC32C
                                | DS41_SKVB_V2_FLAG_ZEROCOPY
                            ),
                            ctypes.byref(v2_q),
                        )
                    )
                    stop_d.set()
                    td.join(timeout=2.0)
                    self.assertEqual(rc_q, -errno.ETIMEDOUT)
                    # Bit 0 failed MAP_FIXED -> MUST remain quarantined & busy!
                    self.assertEqual(lib.ds41_kv_stream_v2_quarantined_mask(), 0x1)
                    self.assertEqual(lib.ds41_kv_stream_v2_busy_mask(), 0x1)
                finally:
                    lib.ds41_kv_stream_v2_reset_quarantine_for_test()
                    lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(0)
                    s_srv_q.close()
                    s_cli_q.close()
                self.assertEqual(lib.ds41_kv_stream_v2_busy_mask(), 0)

                # 3. P1-16 [R] (#538 & #546):
                #    - Valid `6 MiB + 1` SKV3 L3 file MUST be a NONDESTRUCTIVE miss (kept on disk, 0 crc_failures)!
                #    - Corrupt truncated SKV3 L3 file MUST be unlinked & counted in crc_failures!
                #    - Oversized 128 MiB relay header MUST be rejected BEFORE reading/allocating body bytes!
                shared_dir = Path(tmp) / "l3_shared"
                sha_oversized_l3 = "a" * 64
                p_over_l3 = shared_dir / "blocks" / "aa" / f"{sha_oversized_l3}.kv"
                p_over_l3.parent.mkdir(parents=True, exist_ok=True)
                over_len = 6 * 1024 * 1024 + 1
                with open(p_over_l3, "wb") as fh:
                    fh.write(SKV3_HEADER_STRUCT.pack(SKV3_MAGIC, 1, over_len, 0x12345678))
                    fh.truncate(SKV3_HEADER_STRUCT.size + over_len)

                sha_corrupt_l3 = "d" * 64
                p_corrupt_l3 = shared_dir / "blocks" / "dd" / f"{sha_corrupt_l3}.kv"
                p_corrupt_l3.parent.mkdir(parents=True, exist_ok=True)
                p_corrupt_l3.write_bytes(b"BAD!" + (b"\x00" * 32))

                sha_valid_l3 = "b" * 64
                valid_l3_payload = b"L3_OK_" * 4096
                p_ok_l3 = shared_dir / "blocks" / "bb" / f"{sha_valid_l3}.kv"
                p_ok_l3.parent.mkdir(parents=True, exist_ok=True)
                p_ok_l3.write_bytes(encode_skv3_block(valid_l3_payload))

                sha_giant_relay = "c" * 64
                relay_body_writes = [0]

                class _GiantRelayHandler(http.server.BaseHTTPRequestHandler):
                    protocol_version = "HTTP/1.1"

                    def log_message(self, fmt: str, *args: object) -> None:
                        pass

                    def do_GET(self) -> None:
                        req_sha = self.path.rsplit("/", 1)[-1].strip().lower()
                        if req_sha != sha_giant_relay:
                            self.send_response(404)
                            self.send_header("Content-Length", "0")
                            self.end_headers()
                            return
                        # Advertise 128 MiB in headers; server MUST reject from headers without reading body!
                        self.send_response(200)
                        self.send_header("X-Spark-KV-SHA256", sha_giant_relay)
                        self.send_header("X-Spark-KV-Bytes", str(128 * 1024 * 1024))
                        self.send_header("Content-Length", str(128 * 1024 * 1024))
                        self.send_header("X-Spark-KV-CRC32", "12345678")
                        self.end_headers()
                        try:
                            self.wfile.write(b"Z" * 65536)
                            relay_body_writes[0] += 1
                        except OSError:
                            pass

                relay_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _GiantRelayHandler)
                threading.Thread(target=relay_srv.serve_forever, daemon=True).start()
                peer_ro2 = ZeroDictKVPeerStoreV080(
                    ring_path=str(ring_p),
                    shared_dir=str(shared_dir),
                    prefer_c_lib=True,
                )
                peer_srv2 = _ThreadedKVPeerServer(
                    ("127.0.0.1", 0),
                    _KVPeerRequestHandler,
                    store=peer_ro2,
                    api_key="p16-key",
                    max_response_bytes=128 * 1024 * 1024,
                    relay_url=f"http://127.0.0.1:{relay_srv.server_address[1]}",
                    enable_stream_batch=True,
                    enable_v2=True,
                )
                threading.Thread(target=peer_srv2.serve_forever, daemon=True).start()
                tracemalloc.start()
                try:
                    snap_before = tracemalloc.take_snapshot()
                    c = http.client.HTTPConnection(
                        "127.0.0.1", peer_srv2.server_address[1], timeout=4.0
                    )
                    c.request(
                        "POST",
                        "/v1/kv/blocks/fetch-batch",
                        body=json.dumps(
                            {"keys": [sha_oversized_l3, sha_corrupt_l3, sha_giant_relay, sha_valid_l3]}
                        ),
                        headers={
                            "Authorization": "Bearer p16-key",
                            "Content-Type": "application/json",
                            "X-Spark-Accept-SKVB-CRC": "crc32c,ieee",
                        },
                    )
                    resp = c.getresponse()
                    raw_skvb = resp.read()
                    c.close()
                    self.assertEqual(resp.status, 200)
                    self.assertIn(valid_l3_payload, raw_skvb)
                    self.assertTrue(p_over_l3.exists())  # Valid 6MiB+1 SKV3 preserved nondestructively!
                    self.assertFalse(p_corrupt_l3.exists())  # Genuinely corrupt SKV3 unlinked!
                    self.assertEqual(peer_ro2.crc_failures, 1)  # Only sha_corrupt_l3 counted!

                    snap_after = tracemalloc.take_snapshot()
                    py_delta = sum(
                        stat.size_diff for stat in snap_after.compare_to(snap_before, "filename")
                    )
                    # Even with _PY_STAGING_POOL_V2 6 MiB lazy slab init, delta is strictly << 16 MiB (never 128 MiB!)
                    self.assertLess(py_delta, 8 * 1024 * 1024)
                finally:
                    tracemalloc.stop()
                    peer_srv2.shutdown()
                    peer_srv2.server_close()
                    peer_ro2.close()
                    relay_srv.shutdown()
                    relay_srv.server_close()
            finally:
                lib.ds41_kv_stream_v2_reset_quarantine_for_test()
                lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(0)
                lib.ds41_kv_ro_index_close(ctypes.c_void_p(ro))

    def test_12_round1_p1_14_and_p1_15_qos_concurrent_init_cas_race_unified_ring_env_and_2_4_8_16(
        self,
    ) -> None:
        """[R] #538 P1-14 + P1-15: Serialized .qos init, 64-bit ctrl CAS race safety, saturated -EBUSY, SPARK_KV_NVME_RING_PATH, & 2->4->8->16."""
        import contextlib as _ctxlib

        from patches.spark_ds41_trellismx.engram_slru_patch import patch_row_plan_source
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            _resolve_local_ring_path,
            offload_key_to_sha256,
            open_kv_nvme_store,
        )

        lib_path = _ensure_csrc_built()
        lib = ctypes.CDLL(str(lib_path))
        lib.ds41_nvme_qos_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32]
        lib.ds41_nvme_qos_open.restype = ctypes.c_void_p
        lib.ds41_nvme_qos_close.argtypes = [ctypes.c_void_p]
        lib.ds41_nvme_qos_close.restype = None
        lib.ds41_nvme_qos_enter.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.ds41_nvme_qos_enter.restype = ctypes.c_int
        lib.ds41_nvme_qos_exit.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.ds41_nvme_qos_exit.restype = None
        lib.ds41_nvme_qos_snapshot.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(_CNvmeQosStats),
        ]
        lib.ds41_nvme_qos_snapshot.restype = ctypes.c_int

        # 1. P1-15: Unified `SPARK_KV_NVME_RING_PATH` recognized by both connector & C99 Engram patcher!
        with mock.patch.dict(
            os.environ, {"SPARK_KV_NVME_RING_PATH": "/tmp/unified_ring.bin"}, clear=False
        ):
            self.assertEqual(_resolve_local_ring_path(), "/tmp/unified_ring.bin")
        sample_patched = patch_row_plan_source(
            "#include <time.h>\n"
            "#define PLE_NO_MISS 0xFFFFFFFFu\n"
            "typedef struct {\n"
            "    size_t max_lookups;\n"
            "    size_t weight_bytes;\n"
            "    size_t scale_bytes;\n"
            "    size_t cache_sets;\n"
            "    size_t cache_populated;\n"
            "    size_t miss_count;\n"
            "    size_t job_count;\n"
            "    bool has_staged_misses;\n"
            "    bool miss_is_prefill;\n"
            "    const char *miss_src_weights;\n"
            "    const char *miss_src_scales;\n"
            "    void *miss_weights;\n"
            "    uint32_t *miss_lookups;\n"
            "    int64_t *miss_ids;\n"
            "    void *miss_scales;\n"
            "    uint64_t cache_hits, cache_misses;\n"
            "} ple_plan_t;\n"
            "static inline void ple_stash_job(ple_plan_t *r, size_t j) { (void)r; (void)j; }\n"
            "void ple_plan_release(ple_plan_t *reader) {\n"
            "    free(reader->miss_scales);\n"
            "}\n"
            "int ple_plan_init(ple_plan_t *reader, size_t max_lookups, size_t cache_rows) {\n"
            "    if (cache_rows > 0) {\n"
            "        (void)reader;\n"
            "    }\n"
            "    (void)max_lookups;\n"
            "    return 0;\n"
            "}\n"
            "static inline void ple_cache_commit(ple_plan_t *reader) {\n"
            "    if (!reader->miss_count) return;\n"
            "    const char *w_base = reader->miss_src_weights;\n"
            "    const char *s_base = reader->miss_src_scales;\n"
            "    bool is_prefill = reader->miss_is_prefill;\n"
            "    (void)w_base; (void)s_base; (void)is_prefill;\n"
            "}\n"
            "void ple_plan(ple_plan_t *reader, const char *ids, size_t count, char *dst_weights, char *dst_scales, bool dst_is_cached) {\n"
            "    int64_t step_seen_id[64];\n"
            "    (void)step_seen_id;\n"
            "    bool use_cache = reader->cache_sets > 0 && (count <= reader->max_lookups || dst_is_cached);\n"
            "    bool check_cache = use_cache && reader->cache_populated > 0;\n"
            "    bool fill_cache = use_cache;\n"
            "    (void)check_cache;\n"
            "    for (size_t i = 0; i < count; i++) {\n"
            "        int64_t id = 0;\n"
            "        (void)ids;\n"
            "        uint32_t frag_miss = PLE_NO_MISS;\n"
            "        if (use_cache) {\n"
            "            (void)frag_miss;\n"
            "        }\n"
            "    }\n"
            "    (void)dst_weights; (void)dst_scales;\n"
            "}\n"
        )
        self.assertIn('getenv("SPARK_KV_NVME_RING_PATH")', sample_patched)
        self.assertIn('getenv("SPARK_NVME_KV_RING_PATH")', sample_patched)
        self.assertIn("reader->qos_enter(reader->qos_handle, 1u) > 0", sample_patched)

        with tempfile.TemporaryDirectory() as tmp:
            ring_p = Path(tmp) / "p14_ring.bin"
            qos_p = Path(f"{ring_p}.qos")
            qos_b = str(qos_p).encode("utf-8")

            # 2. P1-14 [R]: 8 concurrent openers racing first-time `<ring>.qos` creation + enter,
            #    followed by concurrent short-lease snapshot reclamation vs live enter/exit!
            barrier = threading.Barrier(8)
            handles: list[int] = []
            h_lock = threading.Lock()

            def _open_and_enter() -> None:
                barrier.wait(timeout=5.0)
                h = lib.ds41_nvme_qos_open(qos_b, 0, 2000)
                assert h
                rc = int(lib.ds41_nvme_qos_enter(ctypes.c_void_p(h), 1))
                assert rc > 0
                with h_lock:
                    handles.append(int(h))

            ths = [threading.Thread(target=_open_and_enter) for _ in range(8)]
            for t in ths:
                t.start()
            for t in ths:
                t.join(timeout=5.0)
            self.assertEqual(len(handles), 8)

            q_st = _CNvmeQosStats()
            self.assertEqual(lib.ds41_nvme_qos_snapshot(qos_b, 2000, ctypes.byref(q_st)), 0)
            self.assertEqual(q_st.tier0_inflight_ops, 8)

            # Fill remaining 8 slots (total 16 slots active!) and verify 17th handle returns -EBUSY (< 0)!
            extra_handles: list[int] = []
            for _ in range(8):
                eh = lib.ds41_nvme_qos_open(qos_b, 1, 2000)
                self.assertTrue(bool(eh))
                self.assertGreater(lib.ds41_nvme_qos_enter(ctypes.c_void_p(eh), 1), 0)
                extra_handles.append(int(eh))

            h_17 = lib.ds41_nvme_qos_open(qos_b, 2, 2000)
            self.assertTrue(bool(h_17))
            self.assertEqual(lib.ds41_nvme_qos_enter(ctypes.c_void_p(h_17), 1), -errno.EBUSY)
            # Exiting an un-admitted 17th handle MUST be a clean no-op leaving all 16 slots intact!
            lib.ds41_nvme_qos_exit(ctypes.c_void_p(h_17), 1)
            lib.ds41_nvme_qos_close(ctypes.c_void_p(h_17))

            for eh in extra_handles:
                lib.ds41_nvme_qos_exit(ctypes.c_void_p(eh), 1)
                lib.ds41_nvme_qos_close(ctypes.c_void_p(eh))
            for h in handles:
                lib.ds41_nvme_qos_exit(ctypes.c_void_p(h), 1)
                lib.ds41_nvme_qos_close(ctypes.c_void_p(h))

            self.assertEqual(lib.ds41_nvme_qos_snapshot(qos_b, 2000, ctypes.byref(q_st)), 0)
            self.assertEqual(q_st.tier0_inflight_ops, 0)
            self.assertEqual(q_st.tier1_inflight_ops, 0)

            # 3. P1-14 concurrent stale-reclaim vs live enter/exit stress!
            stop_race = threading.Event()
            race_h = lib.ds41_nvme_qos_open(qos_b, 0, 30)  # 30 ms lease
            self.assertTrue(bool(race_h))

            def _reclaimer() -> None:
                st_tmp = _CNvmeQosStats()
                while not stop_race.is_set():
                    lib.ds41_nvme_qos_snapshot(qos_b, 20, ctypes.byref(st_tmp))
                    time.sleep(0.001)

            r_th = threading.Thread(target=_reclaimer, daemon=True)
            r_th.start()
            try:
                for _ in range(120):
                    if lib.ds41_nvme_qos_enter(ctypes.c_void_p(race_h), 2) > 0:
                        time.sleep(0.0005)
                        lib.ds41_nvme_qos_exit(ctypes.c_void_p(race_h), 2)
            finally:
                stop_race.set()
                r_th.join(timeout=2.0)
                lib.ds41_nvme_qos_close(ctypes.c_void_p(race_h))

            self.assertEqual(lib.ds41_nvme_qos_snapshot(qos_b, 2000, ctypes.byref(q_st)), 0)
            self.assertEqual(q_st.tier0_inflight_ops, 0)

            # 4. P1-15 [R]: Verify exact geometric `2 -> 4 -> 8 -> 16` step-up (NEVER jumping 4 -> 16)!
            with mock.patch.dict(
                os.environ,
                {
                    "SPARK_V080_NVME_QOS": "1",
                    "SPARK_KV_NVME_RING_PATH": str(ring_p),
                },
                clear=False,
            ):
                t0 = lib.ds41_nvme_qos_open(qos_b, 0, 2000)
                store = open_kv_nvme_store(
                    str(ring_p), 64 * 1024 * 1024, prefer_native=True, register_cuda=False
                )
                try:
                    blk_sz = 65536
                    cb = (ctypes.c_ubyte * blk_sz).from_buffer_copy(b"\x33" * blk_sz)
                    # Force step-down to QD=2 via Tier-0 read
                    self.assertGreater(lib.ds41_nvme_qos_enter(ctypes.c_void_p(t0), 1), 0)
                    w0 = store.submit_write_batch(
                        [offload_key_to_sha256(f"step0-{i}", namespace="ds41v2") for i in range(4)],
                        [(ctypes.addressof(cb), blk_sz)] * 4,
                    )
                    self.assertTrue(store.wait(w0)[0])
                    lib.ds41_nvme_qos_snapshot(qos_b, 2000, ctypes.byref(q_st))
                    self.assertEqual(q_st.last_tier2_write_qd, 2)

                    # Release Tier-0; after 2 quiet sub-waves -> 4; after 2 more -> 8; after 2 more -> 16!
                    lib.ds41_nvme_qos_exit(ctypes.c_void_p(t0), 1)
                    time.sleep(0.003)

                    # 8 blocks starting at QD=2:
                    # sub-wave 1 (streak=1, qd=2 -> 2 ops), sub-wave 2 (streak=2 -> qd=4! -> 4 ops),
                    # sub-wave 3 (streak=1, qd=4 -> remaining 2 ops) => ends at exact `last_tier2_write_qd == 4`!
                    w4 = store.submit_write_batch(
                        [offload_key_to_sha256(f"step4-{i}", namespace="ds41v2") for i in range(8)],
                        [(ctypes.addressof(cb), blk_sz)] * 8,
                    )
                    self.assertTrue(store.wait(w4)[0])
                    lib.ds41_nvme_qos_snapshot(qos_b, 2000, ctypes.byref(q_st))
                    self.assertEqual(q_st.last_tier2_write_qd, 4)

                    # Next 8 blocks starting at QD=4 (streak=1 from previous job!):
                    # sub-wave 1 (streak=2 -> qd=8! -> all 8 ops) => ends at exact `last_tier2_write_qd == 8`!
                    w8 = store.submit_write_batch(
                        [offload_key_to_sha256(f"step8-{i}", namespace="ds41v2") for i in range(8)],
                        [(ctypes.addressof(cb), blk_sz)] * 8,
                    )
                    self.assertTrue(store.wait(w8)[0])
                    lib.ds41_nvme_qos_snapshot(qos_b, 2000, ctypes.byref(q_st))
                    self.assertEqual(q_st.last_tier2_write_qd, 8)

                    # Next 24 blocks starting at QD=8 (streak=0):
                    # sub-wave 1 (streak=1, qd=8 -> 8 ops), sub-wave 2 (streak=2 -> qd=16! -> 16 ops) => reaches 16!
                    w16 = store.submit_write_batch(
                        [offload_key_to_sha256(f"step16-{i}", namespace="ds41v2") for i in range(24)],
                        [(ctypes.addressof(cb), blk_sz)] * 24,
                    )
                    self.assertTrue(store.wait(w16)[0])
                    lib.ds41_nvme_qos_snapshot(qos_b, 2000, ctypes.byref(q_st))
                    self.assertEqual(q_st.last_tier2_write_qd, 16)
                finally:
                    with _ctxlib.suppress(Exception):
                        store.close()
                    lib.ds41_nvme_qos_close(ctypes.c_void_p(t0))

    def test_13_round2_delta_p1_11_p1_12_p1_14_p1_15_p1_16_and_new2_regressions(
        self,
    ) -> None:
        """[R]/[S] #546 Delta Closure: dual-node UMA/health split, 8,216-tok tool order, 3s-idle/2s-lease QoS, 17th critical reader, 4 slow GETs <=6MiB, & 3/4-stripe ZC slab pressure."""
        import http.client
        import http.server
        import tracemalloc

        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            encode_skv3_block,
            offload_key_to_sha256,
            open_kv_nvme_store,
        )
        from scripts.kvpeer_v080 import (
            DS41_SKVB_V2_FLAG_CRC32C,
            DS41_SKVB_V2_FLAG_HTTP_CHUNKED,
            DS41_SKVB_V2_FLAG_ZEROCOPY,
            MAX_SINGLE_KV_BLOCK_BYTES,
            ZeroDictKVPeerStoreV080,
            _KVPeerRequestHandler,
            _PY_STAGING_POOL_V2,
            _ThreadedKVPeerServer,
        )
        from scripts.prefix_router import (
            NoEligibleBackendError,
            PrefixAffinityRouter,
            extract_chained_prefix_checkpoints,
            parse_backend_urls,
        )

        # ------------------------------------------------------------------
        # 1. [P1-11] [R]:
        #    (a) Unknown UMA (0 nodes / 1 node / `/metrics` without UMA) MUST be ineligible.
        #    (b) Stale UMA MUST NOT become fresh after `/metrics=503` + `/v1/models=200`.
        # ------------------------------------------------------------------
        metrics_mode = ["dual_ok"]  # "dual_ok" | "single_node" | "no_uma" | "503"

        class _P11Upstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/metrics":
                    mode = metrics_mode[0]
                    if mode == "503":
                        self.send_response(503)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    lines = [
                        "vllm:num_requests_running 0",
                        "vllm:num_requests_waiting 0",
                        "vllm:kv_cache_usage_perc 0.12",
                    ]
                    if mode == "dual_ok":
                        lines.append('spark:mem_available_mib{node="head"} 3850')
                        lines.append('spark:mem_available_mib{node="worker"} 3650')
                    elif mode == "single_node":
                        lines.append('spark:mem_available_mib{node="head"} 3850')
                    raw_b = ("\n".join(lines) + "\n").encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(raw_b)))
                    self.end_headers()
                    self.wfile.write(raw_b)
                    return
                if self.path == "/v1/models":
                    raw_m = b'{"object":"list","data":[{"id":"m"}]}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw_m)))
                    self.end_headers()
                    self.wfile.write(raw_m)
                    return
                self.send_response(404)
                self.end_headers()

        p11_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _P11Upstream)
        threading.Thread(target=p11_srv.serve_forever, daemon=True).start()
        try:
            b_list = parse_backend_urls([f"http://127.0.0.1:{p11_srv.server_address[1]}"])
            r_p11 = PrefixAffinityRouter(
                b_list, enable_v071_lpm=True, telemetry_max_age_s=2.0, require_fresh_telemetry=True
            )
            # Brand-new unpolled backend has unknown UMA -> strictly ineligible!
            self.assertFalse(b_list[0].is_uma_eligible())
            with self.assertRaises(NoEligibleBackendError):
                r_p11.eligible_backends()

            # `/metrics=200` with NO UMA metrics -> unknown UMA -> ineligible!
            metrics_mode[0] = "no_uma"
            r_p11.poll_all_backends_sync()
            self.assertTrue(b_list[0].healthy)
            self.assertFalse(b_list[0].is_uma_eligible())
            with self.assertRaises(NoEligibleBackendError):
                r_p11.eligible_backends()

            # `/metrics=200` with ONLY 1 node (`node="head"`, missing worker) -> ineligible!
            metrics_mode[0] = "single_node"
            r_p11.poll_all_backends_sync()
            self.assertEqual(b_list[0].uma_node_count, 1)
            self.assertFalse(b_list[0].is_uma_eligible())
            with self.assertRaises(NoEligibleBackendError):
                r_p11.eligible_backends()

            # `/metrics=200` with valid dual-node UMA -> ELIGIBLE!
            metrics_mode[0] = "dual_ok"
            r_p11.poll_all_backends_sync()
            self.assertEqual(b_list[0].uma_node_count, 2)
            self.assertEqual(b_list[0].mem_available_mib, 3650.0)
            self.assertEqual(len(r_p11.eligible_backends()), 1)

            # Age `last_uma_ts` past 2.0s, then poll with `/metrics=503` + `/v1/models=200`:
            # `last_health_ts` refreshes, `last_uma_ts` MUST stay stale -> INELIGIBLE (`uma_stale`)!
            stale_ts = time.time() - 10.0
            b_list[0].last_uma_ts = stale_ts
            metrics_mode[0] = "503"
            r_p11.poll_all_backends_sync()
            self.assertTrue(b_list[0].healthy)
            self.assertGreater(b_list[0].last_health_ts, stale_ts + 5.0)
            self.assertEqual(b_list[0].last_uma_ts, stale_ts)
            with self.assertRaises(NoEligibleBackendError) as ctx_stale:
                r_p11.eligible_backends()
            self.assertEqual(ctx_stale.exception.reason, "uma_stale")
        finally:
            p11_srv.shutdown()
            p11_srv.server_close()

        # ------------------------------------------------------------------
        # 2. [P1-12] [R]: Exact 8,216-token reversed-tool declaration order repro!
        # ------------------------------------------------------------------
        b_p12 = parse_backend_urls(["http://127.0.0.1:19201", "http://127.0.0.1:19202"])
        for b in b_p12:
            b.record_dual_node_uma(3900.0, 3850.0)
        r_p12 = PrefixAffinityRouter(b_p12, enable_v071_lpm=True)
        tool_alpha = {"type": "function", "function": {"name": "alpha_op", "parameters": {"x": 1}}}
        tool_beta = {"type": "function", "function": {"name": "beta_op", "parameters": {"y": 2}}}
        # Craft exact 8,216-token estimated request (`tools_est_tokens + (stream_bytes + 3)//4 == 8216`)
        tools_ab = [tool_alpha, tool_beta]
        tools_ba = [tool_beta, tool_alpha]
        t_bytes_len = len(
            json.dumps(tools_ab, sort_keys=False, separators=(",", ":")).encode("utf-8")
        )
        t_est = t_bytes_len // 4
        target_msg_tok = 8216 - t_est
        # Account for 7-byte `\x1eR:user\x1f` framing in stream_buf
        msg_text = "M" * (target_msg_tok * 4 - 8)
        plan_ab = extract_chained_prefix_checkpoints(
            {"Authorization": "Bearer ten-p12"},
            {"model": "ds", "tools": tools_ab, "messages": [{"role": "user", "content": msg_text}]},
        )
        self.assertEqual(plan_ab.total_est_tokens, 8216)
        r_p12.record_warm_plan(plan_ab, b_p12[0])

        # Reversed tools `[tool_beta, tool_alpha]` MUST reserve ALL 8,216 uncached tokens (NEVER 2)!
        plan_ba = extract_chained_prefix_checkpoints(
            {"Authorization": "Bearer ten-p12"},
            {"model": "ds", "tools": tools_ba, "messages": [{"role": "user", "content": msg_text}]},
        )
        self.assertEqual(plan_ba.total_est_tokens, 8216)
        _, _, uncached_reversed, _ = r_p12.select_backend_lpm(plan_ba)
        self.assertEqual(uncached_reversed, 8216)

        # Identical tool order `[tool_alpha, tool_beta]` still gets full prefix cache credit!
        _, _, uncached_same, _ = r_p12.select_backend_lpm(plan_ab)
        self.assertLessEqual(uncached_same, 256)

        # ------------------------------------------------------------------
        # 3. [P1-14] & [P1-15] [R]:
        #    - 3s-idle handle with 2s lease (`260 ms` idle with `150 ms` lease) entering QoS
        #      MUST NOT be reclaimed right after entering!
        #    - 17th Tier-0 Critical Reader gets positive overflow hold (`> 0`) and throttles
        #      background writers to `QD <= 2`!
        # ------------------------------------------------------------------
        lib_path = _ensure_csrc_built()
        lib = ctypes.CDLL(str(lib_path))
        lib.ds41_nvme_qos_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32]
        lib.ds41_nvme_qos_open.restype = ctypes.c_void_p
        lib.ds41_nvme_qos_close.argtypes = [ctypes.c_void_p]
        lib.ds41_nvme_qos_close.restype = None
        lib.ds41_nvme_qos_enter.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.ds41_nvme_qos_enter.restype = ctypes.c_int
        lib.ds41_nvme_qos_exit.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.ds41_nvme_qos_exit.restype = None
        lib.ds41_nvme_qos_recommend_write_qd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.ds41_nvme_qos_recommend_write_qd.restype = ctypes.c_uint32
        lib.ds41_nvme_qos_snapshot.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(_CNvmeQosStats),
        ]
        lib.ds41_nvme_qos_snapshot.restype = ctypes.c_int
        lib.ds41_kv_ro_index_open.argtypes = [ctypes.c_char_p]
        lib.ds41_kv_ro_index_open.restype = ctypes.c_void_p
        lib.ds41_kv_ro_index_close.argtypes = [ctypes.c_void_p]
        lib.ds41_kv_ro_index_close.restype = None
        lib.ds41_kv_ro_index_stream_skvb_v2_to_fd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CKvStreamV2Stats),
        ]
        lib.ds41_kv_ro_index_stream_skvb_v2_to_fd.restype = ctypes.c_int
        lib.ds41_kv_recv_skvb_from_fd.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(_CKvRecvItem),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.ds41_kv_recv_skvb_from_fd.restype = ctypes.c_int
        lib.ds41_kv_stream_v2_busy_mask.argtypes = []
        lib.ds41_kv_stream_v2_busy_mask.restype = ctypes.c_uint32
        lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test.argtypes = [ctypes.c_int]
        lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test.restype = None

        with tempfile.TemporaryDirectory() as tmp:
            qos_b = str(Path(tmp) / "p14_idle.qos").encode("utf-8")
            # Lease = 120 ms; sit idle for 220 ms (> 120 ms active lease, < 15*120 ms idle lease),
            # then call `ds41_nvme_qos_enter`: MUST publish fresh `hb_gen` BEFORE `inflight=1`!
            h_idle = lib.ds41_nvme_qos_open(qos_b, 0, 120)
            self.assertTrue(bool(h_idle))
            try:
                time.sleep(0.22)
                self.assertGreater(lib.ds41_nvme_qos_enter(ctypes.c_void_p(h_idle), 1), 0)
                q_st = _CNvmeQosStats()
                self.assertEqual(lib.ds41_nvme_qos_snapshot(qos_b, 120, ctypes.byref(q_st)), 0)
                self.assertEqual(q_st.stale_reclaims_total, 0)
                self.assertEqual(q_st.tier0_inflight_ops, 1)
                self.assertEqual(q_st.recommended_write_qd, 2)
                lib.ds41_nvme_qos_exit(ctypes.c_void_p(h_idle), 1)
            finally:
                lib.ds41_nvme_qos_close(ctypes.c_void_p(h_idle))

            # [P1-15] [R]: Fill 16 idle handles, then open a 17th Tier-0 Critical Reader AND a
            # Tier-2 writer: 17th Tier-0 reader MUST return > 0 and force writer `recommended_write_qd == 2`!
            qos_17_b = str(Path(tmp) / "p15_17th.qos").encode("utf-8")
            t0_16 = [lib.ds41_nvme_qos_open(qos_17_b, 0, 2000) for _ in range(16)]
            h_writer = lib.ds41_nvme_qos_open(qos_17_b, 2, 2000)
            h_17th_t0 = lib.ds41_nvme_qos_open(qos_17_b, 0, 2000)
            try:
                # All 16 slots are currently idle (`inflight == 0`), so writer starts at idle QD=16
                self.assertEqual(
                    lib.ds41_nvme_qos_recommend_write_qd(ctypes.c_void_p(h_writer), 16, None), 16
                )
                # 17th Tier-0 Critical Reader enters -> publishes into shared atomic overflow hold!
                rc_17 = int(lib.ds41_nvme_qos_enter(ctypes.c_void_p(h_17th_t0), 1))
                self.assertGreater(rc_17, 0)
                self.assertEqual(
                    lib.ds41_nvme_qos_recommend_write_qd(ctypes.c_void_p(h_writer), 16, None), 2
                )
                q_st17 = _CNvmeQosStats()
                self.assertEqual(lib.ds41_nvme_qos_snapshot(qos_17_b, 2000, ctypes.byref(q_st17)), 0)
                self.assertEqual(q_st17.tier0_inflight_ops, 1)
                self.assertEqual(q_st17.recommended_write_qd, 2)

                # Exit 17th Tier-0 reader -> overflow drains to 0 & writer returns to QD=16 after 1ms holdover!
                lib.ds41_nvme_qos_exit(ctypes.c_void_p(h_17th_t0), 1)
                time.sleep(0.003)
                self.assertEqual(
                    lib.ds41_nvme_qos_recommend_write_qd(ctypes.c_void_p(h_writer), 16, None), 16
                )
            finally:
                lib.ds41_nvme_qos_close(ctypes.c_void_p(h_17th_t0))
                lib.ds41_nvme_qos_close(ctypes.c_void_p(h_writer))
                for h_i in t0_16:
                    lib.ds41_nvme_qos_close(ctypes.c_void_p(h_i))

            # ------------------------------------------------------------------
            # 4. [P1-16] [R]: 4 concurrent slow `GET /v1/kv/blocks/<sha>` requests on 3 MiB blocks
            #    MUST retain `_PY_STAGING_POOL_V2` leases through transmission and NEVER copy
            #    4 x 3 MiB = 12 MiB (or 4 x 6 MiB = 24 MiB) onto the Python heap outside the 6 MiB slab!
            # ------------------------------------------------------------------
            l3_slow_dir = Path(tmp) / "l3_slow"
            blk_3m = 3 * 1024 * 1024
            slow_shas: list[str] = []
            slow_payloads: list[bytes] = []
            for i in range(4):
                sh = f"{i + 1:064x}"
                pl = bytes([(0x30 + i) & 0xFF]) * blk_3m
                p_f = l3_slow_dir / "blocks" / sh[:2] / f"{sh}.kv"
                p_f.parent.mkdir(parents=True, exist_ok=True)
                p_f.write_bytes(encode_skv3_block(pl))
                slow_shas.append(sh)
                slow_payloads.append(pl)

            # Warm lazy 6 MiB `_PY_STAGING_POOL_V2` once before measuring concurrent GET heap delta
            w_lease = _PY_STAGING_POOL_V2.acquire(256 * 1024, time.monotonic() + 2.0)
            self.assertIsNotNone(w_lease)
            assert w_lease is not None
            _PY_STAGING_POOL_V2.release(w_lease[0], w_lease[1])

            slow_store = ZeroDictKVPeerStoreV080(shared_dir=str(l3_slow_dir), prefer_c_lib=True)
            slow_srv = _ThreadedKVPeerServer(
                ("127.0.0.1", 0),
                _KVPeerRequestHandler,
                store=slow_store,
                api_key="slow-secret",
                max_response_bytes=MAX_SINGLE_KV_BLOCK_BYTES,
                max_concurrency=4,
                stream_timeout_ms=8000,
            )
            threading.Thread(target=slow_srv.serve_forever, daemon=True).start()
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                base_cur, _ = tracemalloc.get_traced_memory()
                first_chunk_ready = threading.Barrier(3)  # 2 active inside 6 MiB slab + main observer
                allow_finish = threading.Event()
                get_ok = [False] * 4

                def _slow_getter(idx: int) -> None:
                    c = http.client.HTTPConnection(
                        "127.0.0.1", slow_srv.server_address[1], timeout=8.0
                    )
                    try:
                        c.request(
                            "GET",
                            f"/v1/kv/blocks/{slow_shas[idx]}",
                            headers={"Authorization": "Bearer slow-secret"},
                        )
                        resp = c.getresponse()
                        if resp.status != 200:
                            return
                        first = resp.read(65536)
                        if idx < 2:
                            with contextlib.suppress(threading.BrokenBarrierError):
                                first_chunk_ready.wait(timeout=3.0)
                        allow_finish.wait(timeout=4.0)
                        received_len = len(first)
                        exp_byte = slow_payloads[idx][0]
                        ok_bytes = all(b == exp_byte for b in first)
                        while True:
                            ch = resp.read(131072)
                            if not ch:
                                break
                            received_len += len(ch)
                            if ok_bytes and ch[0] != exp_byte:
                                ok_bytes = False
                        get_ok[idx] = ok_bytes and (received_len == blk_3m)
                    finally:
                        c.close()

                g_threads = [threading.Thread(target=_slow_getter, args=(gi,)) for gi in range(4)]
                for gt in g_threads:
                    gt.start()
                first_chunk_ready.wait(timeout=3.0)
                time.sleep(0.05)  # Let getters #2 and #3 queue on `_PY_STAGING_POOL_V2.acquire`
                mid_cur, mid_peak = tracemalloc.get_traced_memory()
                allow_finish.set()
                for gt in g_threads:
                    gt.join(timeout=6.0)

                self.assertEqual(get_ok, [True, True, True, True])
                # Server + 4 client threads combined heap delta stays << 3 MiB (NEVER 12-24 MiB!)
                self.assertLess(mid_cur - base_cur, 2 * 1024 * 1024)
                self.assertLess(mid_peak - base_cur, 3 * 1024 * 1024)
            finally:
                allow_finish.set()
                tracemalloc.stop()
                slow_srv.shutdown()
                slow_srv.server_close()
                slow_store.close()

            # ------------------------------------------------------------------
            # 5. [NEW-2] [R]: 4 concurrent stripes x 24 blocks (`8` slots/wave -> 3 stripes exhaust
            #    all 24 slots on Wave 1!) under `sim_mode=4` delayed ZC completions MUST drain
            #    outstanding ZC waves under slab pressure with ZERO deadlock!
            # ------------------------------------------------------------------
            ring_n2 = Path(tmp) / "new2_ring.bin"
            n_n2_blks = 24
            blk_n2_sz = 131072  # 1 chunk (256 KiB slot) per block -> 8 slots per wave!
            n2_shas = [
                offload_key_to_sha256(f"new2-blk-{i}", namespace="ds41v2")
                for i in range(n_n2_blks)
            ]
            n2_payloads: list[bytes] = []
            n2_cbufs: list[ctypes.Array[ctypes.c_ubyte]] = []
            n2_ops: list[tuple[int, int]] = []
            st_n2 = open_kv_nvme_store(
                str(ring_n2), 32 * 1024 * 1024, prefer_native=True, register_cuda=False
            )
            for i in range(n_n2_blks):
                pl = bytes([(i * 17 + 5) & 0xFF]) * blk_n2_sz
                n2_payloads.append(pl)
                cb = (ctypes.c_ubyte * blk_n2_sz).from_buffer_copy(pl)
                n2_cbufs.append(cb)
                n2_ops.append((ctypes.addressof(cb), blk_n2_sz))
            wid_n2 = st_n2.submit_write_batch(n2_shas, n2_ops)
            self.assertTrue(st_n2.wait(wid_n2)[0])
            st_n2.sync_index()
            st_n2.close()

            ro_n2 = lib.ds41_kv_ro_index_open(str(ring_n2).encode("utf-8"))
            self.assertTrue(bool(ro_n2))
            lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(4)
            try:
                flat_n2 = b"".join(n2_shas)
                n_stripes = 4
                start_bar = threading.Barrier(n_stripes)
                stripe_rcs = [-999] * n_stripes
                recv_rcs = [-999] * n_stripes

                def _run_zc_stripe(si: int) -> None:
                    s_srv, s_cli = socket.socketpair()
                    try:
                        v2_st = _CKvStreamV2Stats()

                        def _send_fn() -> None:
                            start_bar.wait(timeout=3.0)
                            stripe_rcs[si] = int(
                                lib.ds41_kv_ro_index_stream_skvb_v2_to_fd(
                                    ctypes.c_void_p(ro_n2),
                                    ctypes.c_int(s_srv.fileno()),
                                    ctypes.c_char_p(flat_n2),
                                    ctypes.c_uint32(n_n2_blks),
                                    ctypes.c_uint32(64 * 1024 * 1024),
                                    ctypes.c_uint32(4000),
                                    ctypes.c_uint32(
                                        DS41_SKVB_V2_FLAG_HTTP_CHUNKED
                                        | DS41_SKVB_V2_FLAG_CRC32C
                                        | DS41_SKVB_V2_FLAG_ZEROCOPY
                                    ),
                                    ctypes.byref(v2_st),
                                )
                            )

                        sth = threading.Thread(target=_send_fn, daemon=True)
                        sth.start()

                        dst_arrs = [(ctypes.c_ubyte * blk_n2_sz)() for _ in range(n_n2_blks)]
                        r_items = (_CKvRecvItem * n_n2_blks)()
                        for bi in range(n_n2_blks):
                            for k_b in range(32):
                                r_items[bi].key[k_b] = n2_shas[bi][k_b]
                            r_items[bi].dst_ptr = ctypes.addressof(dst_arrs[bi])
                            r_items[bi].dst_cap = blk_n2_sz
                        em = ctypes.c_uint32(0)
                        ce = ctypes.c_uint32(0)
                        rrc = int(
                            lib.ds41_kv_recv_skvb_from_fd(
                                ctypes.c_int(s_cli.fileno()),
                                r_items,
                                ctypes.c_uint32(n_n2_blks),
                                ctypes.c_uint32(1),
                                ctypes.c_uint32(1),
                                ctypes.c_uint32(64 * 1024 * 1024),
                                ctypes.c_uint32(4000),
                                ctypes.byref(em),
                                ctypes.byref(ce),
                            )
                        )
                        sth.join(timeout=4.0)
                        if (
                            rrc == 0
                            and em.value == n_n2_blks
                            and ce.value == 0
                            and v2_st.zc_sends == n_n2_blks
                            and v2_st.zc_completions == n_n2_blks
                            and all(bytes(dst_arrs[j]) == n2_payloads[j] for j in range(n_n2_blks))
                        ):
                            recv_rcs[si] = 0
                        else:
                            recv_rcs[si] = rrc or -1
                    finally:
                        s_srv.close()
                        s_cli.close()

                st_threads = [
                    threading.Thread(target=_run_zc_stripe, args=(si,)) for si in range(n_stripes)
                ]
                for st_t in st_threads:
                    st_t.start()
                for st_t in st_threads:
                    st_t.join(timeout=6.0)
                    self.assertFalse(st_t.is_alive(), "Deadlock detected in 4-stripe ZC slab test!")

                self.assertEqual(stripe_rcs, [0, 0, 0, 0])
                self.assertEqual(recv_rcs, [0, 0, 0, 0])
                self.assertEqual(lib.ds41_kv_stream_v2_busy_mask(), 0)
            finally:
                lib.ds41_kv_stream_v2_set_zerocopy_sim_for_test(0)
                lib.ds41_kv_ro_index_close(ctypes.c_void_p(ro_n2))

    def test_13_final_go_553_p1_11_node_labels_p1_14_claiming_pred_cas_and_p1_15_overflow_epoch(
        self,
    ) -> None:
        """[R] #553 Final GO regressions:
        - P1-11: two gauges labeled only model='a' and model='b' do NOT qualify as 2 physical nodes.
        - P1-14: paused scanner / stale predecessor hb_gen cannot clobber reused slot's heartbeat generation backwards.
        - P1-15: expired overflow Reader A's delayed exit/close is epoch-rejected and cannot decrement newer Reader B's hold.
        """
        import mmap
        import struct
        from scripts.prefix_router import BackendState, parse_extended_backend_metrics

        # ---- 1. [P1-11] model="a" / model="b" rejected; explicit physical node / role labels accepted ----
        model_only_metrics = (
            'spark:mem_available_mib{model="a"} 4900\n'
            'spark:mem_available_mib{model="b"} 4850\n'
            "vllm:num_requests_running 0\n"
            "vllm:num_requests_waiting 0\n"
        )
        parsed_bad = parse_extended_backend_metrics(model_only_metrics)
        self.assertEqual(parsed_bad.get("uma_node_count", 0.0), 0.0)
        bs_bad = BackendState(
            backend_id="b0",
            base_url="http://127.0.0.1:8000",
            host="127.0.0.1",
            port=8000,
            healthy=True,
            last_health_ts=time.monotonic(),
            last_uma_ts=time.monotonic(),
            uma_node_count=int(parsed_bad.get("uma_node_count", 0.0)),
            mem_available_mib=float(parsed_bad.get("mem_available_mib", 0.0)),
        )
        self.assertFalse(bs_bad.is_uma_eligible(1536.0))

        # Unlabeled gauge + head gauge is ALSO only 1 physical node -> ineligible!
        unlabeled_plus_head = (
            "spark:mem_available_mib 4900\n"
            "spark:head_mem_available_mib 4900\n"
        )
        self.assertEqual(
            parse_extended_backend_metrics(unlabeled_plus_head).get("uma_node_count", 0.0),
            1.0,
        )

        # Same host label across two models is ALSO only 1 physical node -> ineligible!
        same_host_two_models = (
            'spark:mem_available_mib{host="node0",model="a"} 4900\n'
            'spark:mem_available_mib{host="node0",model="b"} 4850\n'
        )
        parsed_one = parse_extended_backend_metrics(same_host_two_models)
        self.assertEqual(parsed_one.get("uma_node_count", 0.0), 1.0)

        # Two distinct physical nodes (host="node0" & host="node1") -> uma_node_count == 2 -> eligible!
        two_hosts_metrics = (
            'spark:mem_available_mib{host="node0",model="a"} 4900\n'
            'spark:mem_available_mib{host="node1",model="a"} 4750\n'
        )
        parsed_two = parse_extended_backend_metrics(two_hosts_metrics)
        self.assertEqual(parsed_two.get("uma_node_count", 0.0), 2.0)
        self.assertEqual(parsed_two.get("mem_available_mib"), 4750.0)

        # [R] #558 #7: Non-canonical role values (role="api" / role="engine") MUST NOT count as physical nodes!
        non_canonical_roles = (
            'spark:mem_available_mib{role="api"} 4900\n'
            'spark:mem_available_mib{role="engine"} 4850\n'
        )
        self.assertEqual(
            parse_extended_backend_metrics(non_canonical_roles).get("uma_node_count", 0.0),
            0.0,
        )

        # [R] #558 #7: Same physical host with mixed role labels or instance:port MUST collapse to 1 physical node!
        same_host_mixed_roles = (
            'spark:mem_available_mib{host="node0",role="head"} 4900\n'
            'spark:mem_available_mib{host="node0",role="worker"} 4850\n'
        )
        self.assertEqual(
            parse_extended_backend_metrics(same_host_mixed_roles).get("uma_node_count", 0.0),
            1.0,
        )
        same_host_partial_role = (
            'spark:mem_available_mib{host="node0",role="head"} 4900\n'
            'spark:mem_available_mib{host="node0"} 4850\n'
        )
        self.assertEqual(
            parse_extended_backend_metrics(same_host_partial_role).get("uma_node_count", 0.0),
            1.0,
        )
        same_instance_diff_ports = (
            'spark:mem_available_mib{instance="10.0.0.5:8000",role="head"} 4900\n'
            'spark:mem_available_mib{instance="10.0.0.5:9100",role="worker"} 4850\n'
        )
        self.assertEqual(
            parse_extended_backend_metrics(same_instance_diff_ports).get("uma_node_count", 0.0),
            1.0,
        )
        # [R] #562 #7: `:port` stripped on ALL physical-host aliases (`host="same:8080"` + `host="same:8082"` -> 1 node)!
        same_host_diff_ports = (
            'spark:mem_available_mib{host="same:8080"} 4900\n'
            'spark:mem_available_mib{host="same:8082"} 4850\n'
        )
        self.assertEqual(
            parse_extended_backend_metrics(same_host_diff_ports).get("uma_node_count", 0.0),
            1.0,
        )
        # [R] #566 #7: Dedicated head/worker gauges preserve physical labels (`same:8080` + `same:8082` -> 1 node)
        # AND bracketed IPv6 (`[::1]:8080`, `[::1]:8082`, `[::1]`, `::1`) collapses to 1 physical node!
        dedicated_same_host = (
            'spark:head_mem_available_mib{host="same:8080"} 4900\n'
            'spark:worker_mem_available_mib{host="same:8082"} 4850\n'
        )
        self.assertEqual(
            parse_extended_backend_metrics(dedicated_same_host).get("uma_node_count", 0.0),
            1.0,
        )
        ipv6_same_host = (
            'spark:head_mem_available_mib{host="[::1]:8080"} 4900\n'
            'spark:worker_mem_available_mib{host="::1"} 4850\n'
            'spark:mem_available_mib{instance="[::1]:8082"} 4820\n'
        )
        self.assertEqual(
            parse_extended_backend_metrics(ipv6_same_host).get("uma_node_count", 0.0),
            1.0,
        )
        # [R] #562 #7: Ambiguous role-only + unassociated physical sample MUST NOT qualify as 2 physical nodes!
        ambiguous_role_plus_unassoc_phys = (
            "spark:head_mem_available_mib 4900\n"
            'spark:mem_available_mib{host="node0"} 4850\n'
        )
        self.assertLess(
            parse_extended_backend_metrics(ambiguous_role_plus_unassoc_phys).get(
                "uma_node_count", 0.0
            ),
            2.0,
        )
        canonical_tp_roles = (
            'spark:mem_available_mib{role="head"} 4900\n'
            'spark:mem_available_mib{role="worker"} 4780\n'
        )
        self.assertEqual(
            parse_extended_backend_metrics(canonical_tp_roles).get("uma_node_count", 0.0),
            2.0,
        )

        # ---- 2. [P1-14] & 3. [P1-15] C++ QoS mmap slot predecessor-gen guard & overflow epoch protection ----
        lib_path = _ensure_csrc_built()
        lib = ctypes.CDLL(str(lib_path))
        lib.ds41_nvme_qos_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32]
        lib.ds41_nvme_qos_open.restype = ctypes.c_void_p
        lib.ds41_nvme_qos_close.argtypes = [ctypes.c_void_p]
        lib.ds41_nvme_qos_close.restype = None
        lib.ds41_nvme_qos_enter.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.ds41_nvme_qos_enter.restype = ctypes.c_int
        lib.ds41_nvme_qos_exit.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.ds41_nvme_qos_exit.restype = None
        lib.ds41_nvme_qos_recommend_write_qd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.ds41_nvme_qos_recommend_write_qd.restype = ctypes.c_uint32

        with tempfile.TemporaryDirectory() as td:
            qos_file = Path(td) / "kv_ring.bin.qos"
            ring_base = str(qos_file).encode("utf-8")

            # Saturate all 16 slots with Tier-0 handles (idle timeout = 15 * 80 = 1200 ms)
            slot_handles = []
            for _ in range(16):
                h = lib.ds41_nvme_qos_open(ring_base, 0, 80)
                self.assertTrue(bool(h))
                slot_handles.append(h)

            # Open overflow Reader A (17th) and overflow Reader B (18th), plus writer monitor W (80 ms active lease)
            ov_a = lib.ds41_nvme_qos_open(ring_base, 0, 80)
            ov_b = lib.ds41_nvme_qos_open(ring_base, 0, 80)
            w_mon = lib.ds41_nvme_qos_open(ring_base, 2, 80)
            try:
                # Reader A enters overflow in Epoch 1
                tok_a = lib.ds41_nvme_qos_enter(ctypes.c_void_p(ov_a), 1)
                self.assertGreater(tok_a, 0)
                recl = ctypes.c_uint32(0)
                self.assertEqual(
                    lib.ds41_nvme_qos_recommend_write_qd(
                        ctypes.c_void_p(w_mon), 16, ctypes.byref(recl)
                    ),
                    2,
                )

                # Wait >120 ms so Reader A's overflow lease expires & gets reclaimed (Epoch 1 -> Epoch 2)
                time.sleep(0.20)
                _ = lib.ds41_nvme_qos_recommend_write_qd(
                    ctypes.c_void_p(w_mon), 16, ctypes.byref(recl)
                )
                self.assertGreaterEqual(recl.value, 1)

                # Now Reader B enters overflow in Epoch 2!
                tok_b = lib.ds41_nvme_qos_enter(ctypes.c_void_p(ov_b), 1)
                self.assertGreater(tok_b, 0)
                self.assertNotEqual(tok_a, tok_b)

                # Delayed Reader A now calls exit(1): MUST BE REJECTED because Epoch 1 != Epoch 2!
                lib.ds41_nvme_qos_exit(ctypes.c_void_p(ov_a), 1)

                # Inspect raw mmap header word `tier0_overflow_inflight` at offset 56:
                # single-word `[epoch:16 | count:12 | ms:36]` MUST have epoch >= 2, count == 1, ms > 0 (#558 #9)!
                raw_qos = qos_file.read_bytes()
                ov0_word = struct.unpack_from("<Q", raw_qos, 56)[0]
                ov0_epoch = (ov0_word >> 48) & 0xFFFF
                ov0_count = (ov0_word >> 36) & 0xFFF
                ov0_ms = ov0_word & 0xFFFFFFFFF
                self.assertGreaterEqual(ov0_epoch, 2)
                self.assertEqual(
                    ov0_count,
                    1,
                    "Expired Reader A delayed exit corrupted Reader B's active overflow count!",
                )
                self.assertGreater(
                    ov0_ms,
                    0,
                    "Single-word overflow word failed to publish nonzero timestamp atomically with count!",
                )
                self.assertEqual(
                    lib.ds41_nvme_qos_recommend_write_qd(
                        ctypes.c_void_p(w_mon), 16, ctypes.byref(recl)
                    ),
                    2,
                )

                # Reader B exits cleanly -> count AND active timestamp drop to 0 in one 64-bit CAS!
                lib.ds41_nvme_qos_exit(ctypes.c_void_p(ov_b), 1)
                raw_qos_after = qos_file.read_bytes()
                ov0_after = struct.unpack_from("<Q", raw_qos_after, 56)[0]
                self.assertEqual((ov0_after >> 36) & 0xFFF, 0)
                self.assertEqual(ov0_after & 0xFFFFFFFFF, 0)

                # [R] #562 #9: Over-capacity overflow admission (> 4095) is rejected with -EBUSY instead of saturating!
                ov_cap_a = lib.ds41_nvme_qos_open(ring_base, 0, 5000)
                ov_cap_b = lib.ds41_nvme_qos_open(ring_base, 0, 5000)
                ov_cap_c = lib.ds41_nvme_qos_open(ring_base, 0, 5000)
                try:
                    self.assertGreater(
                        lib.ds41_nvme_qos_enter(ctypes.c_void_p(ov_cap_a), 4094), 0
                    )
                    self.assertGreater(
                        lib.ds41_nvme_qos_enter(ctypes.c_void_p(ov_cap_b), 1), 0
                    )
                    # At 4095/4095 capacity: C entering 1 MUST return -EBUSY (< 0), NEVER clamp!
                    rc_over = lib.ds41_nvme_qos_enter(ctypes.c_void_p(ov_cap_c), 1)
                    self.assertLess(rc_over, 0)
                    # Now A exits 4094 -> B's active hold of 1 MUST remain intact (count == 1, QD == 2)!
                    lib.ds41_nvme_qos_exit(ctypes.c_void_p(ov_cap_a), 4094)
                    ov0_cap_mid = struct.unpack_from("<Q", qos_file.read_bytes(), 56)[0]
                    self.assertEqual((ov0_cap_mid >> 36) & 0xFFF, 1)
                    self.assertEqual(
                        lib.ds41_nvme_qos_recommend_write_qd(
                            ctypes.c_void_p(w_mon), 16, ctypes.byref(recl)
                        ),
                        2,
                    )
                    lib.ds41_nvme_qos_exit(ctypes.c_void_p(ov_cap_b), 1)
                    ov0_cap_end = struct.unpack_from("<Q", qos_file.read_bytes(), 56)[0]
                    self.assertEqual((ov0_cap_end >> 36) & 0xFFF, 0)
                finally:
                    lib.ds41_nvme_qos_close(ctypes.c_void_p(ov_cap_a))
                    lib.ds41_nvme_qos_close(ctypes.c_void_p(ov_cap_b))
                    lib.ds41_nvme_qos_close(ctypes.c_void_p(ov_cap_c))

                # [R] #558 #8: Verify tier is coupled directly inside `sl.ctrl` bits [59:58]!
                lib.ds41_nvme_qos_close(ctypes.c_void_p(slot_handles[1]))
                slot_handles[1] = None
                h_tier1 = lib.ds41_nvme_qos_open(ring_base, 1, 80)
                self.assertTrue(bool(h_tier1))
                try:
                    self.assertGreater(lib.ds41_nvme_qos_enter(ctypes.c_void_p(h_tier1), 3), 0)
                    raw_t1 = qos_file.read_bytes()
                    ctrl_s1 = struct.unpack_from("<Q", raw_t1, 256 + 128)[0]
                    self.assertEqual((ctrl_s1 >> 58) & 0x3, 1)
                    self.assertEqual((ctrl_s1 >> 32) & 0x3, 2)
                    self.assertEqual(ctrl_s1 & 0xFFFFFFFF, 3)
                    lib.ds41_nvme_qos_exit(ctypes.c_void_p(h_tier1), 3)
                finally:
                    lib.ds41_nvme_qos_close(ctypes.c_void_p(h_tier1))

                # [P1-14] Inject synthetic Claiming(gen=5) with non-predecessor hb_gen=(gen=7, ms=12345) on slot 0
                # after closing slot_handles[0]: scanner MUST NOT regress hb_gen from 7 back to 5!
                lib.ds41_nvme_qos_close(ctypes.c_void_p(slot_handles[0]))
                slot_handles[0] = None
                with qos_file.open("r+b") as qfh:
                    mm = mmap.mmap(qfh.fileno(), 4096)
                    try:
                        # Slot 0 starts at offset 256; ctrl @ +0, hb_gen @ +32
                        claiming_g5 = (5 << 34) | (1 << 32) | 0
                        newer_hb_g7 = (7 << 40) | 12345
                        struct.pack_into("<Q", mm, 256 + 0, claiming_g5)
                        struct.pack_into("<Q", mm, 256 + 32, newer_hb_g7)
                        _ = lib.ds41_nvme_qos_recommend_write_qd(
                            ctypes.c_void_p(w_mon), 16, ctypes.byref(recl)
                        )
                        hb_after_scan = struct.unpack_from("<Q", mm, 256 + 32)[0]
                        self.assertEqual(
                            (hb_after_scan >> 40) & 0xFFFFFF,
                            7,
                            "Scanner regressed newer owner's hb_gen backwards to stale Claiming(5)!",
                        )
                    finally:
                        mm.close()
            finally:
                for sh in slot_handles:
                    if sh is not None:
                        lib.ds41_nvme_qos_close(ctypes.c_void_p(sh))
                lib.ds41_nvme_qos_close(ctypes.c_void_p(ov_a))
                lib.ds41_nvme_qos_close(ctypes.c_void_p(ov_b))
                lib.ds41_nvme_qos_close(ctypes.c_void_p(w_mon))


if __name__ == "__main__":
    unittest.main()
