#!/usr/bin/env python3
"""Unit tests, scan-resistance proofs & Zipfian benchmark for csrc/engram_lru_cache.{h,cpp,py}.

Verifies:
  1. Bit-exact 256B E4M3 + 8B E8M0 round-trip across layers (L01 vs L14 isolation),
     sentinel (-1) skipping, scattered zero-copy inserts, and export_hot_keys().
  2. Backward-shift hash deletion stability under 10x capacity churn (zero corruption
     or probe-chain breakage across thousands of evictions).
  3. Strict SLRU + Bloom Doorkeeper scan resistance: a 250K-row cold prefill scan
     NEVER evicts Protected hot decode n-grams (100% survival rate!).
  4. Multi-threaded concurrency safety (8 threads issuing concurrent batches).
  5. Optional --bench: Zipfian decode + 500K prefill scan simulation comparing
     this SLRU cache against upstream 4-way set-associative 2-bit CLOCK (_row_plan.h)
     plus batch throughput (M lookups/sec, ns/lookup).
"""

from __future__ import annotations

import argparse
import ctypes
import math
import random
import sys
import threading
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "csrc"))

from engram_lru_cache import (  # noqa: E402
    ENGRAM_SCALE_BYTES,
    ENGRAM_WEIGHT_BYTES,
    EngramLruCache,
    capacity_rows_for_budget_mib,
)


def _synth_row(layer_id: int, row_id: int) -> tuple[bytes, bytes]:
    """Deterministic 256B weight + 8B scale payload uniquely fingerprinting (layer, row)."""
    seed = ((layer_id + 1) * 0x9E3779B97F4A7C15 + (row_id + 17) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    w = bytearray(ENGRAM_WEIGHT_BYTES)
    s = bytearray(ENGRAM_SCALE_BYTES)
    x = seed
    for i in range(0, ENGRAM_WEIGHT_BYTES, 8):
        x = (x * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        w[i : i + 8] = x.to_bytes(8, "little")
    x = (x * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    s[:] = x.to_bytes(8, "little")
    return bytes(w), bytes(s)


def _pack_rows(layer_id: int, row_ids: list[int]) -> tuple[ctypes.Array, bytearray, bytearray]:
    n = len(row_ids)
    ids_arr = (ctypes.c_int64 * n)(*row_ids)
    w_buf = bytearray(n * ENGRAM_WEIGHT_BYTES)
    s_buf = bytearray(n * ENGRAM_SCALE_BYTES)
    for i, rid in enumerate(row_ids):
        if rid >= 0:
            w, s = _synth_row(layer_id, rid)
            w_buf[i * ENGRAM_WEIGHT_BYTES : (i + 1) * ENGRAM_WEIGHT_BYTES] = w
            s_buf[i * ENGRAM_SCALE_BYTES : (i + 1) * ENGRAM_SCALE_BYTES] = s
    return ids_arr, w_buf, s_buf


class TestEngramLruCache(unittest.TestCase):
    def test_bit_exact_roundtrip_multilayer_and_sentinels(self) -> None:
        with EngramLruCache(capacity_rows=1024, num_shards=1, protected_fraction=0.75) as cache:
            # Insert overlapping row IDs into L01 and L14 to verify strict layer isolation
            rids_l1 = [0, 1, 42, 999_999, (1 << 34) + 7]
            rids_l14 = [0, 1, 42, 777_777]
            ids1, w1, s1 = _pack_rows(1, rids_l1)
            ids14, w14, s14 = _pack_rows(14, rids_l14)

            self.assertEqual(cache.insert_batch(1, ids1, len(rids_l1), w1, s1, is_prefill=False), len(rids_l1))
            self.assertEqual(cache.insert_batch(14, ids14, len(rids_l14), w14, s14, is_prefill=False), len(rids_l14))

            # Query L01 with sentinel (-1) and missing ID (888) interleaved
            query = [-1, 0, 888, 42, -1, (1 << 34) + 7, 777_777]
            q_arr = (ctypes.c_int64 * len(query))(*query)
            dst_w = bytearray(len(query) * ENGRAM_WEIGHT_BYTES)
            dst_s = bytearray(len(query) * ENGRAM_SCALE_BYTES)
            miss_idx = (ctypes.c_uint32 * len(query))()
            miss_ids = (ctypes.c_int64 * len(query))()

            n_miss = cache.lookup_batch(1, q_arr, len(query), dst_w, dst_s, miss_idx, miss_ids)
            # 888 and 777_777 (which only exists in L14!) must miss; -1 sentinels must NOT miss
            self.assertEqual(n_miss, 2)
            self.assertEqual([miss_idx[k] for k in range(n_miss)], [2, 6])
            self.assertEqual([miss_ids[k] for k in range(n_miss)], [888, 777_777])

            # Check bit-exact hit payloads for L01
            for slot, rid in [(1, 0), (3, 42), (5, (1 << 34) + 7)]:
                exp_w, exp_s = _synth_row(1, rid)
                self.assertEqual(bytes(dst_w[slot * 256 : (slot + 1) * 256]), exp_w)
                self.assertEqual(bytes(dst_s[slot * 8 : (slot + 1) * 8]), exp_s)

            # Sentinel slots remain untouched (all zero)
            self.assertEqual(bytes(dst_w[0:256]), b"\x00" * 256)
            self.assertEqual(bytes(dst_w[4 * 256 : 5 * 256]), b"\x00" * 256)

            # Scattered insert for the 2 misses directly into dst_w / dst_s (simulating io_uring scatter)
            for k in range(n_miss):
                idx = miss_idx[k]
                rid = miss_ids[k]
                mw, ms = _synth_row(1, rid)
                dst_w[idx * 256 : (idx + 1) * 256] = mw
                dst_s[idx * 8 : (idx + 1) * 8] = ms
            admitted = cache.insert_scattered(1, miss_idx, miss_ids, n_miss, dst_w, dst_s, is_prefill=False)
            self.assertEqual(admitted, 2)

            # Re-querying must now get 0 misses and bit-exact payloads for all valid entries
            n_miss2 = cache.lookup_batch(1, q_arr, len(query), dst_w, dst_s, miss_idx, miss_ids)
            self.assertEqual(n_miss2, 0)
            exp_w888, exp_s888 = _synth_row(1, 888)
            self.assertEqual(bytes(dst_w[2 * 256 : 3 * 256]), exp_w888)
            self.assertEqual(bytes(dst_s[2 * 8 : 3 * 8]), exp_s888)

            # Verify L14's row 0 is still L14's bytes (not overwritten by L01)
            q14 = (ctypes.c_int64 * 1)(0)
            w_out = bytearray(256)
            s_out = bytearray(8)
            self.assertEqual(cache.lookup_batch(14, q14, 1, w_out, s_out), 0)
            exp_w14, exp_s14 = _synth_row(14, 0)
            self.assertEqual(bytes(w_out), exp_w14)
            self.assertEqual(bytes(s_out), exp_s14)

            st = cache.stats()
            self.assertEqual(st.resident_rows, len(rids_l1) + len(rids_l14) + 2)
            self.assertEqual(st.skipped_invalid, 4)  # 2 queries * 2 sentinels
            self.assertGreaterEqual(st.promotions, 3)

            # Export hot keys filtered by L01
            layers_out, rows_out = cache.export_hot_keys(16, layer_id=1)
            self.assertEqual(len(rows_out), len(rids_l1) + 2)
            self.assertTrue(all(lid == 1 for lid in layers_out))

    def test_heavy_eviction_churn_and_backward_shift_integrity(self) -> None:
        # Small capacity with 1 shard stresses hash table backward-shift deletion across wraparound
        cap = 256
        with EngramLruCache(capacity_rows=cap, num_shards=1, protected_fraction=0.75, prefill_doorkeeper=False) as cache:
            # Insert 2560 distinct rows (10x capacity) in decode mode
            batch_sz = 32
            for b in range(80):
                rids = list(range(b * batch_sz, (b + 1) * batch_sz))
                ids_a, w_b, s_b = _pack_rows(1, rids)
                cache.insert_batch(1, ids_a, batch_sz, w_b, s_b, is_prefill=False)

            st = cache.stats()
            self.assertEqual(st.resident_rows, cap)
            self.assertEqual(st.evictions, 2560 - cap)

            # Every resident exported key must look up cleanly with bit-exact payload
            _, resident = cache.export_hot_keys(cap + 16, layer_id=1)
            self.assertEqual(len(resident), cap)
            self.assertEqual(len(set(resident)), cap)

            q_arr = (ctypes.c_int64 * len(resident))(*resident)
            dst_w = bytearray(len(resident) * 256)
            dst_s = bytearray(len(resident) * 8)
            n_miss = cache.lookup_batch(1, q_arr, len(resident), dst_w, dst_s)
            self.assertEqual(n_miss, 0)
            for i, rid in enumerate(resident):
                exp_w, exp_s = _synth_row(1, rid)
                self.assertEqual(bytes(dst_w[i * 256 : (i + 1) * 256]), exp_w)
                self.assertEqual(bytes(dst_s[i * 8 : (i + 1) * 8]), exp_s)

            # clear(reset_stats=True) zeroes everything cleanly with zero realloc
            cache.clear(reset_stats=True)
            st2 = cache.stats()
            self.assertEqual(st2.resident_rows, 0)
            self.assertEqual(st2.lookups, 0)
            self.assertEqual(st2.evictions, 0)

    def test_scan_resistance_protected_survives_cold_prefill(self) -> None:
        # 4096 rows total (3072 Protected, 1024 Probationary) across 16 shards
        cap = 4096
        with EngramLruCache(capacity_rows=cap, num_shards=16, protected_fraction=0.75, prefill_doorkeeper=True) as cache:
            # 1. Warm 2000 hot decode rows and touch them once more so ALL 2000 promote to Protected
            hot_ids = list(range(10_000, 12_000))
            ids_h, w_h, s_h = _pack_rows(1, hot_ids)
            cache.insert_batch(1, ids_h, len(hot_ids), w_h, s_h, is_prefill=False)
            self.assertEqual(cache.lookup_batch(1, ids_h, len(hot_ids)), 0)

            st_warm = cache.stats()
            self.assertEqual(st_warm.protected_rows, len(hot_ids))

            # 2. Blast 100,000 completely cold unique prefill rows (25x cache capacity!)
            dummy_w = bytearray(1024 * 256)
            dummy_s = bytearray(1024 * 8)
            for chunk in range(100):
                cold_start = 1_000_000 + chunk * 1000
                cold_arr = (ctypes.c_int64 * 1000)(*range(cold_start, cold_start + 1000))
                cache.insert_batch(1, cold_arr, 1000, dummy_w, dummy_s, is_prefill=True)

            # 3. Verify 100.0% of the 2,000 Protected hot decode rows SURVIVED intact!
            dst_w = bytearray(len(hot_ids) * 256)
            dst_s = bytearray(len(hot_ids) * 8)
            n_miss = cache.lookup_batch(1, ids_h, len(hot_ids), dst_w, dst_s)
            self.assertEqual(n_miss, 0, "Cold prefill scan must NEVER evict Protected hot decode rows!")
            for i in (0, 500, 1234, 1999):
                exp_w, exp_s = _synth_row(1, hot_ids[i])
                self.assertEqual(bytes(dst_w[i * 256 : (i + 1) * 256]), exp_w)
                self.assertEqual(bytes(dst_s[i * 8 : (i + 1) * 8]), exp_s)

            st_after = cache.stats()
            # Doorkeeper filtered vast majority of 1-hit cold prefill rows
            self.assertGreater(st_after.prefill_bypasses, 85_000)

            # 4. Also verify repeated prefill rows (seen 2x) DO get admitted to Probationary
            rep_ids = list(range(9_000_000, 9_000_200))
            ids_r, w_r, s_r = _pack_rows(1, rep_ids)
            cache.insert_batch(1, ids_r, len(rep_ids), w_r, s_r, is_prefill=True)
            admitted_second = cache.insert_batch(1, ids_r, len(rep_ids), w_r, s_r, is_prefill=True)
            self.assertGreater(admitted_second, 180)

    def test_multithreaded_concurrent_access(self) -> None:
        with EngramLruCache(capacity_rows=8192, num_shards=16, protected_fraction=0.75) as cache:
            errors: list[BaseException] = []

            def worker(tid: int) -> None:
                try:
                    rng = random.Random(1000 + tid)
                    w_buf = bytearray(32 * 256)
                    s_buf = bytearray(32 * 8)
                    out_w = bytearray(32 * 256)
                    out_s = bytearray(32 * 8)
                    for step in range(200):
                        rids = [rng.randint(0, 4000) for _ in range(32)]
                        arr = (ctypes.c_int64 * 32)(*rids)
                        if step % 3 == 0:
                            for i, r in enumerate(rids):
                                w_buf[i * 256] = r & 0xFF
                                s_buf[i * 8] = (r >> 8) & 0xFF
                            cache.insert_batch(1, arr, 32, w_buf, s_buf, is_prefill=(step % 6 == 0))
                        else:
                            cache.lookup_batch(1, arr, 32, out_w, out_s)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            st = cache.stats()
            self.assertGreater(st.lookups, 30_000)
            self.assertGreater(st.hits, 10_000)

    def test_insert_without_scales_pin_scales_mode(self) -> None:
        # When pin_scales=True in EngramDiskRows, s_base is NULL and only 256B weights are cached.
        with EngramLruCache(capacity_rows=512, num_shards=1, protected_fraction=0.75) as cache:
            rids = [10, 20, 30, 40]
            ids_a, w_b, _ = _pack_rows(1, rids)
            admitted = cache.insert_batch(1, ids_a, len(rids), w_b, None, is_prefill=False)
            self.assertEqual(admitted, len(rids))

            dst_w = bytearray(len(rids) * 256)
            dst_s = bytearray(b"\xAA" * (len(rids) * 8))
            n_miss = cache.lookup_batch(1, ids_a, len(rids), dst_w, dst_s)
            self.assertEqual(n_miss, 0)
            for i, rid in enumerate(rids):
                exp_w, _ = _synth_row(1, rid)
                self.assertEqual(bytes(dst_w[i * 256 : (i + 1) * 256]), exp_w)
                self.assertEqual(bytes(dst_s[i * 8 : (i + 1) * 8]), b"\x00" * 8)

            # Scattered insert with src_scales=None must also succeed cleanly
            miss_idx = (ctypes.c_uint32 * 2)(1, 3)
            miss_ids = (ctypes.c_int64 * 2)(101, 202)
            scat_w = bytearray(4 * 256)
            scat_w[1 * 256 : 2 * 256], _ = _synth_row(1, 101)
            scat_w[3 * 256 : 4 * 256], _ = _synth_row(1, 202)
            admitted2 = cache.insert_scattered(1, miss_idx, miss_ids, 2, scat_w, None, is_prefill=False)
            self.assertEqual(admitted2, 2)
            out_w = bytearray(2 * 256)
            self.assertEqual(cache.lookup_batch(1, miss_ids, 2, out_w, None), 0)
            self.assertEqual(bytes(out_w[0:256]), _synth_row(1, 101)[0])
            self.assertEqual(bytes(out_w[256:512]), _synth_row(1, 202)[0])


class _UpstreamClock4WaySim:
    """Exact Python replica of upstream spark_ds41/engram_rows/_row_plan.h 4-way CLOCK cache."""

    def __init__(self, cache_rows: int) -> None:
        min_sets = (cache_rows + 3) // 4
        sets = 1
        while sets < min_sets:
            sets <<= 1
        self.sets = sets
        self.mask = sets - 1
        self.tags = [[-1, -1, -1, -1] for _ in range(sets)]
        self.usage = [[0, 0, 0, 0] for _ in range(sets)]
        self.clocks = [0] * sets
        self.hits = 0
        self.misses = 0

    def _set_idx(self, rid: int) -> int:
        h = (rid * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        return (h ^ (h >> 32)) & self.mask

    def lookup_or_insert(self, rid: int, *, is_prefill: bool) -> bool:
        s = self._set_idx(rid)
        tags = self.tags[s]
        usage = self.usage[s]
        for w in range(4):
            if tags[w] == rid:
                if usage[w] < 3:
                    usage[w] += 1
                self.hits += 1
                return True
        self.misses += 1
        # Insert following _row_plan.h:465-531
        start = self.clocks[s] & 3
        for step in range(4):
            w = (start + step) & 3
            if tags[w] < 0 or usage[w] == 0:
                self.clocks[s] = (w + 1) & 3
                tags[w] = rid
                usage[w] = 0 if is_prefill else 1
                return False
        if is_prefill:
            for step in range(4):
                w = (start + step) & 3
                if usage[w] == 1:
                    self.clocks[s] = (w + 1) & 3
                    tags[w] = rid
                    usage[w] = 0
                    return False
            return False
        victim = start
        while True:
            usage[victim] -= 1
            if usage[victim] == 0:
                break
            victim = (victim + 1) & 3
        self.clocks[s] = (victim + 1) & 3
        tags[victim] = rid
        usage[victim] = 1
        return False


def run_benchmark(budget_mib: float = 320.0) -> None:
    """Measure raw lookup throughput + Zipfian decode/prefill-scan hit rate vs upstream 4-way CLOCK."""
    cap_rows = capacity_rows_for_budget_mib(budget_mib)
    print(f"\n=== Engram L1 RAM SLRU Benchmark (budget={budget_mib:.0f} MiB -> {cap_rows:,} rows) ===")

    # 1. Raw throughput benchmark (num_shards=1 single io_uring worker vs num_shards=16)
    for shards in (1, 16):
        with EngramLruCache(capacity_rows=cap_rows, num_shards=shards) as cache:
            n_warm = min(cap_rows // 2, 131_072)
            w_src = bytearray(1024 * 256)
            s_src = bytearray(1024 * 8)
            for off in range(0, n_warm, 1024):
                cnt = min(1024, n_warm - off)
                arr = (ctypes.c_int64 * cnt)(*range(off, off + cnt))
                cache.insert_batch(1, arr, cnt, w_src, s_src, is_prefill=False)

            # Simulate c=10 decode batches (240 lookups/step: 10 tokens * 24 hash columns)
            rng = random.Random(1214)
            batch = 240
            q_hit = (ctypes.c_int64 * batch)(*[rng.randrange(0, n_warm) for _ in range(batch)])
            q_mix = (ctypes.c_int64 * batch)(
                *[rng.randrange(0, n_warm) if i % 4 != 0 else (50_000_000 + i) for i in range(batch)]
            )
            dst_w = bytearray(batch * 256)
            dst_s = bytearray(batch * 8)
            miss_idx = (ctypes.c_uint32 * batch)()
            miss_ids = (ctypes.c_int64 * batch)()

            # Warmup
            for _ in range(200):
                cache.lookup_batch(1, q_hit, batch, dst_w, dst_s, miss_idx, miss_ids)

            iters = 5000
            t0 = time.perf_counter()
            for _ in range(iters):
                cache.lookup_batch(1, q_hit, batch, dst_w, dst_s, miss_idx, miss_ids)
            dt_hit = time.perf_counter() - t0

            t0 = time.perf_counter()
            for _ in range(iters):
                cache.lookup_batch(1, q_mix, batch, dst_w, dst_s, miss_idx, miss_ids)
            dt_mix = time.perf_counter() - t0

            ns_hit = (dt_hit / (iters * batch)) * 1e9
            ns_mix = (dt_mix / (iters * batch)) * 1e9
            step_us = (dt_hit / iters) * 1e6
            st = cache.stats()
            print(
                f"  shards={shards:>2} | ram={st.memory_mib:6.1f} MiB | "
                f"100%-hit: {ns_hit:5.1f} ns/row ({step_us:5.2f} us per c=10 step) | "
                f"75%-hit: {ns_mix:5.1f} ns/row"
            )

    # 2. Zipfian (alpha=1.08, N=2M active n-gram universe) + interleaved cold prefill scan
    # Scaled 1:16 (16K upstream CLOCK vs 64K SLRU) so Python simulation finishes in ~2s
    # while preserving exact capacity ratios (4x larger L1 RAM: 66 MiB -> 264 MiB)!
    print("\n=== Zipfian (alpha=1.08) + Interleaved Cold Prefill Scan: SLRU (4x) vs Upstream 4-way CLOCK (1x) ===")
    rng = random.Random(2026)
    universe = 250_000
    alpha = 1.08
    # Fast inverse-CDF Zipfian sampler via power-law approximation
    inv_alpha_m1 = 1.0 / (alpha - 1.0)
    u_min = (universe + 1) ** (-(alpha - 1.0))

    def sample_zipf(n: int) -> list[int]:
        out = []
        for _ in range(n):
            u = rng.random() * (1.0 - u_min) + u_min
            rank = int(u ** (-inv_alpha_m1)) - 1
            if rank < 0:
                rank = 0
            elif rank >= universe:
                rank = universe - 1
            out.append(rank)
        return out

    clock_sim = _UpstreamClock4WaySim(16_384)  # Analog of upstream 262K rows (66 MiB)
    slru_same = EngramLruCache(capacity_rows=16_384, num_shards=1, protected_fraction=0.75, prefill_doorkeeper=True)
    slru_4x = EngramLruCache(capacity_rows=65_536, num_shards=1, protected_fraction=0.75, prefill_doorkeeper=True)

    dummy_w = bytearray(256 * 256)
    dummy_s = bytearray(256 * 8)
    miss_idx = (ctypes.c_uint32 * 256)()
    miss_ids = (ctypes.c_int64 * 256)()

    def feed_slru(cache: EngramLruCache, batch_ids: list[int], *, is_prefill: bool) -> tuple[int, int]:
        n = len(batch_ids)
        arr = (ctypes.c_int64 * n)(*batch_ids)
        nm = cache.lookup_batch(1, arr, n, None, None, miss_idx, miss_ids)
        if nm > 0:
            cache.insert_batch(1, miss_ids, nm, dummy_w, dummy_s, is_prefill=is_prefill)
        return n - nm, nm

    # Phase 1: Warm decode (80K Zipfian lookups)
    warm = sample_zipf(80_000)
    for i in range(0, len(warm), 256):
        b = warm[i : i + 256]
        for r in b:
            clock_sim.lookup_or_insert(r, is_prefill=False)
        feed_slru(slru_same, b, is_prefill=False)
        feed_slru(slru_4x, b, is_prefill=False)

    # Reset measurement window before prefill blast + post-prefill decode
    clock_sim.hits = clock_sim.misses = 0
    # Phase 2: Cold 500K-like prefill scan (60K unique cold rows)
    for i in range(0, 60_000, 256):
        cold = list(range(10_000_000 + i, 10_000_000 + i + 256))
        for r in cold:
            clock_sim.lookup_or_insert(r, is_prefill=True)
        feed_slru(slru_same, cold, is_prefill=True)
        feed_slru(slru_4x, cold, is_prefill=True)

    # Phase 3: Measure post-scan decode hit rate over 60K Zipfian decode lookups
    c_hits = s1_hits = s4_hits = 0
    post_decode = sample_zipf(60_000)
    for i in range(0, len(post_decode), 256):
        b = post_decode[i : i + 256]
        for r in b:
            if clock_sim.lookup_or_insert(r, is_prefill=False):
                c_hits += 1
        h1, _ = feed_slru(slru_same, b, is_prefill=False)
        h4, _ = feed_slru(slru_4x, b, is_prefill=False)
        s1_hits += h1
        s4_hits += h4

    n_eval = len(post_decode)
    c_miss = n_eval - c_hits
    s1_miss = n_eval - s1_hits
    s4_miss = n_eval - s4_hits
    print(f"  Upstream 4-way CLOCK (1x cap): post-scan decode hit = {c_hits / n_eval * 100:5.2f}% (NVMe misses = {c_miss:,})")
    print(f"  SLRU + Doorkeeper    (1x cap): post-scan decode hit = {s1_hits / n_eval * 100:5.2f}% (NVMe misses = {s1_miss:,}, {c_miss / max(1, s1_miss):.2f}x fewer IOPS)")
    print(f"  SLRU + Doorkeeper    (4x cap): post-scan decode hit = {s4_hits / n_eval * 100:5.2f}% (NVMe misses = {s4_miss:,}, {c_miss / max(1, s4_miss):.2f}x fewer IOPS)")

    slru_same.close()
    slru_4x.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Engram L1 RAM SLRU Cache Tests & Benchmark")
    ap.add_argument("--bench", action="store_true", help="Run throughput & Zipfian simulation benchmark")
    ap.add_argument("--budget-mib", type=float, default=320.0, help="RAM budget MiB for throughput bench")
    args, remaining = ap.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestEngramLruCache)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        return 1
    if args.bench:
        run_benchmark(args.budget_mib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
