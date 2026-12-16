#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU + optional CUDA GPU test suite for csrc/expert_budget_kernel.{h,cu,py}.

By default, runs 100% CPU-only (zero CUDA context initialization, safe to run on
macOS CI or live production hosts without touching GPUs).

Pass ``--gpu`` (or set ``SPARK_EXPERT_BUDGET_TEST_GPU=1``) on a CUDA sm_121a host
with ``csrc/build/libexpert_budget.so`` built to run bit-exact GPU vs CPU parity,
FULL CUDA Graph capture/replay + live lockstep ``sched`` switching, and latency
microbenchmarks.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import statistics
import sys
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC_DIR = REPO_ROOT / "csrc"
if str(CSRC_DIR) not in sys.path:
    sys.path.insert(0, str(CSRC_DIR))

import expert_budget_kernel as ebk  # noqa: E402


def _independent_sort_oracle_keep(
    topk_ids: list[list[int]],
    topk_weights: list[list[float]],
    num_experts: int,
    p: float,
    kcap: int,
) -> tuple[list[bool], list[int], int]:
    """Independent O(E log E) sort-based oracle to verify binary search & tie-breaking."""
    mass = [0] * num_experts
    for row_ids, row_ws in zip(topk_ids, topk_weights):
        for eid, w in zip(row_ids, row_ws):
            if 0 <= eid < num_experts:
                wf = ebk._f32(float(w))
                if math.isfinite(wf) and wf > 0.0:
                    clamped = min(wf, ebk.MAX_SLOT_WEIGHT_CLAMP)
                    q = int(round(ebk._f32(clamped * ebk.QSCALE)))
                    if q == 0:
                        q = 1
                    mass[eid] += q
    total_mass = sum(mass)
    keep = [False] * num_experts
    if total_mass == 0:
        return keep, mass, 0

    p_f32 = ebk._f32(min(max(float(p), 0.0), 1.0))
    target = max(1, min(total_mass, int(math.ceil(float(total_mass) * float(p_f32)))))

    # Sort descending by mass, ascending by expert ID on ties.
    active = [e for e in range(num_experts) if mass[e] > 0]
    active.sort(key=lambda e: (-mass[e], e))

    cum_mass = 0
    for idx, e in enumerate(active):
        keep[e] = True
        cum_mass += mass[e]
        if cum_mass >= target:
            break
        if kcap > 0 and (idx + 1) >= kcap:
            break
    return keep, mass, total_mass


def _make_zipf_batch(
    rng: random.Random,
    m: int,
    k: int,
    e_num: int,
    *,
    alpha: float = 1.2,
    scale: float = 2.5,
) -> tuple[list[list[int]], list[list[float]]]:
    """Generate a synthetic Zipfian MoE routing batch (realistic DeepSeek-V4.1 distribution)."""
    probs = [1.0 / ((i + 1) ** alpha) for i in range(e_num)]
    cdf = []
    acc = 0.0
    for pr in probs:
        acc += pr
        cdf.append(acc)
    # Permute expert IDs so hot experts aren't just 0..N
    perm = list(range(e_num))
    rng.shuffle(perm)

    ids_out: list[list[int]] = []
    w_out: list[list[float]] = []
    for _ in range(m):
        chosen: list[int] = []
        seen: set[int] = set()
        while len(chosen) < k:
            u = rng.random() * acc
            # Binary search CDF
            lo, hi = 0, e_num - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cdf[mid] < u:
                    lo = mid + 1
                else:
                    hi = mid
            eid = perm[lo]
            if eid not in seen:
                seen.add(eid)
                chosen.append(eid)
        raw_w = [rng.uniform(0.02, 1.0) for _ in range(k)]
        s = sum(raw_w)
        ws = [ebk._f32(scale * (w / s)) for w in raw_w]
        ids_out.append(chosen)
        w_out.append(ws)
    return ids_out, w_out


class TestExpertBudgetCPU(unittest.TestCase):
    def test_header_python_abi_parity(self) -> None:
        header_text = (CSRC_DIR / "expert_budget_kernel.h").read_text(encoding="utf-8")
        defines: dict[str, int] = {}
        for m in re.finditer(r"^\s*#define\s+(DS41_\w+)\s+([0-9]+)u?\b", header_text, re.M):
            defines[m.group(1)] = int(m.group(2))

        expected = {
            "DS41_EXPERT_BUDGET_ABI_VERSION": ebk.ABI_VERSION,
            "DS41_EXPERT_BUDGET_MAX_EXPERTS": ebk.MAX_EXPERTS,
            "DS41_EXPERT_BUDGET_MAX_K": ebk.MAX_K,
            "DS41_EXPERT_BUDGET_DEFAULT_MAXM": ebk.DEFAULT_MAX_M,
            "DS41_EXPERT_BUDGET_CTRL_WORDS": ebk.CTRL_WORDS,
            "DS41_EB_CTRL_ARMED": ebk.CTRL_ARMED,
            "DS41_EB_CTRL_P_BITS": ebk.CTRL_P_BITS,
            "DS41_EB_CTRL_KCAP": ebk.CTRL_KCAP,
            "DS41_EB_CTRL_MAX_M": ebk.CTRL_MAX_M,
            "DS41_EB_CTRL_MIN_M": ebk.CTRL_MIN_M,
            "DS41_EB_CTRL_FLAGS": ebk.CTRL_FLAGS,
            "DS41_EB_CTRL_GENERATION": ebk.CTRL_GENERATION,
            "DS41_EB_CTRL_RESERVED": ebk.CTRL_RESERVED,
            "DS41_EB_FLAG_DISABLE_STATS": ebk.FLAG_DISABLE_STATS,
            "DS41_EXPERT_BUDGET_SCHED_WORDS": ebk.SCHED_WORDS,
            "DS41_EB_SCHED_CALL_COUNT": ebk.SCHED_CALL_COUNT,
            "DS41_EB_SCHED_PENDING": ebk.SCHED_PENDING,
            "DS41_EB_SCHED_AT_CALLS": ebk.SCHED_AT_CALLS,
            "DS41_EB_SCHED_NEXT_ARMED": ebk.SCHED_NEXT_ARMED,
            "DS41_EB_SCHED_NEXT_P_BITS": ebk.SCHED_NEXT_P_BITS,
            "DS41_EB_SCHED_NEXT_KCAP": ebk.SCHED_NEXT_KCAP,
            "DS41_EB_SCHED_NEXT_MAX_M": ebk.SCHED_NEXT_MAX_M,
            "DS41_EB_SCHED_NEXT_MIN_M": ebk.SCHED_NEXT_MIN_M,
            "DS41_EXPERT_BUDGET_STAT_BUCKETS": ebk.STAT_BUCKETS,
            "DS41_EXPERT_BUDGET_STAT_COLS": ebk.STAT_COLS,
            "DS41_EB_STAT_CALLS": ebk.STAT_CALLS,
            "DS41_EB_STAT_ACTIVE_CALLS": ebk.STAT_ACTIVE_CALLS,
            "DS41_EB_STAT_TOKENS": ebk.STAT_TOKENS,
            "DS41_EB_STAT_EXPERTS_BEFORE": ebk.STAT_EXPERTS_BEFORE,
            "DS41_EB_STAT_EXPERTS_AFTER": ebk.STAT_EXPERTS_AFTER,
            "DS41_EB_STAT_SLOTS_DROPPED": ebk.STAT_SLOTS_DROPPED,
            "DS41_EB_STAT_ROWS_RESCUED": ebk.STAT_ROWS_RESCUED,
            "DS41_EB_STAT_MASS_KEPT_BPS": ebk.STAT_MASS_KEPT_BPS,
        }
        for name, py_val in expected.items():
            self.assertIn(name, defines, f"Missing #define {name} in header")
            self.assertEqual(defines[name], py_val, f"Mismatch for {name}")

    def test_passthrough_bit_exact(self) -> None:
        rng = random.Random(101)
        ids_orig, ws_orig = _make_zipf_batch(rng, m=12, k=6, e_num=384)
        ids_orig[0][0] = -1
        ws_orig[1][2] = float("nan")

        cases = [
            {"armed": False, "p": 0.5, "kcap": 4, "max_m": 512, "min_m": 1},
            {"armed": True, "p": 1.0, "kcap": 0, "max_m": 512, "min_m": 1},
            {"armed": True, "p": float("nan"), "kcap": 4, "max_m": 512, "min_m": 1},
            {"armed": True, "p": 0.5, "kcap": 4, "max_m": 8, "min_m": 1},    # M=12 > max_m=8
            {"armed": True, "p": 0.5, "kcap": 4, "max_m": 512, "min_m": 16},  # M=12 < min_m=16
        ]
        for cfg in cases:
            state = ebk.ExpertBudgetState(device="python", **cfg)
            ids = copy.deepcopy(ids_orig)
            ws = copy.deepcopy(ws_orig)
            state.apply(ids, ws, num_experts=384)
            self.assertEqual(ids, ids_orig)
            for r0, r1 in zip(ws_orig, ws):
                for a, b in zip(r0, r1):
                    if math.isnan(a):
                        self.assertTrue(math.isnan(b))
                    else:
                        self.assertEqual(a, b)
            st = state.read_stats()
            self.assertEqual(st["total"]["calls"], 1)
            self.assertEqual(st["total"]["active_calls"], 0)
            self.assertEqual(st["total"]["tokens"], 12)
            self.assertEqual(state.call_count(), 1)

    def test_zero_total_mass_passthrough(self) -> None:
        state = ebk.ExpertBudgetState(device="python", armed=True, p=0.5, kcap=2)
        ids = [[0, 1, 2, 3, 4, 5], [-1, 400, 10, 11, 12, 13]]
        ws = [[0.0, -0.5, float("nan"), 0.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0, 0.0, 0.0]]
        ids_before = copy.deepcopy(ids)
        state.apply(ids, ws, num_experts=384)
        self.assertEqual(ids, ids_before)
        st = state.read_stats()
        self.assertEqual(st["total"]["calls"], 1)
        self.assertEqual(st["total"]["active_calls"], 0)

    def test_randomized_parity_against_independent_sort_oracle(self) -> None:
        rng = random.Random(2026)
        configs = [
            # (M, K, E, p, kcap)
            (1, 6, 384, 0.80, 0),
            (6, 6, 384, 0.90, 0),
            (16, 6, 384, 0.95, 0),
            (60, 6, 384, 0.95, 0),
            (60, 6, 384, 0.85, 32),
            (60, 6, 384, 1.00, 24),
            (128, 6, 384, 0.90, 48),
            (512, 6, 384, 0.95, 0),
            (10, 1, 1, 0.50, 0),
            (32, 16, 512, 0.75, 40),
            (12, 6, 384, 0.00, 0),   # p=0 -> single hottest expert
            (12, 6, 384, 0.99, 1),   # kcap=1 -> single hottest expert
        ]
        for trial in range(15):
            for m, k, e_num, p, kcap in configs:
                ids_orig, ws_orig = _make_zipf_batch(
                    rng, m, k, e_num, alpha=0.5 + 0.1 * (trial % 10)
                )
                oracle_keep, oracle_mass, oracle_tot = _independent_sort_oracle_keep(
                    ids_orig, ws_orig, e_num, p, kcap
                )

                state = ebk.ExpertBudgetState(
                    device="python", armed=True, p=p, kcap=kcap, max_m=512, min_m=1
                )
                ids = copy.deepcopy(ids_orig)
                ws = copy.deepcopy(ws_orig)
                state.apply(ids, ws, num_experts=e_num)

                # Verify every row invariant against oracle_keep
                rescued_eids: set[int] = set()
                expected_rescues = 0
                expected_drops = 0
                for r in range(m):
                    in_ids = ids_orig[r]
                    in_ws = ws_orig[r]
                    out_ids = ids[r]
                    out_ws = ws[r]

                    in_sum = sum(w for w in in_ws if w > 0.0)
                    out_sum = sum(out_ws)
                    self.assertAlmostEqual(
                        out_sum, in_sum, delta=max(1e-5, 1e-5 * in_sum),
                        msg=f"Row sum mismatch trial={trial} cfg={(m,k,e_num,p,kcap)} row={r}",
                    )

                    kept_in_row = [eid for eid in in_ids if oracle_keep[eid]]
                    if not kept_in_row:
                        expected_rescues += 1
                        best_k = max(range(k), key=lambda idx: (in_ws[idx], -idx))
                        rescue_eid = in_ids[best_k]
                        rescued_eids.add(rescue_eid)
                        allowed_row_eids = {rescue_eid}
                        expected_drops += k - 1
                        self.assertEqual(out_ids[best_k], rescue_eid)
                        self.assertAlmostEqual(out_ws[best_k], in_sum, delta=1e-5)
                    else:
                        allowed_row_eids = set(kept_in_row)
                        expected_drops += sum(1 for eid in in_ids if not oracle_keep[eid])

                    for slot in range(k):
                        self.assertIn(out_ids[slot], allowed_row_eids)
                        if not oracle_keep[in_ids[slot]] and (
                            kept_in_row or in_ids[slot] not in rescued_eids or out_ws[slot] == 0.0
                        ):
                            if kept_in_row:
                                self.assertEqual(out_ws[slot], 0.0)

                final_kept_set = {e for e in range(e_num) if oracle_keep[e]} | rescued_eids
                st = state.read_stats()["total"]
                self.assertEqual(st["active_calls"], 1)
                self.assertEqual(st["experts_before"], sum(1 for x in oracle_mass if x > 0))
                self.assertEqual(st["experts_after"], len(final_kept_set))
                self.assertEqual(st["rows_rescued"], expected_rescues)
                self.assertEqual(st["slots_dropped"], expected_drops)
                expected_mass = sum(oracle_mass[e] for e in final_kept_set)
                expected_bps = (
                    10000
                    if expected_mass >= oracle_tot
                    else (expected_mass * 10000 + (oracle_tot >> 1)) // oracle_tot
                )
                self.assertEqual(st["mass_kept_bps_sum"], expected_bps)

    def test_deterministic_ascending_tie_break(self) -> None:
        # 8 experts (IDs 10..17) all with identical total mass = 4096.
        # Keep p=0.375 -> target = ceil(8 * 4096 * 0.375) = 3 * 4096 -> strictly IDs {10, 11, 12}!
        ids = [[17, 16, 15, 14], [13, 12, 11, 10]]
        ws = [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
        state = ebk.ExpertBudgetState(device="python", armed=True, p=0.375, kcap=0)
        state.apply(ids, ws, num_experts=32)

        # Row 0 had none of {10, 11, 12} -> rescues lowest slot k=0 (eid=17) with weight 4.0!
        self.assertEqual(ids[0], [17, 17, 17, 17])
        self.assertEqual(ws[0], [4.0, 0.0, 0.0, 0.0])

        # Row 1 had {12, 11, 10} kept, 13 dropped -> donor is lowest kept k with max weight (k=1 -> eid=12)!
        self.assertEqual(ids[1], [12, 12, 11, 10])
        self.assertAlmostEqual(ws[1][0], 0.0, places=6)
        self.assertAlmostEqual(sum(ws[1]), 4.0, places=5)
        st = state.read_stats()["total"]
        self.assertEqual(st["experts_before"], 8)
        self.assertEqual(st["experts_after"], 4)  # {10, 11, 12} + rescued {17}
        self.assertEqual(st["rows_rescued"], 1)
        self.assertEqual(st["slots_dropped"], 4)  # 3 on row 0 + 1 on row 1

    def test_edge_cases_zero_weight_row_and_zero_kept_sum_and_invalid_ids(self) -> None:
        # Row 0: hot expert 5 (mass 40960)
        # Row 1: zero-weight row pointing to pruned experts 20, 21 -> remaps to first_kept (5) without rescue!
        # Row 2: kept expert 5 has w=0.0, pruned expert 30 has w=2.0 -> kept_sum==0, row_sum>0 -> rescues 30!
        # Row 3: all invalid expert IDs (-1, 500) -> untouched!
        # Row 4: mixed invalid (-1) and valid (5 kept, 40 pruned) -> invalid untouched, 40 remapped to 5!
        ids = [
            [5, 5],
            [20, 21],
            [5, 30],
            [-1, 500],
            [-1, 40],
        ]
        ws = [
            [5.0, 5.0],
            [0.0, 0.0],
            [0.0, 2.0],
            [1.0, 1.0],
            [9.0, 0.5],
        ]
        state = ebk.ExpertBudgetState(device="python", armed=True, p=0.5, kcap=1)
        state.apply(ids, ws, num_experts=64)

        # Row 0: unchanged (all kept)
        self.assertEqual(ids[0], [5, 5])
        self.assertEqual(ws[0], [5.0, 5.0])
        # Row 1: zero-weight row remapped to first_kept=5, NO rescue!
        self.assertEqual(ids[1], [5, 5])
        self.assertEqual(ws[1], [0.0, 0.0])
        # Row 2: rescued slot 1 (eid=30) with row_sum=2.0!
        self.assertEqual(ids[2], [30, 30])
        self.assertEqual(ws[2], [0.0, 2.0])
        # Row 3: all invalid -> untouched!
        self.assertEqual(ids[3], [-1, 500])
        self.assertEqual(ws[3], [1.0, 1.0])
        # Row 4: invalid slot 0 untouched, valid slot 1 (40) rescued (only valid slot, positive w) -> stays 40!
        self.assertEqual(ids[4], [-1, 40])
        self.assertEqual(ws[4], [9.0, 0.5])

        st = state.read_stats()["total"]
        self.assertEqual(st["rows_rescued"], 2)  # rows 2 and 4 (NOT row 1!)
        self.assertEqual(st["experts_after"], 3)  # {5, 30, 40}

    def test_extreme_weights_and_tiny_positive_weights(self) -> None:
        # Huge weights (>16384) and tiny positive weights (1e-6 -> q=1) must never overflow or NaN
        ids = [[0, 1, 2, 3], [0, 1, 2, 3]]
        ws = [[1e9, 1e-6, float("nan"), -5.0], [16384.0, 1e-6, 0.0, float("inf")]]
        state = ebk.ExpertBudgetState(device="python", armed=True, p=0.5, kcap=1)
        state.apply(ids, ws, num_experts=16)

        # Expert 0 has max clamped mass -> kept; slots 1..3 remapped to 0 with 0.0
        self.assertEqual(ids[0], [0, 0, 0, 0])
        self.assertEqual(ids[1], [0, 0, 0, 0])
        self.assertTrue(all(math.isfinite(x) for row in ws for x in row))
        self.assertAlmostEqual(ws[0][0], ebk._f32(1e9 + 1e-6), delta=1e3)
        self.assertAlmostEqual(ws[1][0], ebk._f32(16384.0 + 1e-6), delta=1e-2)

    def test_synchronized_sched_lockstep_switch_and_cancel(self) -> None:
        rng = random.Random(77)
        state = ebk.ExpertBudgetState(device="python", armed=False, p=1.0, kcap=0)

        # Schedule arming at call #4 using readback=False (zero-sync path)
        cfg = state.set_schedule(
            at_calls=4, armed=True, p=0.70, kcap=8, max_m=512, min_m=1, readback=False
        )
        self.assertTrue(cfg["pending_switch"])
        self.assertEqual(cfg["at_calls"], 4)

        for call_idx in range(1, 4):
            ids, ws = _make_zipf_batch(rng, m=10, k=6, e_num=384)
            ids_copy = copy.deepcopy(ids)
            state.apply(ids, ws, num_experts=384)
            self.assertEqual(ids, ids_copy, f"Call {call_idx} should be pass-through")
            self.assertEqual(state.call_count(), call_idx)
            self.assertTrue(state.read_config()["pending_switch"])
            self.assertEqual(state.read_config()["generation"], 0)

        # Call #4 commits scheduled switch BEFORE budgeting!
        ids4, ws4 = _make_zipf_batch(rng, m=10, k=6, e_num=384)
        state.apply(ids4, ws4, num_experts=384)
        cfg4 = state.read_config()
        self.assertEqual(cfg4["call_count"], 4)
        self.assertFalse(cfg4["pending_switch"])
        self.assertTrue(cfg4["armed"])
        self.assertAlmostEqual(cfg4["p"], 0.70, places=5)
        self.assertEqual(cfg4["kcap"], 8)
        self.assertEqual(cfg4["generation"], 1)
        self.assertEqual(state.read_stats()["total"]["active_calls"], 1)

        # Stage a disarm at call #7, then cancel it before call #5
        state.schedule_switch(at_calls=7, armed=False, p=1.0, kcap=0, readback=False)
        self.assertTrue(state.read_config()["pending_switch"])
        state.cancel_schedule(non_blocking=True)
        self.assertFalse(state.read_config()["pending_switch"])

        # Direct set_config(readback=False) path check (increments generation 1 -> 2 -> 3)
        cfg_direct = state.set_config(p=0.72, readback=False)
        self.assertAlmostEqual(cfg_direct["p"], 0.72, places=5)
        self.assertEqual(cfg_direct["generation"], 2)
        self.assertAlmostEqual(state.read_config()["p"], 0.72, places=5)
        state.set_config(p=0.70, readback=False)

        # Re-schedule disarm at call #6
        state.set_schedule(at_calls=6, armed=False, p=1.0, kcap=0)
        ids5, ws5 = _make_zipf_batch(rng, m=10, k=6, e_num=384)
        state.apply(ids5, ws5, num_experts=384)
        self.assertEqual(state.read_stats()["total"]["active_calls"], 2)  # call #5 still active

        ids6, ws6 = _make_zipf_batch(rng, m=10, k=6, e_num=384)
        ids6_orig = copy.deepcopy(ids6)
        state.apply(ids6, ws6, num_experts=384)
        self.assertEqual(ids6, ids6_orig)  # call #6 disarmed cleanly!
        cfg6 = state.read_config()
        self.assertFalse(cfg6["armed"])
        self.assertEqual(cfg6["generation"], 4)
        self.assertEqual(state.read_stats()["total"]["active_calls"], 2)

    def test_all_17_stats_buckets_and_disable_flag(self) -> None:
        rng = random.Random(303)
        state = ebk.ExpertBudgetState(device="python", armed=True, p=0.85, kcap=0, max_m=512)
        test_ms = [1, 2, 3, 5, 7, 10, 14, 20, 28, 40, 60, 80, 110, 200, 300, 513]
        self.assertEqual(len(test_ms), 16)
        for idx, m in enumerate(test_ms, start=1):
            self.assertEqual(ebk.m_bucket_index(m), idx)
            ids, ws = _make_zipf_batch(rng, m=m, k=6, e_num=384)
            state.apply(ids, ws, num_experts=384)

        summary = state.read_stats(include_empty_buckets=True)
        self.assertEqual(len(summary["buckets"]), 16)
        # Bucket 0 ("all") must equal sum of buckets 1..16 across all raw counters
        for key in (
            "calls",
            "active_calls",
            "tokens",
            "experts_before",
            "experts_after",
            "slots_dropped",
            "rows_rescued",
            "mass_kept_bps_sum",
        ):
            bucket_sum = sum(b[key] for b in summary["buckets"].values())
            self.assertEqual(summary["total"][key], bucket_sum, f"Mismatch on total.{key}")

        self.assertEqual(summary["total"]["calls"], 16)
        self.assertEqual(summary["total"]["active_calls"], 15)  # M=513 > max_m=512 passed through!
        self.assertEqual(summary["buckets"][">512"]["calls"], 1)
        self.assertEqual(summary["buckets"][">512"]["active_calls"], 0)

        # Disable stats recording and verify counters freeze while budgeting still runs
        state.set_config(record_stats=False)
        ids, ws = _make_zipf_batch(rng, m=16, k=6, e_num=384)
        state.apply(ids, ws, num_experts=384)
        self.assertEqual(state.read_stats()["total"]["calls"], 16)

        # Reset stats
        state.reset_stats()
        self.assertEqual(state.read_stats()["total"]["calls"], 0)
        self.assertEqual(state.read_stats()["buckets"], {})

    def test_torch_cpu_int32_and_int64_parity(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on this CPU host")

        rng = random.Random(909)
        ids_py, ws_py = _make_zipf_batch(rng, m=24, k=6, e_num=384)

        st_py = ebk.ExpertBudgetState(device="python", armed=True, p=0.90, kcap=32)
        ids_ref = copy.deepcopy(ids_py)
        ws_ref = copy.deepcopy(ws_py)
        st_py.apply(ids_ref, ws_ref, num_experts=384)

        for dtype in (torch.int32, torch.int64):
            st_t = ebk.ExpertBudgetState(device="cpu", armed=True, p=0.90, kcap=32)
            t_ids = torch.tensor(ids_py, dtype=dtype)
            t_ws = torch.tensor(ws_py, dtype=torch.float32)
            st_t.apply(t_ids, t_ws, num_experts=384)

            self.assertEqual(t_ids.tolist(), ids_ref)
            self.assertTrue(
                torch.equal(t_ws, torch.tensor(ws_ref, dtype=torch.float32)),
                f"Weight mismatch for dtype={dtype}",
            )
            self.assertEqual(st_t.read_stats()["total"], st_py.read_stats()["total"])

        # Functional call with sched=None, stats=None
        t_ids = torch.tensor(ids_py, dtype=torch.int32)
        t_ws = torch.tensor(ws_py, dtype=torch.float32)
        ctrl = torch.zeros(ebk.CTRL_WORDS, dtype=torch.int32)
        ctrl[ebk.CTRL_ARMED] = 1
        ctrl[ebk.CTRL_P_BITS] = ebk.float_to_i32_bits(0.90)
        ctrl[ebk.CTRL_KCAP] = 32
        ebk.apply_expert_budget(t_ids, t_ws, 384, ctrl, sched=None, stats=None)
        self.assertEqual(t_ids.tolist(), ids_ref)

    def test_ctypes_library_abi_and_arg_validation(self) -> None:
        if not ebk.is_available():
            self.skipTest("libexpert_budget.so not built in this checkout")
        import ctypes

        lib = ebk.load_library()
        self.assertEqual(lib.ds41_expert_budget_abi_version(), ebk.ABI_VERSION)
        dummy_ptr = ctypes.c_void_p(0x1000)
        for fn in (lib.ds41_expert_budget_apply_i32, lib.ds41_expert_budget_apply_i64):
            # Null pointers -> -1 (pure host C check, zero CUDA calls)
            self.assertEqual(fn(None, dummy_ptr, 1, 6, 384, dummy_ptr, None, None, None), -1)
            self.assertEqual(fn(dummy_ptr, None, 1, 6, 384, dummy_ptr, None, None, None), -1)
            self.assertEqual(fn(dummy_ptr, dummy_ptr, 1, 6, 384, None, None, None, None), -1)
            # Invalid K / E -> -2
            self.assertEqual(fn(dummy_ptr, dummy_ptr, 1, 0, 384, dummy_ptr, None, None, None), -2)
            self.assertEqual(fn(dummy_ptr, dummy_ptr, 1, 17, 384, dummy_ptr, None, None, None), -2)
            self.assertEqual(fn(dummy_ptr, dummy_ptr, 1, 6, 0, dummy_ptr, None, None, None), -2)
            self.assertEqual(fn(dummy_ptr, dummy_ptr, 1, 6, 513, dummy_ptr, None, None, None), -2)
            # M=0 -> 0 no-op without launching kernel
            self.assertEqual(fn(dummy_ptr, dummy_ptr, 0, 6, 384, dummy_ptr, None, None, None), 0)


def _gpu_tests_enabled() -> bool:
    return os.environ.get("SPARK_EXPERT_BUDGET_TEST_GPU", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class TestExpertBudgetGPU(unittest.TestCase):
    def setUp(self) -> None:
        if not _gpu_tests_enabled():
            self.skipTest("GPU tests gated behind --gpu / SPARK_EXPERT_BUDGET_TEST_GPU=1")
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA device not available")
        if not ebk.is_available():
            self.skipTest("libexpert_budget.so not built")

    def test_gpu_vs_cpu_bit_exact_parity(self) -> None:
        import torch

        rng = random.Random(4242)
        cases = [
            (1, 6, 384, True, 0.85, 0),
            (6, 6, 384, True, 0.95, 0),
            (6, 6, 384, True, 0.90, 0),
            (16, 6, 384, True, 0.90, 24),
            (32, 6, 384, True, 0.40, 2),   # heavy argmax rescue + kcap=2
            (60, 6, 384, True, 0.95, 0),
            (60, 6, 384, True, 0.90, 0),
            (60, 6, 384, True, 1.00, 0),   # p=1.0 lossless pass-through
            (60, 6, 384, True, 1.00, 32),  # hard kcap only
            (60, 6, 384, False, 0.80, 16), # armed=False pass-through
            (128, 6, 384, True, 0.95, 0),
            (512, 6, 384, True, 0.95, 64),
            (513, 6, 384, True, 0.95, 0),  # M > max_m pass-through
            (32, 16, 512, True, 0.80, 48),
        ]
        for dtype in (torch.int32, torch.int64):
            for m, k, e_num, armed, p, kcap in cases:
                ids_py, ws_py = _make_zipf_batch(rng, m, k, e_num)
                if m >= 6:
                    ids_py[0][0] = -1               # invalid expert ID isolation
                    ws_py[1][0] = 0.0               # zero-weight single slot
                    ws_py[2][0] = float("nan")      # NaN weight handling
                    ws_py[3] = [0.0] * k            # zero-weight padding row remap

                st_cpu = ebk.ExpertBudgetState(device="cpu", armed=armed, p=p, kcap=kcap)
                st_gpu = ebk.ExpertBudgetState(device="cuda", armed=armed, p=p, kcap=kcap)

                c_ids = torch.tensor(ids_py, dtype=dtype, device="cpu")
                c_ws = torch.tensor(ws_py, dtype=torch.float32, device="cpu")
                g_ids = c_ids.to("cuda")
                g_ws = c_ws.to("cuda")

                st_cpu.apply(c_ids, c_ws, num_experts=e_num)
                st_gpu.apply(g_ids, g_ws, num_experts=e_num)
                torch.cuda.synchronize()

                self.assertTrue(
                    torch.equal(g_ids.cpu(), c_ids),
                    f"GPU/CPU topk_ids mismatch dtype={dtype} case={(m,k,e_num,armed,p,kcap)}",
                )
                g_ws_cpu = g_ws.cpu()
                nan_mask = torch.isnan(c_ws)
                self.assertTrue(torch.equal(torch.isnan(g_ws_cpu), nan_mask))
                self.assertTrue(
                    torch.equal(g_ws_cpu[~nan_mask], c_ws[~nan_mask]),
                    f"GPU/CPU topk_weights bit mismatch dtype={dtype} case={(m,k,e_num,armed,p,kcap)}",
                )
                self.assertTrue(torch.equal(st_gpu.ctrl.cpu(), st_cpu.ctrl))
                self.assertTrue(torch.equal(st_gpu.sched.cpu(), st_cpu.sched))
                self.assertTrue(torch.equal(st_gpu.stats.cpu(), st_cpu.stats))

    def test_full_cudagraph_capture_and_live_sched_switch(self) -> None:
        import torch

        rng = random.Random(8888)
        m, k, e_num = 60, 6, 384
        ids_py, ws_py = _make_zipf_batch(rng, m, k, e_num)
        orig_ids = torch.tensor(ids_py, dtype=torch.int32, device="cuda")
        orig_ws = torch.tensor(ws_py, dtype=torch.float32, device="cuda")

        work_ids = orig_ids.clone()
        work_ws = orig_ws.clone()
        state = ebk.ExpertBudgetState(device="cuda", armed=False, p=1.0, kcap=0)

        # Warmup before capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            work_ids.copy_(orig_ids)
            work_ws.copy_(orig_ws)
            state.apply(work_ids, work_ws, num_experts=e_num)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.assertEqual(state.call_count(), 1)
        self.assertTrue(torch.equal(work_ids, orig_ids))

        # Capture FULL CUDA Graph while armed=False
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            work_ids.copy_(orig_ids)
            work_ws.copy_(orig_ws)
            state.apply(work_ids, work_ws, num_experts=e_num)

        # Replay 2 times (calls #2, #3): still armed=False -> bit-exact pass-through
        for expected_calls in (2, 3):
            g.replay()
            torch.cuda.synchronize()
            self.assertEqual(state.call_count(), expected_calls)
            self.assertTrue(torch.equal(work_ids, orig_ids))
            self.assertTrue(torch.equal(work_ws, orig_ws))

        # Stage live switch to armed=True, p=0.80, kcap=20 at call #5 on a separate
        # non-capturing CUDA control stream with readback=False WITHOUT recapturing graph!
        ctrl_stream = torch.cuda.Stream()
        with torch.cuda.stream(ctrl_stream):
            state.set_schedule(at_calls=5, armed=True, p=0.80, kcap=20, readback=False)
        ctrl_stream.synchronize()

        # Replay call #4: still pass-through
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(state.call_count(), 4)
        self.assertTrue(torch.equal(work_ids, orig_ids))

        # Replay call #5: commits switch inside captured graph & budgets live!
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(state.call_count(), 5)
        self.assertFalse(torch.equal(work_ids, orig_ids))
        cfg = state.read_config()
        self.assertTrue(cfg["armed"])
        self.assertFalse(cfg["pending_switch"])
        self.assertEqual(cfg["kcap"], 20)
        self.assertEqual(state.read_stats()["total"]["active_calls"], 1)

        # Cross-check captured GPU output bit-for-bit against CPU ref
        ref_state = ebk.ExpertBudgetState(device="cpu", armed=True, p=0.80, kcap=20)
        ref_ids = orig_ids.cpu().clone()
        ref_ws = orig_ws.cpu().clone()
        ref_state.apply(ref_ids, ref_ws, num_experts=e_num)
        self.assertTrue(torch.equal(work_ids.cpu(), ref_ids))
        self.assertTrue(torch.equal(work_ws.cpu(), ref_ws))


def _run_gpu_microbench(json_out: str | None = None) -> dict[str, Any] | None:
    import torch

    if not torch.cuda.is_available() or not ebk.is_available():
        print("Skipping GPU microbenchmark (CUDA or libexpert_budget.so unavailable)")
        return None

    rng = random.Random(1234)
    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    graph_iters = 100
    trials = 10
    ms = (1, 6, 16, 32, 60, 128, 256, 512)
    modes = (
        ("pass_through", False, 1.00, 0),
        ("active_p095", True, 0.95, 0),
        ("active_p090", True, 0.90, 0),
    )

    report: dict[str, Any] = {
        "kernel": "ds41_expert_budget_apply_i32",
        "abi_version": ebk.ABI_VERSION,
        "gpu": dev_name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "cuda_version": str(torch.version.cuda),
        "num_experts": 384,
        "topk": 6,
        "graph_calls_per_replay": graph_iters,
        "timed_replays": trials,
        "parity_and_cudagraph_tests": "PASS",
        "benchmarks": {},
    }

    print(
        f"\n== GPU Single-CTA Latency Microbenchmark ({dev_name}, E=384, K=6, "
        f"{graph_iters} fresh calls/graph x {trials} replays) =="
    )
    for mode_key, armed, p_val, kcap in modes:
        state = ebk.ExpertBudgetState(device="cuda", armed=armed, p=p_val, kcap=kcap)
        mode_rows: dict[str, Any] = {}
        for m in ms:
            ids_py, ws_py = _make_zipf_batch(rng, m, 6, 384)
            ids_src = torch.tensor(ids_py, dtype=torch.int32, device="cuda")
            ws_src = torch.tensor(ws_py, dtype=torch.float32, device="cuda")

            # Single-call telemetry check on fresh inputs
            state.reset_stats()
            probe_ids = ids_src.clone()
            probe_ws = ws_src.clone()
            state.apply(probe_ids, probe_ws, num_experts=384)
            torch.cuda.synchronize()
            probe_st = state.read_stats()["total"]

            # 100-slice ring so every call inside the CUDA Graph sees fresh unpruned routing
            ids_ring = ids_src.unsqueeze(0).repeat(graph_iters, 1, 1).contiguous()
            ws_ring = ws_src.unsqueeze(0).repeat(graph_iters, 1, 1).contiguous()

            # Warmup capture stream
            ws_s = torch.cuda.Stream()
            ws_s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(ws_s):
                state.apply(ids_ring[0], ws_ring[0], num_experts=384)
            torch.cuda.current_stream().wait_stream(ws_s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for idx in range(graph_iters):
                    state.apply(ids_ring[idx], ws_ring[idx], num_experts=384)

            samples_us: list[float] = []
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for _ in range(trials):
                ids_ring.copy_(ids_src.unsqueeze(0).expand(graph_iters, -1, -1))
                ws_ring.copy_(ws_src.unsqueeze(0).expand(graph_iters, -1, -1))
                torch.cuda.synchronize()
                start.record()
                g.replay()
                end.record()
                torch.cuda.synchronize()
                samples_us.append((start.elapsed_time(end) * 1000.0) / graph_iters)

            med_us = round(statistics.median(samples_us), 3)
            min_us = round(min(samples_us), 3)
            max_us = round(max(samples_us), 3)
            mode_rows[str(m)] = {
                "m": m,
                "median_us": med_us,
                "min_us": min_us,
                "max_us": max_us,
                "experts_before": probe_st["experts_before"],
                "experts_after": probe_st["experts_after"],
                "experts_saved_pct": probe_st["avg_experts_saved_pct"],
                "mass_kept_pct": probe_st["avg_mass_kept_pct"],
                "rows_rescued": probe_st["rows_rescued"],
            }
            print(
                f"  [{mode_key:12s}] M={m:3d}: med={med_us:6.2f} us "
                f"(min={min_us:5.2f}, max={max_us:5.2f}) | "
                f"experts {probe_st['experts_before']:3d}->{probe_st['experts_after']:3d} "
                f"(-{probe_st['avg_experts_saved_pct']:5.1f}%, mass={probe_st['avg_mass_kept_pct']:6.2f}%)"
            )
        report["benchmarks"][mode_key] = mode_rows

    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote GPU benchmark JSON to {out_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Unit tests for expert_budget_kernel")
    parser.add_argument("--gpu", action="store_true", help="Enable CUDA GPU parity & CUDA Graph tests")
    parser.add_argument("--bench", action="store_true", help="Run GPU latency microbenchmark (requires --gpu)")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write scrubbed benchmark JSON")
    args, remaining = parser.parse_known_args()
    if args.gpu:
        os.environ["SPARK_EXPERT_BUDGET_TEST_GPU"] = "1"

    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful() and args.gpu and args.bench:
        _run_gpu_microbench(json_out=args.json_out or None)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
