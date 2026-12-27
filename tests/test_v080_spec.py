# SPDX-License-Identifier: Apache-2.0
"""Offline stdlib-only CPU CI unit & differential tests for v0.7.1 + v0.8.0 Spec/Scheduler Track.

Runs cleanly under BOTH normal Python AND pure-stdlib Python with
``sys.modules["numpy"] = None; sys.modules["torch"] = None``.

Verifies all #521 / #524 locked contracts:
  1. ``SPARK_V071_PRIORITY_FAIRNESS=1`` (v0.7.1-S2, default ``0``):
     - Continuous 0ms-gap ``-10`` control flood never starves ``priority=0`` foreground
       prefills: guaranteed >= 1 foreground segment every ``<= 6`` consecutive priority
       yields OR after ``12.0s`` wait via oldest-first effective ``-10`` overlay.
     - Unconditional priority & min-heap restoration in ``finally:``, continuous
       ``_inflight_prefills`` KV reservations, single ``_paused_prefill`` carry slot,
       KV-full backoff, and external/UMA pause preservation.
     - Realistic ``<5%`` control traffic non-regression (immediate next-segment preemption).
  2. ``SPARK_V080_SPEC_EWMA=1`` (v0.8.0-S1a, default ``0``):
     - Preallocation of depth ``7`` via ``DSparkConfig`` + ``max_wide_reqs = 2`` (``c <= 2``).
     - ``1.015x`` EWMA hysteresis retreat to ``q = 5`` + bounded cooldown/re-probe recovery.
     - Rank-0 TP=2 broadcast unanimity piggybacked on ``_confidence_buffer`` metadata row.
     - Strict ``k <= 5`` DSpark cap at ``c >= 5`` (``MAX_CG = 60`` invariant) while keeping
       DSpark depth 100% independent of profitable ``CopyDrafter`` runs (including 6/7-tok).
  3. ``SPARK_V080_COPY_V3=1`` & ``SPARK_V080_RECALL_SLRU=1`` (v0.8.0-S2, default ``0``):
     - Verified-run ``run >= 16 -> d >= 2``, ``run >= 32 -> d >= 3`` fast-ramp applied
       BEFORE ``tilelang_copy.py`` ``cap`` calculation with updated ``est >= 0.85``,
       complete-match bounds, positive ``slot_gen``, and non-rejection guard.
     - ``< 6.5 MiB`` flat-arena 2-segment SLRU (25% Window / 75% Protected) with
       ``T_{1/2} = 180s`` / ``128``-req exponential half-life decay (zero prompt/tool
       strings), strict tenant isolation, CRC32C ``DS41NGB2`` v3 timestamp persistence,
       and ``prompt[:4096] | prompt[-8192:]`` dual-window gap fencing.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import heapq
import json
import os
from pathlib import Path
import py_compile
import subprocess
import symtable
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = REPO_ROOT / "patches"

if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))

from spark_ds41_trellismx.cross_session_copy_hook import (  # noqa: E402
    DS41NGB2_MAGIC,
    DS41NGB2_V3_VERSION,
    DS41NGB2_VERSION,
    V080_RECALL_SLRU_MAX_BYTES_DEFAULT,
    CrossSessionCopyBank,
    CrossSessionCopyConfig,
    FlatNgramSLRUBank,
    compute_tenant_tag64,
    decode_ds41ngb2,
    decode_ds41ngb2_v3,
    encode_ds41ngb2,
)
from spark_ds41_trellismx.scheduler_priority_hook import (  # noqa: E402
    SchedulerPriorityConfig,
    get_scheduler_priority_stats,
    install_scheduler_priority_hook,
    reset_scheduler_priority_stats,
)
from spark_ds41_trellismx.v070_spec_hooks import (  # noqa: E402
    HOOK_COPY_V3,
    V070SpecConfig,
    compute_copy_alloc_step_v3,
    install_v080_copy_v3_hook,
)
from spark_ds41_trellismx.v080_online_spec_controller import (  # noqa: E402
    OnlineSpecEwmaController,
    V080SpecEwmaConfig,
    cap_dspark_drafts_preserving_copy,
    install_v080_online_spec_controller_hook,
    is_copy_drafter_proposal,
)


@dataclass(eq=False)
class _MockRequest:
    request_id: str
    priority: int
    arrival_time: float
    num_tokens: int
    num_computed_tokens: int = 0
    is_prefill_chunk: bool = False
    status: str = "WAITING"
    num_output_placeholders: int = 0
    num_stale_output_tokens: int = 0
    drop_stale_output: bool = False
    next_decode_eligible_step: int = 0

    def __lt__(self, other: "_MockRequest") -> bool:
        return (self.priority, self.arrival_time) < (
            other.priority,
            other.arrival_time,
        )


class _MockPriorityHeapQueue:
    def __init__(self, items: list[_MockRequest] | None = None) -> None:
        self._heap: list[_MockRequest] = list(items or ())
        heapq.heapify(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self):
        return iter(self._heap)

    def push_request(self, req: _MockRequest) -> None:
        heapq.heappush(self._heap, req)

    def peek_request(self) -> _MockRequest:
        return self._heap[0]

    def pop_request(self) -> _MockRequest:
        return heapq.heappop(self._heap)

    def remove_request(self, req: _MockRequest) -> None:
        for i, item in enumerate(self._heap):
            if item is req:
                last = self._heap.pop()
                if i < len(self._heap):
                    self._heap[i] = last
                    heapq.heapify(self._heap)
                return


@dataclass
class _MockPausedPrefill:
    req_id: str
    next_boundary_idx: int = 1
    interleaved_steps: int = 0


@dataclass
class _MockSchedulerOutput:
    num_scheduled_tokens: dict[str, int] = field(default_factory=dict)
    scheduled_new_reqs: list[Any] = field(default_factory=list)
    prefill_layer_segment: tuple[int, int] | None = None
    finished_req_ids: set[str] = field(default_factory=set)
    preempted_req_ids: set[str] = field(default_factory=set)


class _RealisticPrioritySegmentScheduler:
    """Minimal pure-stdlib scheduler exercising U/scheduler.py + mixin.py priority gates."""

    def __init__(self) -> None:
        self.policy = "priority"
        self.prefill_yield = "short"
        self.max_parallel_prefills = 1
        self.max_num_active_reqs = 10
        self.max_num_running_reqs = 10
        self.max_num_scheduled_tokens = 4096
        self.current_step = 0
        self._pause_state = types.SimpleNamespace(name="UNPAUSED")
        self._prefill_segments_cfg = types.SimpleNamespace(
            enabled=True,
            min_tokens=4096,
            boundaries=tuple(range(2, 40, 2)),
            max_interleave_steps=1,
        )
        self._paused_prefill: _MockPausedPrefill | None = None
        self._inflight_prefills: set[_MockRequest] = set()
        self.running: list[_MockRequest] = []
        self.waiting = _MockPriorityHeapQueue()
        self.skipped_waiting: list[_MockRequest] = []
        self.kv_holding_waiting: list[_MockRequest] = []
        self.async_kv_waiting: list[_MockRequest] = []
        self.requests: dict[str, _MockRequest] = {}
        self.prefill_kv_stopped = False

    def add_waiting(self, req: _MockRequest) -> None:
        req.status = "WAITING"
        self.requests[req.request_id] = req
        self.waiting.push_request(req)

    def _prefill_segments_enabled(self) -> bool:
        return True

    def _needs_no_more_steps(self, _req: _MockRequest) -> bool:
        return False

    def _ec_transfer_pending(self, _req: _MockRequest, _n: int) -> bool:
        return False

    def _prefill_finishes_in_chunk(
        self, computed: int, num_tokens: int, _num_decodes: int
    ) -> bool:
        return (num_tokens - computed) <= 2048

    def _spark_has_runnable_non_paused(self, paused: _MockPausedPrefill) -> bool:
        for req in self.waiting:
            if req.request_id != paused.req_id and (req.num_tokens - req.num_computed_tokens) < 4096:
                return True
        return False

    def _spark_has_waiting_short_for_segments(self) -> bool:
        for req in self.waiting:
            if 0 < (req.num_tokens - req.num_computed_tokens) < 4096:
                return True
        return False

    def _spark_has_long_prefill_candidate(self) -> bool:
        return any((r.num_tokens - r.num_computed_tokens) >= 4096 for r in self.waiting)

    def _spark_begin_prefill_segment_step(self, _token_budget: int) -> str:
        paused = self._paused_prefill
        if paused is None:
            return "normal"
        if paused.interleaved_steps < 1 and self._spark_has_runnable_non_paused(paused):
            return "interleave"
        if paused.interleaved_steps == 1 and self._spark_has_waiting_short_for_segments():
            return "interleave"
        return "resume"

    def _spark_should_force_start_prefill_segment(self, seg_mode: str) -> bool:
        if seg_mode != "normal":
            return False
        if self._spark_has_waiting_short_for_segments():
            return False
        return False

    def _spark_has_concurrent_work_for_segments(
        self,
        _request: _MockRequest,
        *,
        has_other_scheduled: bool,
        num_runnable_decodes: int,
    ) -> bool:
        return has_other_scheduled or num_runnable_decodes > 0 or bool(self.waiting)

    def _spark_plan_prefill_segment(
        self,
        _request: _MockRequest,
        _num_computed_tokens: int,
        num_new_tokens: int,
        *,
        is_prefill: bool,
        has_other_scheduled: bool,
        num_runnable_decodes: int,
        force_start: bool,
        seg_mode: str,
    ) -> tuple[str, bool, tuple[tuple[int, int], ...]]:
        del has_other_scheduled, num_runnable_decodes, force_start
        if not is_prefill or seg_mode == "interleave" or num_new_tokens < 4096:
            return "full", False, ()
        return "start", True, ((0, 2), (2, 4))

    def _spark_begin_step_yield(
        self, _long_prefill_threshold: int, _token_budget: int
    ) -> tuple[float, bool, bool, bool, int]:
        has_short = any(
            self._prefill_finishes_in_chunk(r.num_computed_tokens, r.num_tokens, 0)
            for r in self.waiting
        )
        return 100.0, False, has_short, has_short, 0

    def schedule(self) -> _MockSchedulerOutput:
        self.current_step += 1
        out = _MockSchedulerOutput()
        if getattr(self._pause_state, "name", "UNPAUSED") != "UNPAUSED":
            return out
        seg_mode = self._spark_begin_prefill_segment_step(self.max_num_scheduled_tokens)
        if seg_mode == "resume" and self._paused_prefill is not None:
            p = self._paused_prefill
            req = self.requests[p.req_id]
            out.num_scheduled_tokens[req.request_id] = 4096
            out.prefill_layer_segment = (p.next_boundary_idx * 2, p.next_boundary_idx * 2 + 2)
            p.next_boundary_idx += 1
            p.interleaved_steps = 0
            if p.next_boundary_idx >= 3:
                req.num_computed_tokens = min(req.num_tokens, req.num_computed_tokens + 4096)
                self._paused_prefill = None
                if req.num_computed_tokens >= req.num_tokens:
                    req.is_prefill_chunk = False
                    self._inflight_prefills.discard(req)
            return out

        force_start = self._spark_should_force_start_prefill_segment(seg_mode)
        _y_now, _inter_due, short_wait, yield_long, num_dec = self._spark_begin_step_yield(
            4096, self.max_num_scheduled_tokens
        )

        if seg_mode == "normal":
            for req in list(self.running):
                if not req.is_prefill_chunk:
                    continue
                is_short_rem = self._prefill_finishes_in_chunk(
                    req.num_computed_tokens, req.num_tokens, num_dec
                )
                if yield_long and not force_start and not is_short_rem:
                    continue
                chunk = min(4096, req.num_tokens - req.num_computed_tokens)
                action, _seg, _bounds = self._spark_plan_prefill_segment(
                    req,
                    req.num_computed_tokens,
                    chunk,
                    is_prefill=True,
                    has_other_scheduled=False,
                    num_runnable_decodes=num_dec,
                    force_start=force_start,
                    seg_mode=seg_mode,
                )
                if action == "defer":
                    continue
                out.num_scheduled_tokens[req.request_id] = chunk
                if action == "start":
                    out.prefill_layer_segment = (0, 2)
                    self._paused_prefill = _MockPausedPrefill(req_id=req.request_id)
                else:
                    req.num_computed_tokens += chunk
                    if req.num_computed_tokens >= req.num_tokens:
                        req.is_prefill_chunk = False
                        self._inflight_prefills.discard(req)
                return out

        skipped: list[_MockRequest] = []
        admitted: _MockRequest | None = None
        while self.waiting:
            cand = self.waiting.pop_request()
            is_short = self._prefill_finishes_in_chunk(
                cand.num_computed_tokens, cand.num_tokens, num_dec
            )
            if seg_mode == "interleave" and not is_short:
                skipped.append(cand)
                continue
            if (
                self.max_parallel_prefills > 0
                and not is_short
                and len(self._inflight_prefills) >= self.max_parallel_prefills
            ):
                skipped.append(cand)
                continue
            if yield_long and not force_start and not is_short:
                skipped.append(cand)
                continue
            admitted = cand
            break

        for s in skipped:
            self.waiting.push_request(s)

        if admitted is not None:
            admitted.status = "RUNNING"
            chunk = min(4096, admitted.num_tokens - admitted.num_computed_tokens)
            out.scheduled_new_reqs.append(types.SimpleNamespace(req_id=admitted.request_id))
            out.num_scheduled_tokens[admitted.request_id] = chunk
            if seg_mode == "interleave" and self._paused_prefill is not None:
                self._paused_prefill.interleaved_steps += 1
            if chunk < (admitted.num_tokens - admitted.num_computed_tokens) or chunk >= 4096:
                admitted.is_prefill_chunk = True
                self.running.append(admitted)
                self._inflight_prefills.add(admitted)
                self._paused_prefill = _MockPausedPrefill(req_id=admitted.request_id)
                out.prefill_layer_segment = (0, 2)
            else:
                admitted.num_computed_tokens = admitted.num_tokens
                out.finished_req_ids.add(admitted.request_id)
                self.requests.pop(admitted.request_id, None)
        return out


class TestV071PriorityFairness(unittest.TestCase):
    def setUp(self) -> None:
        reset_scheduler_priority_stats()

    def test_default_off_and_env_parsing(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_V071_PRIORITY_FAIRNESS", None)
            cfg_def = SchedulerPriorityConfig.from_env()
            self.assertFalse(cfg_def.priority_fairness)
            self.assertEqual(cfg_def.max_priority_yield_streak, 6)
            self.assertAlmostEqual(cfg_def.fg_control_tie_wait_s, 12.0)

        with mock.patch.dict(
            os.environ,
            {
                "SPARK_V071_PRIORITY_FAIRNESS": "1",
                "SPARK_V071_MAX_PRIORITY_YIELD_STREAK": "6",
                "SPARK_V071_FG_CONTROL_TIE_WAIT_S": "12.0",
            },
        ):
            cfg_on = SchedulerPriorityConfig.from_env()
            self.assertTrue(cfg_on.priority_fairness)

    def test_continuous_control_flood_never_starves_foreground_prefill(self) -> None:
        class _SchedCls(_RealisticPrioritySegmentScheduler):
            pass

        cfg = SchedulerPriorityConfig(
            enabled=True,
            priority_preemption=True,
            priority_fairness=True,
            max_priority_yield_streak=6,
            fg_control_tie_wait_s=120.0,  # isolate 6-yield streak trigger
            uma_admission_floor_mib=0,
        )
        self.assertTrue(install_scheduler_priority_hook(_SchedCls, config=cfg))

        sched = _SchedCls()
        t0 = 1_700_000_000.0
        # Enqueue continuous 0ms-gap flood of 40 `-10` short control requests BEFORE fg
        for i in range(40):
            sched.add_waiting(
                _MockRequest(
                    request_id=f"ctrl-{i}",
                    priority=-10,
                    arrival_time=t0 + i * 0.0001,
                    num_tokens=1536,
                )
            )
        fg_req = _MockRequest(
            request_id="fg-chat-0",
            priority=0,
            arrival_time=t0 + 0.01,
            num_tokens=8192,  # multi-chunk segmented prefill
        )
        sched.add_waiting(fg_req)

        fg_steps: list[int] = []
        with mock.patch("time.time", return_value=t0 + 1.0):
            for step in range(1, 36):
                out = sched.schedule()
                # Verify heap property and priority restoration after EVERY schedule() step
                heap_items = sched.waiting._heap
                for idx in range(len(heap_items)):
                    left = 2 * idx + 1
                    right = 2 * idx + 2
                    if left < len(heap_items):
                        self.assertLessEqual(
                            (heap_items[idx].priority, heap_items[idx].arrival_time),
                            (heap_items[left].priority, heap_items[left].arrival_time),
                        )
                    if right < len(heap_items):
                        self.assertLessEqual(
                            (heap_items[idx].priority, heap_items[idx].arrival_time),
                            (heap_items[right].priority, heap_items[right].arrival_time),
                        )
                self.assertEqual(fg_req.priority, 0)
                if "fg-chat-0" in out.num_scheduled_tokens:
                    fg_steps.append(step)

        # Without priority_fairness, fg_steps would be [] until all 40 control reqs drained!
        # With max_priority_yield_streak=6, fg advances its first segment on step 7 and
        # continues advancing across both 4K chunks with <= 6 control steps between segments.
        self.assertGreaterEqual(len(fg_steps), 5)
        self.assertEqual(fg_steps[0], 7)
        for prev_s, next_s in zip(fg_steps, fg_steps[1:]):
            self.assertLessEqual(next_s - prev_s, 7)
        self.assertGreater(get_scheduler_priority_stats().priority_fairness_grants, 0)

    def test_12s_wait_triggers_oldest_first_foreground_overlay_and_preserves_pause(
        self,
    ) -> None:
        class _SchedCls(_RealisticPrioritySegmentScheduler):
            pass

        cfg = SchedulerPriorityConfig(
            enabled=True,
            priority_preemption=True,
            priority_fairness=True,
            max_priority_yield_streak=99,  # isolate 12s wait trigger
            fg_control_tie_wait_s=12.0,
            uma_admission_floor_mib=0,
        )
        install_scheduler_priority_hook(_SchedCls, config=cfg)
        sched = _SchedCls()
        t0 = 1_700_000_000.0
        fg_newer = _MockRequest("fg-newer", priority=0, arrival_time=t0 + 1.0, num_tokens=1024)
        fg_oldest = _MockRequest("fg-oldest", priority=0, arrival_time=t0 + 0.0, num_tokens=1024)
        ctrl = _MockRequest("ctrl-0", priority=-10, arrival_time=t0 + 12.1, num_tokens=1024)
        sched.add_waiting(fg_newer)
        sched.add_waiting(fg_oldest)
        sched.add_waiting(ctrl)

        # External PAUSED_NEW must strictly block waiting admission even past 12s wait
        sched._pause_state = types.SimpleNamespace(name="PAUSED_NEW")
        with mock.patch("time.time", return_value=t0 + 13.5):
            paused_out = sched.schedule()
        self.assertEqual(paused_out.num_scheduled_tokens, {})
        self.assertEqual(fg_oldest.priority, 0)

        # Unpause: oldest waiting foreground (`fg-oldest`, waited 13.5s >= 12s) runs ahead of ctrl
        sched._pause_state = types.SimpleNamespace(name="UNPAUSED")
        with mock.patch("time.time", return_value=t0 + 13.5):
            out1 = sched.schedule()
        self.assertIn("fg-oldest", out1.num_scheduled_tokens)
        self.assertEqual(fg_newer.priority, 0)

        # Realistic <5% control traffic: next foreground only waited 0.5s (<12s), so ctrl preempts immediately!
        fg_fresh = _MockRequest("fg-fresh", priority=0, arrival_time=t0 + 13.2, num_tokens=1024)
        sched.waiting._heap.clear()
        sched.add_waiting(fg_fresh)
        sched.add_waiting(ctrl)
        with mock.patch("time.time", return_value=t0 + 13.5):
            out2 = sched.schedule()
        self.assertIn("ctrl-0", out2.num_scheduled_tokens)


class TestV080OnlineSpecEwmaController(unittest.TestCase):
    def test_default_off_and_hysteresis_retreat_and_reprobe(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_V080_SPEC_EWMA", None)
            self.assertFalse(V080SpecEwmaConfig.from_env().enabled)

        cfg = V080SpecEwmaConfig(
            enabled=True,
            hysteresis_ratio=1.015,
            min_observations=3,
            cooldown_steps=4,
            reprobe_steps=2,
            ewma_alpha=0.5,
        )
        ctrl = OnlineSpecEwmaController(config=cfg)

        # Feed q=5 at 70 tok/s and q=7 at 69 tok/s (< 1.015 * 70) -> must retreat to q=5!
        for _ in range(3):
            ctrl.observe_completed_step(
                conc=1, depth_used=5, accepted_tokens_total=3, dt_s=3.0 / 70.0
            )
            ctrl.observe_completed_step(
                conc=1, depth_used=7, accepted_tokens_total=3, dt_s=3.0 / 69.0
            )
        bcast = ctrl.encode_broadcast_row(width=7)
        c1_ok, c2_ok, epoch1 = ctrl.decode_broadcast_allow_wide(bcast)
        self.assertFalse(c1_ok)
        self.assertTrue(c2_ok)
        self.assertGreaterEqual(epoch1, 1)
        self.assertFalse(
            ctrl.should_propose_wide_depth(
                num_reqs=1,
                slot_accept_streaks=[5],
                broadcast_row=bcast,
            )
        )

        # Advance 4 base cooldown steps -> triggers bounded 2-step re-probe
        for _ in range(4):
            ctrl.observe_completed_step(
                conc=1, depth_used=5, accepted_tokens_total=3, dt_s=3.0 / 70.0
            )
        bcast_probe = ctrl.encode_broadcast_row(width=7)
        self.assertTrue(ctrl.decode_broadcast_allow_wide(bcast_probe)[0])

        # Workload shifts to structured code/JSON (q=7 achieves 95 tok/s >= 1.015 * 70) -> re-locks q=7!
        for _ in range(2):
            ctrl.observe_completed_step(
                conc=1, depth_used=7, accepted_tokens_total=6, dt_s=6.0 / 95.0
            )
        bcast_recovered = ctrl.encode_broadcast_row(width=7)
        self.assertTrue(ctrl.decode_broadcast_allow_wide(bcast_recovered)[0])
        # Never allows q=7 at c >= 3
        self.assertFalse(
            ctrl.should_propose_wide_depth(
                num_reqs=3,
                slot_accept_streaks=[10],
                broadcast_row=bcast_recovered,
            )
        )

    def test_copy_drafter_independence_and_high_concurrency_cap(self) -> None:
        # 6-token initial CopyDrafter match with explicit generation-verified COPY provenance
        # (even when DSpark slot depth = 7 and planned[5] was 1-step-stale 0.0!):
        # MUST NOT be capped to 5 when allow_wide=False or c >= 5!
        self.assertTrue(
            is_copy_drafter_proposal(
                6,
                base_draft_steps=5,
                wide_draft_steps=7,
                slot_dspark_depth=7,
                proposal_source="copy",
                slot_gen=3,
                proposal_gen=3,
            )
        )
        # Stale COPY provenance from previous request generation (proposal_gen=2 != slot_gen=3)
        # MUST be rejected across slot reuse!
        self.assertFalse(
            is_copy_drafter_proposal(
                6,
                base_draft_steps=5,
                wide_draft_steps=7,
                slot_dspark_depth=5,
                proposal_source="copy",
                slot_gen=3,
                proposal_gen=2,
            )
        )
        # 7-token DSpark proposal (even without explicit provenance): IS DSpark-only -> capped to 5!
        self.assertFalse(
            is_copy_drafter_proposal(
                7,
                base_draft_steps=5,
                wide_draft_steps=7,
                slot_dspark_depth=5,
            )
        )

        # At c=6 (>= 5): DSpark 7-tok capped to 5, while generation-verified CopyDrafter 6-tok
        # and >7-tok (24-tok) runs are preserved, and stale-gen CopyDrafter (index 3) is capped!
        scheduled = [7, 6, 24, 6, 5, 7]
        slot_depths = [7, 7, 5, 5, 5, 7]
        sources = ["dspark", "copy", "copy", "copy", "dspark", None]
        slot_gens = [1, 4, 2, 5, 1, 1]
        prop_gens = [1, 4, 2, 4, 1, 1]  # index 3 has stale gen 4 != 5!
        capped = cap_dspark_drafts_preserving_copy(
            scheduled,
            slot_depths,
            sources,
            slot_gens=slot_gens,
            proposal_gens=prop_gens,
            broadcast_allow_wide_c1=True,
            broadcast_allow_wide_c2=True,
        )
        self.assertEqual(capped, [5, 6, 24, 5, 5, 5])

    def test_dspark_depth7_preallocation_and_max_wide_reqs_hook(self) -> None:
        class _DummyDSparkCfg:
            @classmethod
            def resolve_num_speculative_tokens(cls, spec: Any) -> None:
                if spec.num_speculative_tokens is None:
                    spec.num_speculative_tokens = 5

            @classmethod
            def apply_options(cls, _spec: Any) -> None:
                return None

        class _DummyDSparkSpec:
            max_num_reqs = 10
            _base_draft_steps = 5

            def _init_dynamic_draft_depth_state(self, _device: Any) -> None:
                self._dynamic_max_wide_reqs = 4

            def _choose_dynamic_draft_steps(
                self, _batch: Any, requested_steps: int | None
            ) -> int:
                return requested_steps or 7

        class _DummyAV:
            def _v080_spec_ewma_enabled(self) -> bool:
                return True

        cfg = V080SpecEwmaConfig(enabled=True)
        self.assertTrue(
            install_v080_online_spec_controller_hook(
                dspark_cfg_cls=_DummyDSparkCfg,
                dspark_spec_cls=_DummyDSparkSpec,
                av_cls=_DummyAV,
                config=cfg,
            )
        )
        # Missing capabilities MUST fail closed (stays at 5)
        bare_spec = types.SimpleNamespace(num_speculative_tokens=5)
        _DummyDSparkCfg.apply_options(bare_spec)
        self.assertEqual(bare_spec.num_speculative_tokens, 5)

        # Affirmatively capable SpeculativeConfig widens 5 -> 7
        spec_obj = types.SimpleNamespace(
            num_speculative_tokens=5,
            method="dspark",
            max_speculative_tokens=7,
            target_model_config=types.SimpleNamespace(max_model_len=131072),
            scheduler_config=types.SimpleNamespace(
                max_num_batched_tokens=4096, max_num_seqs=10
            ),
            compilation_config=types.SimpleNamespace(
                max_cudagraph_capture_size=60,
                cudagraph_capture_sizes=[1, 2, 4, 8, 16, 24, 32, 48, 60],
            ),
        )
        _DummyDSparkCfg.apply_options(spec_obj)
        self.assertEqual(spec_obj.num_speculative_tokens, 7)

        sp = _DummyDSparkSpec()
        sp._init_dynamic_draft_depth_state("cuda")
        self.assertEqual(sp._dynamic_max_wide_reqs, 2)
        # When broadcast row says allow_wide_c1=0.0, speculator chooses base_q=5
        sp._v080_broadcast_ewma_row = [0.0, 1.0, 70.0, 68.0, 1.0]
        self.assertEqual(
            sp._choose_dynamic_draft_steps(types.SimpleNamespace(num_reqs=1), 7), 5
        )
        self.assertEqual(
            sp._choose_dynamic_draft_steps(types.SimpleNamespace(num_reqs=2), 7), 7
        )


class TestV080CopyDrafterV3AndRecallSLRU(unittest.TestCase):
    def test_copy_v3_fast_ramp_before_cap_and_guards(self) -> None:
        # Default fast_ramp=False: run=20 starts at doublings=0 -> offered=6, after=12
        base_res = compute_copy_alloc_step_v3(
            length=500, source=200, best_run=20, fast_ramp=False
        )
        self.assertEqual(base_res["doublings"], 0)
        self.assertEqual(base_res["offered"], 6)
        self.assertEqual(base_res["after"], 12)

        # fast_ramp=True, run=16 -> doublings=2 -> cap=24, offered=24, after=31
        r16 = compute_copy_alloc_step_v3(
            length=500, source=200, best_run=16, fast_ramp=True
        )
        self.assertEqual(r16["doublings"], 2)
        self.assertEqual(r16["offered"], 24)
        self.assertEqual(r16["after"], 31)

        # fast_ramp=True, run=32 -> doublings=3 -> cap=31, offered=31, after=31
        r32 = compute_copy_alloc_step_v3(
            length=500, source=200, best_run=32, fast_ramp=True
        )
        self.assertEqual(r32["doublings"], 3)
        self.assertEqual(r32["offered"], 31)

        # Guard 1: est < 0.85 blocks fast-ramp
        r_low_est = compute_copy_alloc_step_v3(
            length=500,
            source=200,
            best_run=32,
            prev_hits=0.0,
            prev_trials=15.0,  # (0 + 19) / (15 + 20) = 19/35 = 0.543 < 0.85
            fast_ramp=True,
        )
        self.assertEqual(r_low_est["doublings"], 0)
        self.assertEqual(r_low_est["offered"], 6)

        # Guard 2: previous step partial copy rejection (accepted=6 < live=12) steps down, never overrides!
        r_rej = compute_copy_alloc_step_v3(
            length=500,
            source=200,
            best_run=32,
            prev_doublings=1,
            prev_pending=12,
            num_sampled=7,  # accepted = 6 < live = 12
            verified=12,
            cut=12,
            fast_ramp=True,
        )
        self.assertTrue(r_rej["just_rejected"])
        self.assertEqual(r_rej["doublings"], 0)

        # Guard 3: invalid slot_gen <= 0 or incomplete match bounds (source < best_run) blocks fast-ramp
        r_bad_gen = compute_copy_alloc_step_v3(
            length=500, source=200, best_run=24, slot_gen=0, fast_ramp=True
        )
        self.assertEqual(r_bad_gen["doublings"], 0)
        r_bad_bounds = compute_copy_alloc_step_v3(
            length=500, source=10, best_run=16, slot_gen=1, fast_ramp=True
        )
        self.assertEqual(r_bad_bounds["doublings"], 0)

        fake_tl_mod = types.SimpleNamespace(_SPARK_V080_COPY_V3_OVERLAY=True)
        self.assertTrue(
            install_v080_copy_v3_hook(
                tilelang_copy_mod=fake_tl_mod,
                config=V070SpecConfig(copy_v3=True),
            )
        )

    def test_flat_slru_memory_bound_under_6_5_mib(self) -> None:
        # Even if caller requests 262,144 entries, FlatNgramSLRUBank clamps strictly < 6.5 MiB!
        slru = FlatNgramSLRUBank(
            ngram_size=8,
            max_drafts=31,
            max_entries=262_144,
            max_bytes=V080_RECALL_SLRU_MAX_BYTES_DEFAULT,
        )
        mem = slru.memory_bytes()
        self.assertGreater(slru.capacity, 16_000)
        self.assertLess(mem, V080_RECALL_SLRU_MAX_BYTES_DEFAULT)
        self.assertAlmostEqual(
            slru.window_cap / float(slru.capacity), 0.25, delta=0.02
        )

    def test_slru_half_life_decay_adapts_to_prompt_refactor_and_tenant_isolation(
        self,
    ) -> None:
        cfg = CrossSessionCopyConfig(
            enabled=True,
            recall_slru=True,
            max_entries=64,  # 16 Window + 48 Protected
            ngram_size=8,
            min_continuation=6,
            max_drafts=16,
            slru_half_life_s=180.0,
            slru_req_half_life=128,
        )
        bank = CrossSessionCopyBank(config=cfg)
        self.assertLess(bank.slru_memory_bytes(), V080_RECALL_SLRU_MAX_BYTES_DEFAULT)
        assert bank._slru is not None

        t0 = 1_700_000_000.0
        # 1. Fill Protected (48 entries) with pre-refactor n-grams (inserted twice -> promoted to Protected)
        old_keys: list[tuple[int, ...]] = []
        for i in range(48):
            seq = [1000 + i, 1, 2, 3, 4, 5, 6, 7, 900 + i, 901, 902, 903, 904, 905]
            old_keys.append(tuple(seq[:8]))
            bank._slru.put(seq[:8], seq[8:], now_s=t0)
            bank._slru.put(seq[:8], seq[8:], now_s=t0 + 1.0)  # promotes to Protected!
        self.assertEqual(bank._slru.protected_size, 48)
        self.assertEqual(bank._slru.get_segment(old_keys[0]), "protected")

        # 2. Advance 380s (> 2 half-lives -> old Protected weight = 2.0 * 0.5^(380/180) = 0.46 < 0.5)
        #    and stream 40 new post-refactor single-hit n-grams: they MUST displace stale Protected entries!
        t_post = t0 + 380.0
        new_keys: list[tuple[int, ...]] = []
        for j in range(40):
            nseq = [5000 + j, 8, 7, 6, 5, 4, 3, 2, 800 + j, 801, 802, 803, 804, 805]
            new_keys.append(tuple(nseq[:8]))
            bank._slru.put(nseq[:8], nseq[8:], now_s=t_post)

        evicted_old = sum(
            1 for ok in old_keys if bank.lookup_suffix(ok, now_s=t_post) is None
        )
        self.assertGreaterEqual(evicted_old, 20)
        self.assertIsNotNone(bank.lookup_suffix(new_keys[-1], now_s=t_post))

        # 3. Strict Tenant Isolation across both n-gram SLRU and 4-level QHash
        shared_prefix = [42, 43, 44, 45, 46, 47, 48, 49]
        cont_a = [101, 102, 103, 104, 105, 106, 107]
        cont_b = [201, 202, 203, 204, 205, 206, 207]
        bank.ingest_tokens(shared_prefix + cont_a, tenant_id="tenant_alpha", now_s=t_post)
        bank.ingest_tokens(shared_prefix + cont_b, tenant_id="tenant_beta", now_s=t_post)

        self.assertEqual(
            bank.lookup_suffix(shared_prefix, tenant_id="tenant_alpha", now_s=t_post),
            tuple(cont_a),
        )
        self.assertEqual(
            bank.lookup_suffix(shared_prefix, tenant_id="tenant_beta", now_s=t_post),
            tuple(cont_b),
        )
        self.assertIsNone(
            bank.lookup_suffix(shared_prefix, tenant_id="tenant_gamma", now_s=t_post)
        )

        bank.record_qhash_completion(shared_prefix, cont_a, tenant_id="tenant_alpha")
        self.assertIsNone(bank.probe_qhash(shared_prefix, tenant_id="tenant_beta"))
        q_hit = bank.probe_qhash(shared_prefix, tenant_id="tenant_alpha")
        self.assertIsNotNone(q_hit)
        assert q_hit is not None
        self.assertEqual(q_hit.continuation, tuple(cont_a))

        # 4. Dual-window prompt[:4096] | prompt[-8192:] gap fencing: zero cross-gap n-gram
        head = [10 + (i % 97) for i in range(4096)]
        omitted_mid = [777_000 + i for i in range(100)]
        tail = [200 + (i % 89) for i in range(8192)]
        long_prompt = head + omitted_mid + tail
        bank.ingest_prompt_dedup(long_prompt, tenant_id="tenant_gap", stride=1, now_s=t_post)
        boundary_cross_key = head[-4:] + tail[:4]
        self.assertIsNone(
            bank.lookup_suffix(boundary_cross_key, tenant_id="tenant_gap", now_s=t_post)
        )

    def test_ds41ngb2_v3_timestamp_crc_and_persistence_roundtrip(self) -> None:
        tag_a = compute_tenant_tag64("tenant_a")
        entries = [
            ((1, 2, 3, 4, 5, 6, 7, 8), (11, 12, 13, 14, 15, 16)),
            ((2, 3, 4, 5, 6, 7, 8, 9), (21, 22, 23, 24, 25, 26)),
        ]
        raw_v3 = encode_ds41ngb2(
            entries,
            ngram_size=8,
            replica_id="rep0",
            version=DS41NGB2_V3_VERSION,
            timestamps=[1700000100.5, 1700000200.25],
            scores=[2.5, 1.25],
            seg_flags=[2, 1],
            tenant_tags=[tag_a, tag_a],
        )
        self.assertEqual(raw_v3[:8], DS41NGB2_MAGIC)
        # P0-7 Invariant: unscoped 2-tuple decode_ds41ngb2 defaults to DEFAULT_TENANT_TAG64
        # so private non-default v3 snapshots NEVER leak into an unscoped caller!
        compat_default = decode_ds41ngb2(raw_v3, expected_ngram_size=8, min_continuation=6)
        self.assertIsNotNone(compat_default)
        assert compat_default is not None
        self.assertEqual(compat_default[1], [])

        compat_scoped = decode_ds41ngb2(
            raw_v3,
            expected_ngram_size=8,
            min_continuation=6,
            allowed_tenant_tag=tag_a,
        )
        assert compat_scoped is not None
        self.assertEqual(compat_scoped[1], entries)

        # Full v3 decode preserves timestamps, scores, segments, and filters tenant tags
        dec3 = decode_ds41ngb2_v3(
            raw_v3,
            expected_ngram_size=8,
            min_continuation=6,
            allowed_tenant_tag=tag_a,
        )
        self.assertIsNotNone(dec3)
        assert dec3 is not None
        ver, fn, rows = dec3
        self.assertEqual(ver, DS41NGB2_V3_VERSION)
        self.assertEqual(fn, 8)
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0][2], 1700000100.5, places=3)
        self.assertAlmostEqual(rows[0][3], 2.5, places=3)
        self.assertEqual(rows[0][4], 2)
        self.assertEqual(rows[0][5], tag_a)

        # Wrong tenant filter excludes all mismatched entries
        dec_wrong_t = decode_ds41ngb2_v3(
            raw_v3,
            expected_ngram_size=8,
            min_continuation=6,
            allowed_tenant_tag=compute_tenant_tag64("other_tenant"),
        )
        assert dec_wrong_t is not None
        self.assertEqual(dec_wrong_t[2], [])

        # Single bit flip anywhere in body or header fails CRC32C closed
        corrupted = bytearray(raw_v3)
        corrupted[-3] ^= 0x01
        self.assertIsNone(decode_ds41ngb2_v3(corrupted, expected_ngram_size=8))
        corrupted_hdr = bytearray(raw_v3)
        corrupted_hdr[16] ^= 0x01
        self.assertIsNone(decode_ds41ngb2_v3(corrupted_hdr, expected_ngram_size=8))

        # Default version remains v2 when version is omitted
        raw_v2 = encode_ds41ngb2(entries, ngram_size=8)
        dec2 = decode_ds41ngb2_v3(raw_v2, expected_ngram_size=8)
        assert dec2 is not None
        self.assertEqual(dec2[0], DS41NGB2_VERSION)

        # End-to-end disk save & reload across CrossSessionCopyBank restart
        with tempfile.TemporaryDirectory() as tmpdir:
            b1 = CrossSessionCopyBank(
                CrossSessionCopyConfig(
                    enabled=True,
                    recall_slru=True,
                    persist_dir=tmpdir,
                    replica_id="r0",
                    tenant_id="tenant_persist",
                )
            )
            seq = list(range(100, 122))
            b1.ingest_tokens(seq, now_s=1700000500.0)
            self.assertTrue(b1.save_ngrams_to_disk(write_legacy_json=False))
            b1.close()

            b2 = CrossSessionCopyBank(
                CrossSessionCopyConfig(
                    enabled=True,
                    recall_slru=True,
                    persist_dir=tmpdir,
                    replica_id="r0",
                    tenant_id="tenant_persist",
                )
            )
            hit = b2.lookup_suffix(seq[:8], now_s=1700000510.0)
            self.assertEqual(hit, tuple(seq[8:]))
            b2.close()


class _PureStdlibNDArray:
    """Minimal pure-stdlib 1D/2D/3D array backing ``AdaptiveVerificationManager`` without numpy/torch."""

    def __init__(self, data: Any, shape: tuple[int, ...], dtype: Any = float) -> None:
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        if isinstance(data, list):
            self._flat = data
        else:
            self._flat = list(data)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        p = 1
        for d in self.shape:
            p *= d
        return p

    def _cast(self, v: Any) -> Any:
        if self.dtype is bool:
            return bool(v)
        if self.dtype is int:
            return int(v)
        return float(v)

    def copy(self) -> "_PureStdlibNDArray":
        return _PureStdlibNDArray(list(self._flat), self.shape, self.dtype)

    def astype(self, dtype: Any, copy: bool = True) -> "_PureStdlibNDArray":
        norm_dt = bool if dtype in (bool, "bool") else (int if dtype in (int, "int8", "int32", "int64") else float)
        if not copy and norm_dt is self.dtype:
            return self
        return _PureStdlibNDArray([norm_dt(x) for x in self._flat], self.shape, norm_dt)

    def tolist(self) -> Any:
        if len(self.shape) == 1:
            return list(self._flat)
        if len(self.shape) == 2:
            r, c = self.shape
            return [list(self._flat[i * c : (i + 1) * c]) for i in range(r)]
        p, r, c = self.shape
        out = []
        for pi in range(p):
            plane = []
            for ri in range(r):
                base = (pi * r + ri) * c
                plane.append(list(self._flat[base : base + c]))
            out.append(plane)
        return out

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __iter__(self):
        if len(self.shape) == 1:
            return iter(self._flat)
        return (self[i] for i in range(self.shape[0]))

    def max(self, initial: Any = None) -> Any:
        if not self._flat:
            return initial if initial is not None else 0
        m = max(self._flat)
        return max(m, initial) if initial is not None else m

    def sum(self) -> Any:
        return sum(self._flat)

    def any(self) -> bool:
        return any(bool(x) for x in self._flat)

    def _resolve_1d_indices(self, key: Any, dim_len: int) -> tuple[list[int], bool]:
        if isinstance(key, int):
            idx = key if key >= 0 else dim_len + key
            return [idx], True
        if isinstance(key, slice):
            return list(range(*key.indices(dim_len))), False
        if isinstance(key, _PureStdlibNDArray):
            if key.dtype is bool:
                return [i for i, b in enumerate(key._flat) if b], False
            return [int(x) if int(x) >= 0 else dim_len + int(x) for x in key._flat], False
        if isinstance(key, (list, tuple)):
            if key and isinstance(key[0], bool):
                return [i for i, b in enumerate(key) if b], False
            return [int(x) if int(x) >= 0 else dim_len + int(x) for x in key], False
        raise TypeError(f"Unsupported index {key!r}")

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and any(k is None for k in key):
            if len(self.shape) == 1 and key == (None, slice(None)):
                return _PureStdlibNDArray(list(self._flat), (1, self.shape[0]), self.dtype)
            if len(self.shape) == 1 and key == (slice(None), None):
                return _PureStdlibNDArray(list(self._flat), (self.shape[0], 1), self.dtype)
        if len(self.shape) == 1:
            idxs, scalar = self._resolve_1d_indices(key, self.shape[0])
            if scalar:
                return self._flat[idxs[0]]
            return _PureStdlibNDArray([self._flat[i] for i in idxs], (len(idxs),), self.dtype)
        if len(self.shape) == 2:
            r_len, c_len = self.shape
            if not isinstance(key, tuple):
                r_key, c_key = key, slice(None)
            else:
                r_key, c_key = key
            if isinstance(key, _PureStdlibNDArray) and key.shape == self.shape and key.dtype is bool:
                picked = [v for v, m in zip(self._flat, key._flat) if m]
                return _PureStdlibNDArray(picked, (len(picked),), self.dtype)
            r_idxs, r_scalar = self._resolve_1d_indices(r_key, r_len)
            c_idxs, c_scalar = self._resolve_1d_indices(c_key, c_len)
            if r_scalar and c_scalar:
                return self._flat[r_idxs[0] * c_len + c_idxs[0]]
            vals = [self._flat[ri * c_len + ci] for ri in r_idxs for ci in c_idxs]
            if r_scalar:
                return _PureStdlibNDArray(vals, (len(c_idxs),), self.dtype)
            if c_scalar:
                return _PureStdlibNDArray(vals, (len(r_idxs),), self.dtype)
            return _PureStdlibNDArray(vals, (len(r_idxs), len(c_idxs)), self.dtype)
        p_len, r_len, c_len = self.shape
        if not isinstance(key, tuple):
            p_key, r_key, c_key = key, slice(None), slice(None)
        elif len(key) == 2:
            p_key, r_key, c_key = key[0], key[1], slice(None)
        else:
            p_key, r_key, c_key = key
        p_idxs, p_scalar = self._resolve_1d_indices(p_key, p_len)
        r_idxs, r_scalar = self._resolve_1d_indices(r_key, r_len)
        c_idxs, c_scalar = self._resolve_1d_indices(c_key, c_len)
        vals = [
            self._flat[(pi * r_len + ri) * c_len + ci]
            for pi in p_idxs
            for ri in r_idxs
            for ci in c_idxs
        ]
        if p_scalar and r_scalar and c_scalar:
            return vals[0]
        new_shape = tuple(
            ln
            for ln, sc in ((len(p_idxs), p_scalar), (len(r_idxs), r_scalar), (len(c_idxs), c_scalar))
            if not sc
        )
        return _PureStdlibNDArray(vals, new_shape, self.dtype)

    def __setitem__(self, key: Any, value: Any) -> None:
        val_arr = value._flat if isinstance(value, _PureStdlibNDArray) else (
            list(value) if isinstance(value, (list, tuple)) else None
        )
        if len(self.shape) == 1:
            idxs, scalar = self._resolve_1d_indices(key, self.shape[0])
            if scalar:
                self._flat[idxs[0]] = self._cast(value)
                return
            for pos, i in enumerate(idxs):
                v = val_arr[pos] if val_arr is not None else value
                self._flat[i] = self._cast(v)
            return
        if len(self.shape) == 2:
            r_len, c_len = self.shape
            r_key, c_key = key if isinstance(key, tuple) else (key, slice(None))
            r_idxs, _ = self._resolve_1d_indices(r_key, r_len)
            c_idxs, _ = self._resolve_1d_indices(c_key, c_len)
            if isinstance(value, _PureStdlibNDArray):
                if len(value.shape) == 1 and len(c_idxs) == value.shape[0]:
                    for ri in r_idxs:
                        for pos_c, ci in enumerate(c_idxs):
                            self._flat[ri * c_len + ci] = self._cast(value._flat[pos_c])
                    return
                pos = 0
                for ri in r_idxs:
                    for ci in c_idxs:
                        self._flat[ri * c_len + ci] = self._cast(value._flat[pos % len(value._flat)])
                        pos += 1
                return
            if isinstance(value, (list, tuple)):
                for ri in r_idxs:
                    for pos_c, ci in enumerate(c_idxs):
                        self._flat[ri * c_len + ci] = self._cast(value[pos_c])
                return
            for ri in r_idxs:
                for ci in c_idxs:
                    self._flat[ri * c_len + ci] = self._cast(value)
            return
        p_len, r_len, c_len = self.shape
        p_key, r_key, c_key = key if (isinstance(key, tuple) and len(key) == 3) else (key[0], key[1], slice(None))
        p_idxs, _ = self._resolve_1d_indices(p_key, p_len)
        r_idxs, _ = self._resolve_1d_indices(r_key, r_len)
        c_idxs, _ = self._resolve_1d_indices(c_key, c_len)
        for pi in p_idxs:
            for ri in r_idxs:
                for ci in c_idxs:
                    self._flat[(pi * r_len + ri) * c_len + ci] = self._cast(value)

    def _binop(self, other: Any, fn: Any, out_dt: Any = None) -> "_PureStdlibNDArray":
        dt = self.dtype if out_dt is None else out_dt
        if isinstance(other, _PureStdlibNDArray):
            if self.shape == other.shape:
                return _PureStdlibNDArray([fn(a, b) for a, b in zip(self._flat, other._flat)], self.shape, dt)
            if len(self.shape) == 2 and len(other.shape) == 2:
                r1, c1 = self.shape
                r2, c2 = other.shape
                r = max(r1, r2)
                c = max(c1, c2)
                out = []
                for ri in range(r):
                    for ci in range(c):
                        va = self._flat[(ri if r1 > 1 else 0) * c1 + (ci if c1 > 1 else 0)]
                        vb = other._flat[(ri if r2 > 1 else 0) * c2 + (ci if c2 > 1 else 0)]
                        out.append(fn(va, vb))
                return _PureStdlibNDArray(out, (r, c), dt)
        return _PureStdlibNDArray([fn(a, other) for a in self._flat], self.shape, dt)

    def __add__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: a + b)
    def __radd__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: o + a)
    def __sub__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: a - b)
    def __mul__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: a * b)
    def __rmul__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: o * a)
    def __truediv__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: float(a) / float(b), float)
    def __gt__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: a > b, bool)
    def __ge__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: a >= b, bool)
    def __lt__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: a < b, bool)
    def __le__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: a <= b, bool)
    def __eq__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: a == b, bool)  # type: ignore[override]
    def __ne__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: a != b, bool)  # type: ignore[override]
    def __and__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: bool(a) and bool(b), bool)
    def __or__(self, o: Any) -> "_PureStdlibNDArray": return self._binop(o, lambda a, b: bool(a) or bool(b), bool)
    def __invert__(self) -> "_PureStdlibNDArray":
        return _PureStdlibNDArray([not bool(x) for x in self._flat], self.shape, bool)


def _load_real_adaptive_verification_with_sim():
    """Load real ``patches/v070_upstream/adaptive_verification.py`` with deterministic stream/TP sim."""
    import contextlib
    import importlib.util
    import math

    active_stream_box: list[Any] = [None]
    tp_state = {"world_size": 1, "rank_in_group": 0, "broadcast_fn": None}

    class _SimStream:
        def __init__(self, device: Any = None, *, deferred: bool = False) -> None:
            self.device = device
            self.deferred = deferred
            self._queue: list[Any] = []

        def wait_stream(self, other: "_SimStream") -> None:
            if not self.deferred:
                other.flush()

        def wait_event(self, ev: "_SimEvent") -> None:
            if not self.deferred:
                ev.synchronize()

        def enqueue_or_run(self, fn: Any) -> None:
            if self.deferred:
                self._queue.append(fn)
            else:
                fn()

        def flush(self) -> None:
            while self._queue:
                fn = self._queue.pop(0)
                fn()

    main_stream = _SimStream("cuda", deferred=False)
    active_stream_box[0] = main_stream

    class _SimEvent:
        def __init__(self, blocking: bool = True, enable_timing: bool = False) -> None:
            del blocking, enable_timing
            self._stream: _SimStream | None = None

        def record(self, s: _SimStream | None = None) -> None:
            self._stream = s or active_stream_box[0]

        def synchronize(self) -> None:
            if self._stream is not None:
                self._stream.flush()

    class _SimTensor:
        def __init__(
            self,
            storage: list[Any],
            shape: tuple[int, ...],
            strides: tuple[int, ...],
            offset: int = 0,
            dtype: str = "float32",
            device_type: str = "cuda",
        ) -> None:
            self._storage = storage
            self.shape = tuple(int(x) for x in shape)
            self._strides = tuple(int(x) for x in strides)
            self._offset = int(offset)
            self.dtype = dtype
            self.device = types.SimpleNamespace(type=device_type)

        @property
        def is_cuda(self) -> bool:
            return self.device.type == "cuda"

        def _iter_linear_offsets(self) -> list[int]:
            if len(self.shape) == 0:
                return [self._offset]
            if len(self.shape) == 1:
                return [self._offset + i * self._strides[0] for i in range(self.shape[0])]
            if len(self.shape) == 2:
                return [
                    self._offset + i * self._strides[0] + j * self._strides[1]
                    for i in range(self.shape[0])
                    for j in range(self.shape[1])
                ]
            return [
                self._offset
                + p * self._strides[0]
                + i * self._strides[1]
                + j * self._strides[2]
                for p in range(self.shape[0])
                for i in range(self.shape[1])
                for j in range(self.shape[2])
            ]

        def _read_vals(self) -> list[Any]:
            return [self._storage[o] for o in self._iter_linear_offsets()]

        def _write_vals(self, vals: list[Any]) -> None:
            offs = self._iter_linear_offsets()
            if len(offs) != len(vals):
                raise RuntimeError(
                    f"Shape mismatch in copy_: dst shape {self.shape} ({len(offs)}) vs src ({len(vals)})"
                )
            for o, v in zip(offs, vals):
                self._storage[o] = v

        def fill_(self, val: Any) -> "_SimTensor":
            for o in self._iter_linear_offsets():
                self._storage[o] = val
            return self

        def copy_(self, src: "_SimTensor", non_blocking: bool = False) -> "_SimTensor":
            if len(self.shape) != len(src.shape) or self.shape != src.shape:
                raise RuntimeError(
                    f"The size of tensor a {self.shape} must match the size of tensor b {src.shape}"
                )
            cur_s = active_stream_box[0]
            if non_blocking and isinstance(cur_s, _SimStream) and cur_s.deferred:
                # Deferred async DMA reads `src` at execution time (reproducing P0-6 if `src` is overwritten!)
                cur_s.enqueue_or_run(lambda: self._write_vals(src._read_vals()))
            else:
                self._write_vals(src._read_vals())
            return self

        def clone(self) -> "_SimTensor":
            vals = self._read_vals()
            return _make_tensor_from_vals(vals, self.shape, self.dtype, self.device.type)

        def to(self, dtype: str) -> "_SimTensor":
            return _make_tensor_from_vals(self._read_vals(), self.shape, dtype, self.device.type)

        def long(self) -> "_SimTensor":
            return self.to("int64")

        def contiguous(self) -> "_SimTensor":
            return self.clone()

        def detach(self) -> "_SimTensor":
            return self

        def cpu(self) -> "_SimTensor":
            return _make_tensor_from_vals(self._read_vals(), self.shape, self.dtype, "cpu")

        def item(self) -> Any:
            return self._read_vals()[0]

        def unsqueeze(self, dim: int) -> "_SimTensor":
            assert dim == 0
            return _make_tensor_from_vals(self._read_vals(), (1, *self.shape), self.dtype, self.device.type)

        def index_copy_(self, dim: int, idx: "_SimTensor", src: "_SimTensor") -> "_SimTensor":
            assert dim == 0
            for src_r, dst_r in enumerate(idx._read_vals()):
                if len(self.shape) == 1:
                    self[int(dst_r)] = src[src_r]
                else:
                    self[int(dst_r)].copy_(src[src_r])
            return self

        def numpy(self) -> _PureStdlibNDArray:
            dt = int if "int" in str(self.dtype) else float
            arr = _PureStdlibNDArray(self._storage, self.shape, dt)
            return arr

        def __getitem__(self, key: Any) -> Any:
            if not isinstance(key, tuple):
                key = (key,)
            full_keys = list(key) + [slice(None)] * (len(self.shape) - len(key))
            if isinstance(full_keys[0], _SimTensor):
                idx_vals = [int(x) for x in full_keys[0]._read_vals()]
                rem_keys = tuple(full_keys[1:])
                rows = [self[(r_i, *rem_keys)] for r_i in idx_vals]
                if rows and isinstance(rows[0], _SimTensor):
                    flat = [v for r_t in rows for v in r_t._read_vals()]
                    return _make_tensor_from_vals(
                        flat, (len(rows), *rows[0].shape), self.dtype, self.device.type
                    )
                return _make_tensor_from_vals(
                    list(rows), (len(rows),), self.dtype, self.device.type
                )
            new_off = self._offset
            new_shape: list[int] = []
            new_strides: list[int] = []
            for dim_i, k in enumerate(full_keys):
                d_len = self.shape[dim_i]
                d_str = self._strides[dim_i]
                if isinstance(k, int):
                    idx = k if k >= 0 else d_len + k
                    new_off += idx * d_str
                elif isinstance(k, slice):
                    start, stop, step = k.indices(d_len)
                    cnt = len(range(start, stop, step))
                    new_off += start * d_str
                    new_shape.append(cnt)
                    new_strides.append(d_str * step)
                else:
                    raise TypeError(f"Unsupported SimTensor slice {k!r}")
            if not new_shape:
                return self._storage[new_off]
            return _SimTensor(
                self._storage,
                tuple(new_shape),
                tuple(new_strides),
                new_off,
                self.dtype,
                self.device.type,
            )

        def __setitem__(self, key: Any, val: Any) -> None:
            if isinstance(key, tuple) and isinstance(key[0], _SimTensor):
                idx_vals = [int(x) for x in key[0]._read_vals()]
                rem_keys = key[1:]
                for src_i, r_i in enumerate(idx_vals):
                    sub_v = val[src_i] if isinstance(val, _SimTensor) else val
                    self[(r_i, *rem_keys)] = sub_v
                return
            view = self[key]
            if isinstance(view, _SimTensor):
                if isinstance(val, _SimTensor):
                    view._write_vals(val._read_vals())
                else:
                    view.fill_(val)
            else:
                k_tup = (key,) if isinstance(key, int) else tuple(key)
                off = self._offset
                for dim_i, k_v in enumerate(k_tup):
                    idx = int(k_v) if int(k_v) >= 0 else self.shape[dim_i] + int(k_v)
                    off += idx * self._strides[dim_i]
                self._storage[off] = val

    def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
        if not shape:
            return ()
        st = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            st[i] = st[i + 1] * shape[i + 1]
        return tuple(st)

    def _make_tensor_from_vals(
        vals: list[Any], shape: tuple[int, ...], dtype: str = "float32", dev: str = "cuda"
    ) -> _SimTensor:
        return _SimTensor(list(vals), shape, _contiguous_strides(shape), 0, dtype, dev)

    def _zeros(shape: Any, dtype: str = "float32", device: Any = "cpu", pin_memory: bool = False) -> _SimTensor:
        del pin_memory
        shp = (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)
        n = 1
        for d in shp:
            n *= d
        dev_t = getattr(device, "type", str(device))
        zero_v = 0 if "int" in str(dtype) else 0.0
        return _make_tensor_from_vals([zero_v] * n, shp, str(dtype), dev_t)

    fake_np = types.ModuleType("numpy")
    fake_np.int8 = int
    fake_np.int32 = int
    fake_np.int64 = int
    fake_np.float32 = float
    fake_np.float64 = float
    fake_np.bool_ = bool
    fake_np.integer = int
    fake_np.ndarray = _PureStdlibNDArray
    fake_np.isnan = lambda x: (
        _PureStdlibNDArray([math.isnan(float(v)) for v in x._flat], x.shape, bool)
        if isinstance(x, _PureStdlibNDArray)
        else math.isnan(float(x))
    )
    fake_np.array = lambda seq, dtype=float: _PureStdlibNDArray(
        [
            (bool(x) if dtype is bool else (int(x) if dtype is int else float(x)))
            for x in (seq._flat if isinstance(seq, _PureStdlibNDArray) else (
                [elem for row in seq for elem in row]
                if (isinstance(seq, list) and seq and isinstance(seq[0], list))
                else seq
            ))
        ],
        (
            seq.shape
            if isinstance(seq, _PureStdlibNDArray)
            else ((len(seq), len(seq[0])) if (isinstance(seq, list) and seq and isinstance(seq[0], list)) else (len(seq),))
        ),
        bool if dtype is bool else (int if dtype is int else float),
    )
    fake_np.asarray = lambda seq, dtype=None: (
        seq.astype(dtype, copy=False)
        if (isinstance(seq, _PureStdlibNDArray) and dtype is not None)
        else (
            seq
            if isinstance(seq, _PureStdlibNDArray)
            else (
                _PureStdlibNDArray([seq], (1,), int if isinstance(seq, int) and not isinstance(seq, bool) else (bool if isinstance(seq, bool) else float))
                if not isinstance(seq, (list, tuple))
                else fake_np.array(list(seq), dtype=(dtype or (bool if (seq and isinstance(seq[0], bool)) else (int if (seq and isinstance(seq[0], int)) else float))))
            )
        )
    )
    fake_np.atleast_1d = lambda a: a if isinstance(a, _PureStdlibNDArray) else fake_np.asarray(a)
    fake_np.zeros = lambda shape, dtype=float: _PureStdlibNDArray(
        [(False if dtype is bool else (0 if dtype is int else 0.0))] * (shape if isinstance(shape, int) else shape[0] * shape[1]),
        (shape,) if isinstance(shape, int) else tuple(shape),
        bool if dtype is bool else (int if dtype is int else float),
    )
    fake_np.ones = lambda shape, dtype=float: _PureStdlibNDArray(
        [(True if dtype is bool else (1 if dtype is int else 1.0))] * (shape if isinstance(shape, int) else shape[0] * shape[1]),
        (shape,) if isinstance(shape, int) else tuple(shape),
        bool if dtype is bool else (int if dtype is int else float),
    )
    fake_np.empty = lambda shape, dtype=float: fake_np.zeros(shape, dtype=dtype)
    fake_np.full = lambda shape, fill, dtype=int: _PureStdlibNDArray(
        [(int(fill) if dtype is int else float(fill))] * (shape if isinstance(shape, int) else shape[0] * shape[1]),
        (shape,) if isinstance(shape, int) else tuple(shape),
        int if dtype is int else float,
    )
    fake_np.fromiter = lambda it, dtype=int, count=-1: fake_np.array(list(it), dtype=dtype)
    fake_np.arange = lambda n, dtype=int: _PureStdlibNDArray([dtype(i) for i in range(int(n))], (int(n),), int if dtype is int else float)
    fake_np.count_nonzero = lambda a: sum(1 for x in (a._flat if isinstance(a, _PureStdlibNDArray) else a) if bool(x))
    fake_np.any = lambda a: any(bool(x) for x in (a._flat if isinstance(a, _PureStdlibNDArray) else a))
    fake_np.all = lambda a: all(bool(x) for x in (a._flat if isinstance(a, _PureStdlibNDArray) else a))
    fake_np.flatnonzero = lambda a: _PureStdlibNDArray([i for i, x in enumerate(a._flat) if bool(x)], (sum(1 for x in a._flat if bool(x)),), int)
    fake_np.where = lambda cond, x, y: _PureStdlibNDArray(
        [
            (x._flat[i] if isinstance(x, _PureStdlibNDArray) else x)
            if bool(c)
            else (y._flat[i] if isinstance(y, _PureStdlibNDArray) else y)
            for i, c in enumerate(cond._flat)
        ],
        cond.shape,
        (x.dtype if isinstance(x, _PureStdlibNDArray) else (y.dtype if isinstance(y, _PureStdlibNDArray) else type(x))),
    )
    fake_np.maximum = lambda a, b: a._binop(b, max) if isinstance(a, _PureStdlibNDArray) else max(a, b)
    fake_np.minimum = lambda a, b: a._binop(b, min) if isinstance(a, _PureStdlibNDArray) else min(a, b)
    fake_np.max = lambda a: a.max()

    def _cumprod(a: _PureStdlibNDArray, axis: int | None = None) -> _PureStdlibNDArray:
        if axis is None or len(a.shape) == 1:
            out = []
            p = 1.0
            for v in a._flat:
                p *= float(v)
                out.append(p)
            return _PureStdlibNDArray(out, a.shape, float)
        r, c = a.shape
        out = []
        for ri in range(r):
            p = 1.0
            for ci in range(c):
                p *= float(a._flat[ri * c + ci])
                out.append(p)
        return _PureStdlibNDArray(out, (r, c), float)

    fake_np.cumprod = _cumprod
    fake_np.cumsum = lambda a: _PureStdlibNDArray(
        [sum(float(x) for x in a._flat[: i + 1]) for i in range(len(a._flat))], a.shape, float
    )
    fake_np.sort = lambda a: _PureStdlibNDArray(sorted(a._flat), a.shape, a.dtype)
    fake_np.concatenate = lambda seqs: _PureStdlibNDArray(
        [
            float(x)
            for s in seqs
            for x in (s._flat if isinstance(s, _PureStdlibNDArray) else s)
        ],
        (sum(len(s._flat) if isinstance(s, _PureStdlibNDArray) else len(s) for s in seqs),),
        float,
    )
    fake_np.argmax = lambda a: max(range(len(a._flat)), key=lambda i: a._flat[i]) if a._flat else 0

    @contextlib.contextmanager
    def _stream_ctx(s: _SimStream, _prev: Any = None):
        old = active_stream_box[0]
        active_stream_box[0] = s
        try:
            yield s
        finally:
            active_stream_box[0] = old

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.int32 = "int32"
    fake_torch.int64 = "int64"
    fake_torch.Tensor = _SimTensor
    fake_torch.zeros = _zeros
    fake_torch.empty = _zeros
    fake_torch.empty_like = lambda t: _zeros(t.shape, dtype=t.dtype, device=t.device)
    fake_torch.ones_like = lambda t: _zeros(t.shape, dtype=t.dtype, device=t.device).fill_(1.0)
    fake_torch.tensor = lambda vals, dtype="float32", device="cuda": _make_tensor_from_vals(
        list(vals), (len(vals),), dtype, getattr(device, "type", str(device))
    )
    fake_torch.stack = lambda tensors, dim=0: _make_tensor_from_vals(
        [v for t in tensors for v in t._read_vals()],
        (len(tensors), *tensors[0].shape),
        tensors[0].dtype,
        tensors[0].device.type,
    )
    fake_torch.cat = lambda tensors, dim=1: _make_tensor_from_vals(
        [
            v
            for p in range(tensors[0].shape[0])
            for t in tensors
            for v in t[p]._read_vals()
        ],
        (tensors[0].shape[0], sum(t.shape[1] for t in tensors), tensors[0].shape[2]),
        tensors[0].dtype,
        tensors[0].device.type,
    )
    fake_torch.cuda = types.SimpleNamespace(
        Stream=lambda dev=None: _SimStream(dev, deferred=False),
        Event=_SimEvent,
        current_stream=lambda _dev=None: main_stream,
        stream=lambda s: _stream_ctx(s),
        is_available=lambda: True,
        synchronize=lambda _dev=None: None,
    )

    class _CpuGpuBuffer:
        def __init__(self, *dims: int, dtype: str = "float32", device: Any = "cuda") -> None:
            shp = dims if len(dims) > 1 else (dims[0],)
            self.cpu = _zeros(shp, dtype=dtype, device="cpu")
            self.gpu = _zeros(shp, dtype=dtype, device=device)
            self.np = self.cpu.numpy()

        def copy_to_cpu(self) -> None:
            self.cpu.copy_(self.gpu, non_blocking=True)

    def _scatter_rows(idx_mapping: _SimTensor, src: _SimTensor, dst: _SimTensor) -> None:
        for r_i, slot_i in enumerate(idx_mapping._read_vals()):
            if int(slot_i) >= 0:
                dst[int(slot_i)].copy_(src[r_i])

    def _scatter_rows_pair(
        idx_mapping: _SimTensor,
        src1: _SimTensor,
        dst1: _SimTensor,
        src2: _SimTensor,
        dst2: _SimTensor,
    ) -> None:
        _scatter_rows(idx_mapping, src1, dst1)
        _scatter_rows(idx_mapping, src2, dst2)

    def _fill_rows(rows: _SimTensor, dst: _SimTensor, val: float) -> None:
        for r in rows._read_vals():
            dst[int(r)].fill_(val)

    class _FakeTPGroup:
        @property
        def world_size(self) -> int:
            return int(tp_state["world_size"])

        @property
        def rank_in_group(self) -> int:
            return int(tp_state["rank_in_group"])

        device_communicator = types.SimpleNamespace(rank_order_reduce_scatter=True)

        def broadcast(self, tensor: _SimTensor, src: int = 0) -> None:
            fn = tp_state["broadcast_fn"]
            if callable(fn):
                fn(tensor, src)

    tp_group_singleton = _FakeTPGroup()

    def _mk_mod(name: str, **attrs: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    fake_modules = {
        "numpy": fake_np,
        "torch": fake_torch,
        "vllm": _mk_mod("vllm"),
        "vllm.config": _mk_mod("vllm.config"),
        "vllm.config.compilation": _mk_mod("vllm.config.compilation", CUDAGraphMode=object),
        "vllm.distributed": _mk_mod("vllm.distributed"),
        "vllm.distributed.parallel_state": _mk_mod(
            "vllm.distributed.parallel_state", get_tp_group=lambda: tp_group_singleton
        ),
        "vllm.logger": _mk_mod("vllm.logger", init_logger=logging.getLogger),
        "vllm.utils": _mk_mod("vllm.utils"),
        "vllm.utils.gpu_sync_debug": _mk_mod(
            "vllm.utils.gpu_sync_debug", gpu_sync_allowed=contextlib.nullcontext
        ),
        "vllm.utils.torch_utils": _mk_mod(
            "vllm.utils.torch_utils",
            async_tensor_h2d=lambda arr, dtype="int64", device="cuda": _make_tensor_from_vals(
                list(arr._flat if isinstance(arr, _PureStdlibNDArray) else arr),
                (len(arr._flat) if isinstance(arr, _PureStdlibNDArray) else len(arr),),
                dtype,
                getattr(device, "type", str(device)),
            ),
        ),
        "vllm.v1": _mk_mod("vllm.v1"),
        "vllm.v1.attention": _mk_mod("vllm.v1.attention"),
        "vllm.v1.attention.backend": _mk_mod("vllm.v1.attention.backend", AttentionCGSupport=object),
        "vllm.v1.utils": _mk_mod("vllm.v1.utils", CpuGpuBuffer=_CpuGpuBuffer),
        "vllm.v1.worker": _mk_mod("vllm.v1.worker"),
        "vllm.v1.worker.gpu": _mk_mod("vllm.v1.worker.gpu"),
        "vllm.v1.worker.gpu.async_utils": _mk_mod("vllm.v1.worker.gpu.async_utils", stream=_stream_ctx),
        "vllm.v1.worker.gpu.attn_utils": _mk_mod(
            "vllm.v1.worker.gpu.attn_utils",
            get_attn_cg_support=lambda *a, **k: None,
            get_query_lens_mismatch_unsupported_backend=lambda *a, **k: None,
        ),
        "vllm.v1.worker.gpu.spec_decode": _mk_mod("vllm.v1.worker.gpu.spec_decode"),
        "vllm.v1.worker.gpu.spec_decode.adaptive_verification": _mk_mod(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification", AdmittedDraftCounts=object
        ),
        "spark_ds41": _mk_mod("spark_ds41"),
        "spark_ds41.cluster_features": _mk_mod(
            "spark_ds41.cluster_features",
            get_additional_config=lambda _c=None: {},
            get_dead_rows_tau=lambda _c=None: 0.14,
            get_expert_offload_config=lambda _c=None: types.SimpleNamespace(slots=0),
        ),
        "spark_ds41.lite": _mk_mod(
            "spark_ds41.lite",
            get_lite_config=lambda _c=None: types.SimpleNamespace(
                enabled=False, speculative=types.SimpleNamespace(dead_rows_tau=None)
            ),
        ),
        "spark_ds41.sampling": _mk_mod("spark_ds41.sampling"),
        "spark_ds41.sampling.tilelang_inputs": _mk_mod(
            "spark_ds41.sampling.tilelang_inputs",
            DeadRows=object,
            scatter_rows=_scatter_rows,
            scatter_rows_pair=_scatter_rows_pair,
            fill_rows=_fill_rows,
        ),
    }
    fake_modules["spark_ds41"].sampling = fake_modules["spark_ds41.sampling"]
    fake_modules["spark_ds41.sampling"].tilelang_inputs = fake_modules[
        "spark_ds41.sampling.tilelang_inputs"
    ]

    av_path = REPO_ROOT / "patches/v070_upstream/adaptive_verification.py"
    with mock.patch.dict(sys.modules, fake_modules):
        spec = importlib.util.spec_from_file_location("_real_v080_av_sim", av_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod, fake_np, fake_torch, _SimStream, _make_tensor_from_vals, tp_state


import logging
import shutil
import tracemalloc
from spark_ds41_trellismx.attach_ledger import get_attach_ledger
from spark_ds41_trellismx.cross_session_copy_hook import (
    ZeroSyncCrossSessionCoordinator,
    install_cross_session_copy_hook,
    write_recall_seed_snapshot,
)
from spark_ds41_trellismx.v080_online_spec_controller import (
    HOOK_V080_SPEC_EWMA,
    validate_depth7_spec_capability,
)


class TestAstraReview538Regressions(unittest.TestCase):
    """Explicit [R] & [S] regressions for all 10 Astra #538 findings (P0-5..P0-7, P1-4..P1-10)."""

    def setUp(self) -> None:
        reset_scheduler_priority_stats()

    def test_p0_5_paused_all_token_budget_zero_and_prefill_hold_never_resume(
        self,
    ) -> None:
        class _PausedAllSched(_RealisticPrioritySegmentScheduler):
            def __init__(self) -> None:
                super().__init__()
                self.prefill_hold = types.SimpleNamespace(hold=False)
                self.last_seg_mode: str | None = None

            def _spark_begin_prefill_segment_step(self, token_budget: int) -> str:
                # Exact mixin.py:390-399 guard semantics!
                if not self._prefill_segments_enabled() or token_budget <= 0:
                    return "disabled"
                paused = self._paused_prefill
                if paused is None:
                    return "normal"
                req = self.requests.get(paused.req_id)
                if req is None or req not in self.running or self._needs_no_more_steps(req):
                    self._paused_prefill = None
                    return "normal"
                if self.prefill_hold.hold:
                    return "interleave"
                return super()._spark_begin_prefill_segment_step(token_budget)

            def schedule(self) -> _MockSchedulerOutput:
                # Exact scheduler.py:815-817 behavior: PAUSED_ALL sets token_budget = 0
                # and STILL enters _spark_begin_prefill_segment_step(token_budget)!
                budget = (
                    0
                    if getattr(self._pause_state, "name", "UNPAUSED") == "PAUSED_ALL"
                    else self.max_num_scheduled_tokens
                )
                self.last_seg_mode = self._spark_begin_prefill_segment_step(budget)
                if self.last_seg_mode == "resume" and self._paused_prefill is not None:
                    out = _MockSchedulerOutput()
                    out.num_scheduled_tokens[self._paused_prefill.req_id] = 4096
                    out.prefill_layer_segment = (2, 4)
                    return out
                if budget <= 0:
                    return _MockSchedulerOutput()
                return super().schedule()

        cfg = SchedulerPriorityConfig(
            enabled=True,
            priority_preemption=True,
            max_priority_segment_interleaves=10,
            priority_fairness=True,
            max_priority_yield_streak=6,
            fg_control_tie_wait_s=12.0,
            uma_admission_floor_mib=0,
        )
        install_scheduler_priority_hook(_PausedAllSched, config=cfg)

        sched = _PausedAllSched()
        t0 = 1_700_000_000.0
        fg = _MockRequest(
            request_id="fg-paused",
            priority=0,
            arrival_time=t0,
            num_tokens=8192,
            is_prefill_chunk=True,
            status="RUNNING",
        )
        sched.requests[fg.request_id] = fg
        sched.running.append(fg)
        sched._inflight_prefills.add(fg)
        sched._paused_prefill = _MockPausedPrefill(req_id=fg.request_id, next_boundary_idx=1)

        # 1. Under PAUSED_ALL (token_budget=0), a 15s-old paused foreground req MUST NOT resume!
        sched._pause_state = types.SimpleNamespace(name="PAUSED_ALL")
        with mock.patch("time.time", return_value=t0 + 15.0):
            out_paused = sched.schedule()
        self.assertEqual(sched.last_seg_mode, "disabled")
        self.assertEqual(out_paused.num_scheduled_tokens, {})
        self.assertEqual(get_scheduler_priority_stats().priority_fairness_grants, 0)

        # 2. Under prefill_hold.hold=True, MUST NOT force resume!
        sched._pause_state = types.SimpleNamespace(name="UNPAUSED")
        sched.prefill_hold.hold = True
        with mock.patch("time.time", return_value=t0 + 15.0):
            out_hold = sched.schedule()
        self.assertEqual(sched.last_seg_mode, "interleave")
        self.assertNotIn("fg-paused", out_hold.num_scheduled_tokens)

        # 3. If paused_req was evicted from `running`, orig_seg_begin clears _paused_prefill -> "normal"!
        sched.prefill_hold.hold = False
        sched.running.remove(fg)
        with mock.patch("time.time", return_value=t0 + 15.0):
            _ = sched.schedule()
        self.assertEqual(sched.last_seg_mode, "normal")
        self.assertIsNone(sched._paused_prefill)

    def test_p0_6_delayed_rank1_d2h_preserves_tp2_unanimity(self) -> None:
        av_mod, fake_np, _fake_torch, sim_stream_cls, mk_tensor, tp_state = (
            _load_real_adaptive_verification_with_sim()
        )

        def _make_rank_av(deferred_d2h: bool) -> Any:
            req_states = types.SimpleNamespace(
                max_num_reqs=4,
                num_speculative_steps=7,
                device=types.SimpleNamespace(type="cuda"),
                req_id_to_index={"r0": 0},
                num_computed_tokens_np=fake_np.array([64, 0, 0, 0], dtype=int),
                prefill_len=types.SimpleNamespace(np=fake_np.array([16, 0, 0, 0], dtype=int)),
            )
            qsl = mk_tensor([0, 8], (2,), "int32", "cuda")
            with mock.patch.dict(os.environ, {"SPARK_V080_SPEC_EWMA": "1"}):
                av = av_mod.AdaptiveVerificationManager(
                    req_states,
                    qsl,
                    num_bonus_tokens=1,
                    max_total_logits=64,
                    row_cost=0.035,
                    planned_confidences=True,
                    num_draft_steps=7,
                    calibrated_confidence=True,
                )
            av._v080_spec_ewma = True
            av._copy_stream = sim_stream_cls("cuda", deferred=deferred_d2h)
            av._draft_depth_provider = lambda slots: fake_np.full(len(slots), 7, dtype=int)
            return av

        rank0 = _make_rank_av(deferred_d2h=False)
        rank1 = _make_rank_av(deferred_d2h=True)  # Rank-1 D2H delayed across step boundary!

        ctrl0 = OnlineSpecEwmaController(config=V080SpecEwmaConfig(enabled=True))
        rank0._v080_ewma_ctrl = ctrl0
        tp_state["world_size"] = 2

        def _run_lockstep_record(allow_wide_c1: bool) -> None:
            ctrl0._buckets[1].allow_wide = allow_wide_c1
            bcast_snapshot: list[float] = []

            def _bcast_r0(tensor: Any, src: int = 0) -> None:
                assert src == 0
                bcast_snapshot[:] = tensor._read_vals()

            def _bcast_r1(tensor: Any, src: int = 0) -> None:
                assert src == 0
                tensor._write_vals(list(bcast_snapshot))

            batch = types.SimpleNamespace(
                idx_mapping=mk_tensor([0], (1,), "int64", "cuda"),
                idx_mapping_np=fake_np.array([0], dtype=int),
                has_prefill=False,
            )
            conf = mk_tensor([0.9] * 7, (1, 7), "float32", "cuda")
            plan = mk_tensor([0.9] * 7, (1, 7), "float32", "cuda")

            tp_state["rank_in_group"] = 0
            tp_state["broadcast_fn"] = _bcast_r0
            rank0.record_confidences(conf, batch, planned=plan)

            tp_state["rank_in_group"] = 1
            tp_state["broadcast_fn"] = _bcast_r1
            rank1.record_confidences(conf, batch, planned=plan)

        # Step 0: Rank 0 broadcasts allow_wide=1 (Rank-1 D2H NOT yet flushed!)
        _run_lockstep_record(True)
        # Step 1: Rank 0 retreats & broadcasts allow_wide=0 (overwriting _confidence_buffer
        # BEFORE Rank-1's Step-0 D2H stream flushes!)
        _run_lockstep_record(False)

        # Step 2 get_num_tokens consumes Step-0 ring slot: BOTH ranks MUST agree on 1 (8 tokens = 1 + 7 drafts)
        tp_state["rank_in_group"] = 0
        tok_r0_s2 = rank0.get_num_tokens({"r0": 8}, {"r0": [1, 2, 3, 4, 5, 6, 7]})
        tp_state["rank_in_group"] = 1
        tok_r1_s2 = rank1.get_num_tokens({"r0": 8}, {"r0": [1, 2, 3, 4, 5, 6, 7]})
        self.assertEqual(tok_r0_s2, 8)
        self.assertEqual(tok_r1_s2, 8)

        # Promote Step-1 ring slot and verify Step 3 get_num_tokens: BOTH ranks MUST agree on 0 (6 tokens = 1 + 5 drafts)
        _run_lockstep_record(False)
        tp_state["rank_in_group"] = 0
        tok_r0_s3 = rank0.get_num_tokens({"r0": 8}, {"r0": [1, 2, 3, 4, 5, 6, 7]})
        tp_state["rank_in_group"] = 1
        tok_r1_s3 = rank1.get_num_tokens({"r0": 8}, {"r0": [1, 2, 3, 4, 5, 6, 7]})
        self.assertEqual(tok_r0_s3, 6)
        self.assertEqual(tok_r1_s3, 6)

    def test_p0_7_raw_tenant_isolation_worker_propagation_and_scoped_peer_sync(
        self,
    ) -> None:
        # 1. Raw tenant hashing: "tenant/a" and "tenant_a" MUST NEVER collide!
        tag_slash = compute_tenant_tag64("tenant/a")
        tag_under = compute_tenant_tag64("tenant_a")
        self.assertNotEqual(tag_slash, tag_under)

        with mock.patch.dict(os.environ, {"SPARK_TENANT_ID": "tenant/a"}):
            self.assertEqual(CrossSessionCopyConfig.from_env().tenant_id, "tenant/a")

        prefix = [11, 12, 13, 14, 15, 16, 17, 18]
        out_slash = [301, 302, 303, 304, 305, 306, 307]
        out_under = [401, 402, 403, 404, 405, 406, 407]
        for use_slru in (True, False):
            b_iso = CrossSessionCopyBank(
                CrossSessionCopyConfig(enabled=True, recall_slru=use_slru)
            )
            b_iso.ingest_tokens(prefix + out_slash, tenant_id="tenant/a")
            b_iso.ingest_tokens(prefix + out_under, tenant_id="tenant_a")
            b_iso.record_qhash_completion(prefix, out_slash, tenant_id="tenant/a")
            b_iso.record_qhash_completion(prefix, out_under, tenant_id="tenant_a")

            self.assertEqual(
                b_iso.lookup_suffix(prefix, tenant_id="tenant/a"), tuple(out_slash)
            )
            self.assertEqual(
                b_iso.lookup_suffix(prefix, tenant_id="tenant_a"), tuple(out_under)
            )
            q_slash = b_iso.probe_qhash(prefix, tenant_id="tenant/a")
            q_under = b_iso.probe_qhash(prefix, tenant_id="tenant_a")
            assert q_slash is not None and q_under is not None
            self.assertEqual(q_slash.continuation, tuple(out_slash))
            self.assertEqual(q_under.continuation, tuple(out_under))

        # 2. Worker ZeroSyncCrossSessionCoordinator & GPUModelRunner.add_requests tenant propagation
        fake_torch_coord = types.ModuleType("torch")
        fake_torch_coord.int32 = "int32"
        fake_torch_coord.int64 = "int64"
        fake_torch_coord.zeros = lambda shape, dtype=None, device=None, pin_memory=False: (
            _PureStdlibNDArray(
                [0] * (shape[0] if len(shape) == 1 else (shape[0] * shape[1] if len(shape) == 2 else shape[0] * shape[1] * shape[2])),
                tuple(shape),
                int,
            )
        )
        fake_torch_coord.arange = lambda a, b, dtype=None, device=None: _PureStdlibNDArray(
            list(range(int(a), int(b))), (int(b) - int(a),), int
        )
        fake_torch_coord.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            is_current_stream_capturing=lambda: False,
            Event=lambda enable_timing=False: None,
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch_coord}):
            bank_w = CrossSessionCopyBank(
                CrossSessionCopyConfig(enabled=True, recall_slru=True)
            )
            coord = ZeroSyncCrossSessionCoordinator(
                bank=bank_w,
                max_reqs=4,
                lookahead=16,
                device=None,
                tp_rank=0,
                tp_world_size=1,
            )
            # patch row.fill_, zero_, & copy_ helpers on _PureStdlibNDArray used by coordinator
            setattr(
                _PureStdlibNDArray,
                "fill_",
                lambda self_a, v: [
                    self_a._flat.__setitem__(i, int(v)) for i in range(len(self_a._flat))
                ],
            )
            setattr(
                _PureStdlibNDArray,
                "zero_",
                lambda self_a: [
                    self_a._flat.__setitem__(i, 0) for i in range(len(self_a._flat))
                ],
            )
            setattr(
                _PureStdlibNDArray,
                "copy_",
                lambda self_a, src_a, non_blocking=False: [
                    self_a._flat.__setitem__(i, int(src_a._flat[i]))
                    for i in range(min(len(self_a._flat), len(src_a._flat)))
                ],
            )

            p_toks = [51, 52, 53, 54, 55, 56, 57, 58]
            gen_slash = [701, 702, 703, 704, 705, 706, 707, 708, 709]
            coord.on_request_added(0, prompt_tokens=p_toks, tenant_id="tenant/a")
            coord._slots[0].tokens.extend(gen_slash)
            self.assertTrue(coord.on_request_finished(0))

            # "tenant_a" (underscore!) on slot 1 with identical prompt MUST NOT hit "tenant/a"'s qhash or n-grams!
            hit_wrong = coord.on_request_added(
                1, prompt_tokens=p_toks, tenant_id="tenant_a"
            )
            self.assertIsNone(hit_wrong)
            self.assertIsNone(bank_w.lookup_suffix(p_toks, tenant_id="tenant_a"))
            self.assertIsNone(bank_w.lookup_suffix(p_toks))  # default unscoped also isolated!

            # "tenant/a" (slash!) on slot 2 hits immediately!
            hit_right = coord.on_request_added(
                2, prompt_tokens=p_toks, tenant_id="tenant/a"
            )
            self.assertIsNotNone(hit_right)
            assert hit_right is not None
            self.assertEqual(hit_right.continuation, tuple(gen_slash))

        # 3. Peer sync preserves tenant tags on harvested qhash continuations AND non-default
        #    tenant bank rejects unscoped legacy / cross-tenant imports!
        with tempfile.TemporaryDirectory() as tmpdir:
            b_peer = CrossSessionCopyBank(
                CrossSessionCopyConfig(
                    enabled=True,
                    recall_slru=True,
                    persist_dir=tmpdir,
                    replica_id="rep0",
                )
            )
            q_prompt = [81, 82, 83, 84, 85, 86, 87, 88]
            q_cont = [901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914]
            b_peer.record_qhash_completion(
                q_prompt, q_cont, persist_now=True, tenant_id="tenant/a"
            )
            b_peer.close()

            # Write an unscoped legacy ngrams_v1.json in rep_legacy + an unscoped seed snapshot
            leg_dir = Path(tmpdir) / "replicas" / "rep_legacy"
            leg_dir.mkdir(parents=True, exist_ok=True)
            unscoped_key = [61, 62, 63, 64, 65, 66, 67, 68]
            unscoped_val = [601, 602, 603, 604, 605, 606]
            (leg_dir / "ngrams_v1.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "replica_id": "rep_legacy",
                        "ngram_size": 8,
                        "entries": [[unscoped_key, unscoped_val]],
                    }
                ),
                encoding="utf-8",
            )
            write_recall_seed_snapshot(
                tmpdir,
                "unscoped-seed",
                token_sequences=[unscoped_key + unscoped_val],
                qhash_pairs=[(unscoped_key, unscoped_val)],
            )

            # Multi-tenant replica rep1 syncs: harvested qhash continuation n-grams stay scoped to "tenant/a"!
            b_multi = CrossSessionCopyBank(
                CrossSessionCopyConfig(
                    enabled=True,
                    recall_slru=True,
                    persist_dir=tmpdir,
                    replica_id="rep1",
                )
            )
            self.assertEqual(
                b_multi.lookup_suffix(q_cont[:8], tenant_id="tenant/a"),
                tuple(q_cont[8:]),
            )
            self.assertIsNone(b_multi.lookup_suffix(q_cont[:8], tenant_id="tenant_a"))
            self.assertIsNone(b_multi.lookup_suffix(q_cont[:8]))  # default tenant isolated!
            b_multi.close()

            # Non-default tenant bank ("tenant_a") MUST reject "tenant/a" qhash AND unscoped legacy/seed files!
            b_under = CrossSessionCopyBank(
                CrossSessionCopyConfig(
                    enabled=True,
                    recall_slru=True,
                    persist_dir=tmpdir,
                    replica_id="rep2",
                    tenant_id="tenant_a",
                )
            )
            self.assertIsNone(b_under.probe_qhash(q_prompt))
            self.assertIsNone(b_under.lookup_suffix(q_cont[:8]))
            self.assertIsNone(b_under.lookup_suffix(unscoped_key))
            self.assertIsNone(b_under.probe_qhash(unscoped_key))
            b_under.close()

    def test_p1_4_fairness_wait_resets_after_prefill_service_no_8_step_monopoly(
        self,
    ) -> None:
        class _LongSegSched(_RealisticPrioritySegmentScheduler):
            def schedule(self) -> _MockSchedulerOutput:
                self.current_step += 1
                out = _MockSchedulerOutput()
                seg_mode = self._spark_begin_prefill_segment_step(
                    self.max_num_scheduled_tokens
                )
                if seg_mode == "resume" and self._paused_prefill is not None:
                    p = self._paused_prefill
                    req = self.requests[p.req_id]
                    out.num_scheduled_tokens[req.request_id] = 4096
                    out.prefill_layer_segment = (
                        p.next_boundary_idx * 2,
                        p.next_boundary_idx * 2 + 2,
                    )
                    p.next_boundary_idx += 1
                    p.interleaved_steps = 0
                    if p.next_boundary_idx >= 12:
                        self._paused_prefill = None
                    return out
                return super().schedule()

        cfg = SchedulerPriorityConfig(
            enabled=True,
            priority_preemption=True,
            max_priority_segment_interleaves=10,
            priority_fairness=True,
            max_priority_yield_streak=6,
            fg_control_tie_wait_s=12.0,
            uma_admission_floor_mib=0,
        )
        install_scheduler_priority_hook(_LongSegSched, config=cfg)

        sched = _LongSegSched()
        t0 = 1_700_000_000.0
        fg = _MockRequest(
            request_id="fg-old",
            priority=0,
            arrival_time=t0,  # 15s old at t0 + 15.0!
            num_tokens=16384,
            is_prefill_chunk=True,
            status="RUNNING",
        )
        sched.requests[fg.request_id] = fg
        sched.running.append(fg)
        sched._inflight_prefills.add(fg)
        sched._paused_prefill = _MockPausedPrefill(req_id=fg.request_id, next_boundary_idx=1)

        for i in range(16):
            sched.add_waiting(
                _MockRequest(
                    request_id=f"ctrl-{i}",
                    priority=-10,
                    arrival_time=t0 + 14.5 + i * 0.001,
                    num_tokens=1024,
                )
            )

        winners: list[str] = []
        for step_i in range(8):
            with mock.patch("time.time", return_value=t0 + 15.0 + step_i * 0.05):
                out = sched.schedule()
            winners.append(next(iter(out.num_scheduled_tokens)))

        # Step 0: fg-old wins (15s >= 12s), resetting _spark_fairness_wait_since!
        # Steps 1..6: 6 control requests preempt cleanly!
        # Step 7: fg-old wins again after 6 consecutive yields!
        self.assertEqual(winners[0], "fg-old")
        self.assertTrue(all(w.startswith("ctrl-") for w in winners[1:7]), f"Unexpected winners: {winners}")
        self.assertEqual(winners[7], "fg-old")

    def test_p1_5_try_finally_restores_all_three_heaps_and_mid_setup_exceptions(
        self,
    ) -> None:
        class _MultiHeapSched(_RealisticPrioritySegmentScheduler):
            def __init__(self) -> None:
                super().__init__()
                self.skipped_waiting = _MockPriorityHeapQueue()  # type: ignore[assignment]
                self.kv_holding_waiting = _MockPriorityHeapQueue()  # type: ignore[assignment]

        cfg = SchedulerPriorityConfig(
            enabled=True,
            priority_preemption=True,
            priority_fairness=True,
            max_priority_yield_streak=6,
            fg_control_tie_wait_s=12.0,
            uma_admission_floor_mib=2048,
        )
        install_scheduler_priority_hook(_MultiHeapSched, config=cfg)

        sched = _MultiHeapSched()
        t0 = 1_700_000_000.0
        fg_skip = _MockRequest("fg-skip", priority=0, arrival_time=t0, num_tokens=1024)
        other_skip = _MockRequest("bg-skip", priority=-5, arrival_time=t0 + 1.0, num_tokens=1024)
        sched.requests[fg_skip.request_id] = fg_skip
        sched.requests[other_skip.request_id] = other_skip
        sched.skipped_waiting.push_request(fg_skip)  # type: ignore[attr-defined]
        sched.skipped_waiting.push_request(other_skip)  # type: ignore[attr-defined]
        sched.add_waiting(
            _MockRequest("ctrl-w", priority=-10, arrival_time=t0 + 2.0, num_tokens=1024)
        )

        # Force mid-setup RuntimeError inside read_host_mem_available_mib AFTER priority overlay!
        with (
            mock.patch("time.time", return_value=t0 + 15.0),
            mock.patch(
                "spark_ds41_trellismx.scheduler_priority_hook.read_host_mem_available_mib",
                side_effect=RuntimeError("simulated mid-setup UMA probe error"),
            ),
        ):
            with self.assertRaises(RuntimeError):
                sched.schedule()

        # Priority, overlay flags, and skipped_waiting min-heap MUST be cleanly restored!
        self.assertEqual(fg_skip.priority, 0)
        self.assertFalse(getattr(fg_skip, "_spark_fairness_overlay_active", False))
        self.assertIsNone(getattr(sched, "_spark_fairness_grant_req", None))
        skip_heap = sched.skipped_waiting._heap  # type: ignore[attr-defined]
        self.assertEqual(skip_heap[0].request_id, "bg-skip")

    def test_p1_6_retreat_clamps_to_requested_steps_and_capability_gated_install(
        self,
    ) -> None:
        # 1. Partial/missing classes MUST NOT report "on" or partially mutate classes!
        class _IncompleteCfg:
            @classmethod
            def resolve_num_speculative_tokens(cls, spec: Any) -> None:
                spec.num_speculative_tokens = 5
            # missing apply_options!

        class _CompleteSpec:
            max_num_reqs = 8
            _base_draft_steps = 5

            def _init_dynamic_draft_depth_state(self, _dev: Any) -> None:
                self._dynamic_max_wide_reqs = 4

            def _choose_dynamic_draft_steps(
                self, _batch: Any, requested_steps: int | None
            ) -> int:
                return 1 if requested_steps == 1 else (requested_steps or 7)

        self.assertFalse(
            install_v080_online_spec_controller_hook(
                dspark_cfg_cls=_IncompleteCfg,
                dspark_spec_cls=_CompleteSpec,
                av_cls=None,
                config=V080SpecEwmaConfig(enabled=True),
            )
        )
        self.assertFalse(hasattr(_CompleteSpec, "_ds41_1214_v080_dspark_spec_patched"))
        ledger = get_attach_ledger().snapshot()
        self.assertEqual(ledger["hooks"][HOOK_V080_SPEC_EWMA]["status"], "off")

        # 2. Full valid install: retreat clamps to min(base_choice, base_q) & respects capability validation
        class _FullCfg:
            @classmethod
            def resolve_num_speculative_tokens(cls, spec: Any) -> None:
                if spec.num_speculative_tokens is None:
                    spec.num_speculative_tokens = 5

            @classmethod
            def apply_options(cls, _spec: Any) -> None:
                return None

        class _FullAV:
            def _v080_spec_ewma_enabled(self) -> bool:
                return True

        self.assertTrue(
            install_v080_online_spec_controller_hook(
                dspark_cfg_cls=_FullCfg,
                dspark_spec_cls=_CompleteSpec,
                av_cls=_FullAV,
                config=V080SpecEwmaConfig(enabled=True),
            )
        )
        sp = _CompleteSpec()
        sp._v080_broadcast_ewma_row = [0.0, 0.0, 70.0, 65.0, 2.0]  # allow_wide=False!
        # Upstream requested only 1 step -> MUST return 1, NEVER 5!
        self.assertEqual(
            sp._choose_dynamic_draft_steps(types.SimpleNamespace(num_reqs=1), 1), 1
        )
        self.assertEqual(
            sp._choose_dynamic_draft_steps(types.SimpleNamespace(num_reqs=1), 0), 0
        )

        # Capability gate rejects spec with max_cudagraph_capture_size=6 (< 8) or pp_size=2
        ineligible_cg = types.SimpleNamespace(
            num_speculative_tokens=5,
            compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=6),
        )
        _FullCfg.apply_options(ineligible_cg)
        self.assertEqual(ineligible_cg.num_speculative_tokens, 5)
        ok_pp, _ = validate_depth7_spec_capability(
            types.SimpleNamespace(
                num_speculative_tokens=5,
                parallel_config=types.SimpleNamespace(pipeline_parallel_size=2),
            )
        )
        self.assertFalse(ok_pp)

    def test_p1_7_pp_disables_ewma_and_handles_ewma_meta_row_cleanly(self) -> None:
        av_mod, fake_np, _fake_torch, _sim_stream_cls, mk_tensor, tp_state = (
            _load_real_adaptive_verification_with_sim()
        )
        req_states = types.SimpleNamespace(
            max_num_reqs=4,
            num_speculative_steps=7,
            device=types.SimpleNamespace(type="cuda"),
            req_id_to_index={"r0": 0},
        )
        qsl = mk_tensor([0, 8], (2,), "int32", "cuda")

        # 1. With pp_size=2, _v080_spec_ewma_enabled() is False and _v080_ewma_meta_rows == 0
        with mock.patch.dict(os.environ, {"SPARK_V080_SPEC_EWMA": "1"}):
            av_pp2 = av_mod.AdaptiveVerificationManager(
                req_states,
                qsl,
                num_bonus_tokens=1,
                max_total_logits=64,
                row_cost=0.035,
                planned_confidences=True,
                num_draft_steps=7,
                pp_size=2,
            )
            self.assertFalse(av_pp2._v080_spec_ewma_enabled())
            self.assertEqual(av_pp2._v080_ewma_meta_rows, 0)

        # 2. Even on an instance with _v080_ewma_meta_rows=1 (N+1=5 ring rows vs N=4 planned rows),
        #    prepare_pp_confidences + apply_pp_confidences transfers EWMA row with ZERO shape mismatch!
        with mock.patch.dict(os.environ, {"SPARK_V080_SPEC_EWMA": "1"}):
            av_meta = av_mod.AdaptiveVerificationManager(
                req_states,
                qsl,
                num_bonus_tokens=1,
                max_total_logits=64,
                row_cost=0.035,
                planned_confidences=True,
                num_draft_steps=7,
                pp_size=1,
            )
        av_meta._v080_spec_ewma = True
        self.assertEqual(av_meta._v080_ewma_meta_rows, 1)
        ctrl = OnlineSpecEwmaController(config=V080SpecEwmaConfig(enabled=True))
        ctrl._buckets[1].allow_wide = False
        ctrl._epoch = 9
        av_meta._v080_ewma_ctrl = ctrl
        tp_state["world_size"] = 1
        tp_state["rank_in_group"] = 0

        batch = types.SimpleNamespace(
            idx_mapping=mk_tensor([0], (1,), "int64", "cuda"),
            idx_mapping_np=fake_np.array([0], dtype=int),
            has_prefill=False,
        )
        conf = mk_tensor([0.85] * 7, (1, 7), "float32", "cuda")
        plan = mk_tensor([0.85] * 7, (1, 7), "float32", "cuda")
        pp_slice, is_cal = av_meta.prepare_pp_confidences(conf, batch, planned=plan)
        self.assertEqual(pp_slice.shape, (2, 2, 7))
        av_meta.apply_pp_confidences(
            batch.idx_mapping,
            batch.idx_mapping_np,
            pp_slice,
            mk_tensor([int(is_cal)], (1,), "int32", "cuda"),
        )
        av_meta._ensure_stale_synced()
        meta_row = av_meta._stale_confidences[av_meta._stale_idx].np[4].tolist()
        self.assertEqual(meta_row[0], 0.0)
        self.assertEqual(int(round(meta_row[4])), 9)

    def test_p1_8_generation_qualified_copy_provenance_and_dspark_exclusions(
        self,
    ) -> None:
        av_mod, fake_np, _fake_torch, _sim_stream_cls, mk_tensor, tp_state = (
            _load_real_adaptive_verification_with_sim()
        )
        tp_state["world_size"] = 1
        tp_state["rank_in_group"] = 0
        req_states = types.SimpleNamespace(
            max_num_reqs=4,
            num_speculative_steps=7,
            device=types.SimpleNamespace(type="cuda"),
            req_id_to_index={"r0": 0},
            num_computed_tokens_np=fake_np.array([64, 0, 0, 0], dtype=int),
            prefill_len=types.SimpleNamespace(np=fake_np.array([16, 0, 0, 0], dtype=int)),
        )
        qsl = mk_tensor([0, 8], (2,), "int32", "cuda")
        with mock.patch.dict(os.environ, {"SPARK_V080_SPEC_EWMA": "1"}):
            av = av_mod.AdaptiveVerificationManager(
                req_states,
                qsl,
                num_bonus_tokens=1,
                max_total_logits=64,
                row_cost=0.035,
                planned_confidences=True,
                num_draft_steps=7,
                calibrated_confidence=True,
            )
        av._v080_spec_ewma = True
        ctrl = OnlineSpecEwmaController(config=V080SpecEwmaConfig(enabled=True))
        av._v080_ewma_ctrl = ctrl
        # Force allow_wide_c1 = False in active stale ring metadata row!
        av._stale_confidences[av._stale_idx].np[4] = [0.0, 1.0, 70.0, 65.0, 1.0, 0.0, 0.0]
        av._draft_depth_provider = lambda slots: fake_np.full(len(slots), 5, dtype=int)

        # 1. Initial calibrated stale priors have col[5] == 0.46 > 0.0, yet DSpark 6/7-tok
        #    proposal MUST NOT be misclassified as Copy (must cap to 5)!
        self.assertGreater(float(av._stale_confidences[av._stale_idx].np[0, 5]), 0.40)
        tot_init = av.get_num_tokens({"r0": 7}, {"r0": [1, 2, 3, 4, 5, 6]})
        self.assertEqual(tot_init, 6)  # 1 bonus + 5 capped DSpark drafts!
        self.assertTrue(ctrl._last_step_pure_dspark)

        # 2. Fresh 6-token CopyDrafter run when stale_ring_np[0, 5] == 0.0 (1-step stale!)
        #    AND even when _draft_depth_provider reports 7: explicit generation-qualified
        #    provenance preserves all 6 tokens AND marks pure_dspark=False!
        av._stale_confidences[av._stale_idx].np[0] = [0.95, 0.95, 0.95, 0.95, 0.95, 0.0, 0.0]
        av._draft_depth_provider = lambda slots: fake_np.full(len(slots), 7, dtype=int)
        gen_before = av.get_slot_generation(0)
        av.record_proposal_provenance(0, "copy", slot_gens=gen_before)
        tot_copy6 = av.get_num_tokens({"r0": 7}, {"r0": [10, 11, 12, 13, 14, 15]})
        self.assertEqual(tot_copy6, 7)  # 1 bonus + 6 preserved CopyDrafter tokens!
        self.assertEqual(av._batch_budget[0]["r0"], 6)
        self.assertFalse(ctrl._last_step_pure_dspark)

        # 3. Slot reuse (add_request(0)) increments slot_gen and rejects stale gen_before provenance!
        av.add_request(0)
        self.assertEqual(av.get_slot_generation(0), gen_before + 1)
        tot_stale_gen = av.get_num_tokens(
            {"r0": 7},
            {"r0": [10, 11, 12, 13, 14, 15]},
            proposal_provenance={"r0": (gen_before, "copy")},
        )
        self.assertEqual(tot_stale_gen, 6)  # stale copy provenance rejected -> capped to 5!

    def test_p1_9_slru_snapshot_export_caps_mru_walk_and_bounds_transient_memory(
        self,
    ) -> None:
        slru = FlatNgramSLRUBank(
            ngram_size=8,
            max_drafts=31,
            max_entries=24_576,
            max_bytes=V080_RECALL_SLRU_MAX_BYTES_DEFAULT,
        )
        cont31 = list(range(500, 531))
        total_inserted = min(slru.capacity, 18_000)
        for i in range(total_inserted):
            key = [
                (i >> 16) & 0xFF,
                (i >> 8) & 0xFF,
                i & 0xFF,
                1,
                2,
                3,
                4,
                5,
            ]
            slru.put(key, cont31, now_s=1700000000.0 + i * 0.01)

        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            compact = slru.export_compact_v3_snapshot(max_entries=2048)
            _cur_c, peak_compact = tracemalloc.get_traced_memory()

            tracemalloc.reset_peak()
            rows = slru.export_immutable_v3_snapshot(max_entries=2048)
            _cur_r, peak_rows = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(len(compact[0]), 2048)
        self.assertEqual(len(rows), 2048)
        # Compact export under lock allocates < 1.0 MiB (vs 45.35 MiB pre-fix!),
        # and tuple snapshot allocates < 5.0 MiB!
        self.assertLess(peak_compact, 1_048_576, f"peak_compact={peak_compact} >= 1 MiB")
        self.assertLess(peak_rows, 5_242_880, f"peak_rows={peak_rows} >= 5 MiB")
        # Verify LRU -> MRU ordering is preserved (timestamps monotonically non-decreasing)
        self.assertLessEqual(rows[0][2], rows[-1][2])
        last_i = total_inserted - 1
        expected_mru_key = (
            (last_i >> 16) & 0xFF,
            (last_i >> 8) & 0xFF,
            last_i & 0xFF,
            1,
            2,
            3,
            4,
            5,
        )
        self.assertEqual(rows[-1][0], expected_mru_key)

    def test_p1_10_seed_removal_never_deletes_live_refreshed_slru_entries(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            k_seed_only = [101, 102, 103, 104, 105, 106, 107, 108]
            v_seed_only = [201, 202, 203, 204, 205, 206]
            k_shared = [301, 302, 303, 304, 305, 306, 307, 308]
            v_seed_shared = [401, 402, 403, 404, 405, 406]
            v_live_shared = [901, 902, 903, 904, 905, 906, 907]

            write_recall_seed_snapshot(
                tmpdir,
                "alpha",
                token_sequences=[
                    k_seed_only + v_seed_only,
                    k_shared + v_seed_shared,
                ],
            )
            bank = CrossSessionCopyBank(
                CrossSessionCopyConfig(
                    enabled=True,
                    recall_slru=True,
                    persist_dir=tmpdir,
                    replica_id="rep0",
                )
            )
            self.assertEqual(bank.lookup_suffix(k_seed_only), tuple(v_seed_only))
            self.assertEqual(bank.lookup_suffix(k_shared), tuple(v_seed_shared))

            # Live traffic refreshes `k_shared` with `v_live_shared` (clearing _SEG_SEED_BIT & bumping slot_gen)
            bank.ingest_tokens(k_shared + v_live_shared)
            self.assertEqual(bank.lookup_suffix(k_shared), tuple(v_live_shared))

            # Remove `replicas/seed-alpha` and sync_from_peers -> `k_seed_only` evicted, `k_shared` PRESERVED!
            shutil.rmtree(Path(tmpdir) / "replicas" / "seed-alpha")
            bank.sync_from_peers(force=True)
            self.assertIsNone(bank.lookup_suffix(k_seed_only))
            self.assertEqual(bank.lookup_suffix(k_shared), tuple(v_live_shared))
            bank.close()

    def test_go_p0_7_drafter_before_runner_tenant_attach_and_legacy_peer_v3_isolation(
        self,
    ) -> None:
        # 1. Exact Astra P0-7 repro: GPUModelRunner.add_requests writes private prompt 1..16
        #    into CPU-visible req_states.all_token_ids.np and invokes copy_drafter.add_request(slot)
        #    INSIDE orig_add_reqs BEFORE the post-orig_add_reqs loop!
        fake_torch_h = types.ModuleType("torch")
        fake_torch_h.int32 = "int32"
        fake_torch_h.int64 = "int64"
        fake_torch_h.zeros = lambda shape, dtype=None, device=None, pin_memory=False: (
            _PureStdlibNDArray(
                [0]
                * (
                    shape[0]
                    if len(shape) == 1
                    else (
                        shape[0] * shape[1]
                        if len(shape) == 2
                        else shape[0] * shape[1] * shape[2]
                    )
                ),
                tuple(shape),
                int,
            )
        )
        fake_torch_h.arange = lambda a, b, dtype=None, device=None: _PureStdlibNDArray(
            list(range(int(a), int(b))), (int(b) - int(a),), int
        )
        fake_torch_h.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            is_current_stream_capturing=lambda: False,
            Event=lambda enable_timing=False: None,
        )
        setattr(
            _PureStdlibNDArray,
            "fill_",
            lambda self_a, v: [
                self_a._flat.__setitem__(i, int(v)) for i in range(len(self_a._flat))
            ],
        )
        setattr(
            _PureStdlibNDArray,
            "zero_",
            lambda self_a: [
                self_a._flat.__setitem__(i, 0) for i in range(len(self_a._flat))
            ],
        )
        setattr(
            _PureStdlibNDArray,
            "copy_",
            lambda self_a, src_a, non_blocking=False: [
                self_a._flat.__setitem__(i, int(src_a._flat[i]))
                for i in range(min(len(self_a._flat), len(src_a._flat)))
            ],
        )

        for map_populated_before_drafter_add in (True, False):
            with mock.patch.dict(sys.modules, {"torch": fake_torch_h}):
                bank = CrossSessionCopyBank(
                    CrossSessionCopyConfig(
                        enabled=True,
                        recall_slru=True,
                        index_prompts=True,
                        ngram_size=8,
                        min_continuation=6,
                    )
                )

                class _FakeDrafter:
                    def __init__(self, req_states: Any) -> None:
                        self.req_states = req_states
                        self.lookahead = 16
                        self.drafts = types.SimpleNamespace(device=None)

                    def add_request(self, _req_idx: int) -> None:
                        return None

                    def prepare_alloc(self, *a: Any, **k: Any) -> None:
                        return None

                    def propose(self, _idx: Any, d: Any, c: Any) -> tuple[Any, Any, Any]:
                        return d, c, c

                class _FakeRunner:
                    def __init__(self) -> None:
                        tok_np = _PureStdlibNDArray([0] * (4 * 32), (4, 32), int)
                        plen_np = _PureStdlibNDArray([0, 0, 0, 0], (4,), int)
                        self.req_states = types.SimpleNamespace(
                            max_num_reqs=4,
                            req_id_to_index={},
                            all_token_ids=types.SimpleNamespace(np=tok_np),
                            prefill_len=types.SimpleNamespace(np=plen_np),
                            total_len=types.SimpleNamespace(np=plen_np),
                        )
                        self.copy_drafter = _FakeDrafter(self.req_states)
                        self.sampler = None
                        self.speculator = None
                        self.speculative_config = None

                    def add_requests(self, sched_out: Any) -> None:
                        for slot_i, nr in enumerate(sched_out.scheduled_new_reqs):
                            pt = list(nr.prefill_token_ids)
                            for j, t_val in enumerate(pt):
                                self.req_states.all_token_ids.np[slot_i, j] = t_val
                            self.req_states.prefill_len.np[slot_i] = len(pt)
                            if map_populated_before_drafter_add:
                                self.req_states.req_id_to_index[nr.req_id] = slot_i
                            # Nested CopyDrafter.add_request runs BEFORE post-orig_add_reqs!
                            self.copy_drafter.add_request(slot_i)
                            if not map_populated_before_drafter_add:
                                self.req_states.req_id_to_index[nr.req_id] = slot_i

                    def _remove_request(self, req_id: str) -> None:
                        self.req_states.req_id_to_index.pop(req_id, None)

                self.assertTrue(
                    install_cross_session_copy_hook(
                        copy_drafter_cls=_FakeDrafter,
                        model_runner_cls=_FakeRunner,
                        bank=bank,
                    )
                )
                runner = _FakeRunner()
                priv_prompt = list(range(1, 17))  # 1..16
                new_req = types.SimpleNamespace(
                    req_id="req-priv-1",
                    prefill_token_ids=priv_prompt,
                    authenticated_tenant_id="tenant/private",
                )
                runner.add_requests(
                    types.SimpleNamespace(scheduled_new_reqs=[new_req])
                )

                # Default namespace MUST return None; ONLY "tenant/private" sees 9..16!
                self.assertIsNone(bank.lookup_suffix(list(range(1, 9))))
                self.assertEqual(
                    bank.lookup_suffix(list(range(1, 9)), tenant_id="tenant/private"),
                    tuple(range(9, 17)),
                )

        # 2. Private tenant bank persistence prohibits legacy JSON export AND a default
        #    legacy peer (`recall_slru=False, tenant_id=""`) importing the v3 snapshot
        #    preserves the private tenant tag instead of leaking into default!
        with tempfile.TemporaryDirectory() as tmpdir:
            priv_seq = list(range(1, 17))
            b_priv = CrossSessionCopyBank(
                CrossSessionCopyConfig(
                    enabled=True,
                    recall_slru=True,
                    persist_dir=tmpdir,
                    replica_id="rep-priv",
                    tenant_id="tenant/private",
                )
            )
            b_priv.ingest_tokens(priv_seq)
            b_priv.record_qhash_completion(priv_seq[:8], priv_seq[8:], persist_now=True)
            self.assertTrue(b_priv.save_ngrams_to_disk(write_legacy_json=True))
            rep_priv_dir = Path(tmpdir) / "replicas" / "rep-priv"
            self.assertFalse((rep_priv_dir / "ngrams_v1.json").exists())
            self.assertFalse((rep_priv_dir / "qhash_lru_v1.json").exists())
            self.assertTrue((rep_priv_dir / "ngrams_v2.bin").is_file())
            b_priv.close()

            b_legacy_default = CrossSessionCopyBank(
                CrossSessionCopyConfig(
                    enabled=True,
                    recall_slru=False,
                    persist_dir=tmpdir,
                    replica_id="rep-default",
                    tenant_id="",
                )
            )
            # Default namespace MUST NOT receive private continuations!
            self.assertIsNone(b_legacy_default.lookup_suffix(list(range(1, 9))))
            self.assertIsNone(b_legacy_default.probe_qhash(list(range(1, 9))))
            # Scoped lookup under "tenant/private" DOES find it cleanly:
            self.assertEqual(
                b_legacy_default.lookup_suffix(
                    list(range(1, 9)), tenant_id="tenant/private"
                ),
                tuple(range(9, 17)),
            )
            b_legacy_default.close()

    def test_go_p1_6_affirmative_capabilities_and_cg_bucket_16_for_c2(self) -> None:
        # 1. Missing model / scheduler / graph capabilities all fail closed
        ok_empty, _ = validate_depth7_spec_capability(
            types.SimpleNamespace(num_speculative_tokens=5)
        )
        self.assertFalse(ok_empty)

        # 2. CG bucket [8] with max_wide_concurrency=2 (c=2 requiring 16 rows) MUST fail!
        cg_only_8 = types.SimpleNamespace(
            num_speculative_tokens=5,
            method="dspark",
            max_speculative_tokens=7,
            target_model_config=types.SimpleNamespace(max_model_len=32768),
            scheduler_config=types.SimpleNamespace(
                max_num_batched_tokens=4096, max_num_seqs=8
            ),
            compilation_config=types.SimpleNamespace(
                max_cudagraph_capture_size=60,
                cudagraph_capture_sizes=[1, 2, 4, 8],
            ),
        )
        ok_cg8, why_cg8 = validate_depth7_spec_capability(
            cg_only_8, V080SpecEwmaConfig(enabled=True, max_wide_concurrency=2)
        )
        self.assertFalse(ok_cg8, why_cg8)

        # 3. Auto-widened 5 -> 7 during resolve_num_speculative_tokens MUST revert to 5
        #    during apply_options if compilation_config later restricts CG buckets to [8]!
        class _StageCfg:
            @classmethod
            def resolve_num_speculative_tokens(cls, spec: Any) -> None:
                if spec.num_speculative_tokens is None:
                    spec.num_speculative_tokens = 5

            @classmethod
            def apply_options(cls, _spec: Any) -> None:
                return None

        class _StageSpec:
            max_num_reqs = 8
            _base_draft_steps = 5

            def _init_dynamic_draft_depth_state(self, _d: Any) -> None:
                pass

            def _choose_dynamic_draft_steps(self, _b: Any, r: int | None) -> int:
                return r or 7

        class _StageAV:
            def _v080_spec_ewma_enabled(self) -> bool:
                return True

        self.assertTrue(
            install_v080_online_spec_controller_hook(
                dspark_cfg_cls=_StageCfg,
                dspark_spec_cls=_StageSpec,
                av_cls=_StageAV,
                config=V080SpecEwmaConfig(enabled=True, max_wide_concurrency=2),
            )
        )
        spec_live = types.SimpleNamespace(
            num_speculative_tokens=None,
            method="dspark",
            max_speculative_tokens=7,
            target_model_config=types.SimpleNamespace(max_model_len=32768),
            scheduler_config=types.SimpleNamespace(
                max_num_batched_tokens=4096, max_num_seqs=8
            ),
            compilation_config=types.SimpleNamespace(
                max_cudagraph_capture_size=60,
                cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 60],
            ),
        )
        _StageCfg.resolve_num_speculative_tokens(spec_live)
        self.assertEqual(spec_live.num_speculative_tokens, 7)

        # Restrict CG buckets to [8] before apply_options -> must revert 7 -> 5!
        spec_live.compilation_config.cudagraph_capture_sizes = [1, 2, 4, 8]
        _StageCfg.apply_options(spec_live)
        self.assertEqual(spec_live.num_speculative_tokens, 5)

    def test_go_p1_8_production_model_runner_proposal_to_verification_end_to_end(
        self,
    ) -> None:
        # Execute the REAL production proposal & verification code from
        # patches/v061_upstream/model_runner.py against AdaptiveVerificationManager
        # with ZERO synthetic record_proposal_provenance calls!
        av_mod, fake_np, fake_torch, _sim_stream_cls, mk_tensor, tp_state = (
            _load_real_adaptive_verification_with_sim()
        )
        tp_state["world_size"] = 1
        tp_state["rank_in_group"] = 0

        # Extend fake_torch with where / full_like / ones_like for model_runner.py snippet
        fake_torch.bool = "bool"
        fake_torch.full_like = lambda t, fill_v, dtype="int32": mk_tensor(
            [fill_v] * len(t._read_vals()), t.shape, dtype, t.device.type
        )
        fake_torch.ones_like = lambda t, dtype="int32": mk_tensor(
            [1] * len(t._read_vals()), t.shape, dtype, t.device.type
        )
        fake_torch.where = lambda cond, x, y: mk_tensor(
            [
                xv if bool(cv) else yv
                for cv, xv, yv in zip(cond._read_vals(), x._read_vals(), y._read_vals())
            ],
            cond.shape,
            x.dtype,
            x.device.type,
        )
        setattr(
            fake_torch.Tensor,
            "__gt__",
            lambda self_t, thr: mk_tensor(
                [1 if float(v) > float(thr) else 0 for v in self_t._read_vals()],
                self_t.shape,
                "bool",
                self_t.device.type,
            ),
        )
        setattr(
            fake_torch.Tensor,
            "__or__",
            lambda self_t, oth: mk_tensor(
                [
                    1 if (bool(a) or bool(b)) else 0
                    for a, b in zip(self_t._read_vals(), oth._read_vals())
                ],
                self_t.shape,
                "bool",
                self_t.device.type,
            ),
        )

        # Verify model_runner.py actually contains the wired production calls
        mr_src = (REPO_ROOT / "patches/v061_upstream/model_runner.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("proposal_sources=proposal_sources", mr_src)
        self.assertIn("verification_step=next_verify_step", mr_src)

        req_states = types.SimpleNamespace(
            max_num_reqs=4,
            num_speculative_steps=7,
            device=types.SimpleNamespace(type="cuda"),
            req_id_to_index={"r0": 0},
            num_computed_tokens_np=fake_np.array([64, 0, 0, 0], dtype=int),
            prefill_len=types.SimpleNamespace(np=fake_np.array([16, 0, 0, 0], dtype=int)),
            draft_tokens=mk_tensor([-1] * (4 * 31), (4, 31), "int64", "cuda"),
        )
        qsl = mk_tensor([0, 8], (2,), "int32", "cuda")
        with mock.patch.dict(os.environ, {"SPARK_V080_SPEC_EWMA": "1"}):
            av = av_mod.AdaptiveVerificationManager(
                req_states,
                qsl,
                num_bonus_tokens=1,
                max_total_logits=64,
                row_cost=0.035,
                planned_confidences=True,
                num_draft_steps=7,
                calibrated_confidence=True,
            )
        av._v080_spec_ewma = True
        ctrl = OnlineSpecEwmaController(config=V080SpecEwmaConfig(enabled=True))
        ctrl._buckets[1].allow_wide = False  # retreated to q=5!
        av._v080_ewma_ctrl = ctrl
        av._stale_confidences[av._stale_idx].np[4] = [0.0, 1.0, 70.0, 65.0, 1.0, 0.0, 0.0]
        av._stale_confidences[av._stale_idx].np[0] = [0.95, 0.95, 0.95, 0.95, 0.95, 0.0, 0.0]
        av._draft_depth_provider = lambda slots: fake_np.full(len(slots), 5, dtype=int)

        class _ProdCopyDrafter:
            def __init__(self) -> None:
                self.int_state = mk_tensor([0] * 8, (4, 2), "int32", "cuda")
                self._ds41_last_xs_copy_mask = None
                self.emit_copy_len = 6

            def propose(self, _idx: Any, _d: Any, _c: Any) -> tuple[Any, Any, Any]:
                if self.emit_copy_len > 0:
                    self.int_state[0, 1] = self.emit_copy_len
                    d_row = list(range(10, 10 + self.emit_copy_len)) + [-1] * (
                        7 - self.emit_copy_len
                    )
                    c_row = [0.95] * self.emit_copy_len + [0.0] * (7 - self.emit_copy_len)
                else:
                    self.int_state[0, 1] = 0
                    d_row = [1, 2, 3, 4, 5, -1, -1]
                    c_row = [0.8] * 5 + [0.0, 0.0]
                return (
                    mk_tensor(d_row, (1, 7), "int64", "cuda"),
                    mk_tensor(c_row, (1, 7), "float32", "cuda"),
                    mk_tensor(c_row, (1, 7), "float32", "cuda"),
                )

        runner = types.SimpleNamespace(
            req_states=req_states,
            adaptive_verification=av,
            copy_drafter=_ProdCopyDrafter(),
            speculator=types.SimpleNamespace(
                draft_token_confidence_probs=mk_tensor(
                    [0.8] * 5 + [0.0, 0.0], (1, 7), "float32", "cuda"
                )
            ),
            pp_handler=None,
            _use_spark_tilelang=False,
            _spec_model_step_seq=0,
            _pending_spec_verify_step=0,
        )

        # Extract the exact production AST statements directly from U/model_runner.py!
        mr_tree = ast.parse(mr_src)
        enclosing_if = next(
            body_node
            for body_node in ast.walk(mr_tree)
            if isinstance(body_node, ast.If)
            and any(
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id == "dspark_draft_tokens"
                for s in body_node.body
            )
        )
        prop_stmts = list(enclosing_if.body)
        # Keep from `confidences = ...` through `if self.adaptive_verification is not None:`
        start_i = next(
            i
            for i, s in enumerate(prop_stmts)
            if isinstance(s, ast.Assign)
            and isinstance(s.targets[0], ast.Name)
            and s.targets[0].id == "confidences"
        )
        end_i = next(
            i
            for i, s in enumerate(prop_stmts)
            if isinstance(s, ast.If)
            and "adaptive_verification" in ast.dump(s.test)
        )
        prod_propose_code = compile(
            ast.Module(body=prop_stmts[start_i : end_i + 1], type_ignores=[]),
            "<model_runner_propose>",
            "exec",
        )

        batch = types.SimpleNamespace(
            idx_mapping=mk_tensor([0], (1,), "int64", "cuda"),
            idx_mapping_np=fake_np.array([0], dtype=int),
            has_prefill=False,
        )

        # Step 1: Production proposal emits 6-token CopyDrafter run!
        loc1: dict[str, Any] = {
            "self": runner,
            "torch": fake_torch,
            "Any": Any,
            "input_batch": batch,
            "draft_tokens": mk_tensor([1, 2, 3, 4, 5, -1, -1], (1, 7), "int64", "cuda"),
            "num_spec_tokens": 7,
            "draft_tokens_for_next_step": None,
        }
        exec(prod_propose_code, loc1, loc1)

        # Step 2: Production verification (1811-1817) verifies the 6-token copy run -> MUST give 7 rows & pure_dspark=False!
        next_verify_step = int(getattr(runner, "_spec_model_step_seq", 0)) + 1
        runner._pending_spec_verify_step = next_verify_step
        num_toks_copy6 = runner.adaptive_verification.get_num_tokens(
            {"r0": 7},
            {"r0": [10, 11, 12, 13, 14, 15]},
            verification_step=next_verify_step,
        )
        self.assertEqual(num_toks_copy6, 7)
        self.assertFalse(ctrl._last_step_pure_dspark)

        # Step 2b: A step with num_spec_tokens=0 (skip_drafts) invalidates Step 1's stale step provenance!
        loc_skip: dict[str, Any] = {
            "self": runner,
            "torch": fake_torch,
            "Any": Any,
            "input_batch": batch,
            "draft_tokens": mk_tensor([-1] * 7, (1, 7), "int64", "cuda"),
            "num_spec_tokens": 0,
            "draft_tokens_for_next_step": None,
        }
        exec(prod_propose_code, loc_skip, loc_skip)
        next_verify_after_skip = int(getattr(runner, "_spec_model_step_seq", 0)) + 1
        num_toks_after_skip = runner.adaptive_verification.get_num_tokens(
            {"r0": 7},
            {"r0": [10, 11, 12, 13, 14, 15]},
            verification_step=next_verify_after_skip,
        )
        self.assertEqual(num_toks_after_skip, 6)  # stale step invalidated -> capped to 5!

        # Step 3: Production proposal emits DSpark (emit_copy_len=0) -> capped to 5 (6 rows) & pure_dspark=True!
        runner.copy_drafter.emit_copy_len = 0
        runner._pending_spec_verify_step = next_verify_after_skip
        loc3: dict[str, Any] = {
            "self": runner,
            "torch": fake_torch,
            "Any": Any,
            "input_batch": batch,
            "draft_tokens": mk_tensor([1, 2, 3, 4, 5, -1, -1], (1, 7), "int64", "cuda"),
            "num_spec_tokens": 7,
            "draft_tokens_for_next_step": None,
        }
        exec(prod_propose_code, loc3, loc3)
        step4 = int(getattr(runner, "_spec_model_step_seq", 0)) + 1
        num_toks_dspark = runner.adaptive_verification.get_num_tokens(
            {"r0": 8},
            {"r0": [1, 2, 3, 4, 5, 6, 7]},
            verification_step=step4,
        )
        self.assertEqual(num_toks_dspark, 6)
        self.assertTrue(ctrl._last_step_pure_dspark)

    def test_go_p1_10_overlapping_seeds_restore_survivor_and_evict_last_owner(
        self,
    ) -> None:
        key_k = [11, 12, 13, 14, 15, 16, 17, 18]
        cont_a = [101, 102, 103, 104, 105, 106]
        cont_b = [201, 202, 203, 204, 205, 206]

        for use_slru in (True, False):
            with tempfile.TemporaryDirectory() as tmpdir:
                write_recall_seed_snapshot(
                    tmpdir,
                    "a",
                    token_sequences=[key_k + cont_a],
                    qhash_pairs=[(key_k, cont_a)],
                )
                bank = CrossSessionCopyBank(
                    CrossSessionCopyConfig(
                        enabled=True,
                        recall_slru=use_slru,
                        persist_dir=tmpdir,
                        replica_id="rep0",
                    )
                )
                self.assertEqual(bank.lookup_suffix(key_k), tuple(cont_a))
                q_a = bank.probe_qhash(key_k)
                assert q_a is not None
                self.assertEqual(q_a.continuation, tuple(cont_a))

                # Overlapping seed-b overwrites key_k -> cont_b
                write_recall_seed_snapshot(
                    tmpdir,
                    "b",
                    token_sequences=[key_k + cont_b],
                    qhash_pairs=[(key_k, cont_b)],
                )
                bank.sync_from_peers(force=True)
                self.assertEqual(bank.lookup_suffix(key_k), tuple(cont_b))

                # Remove seed-b first -> MUST restore surviving seed-a's continuation cont_a!
                shutil.rmtree(Path(tmpdir) / "replicas" / "seed-b")
                bank.sync_from_peers(force=True)
                self.assertEqual(bank.lookup_suffix(key_k), tuple(cont_a))
                q_restored = bank.probe_qhash(key_k)
                assert q_restored is not None
                self.assertEqual(q_restored.continuation, tuple(cont_a))

                # Remove last owner seed-a -> MUST evict completely (0 resident entries)!
                shutil.rmtree(Path(tmpdir) / "replicas" / "seed-a")
                bank.sync_from_peers(force=True)
                self.assertIsNone(bank.lookup_suffix(key_k))
                self.assertIsNone(bank.probe_qhash(key_k))
                self.assertEqual(bank.stats.resident_entries, 0)
                self.assertEqual(len(bank.qhash), 0)
                bank.close()

    def test_go_new_1_legacy_multi_tenant_lru_strictly_obeys_global_max_entries(
        self,
    ) -> None:
        # Exact Astra NEW-1 repro: 100 tenants * 7 n-grams = 700 inserts with max_entries=64
        # (and directly setting config max_entries=10 via dataclass replace / constructor):
        # CrossSessionCopyConfig(max_entries=10) enforces global resident <= 10!
        cfg10 = CrossSessionCopyConfig(
            enabled=True,
            recall_slru=False,
            max_entries=10,
            ngram_size=8,
            min_continuation=6,
        )
        bank = CrossSessionCopyBank(cfg10)
        for t_idx in range(100):
            seq = list(range(1, 21))  # produces 7 overlapping 8-grams (starts 0..6)
            bank.ingest_tokens(seq, tenant_id=f"tenant/{t_idx}")

        self.assertLessEqual(len(bank._global_lru), 10)
        self.assertEqual(bank.stats.resident_entries, 10)
        self.assertLessEqual(len(bank._bank), 10)
        # Oldest tenants were evicted; newest tenant/99 tail n-gram is resident
        self.assertIsNone(bank.lookup_suffix(list(range(1, 9)), tenant_id="tenant/0"))
        self.assertIsNotNone(
            bank.lookup_suffix(list(range(7, 15)), tenant_id="tenant/99")
        )


class TestV080SpecHygieneAndPureStdlibGate(unittest.TestCase):
    OWNED_FILES: tuple[str, ...] = (
        "patches/spark_ds41_trellismx/scheduler_priority_hook.py",
        "patches/spark_ds41_trellismx/v080_online_spec_controller.py",
        "patches/spark_ds41_trellismx/v070_spec_hooks.py",
        "patches/spark_ds41_trellismx/cross_session_copy_hook.py",
        "patches/v061_upstream/model_runner.py",
        "patches/v070_upstream/adaptive_verification.py",
        "patches/v070_upstream/tilelang_copy.py",
    )

    def test_ast_symtable_and_overlay_invariants(self) -> None:
        import builtins

        builtins_set = set(dir(builtins))
        for rel in self.OWNED_FILES:
            fpath = REPO_ROOT / rel
            self.assertTrue(fpath.is_file(), f"Missing {rel}")
            py_compile.compile(str(fpath), doraise=True)
            src = fpath.read_text(encoding="utf-8")
            ast.parse(src, filename=str(fpath))
            top = symtable.symtable(src, str(fpath), "exec")

            def _walk(tbl: symtable.SymbolTable, enclosing_defs: set[str]) -> None:
                local_defs = {
                    s.get_name()
                    for s in tbl.get_symbols()
                    if s.is_assigned() or s.is_imported() or s.is_parameter() or s.is_namespace()
                }
                known = (
                    enclosing_defs
                    | local_defs
                    | builtins_set
                    | {
                        "__annotations__",
                        "__name__",
                        "__file__",
                        "__package__",
                        "__spec__",
                        "__loader__",
                        "__cached__",
                    }
                )
                for sym in tbl.get_symbols():
                    if sym.is_free() or sym.is_local() or not sym.is_referenced():
                        continue
                    name = sym.get_name()
                    if name.startswith("__") and name.endswith("__"):
                        continue
                    self.assertIn(
                        name,
                        known,
                        f"Undefined global symbol {name!r} in {rel}::{tbl.get_name()}",
                    )
                for child in tbl.get_children():
                    _walk(child, known)

            _walk(top, set())

        # Verify tilelang_copy.py places fast_ramp BEFORE `cap = T.min(T.int32(initial) << doublings, lookahead)`
        tl_src = (REPO_ROOT / "patches/v070_upstream/tilelang_copy.py").read_text(
            encoding="utf-8"
        )
        idx_ramp = tl_src.index("if fast_ramp:")
        idx_cap = tl_src.index("cap = T.min(T.int32(initial) << doublings, lookahead)")
        self.assertLess(idx_ramp, idx_cap)

        # Verify MANIFEST.spec.json integrity
        manifest_path = REPO_ROOT / "patches/v080_upstream/MANIFEST.spec.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], "v0.8.0")
        self.assertEqual(len(manifest["files"]), 2)
        for entry in manifest["files"]:
            self.assertTrue((REPO_ROOT / entry["source"]).is_file())
            self.assertEqual(len(entry["base_v070_sha256"]), 64)

    def test_final_go_553_p0_7_p1_6_p1_8_and_new_1_regressions(self) -> None:
        """[R] #553 Final GO regressions:
        - P0-7: missing tenant identity fails closed in shared-serving mode (both callback orders),
          propagates via Scheduler extra_args / NewRequestData, and permits fallback ONLY with single_tenant=True.
        - P1-6: 32K draft_model_config.max_model_len alone is rejected without depth-7 witness, and
          __slots__-only config objects persist rollback state and contract 7 -> 5.
        - P1-8: SPARK_V080_SPEC_EWMA=0 executes ZERO extra TP broadcasts or event syncs.
        - NEW-1: 100 seed sources x 10 records with max_entries=10 globally bounds _seed_ngram_entries & _seed_entries <= 10.
        """
        fake_torch = types.ModuleType("torch")
        fake_torch.int32 = "int32"
        fake_torch.int64 = "int64"
        fake_torch.zeros = lambda shape, dtype=None, device=None, pin_memory=False: (
            _PureStdlibNDArray(
                [0]
                * (
                    shape[0]
                    if len(shape) == 1
                    else (
                        shape[0] * shape[1]
                        if len(shape) == 2
                        else shape[0] * shape[1] * shape[2]
                    )
                ),
                tuple(shape),
                int,
            )
        )
        fake_torch.arange = lambda a, b, dtype=None, device=None: _PureStdlibNDArray(
            list(range(int(a), int(b))), (int(b) - int(a),), int
        )
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            is_current_stream_capturing=lambda: False,
            Event=lambda enable_timing=False: None,
        )
        setattr(
            _PureStdlibNDArray,
            "fill_",
            lambda self_a, v: [
                self_a._flat.__setitem__(i, int(v)) for i in range(len(self_a._flat))
            ],
        )
        setattr(
            _PureStdlibNDArray,
            "zero_",
            lambda self_a: [
                self_a._flat.__setitem__(i, 0) for i in range(len(self_a._flat))
            ],
        )
        setattr(
            _PureStdlibNDArray,
            "copy_",
            lambda self_a, src_a, non_blocking=False: [
                self_a._flat.__setitem__(i, int(src_a._flat[i]))
                for i in range(min(len(self_a._flat), len(src_a._flat)))
            ],
        )

        # ---- 1. [P0-7] Missing tenant identity fails closed in shared-serving mode (both callback orders) ----
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            for map_before in (True, False):
                shared_bank = CrossSessionCopyBank(
                    CrossSessionCopyConfig(
                        enabled=True,
                        recall_slru=True,
                        single_tenant=False,
                        tenant_id="",
                    )
                )

                class _FD:
                    def __init__(self, rs: Any) -> None:
                        self.req_states = rs
                        self.lookahead = 16
                        self.drafts = types.SimpleNamespace(device=None)

                    def add_request(self, _slot: int) -> None:
                        return None

                    def prepare_alloc(self, *a: Any, **k: Any) -> None:
                        return None

                    def propose(self, _i: Any, d: Any, c: Any) -> tuple[Any, Any, Any]:
                        return d, c, c

                class _FR:
                    def __init__(self) -> None:
                        tok_np = _PureStdlibNDArray([0] * (4 * 32), (4, 32), int)
                        plen_np = _PureStdlibNDArray([0, 0, 0, 0], (4,), int)
                        self.req_states = types.SimpleNamespace(
                            max_num_reqs=4,
                            req_id_to_index={},
                            all_token_ids=types.SimpleNamespace(np=tok_np),
                            prefill_len=types.SimpleNamespace(np=plen_np),
                            total_len=types.SimpleNamespace(np=plen_np),
                        )
                        self.copy_drafter = _FD(self.req_states)
                        self.sampler = None
                        self.speculator = None
                        self.speculative_config = None

                    def add_requests(self, sched_out: Any) -> None:
                        for si, nr in enumerate(sched_out.scheduled_new_reqs):
                            pt = list(nr.prefill_token_ids)
                            for j, tv in enumerate(pt):
                                self.req_states.all_token_ids.np[si, j] = tv
                            self.req_states.prefill_len.np[si] = len(pt)
                            if map_before:
                                self.req_states.req_id_to_index[nr.req_id] = si
                            self.copy_drafter.add_request(si)
                            if not map_before:
                                self.req_states.req_id_to_index[nr.req_id] = si

                    def _remove_request(self, req_id: str) -> None:
                        self.req_states.req_id_to_index.pop(req_id, None)

                self.assertTrue(
                    install_cross_session_copy_hook(
                        copy_drafter_cls=_FD,
                        model_runner_cls=_FR,
                        bank=shared_bank,
                    )
                )
                r_shared = _FR()
                # NO authenticated_tenant_id field on request -> MUST fail closed!
                unscoped_req = types.SimpleNamespace(
                    req_id="req-no-tenant",
                    prefill_token_ids=list(range(1, 17)),
                )
                r_shared.add_requests(
                    types.SimpleNamespace(scheduled_new_reqs=[unscoped_req])
                )
                self.assertIsNone(shared_bank.lookup_suffix(list(range(1, 9))))
                r_shared._remove_request("req-no-tenant")
                self.assertIsNone(shared_bank.lookup_suffix(list(range(1, 9))))

                # [R] #558 #3: Unverified caller sampling_params.extra_args["authenticated_tenant_id"]
                # WITHOUT authoritative Scheduler/request authentication MUST BE REJECTED!
                spoof_req = types.SimpleNamespace(
                    req_id="req-spoof-extra-only",
                    prefill_token_ids=list(range(1, 17)),
                    sampling_params=types.SimpleNamespace(
                        extra_args={"authenticated_tenant_id": "tenant/spoof"}
                    ),
                )
                r_shared.add_requests(
                    types.SimpleNamespace(scheduled_new_reqs=[spoof_req])
                )
                r_shared._remove_request("req-spoof-extra-only")
                self.assertIsNone(
                    shared_bank.lookup_suffix(
                        list(range(1, 9)), tenant_id="tenant/spoof"
                    )
                )

                # [R] #558 #3: Slotted NewRequestData + authoritative scheduler_output.spark_authenticated_tenants
                # MUST defeat conflicting sampling_params.extra_args AND work when extra_args is None!
                class _SlottedNRD:
                    __slots__ = ("req_id", "prefill_token_ids", "sampling_params")

                    def __init__(self, rid: str, toks: list[int], sp: Any) -> None:
                        self.req_id = rid
                        self.prefill_token_ids = toks
                        self.sampling_params = sp

                slotted_auth_req = _SlottedNRD(
                    "req-slotted-auth",
                    list(range(1, 17)),
                    types.SimpleNamespace(
                        extra_args={"authenticated_tenant_id": "tenant/spoof-b"}
                    ),
                )
                r_shared.add_requests(
                    types.SimpleNamespace(
                        scheduled_new_reqs=[slotted_auth_req],
                        spark_authenticated_tenants={"req-slotted-auth": "tenant/alpha"},
                    )
                )
                self.assertIsNone(shared_bank.lookup_suffix(list(range(1, 9))))
                self.assertIsNone(
                    shared_bank.lookup_suffix(
                        list(range(1, 9)), tenant_id="tenant/spoof-b"
                    )
                )
                self.assertEqual(
                    shared_bank.lookup_suffix(
                        list(range(1, 9)), tenant_id="tenant/alpha"
                    ),
                    tuple(range(9, 17)),
                )

                slotted_no_extra = _SlottedNRD(
                    "req-slotted-no-extra",
                    list(range(21, 37)),
                    types.SimpleNamespace(extra_args=None),
                )
                r_shared.add_requests(
                    types.SimpleNamespace(
                        scheduled_new_reqs=[slotted_no_extra],
                        spark_authenticated_tenants={
                            "req-slotted-no-extra": "tenant/alpha"
                        },
                    )
                )
                self.assertEqual(
                    shared_bank.lookup_suffix(
                        list(range(21, 29)), tenant_id="tenant/alpha"
                    ),
                    tuple(range(29, 37)),
                )

        # ---- 2. [P1-6] 32K draft_model_config.max_model_len rejected without depth witness + __slots__ rollback ----
        spec_32k_no_witness = types.SimpleNamespace(
            method="dspark",
            num_speculative_tokens=5,
            target_model_config=types.SimpleNamespace(max_model_len=32768),
            draft_model_config=types.SimpleNamespace(max_model_len=32768),
            scheduler_config=types.SimpleNamespace(
                max_num_batched_tokens=8192, max_num_seqs=16
            ),
            compilation_config=types.SimpleNamespace(
                max_cudagraph_capture_size=64,
                cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64],
            ),
        )
        ok_32k, why_32k = validate_depth7_spec_capability(spec_32k_no_witness)
        self.assertFalse(ok_32k, f"32K draft context alone must not pass: {why_32k}")
        self.assertIn("capability witness", why_32k)

        class _SlottedSpecConfig:
            __slots__ = (
                "method",
                "num_speculative_tokens",
                "max_supported_draft_steps",
                "target_model_config",
                "scheduler_config",
                "compilation_config",
            )

            def __init__(self, cg_sizes: list[int]) -> None:
                self.method = "dspark"
                self.num_speculative_tokens = 5
                self.max_supported_draft_steps = 7
                self.target_model_config = types.SimpleNamespace(max_model_len=32768)
                self.scheduler_config = types.SimpleNamespace(
                    max_num_batched_tokens=8192, max_num_seqs=16
                )
                self.compilation_config = types.SimpleNamespace(
                    max_cudagraph_capture_size=max(cg_sizes),
                    cudagraph_capture_sizes=list(cg_sizes),
                )

        class _SlottedDSparkCfg:
            @classmethod
            def resolve_num_speculative_tokens(cls, _s: Any) -> None:
                return None

            @classmethod
            def apply_options(cls, _s: Any) -> None:
                return None

        class _SlottedDSparkSpec:
            MAX_SUPPORTED_DRAFT_STEPS = 7

            def _init_dynamic_draft_depth_state(self, _d: Any) -> None:
                return None

            def _choose_dynamic_draft_steps(self, *a: Any, **k: Any) -> int:
                return 5

        class _SlottedAV:
            def _v080_spec_ewma_enabled(self) -> bool:
                return True

        self.assertTrue(
            install_v080_online_spec_controller_hook(
                dspark_cfg_cls=_SlottedDSparkCfg,
                dspark_spec_cls=_SlottedDSparkSpec,
                av_cls=_SlottedAV,
                config=V080SpecEwmaConfig(enabled=True),
            )
        )
        slotted_inst = _SlottedSpecConfig([1, 2, 4, 8, 16, 32])
        _SlottedDSparkCfg.resolve_num_speculative_tokens(slotted_inst)
        self.assertEqual(slotted_inst.num_speculative_tokens, 7)
        # Contract CUDA graph buckets to [8] -> slotted object MUST still roll back 7 -> 5!
        slotted_inst.compilation_config = types.SimpleNamespace(
            max_cudagraph_capture_size=8,
            cudagraph_capture_sizes=[1, 2, 4, 8],
        )
        _SlottedDSparkCfg.apply_options(slotted_inst)
        self.assertEqual(slotted_inst.num_speculative_tokens, 5)

        # ---- 3. [P1-8] SPARK_V080_SPEC_EWMA=0 executes ZERO provenance staging / TP broadcast / event sync ----
        mr_src = (REPO_ROOT / "patches/v061_upstream/model_runner.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("_ewma_prov_active", mr_src)
        av_mod, _, _, _, _, _ = _load_real_adaptive_verification_with_sim()
        av_inst = object.__new__(av_mod.AdaptiveVerificationManager)
        av_inst.pp_size = 1
        av_inst._v080_spec_ewma = False
        sync_called = [0]
        av_inst._latest_prov_pending = True
        av_inst._latest_prov_event = types.SimpleNamespace(
            synchronize=lambda: sync_called.__setitem__(0, sync_called[0] + 1)
        )
        av_inst._sync_latest_proposal_provenance()
        av_inst._stage_step_proposal_provenance(
            types.SimpleNamespace(idx_mapping_np=[0]),
            [2],
            1,
            set(),
        )
        av_inst.note_step_without_proposal([0], step_id=1)
        self.assertEqual(sync_called[0], 0)
        self.assertFalse(hasattr(av_inst, "_slot_proposal_src"))

        # ---- 4. [NEW-1] 100 seed sources x 10 records with max_entries=10 globally bounded <= 10 ----
        for use_slru in (False, True):
            seed_bank = CrossSessionCopyBank(
                CrossSessionCopyConfig(
                    enabled=True,
                    recall_slru=use_slru,
                    max_entries=10,
                    single_tenant=True,
                )
            )
            for s_idx in range(100):
                entries_10 = [
                    (
                        tuple(range(s_idx * 100 + k, s_idx * 100 + k + 8)),
                        tuple(range(9000 + k, 9006 + k)),
                    )
                    for k in range(10)
                ]
                seed_bank._replace_seed_ngrams(f"seed-{s_idx:03d}", entries_10)
            total_seed_records = sum(
                len(m) for m in seed_bank._seed_ngram_entries.values()
            )
            total_seed_keys = sum(
                len(s) for s in seed_bank._seed_ngram_keys.values()
            )
            total_seed_gens = sum(
                len(g) for g in seed_bank._seed_slru_gens.values()
            )
            self.assertLessEqual(total_seed_records, 10)
            self.assertLessEqual(total_seed_keys, 10)
            self.assertLessEqual(total_seed_gens, 10)
            if use_slru:
                assert seed_bank._slru is not None
                self.assertLessEqual(len(seed_bank._slru), 10)
            else:
                self.assertLessEqual(len(seed_bank._global_lru), 10)

        with tempfile.TemporaryDirectory() as td_q:
            from spark_ds41_trellismx.cross_session_copy_hook import (
                QHashStore,
                compute_qhash_tenant_prefix,
                encode_ds41qhb2,
            )

            qroot = Path(td_q)
            rep_root = qroot / "replicas"
            rep_root.mkdir(parents=True, exist_ok=True)
            t_pref = compute_qhash_tenant_prefix("")
            for s_idx in range(100):
                sdir = rep_root / f"seed-ns-{s_idx:03d}"
                sdir.mkdir()
                items = [
                    (
                        f"{t_pref}full:key_{s_idx}_{k}",
                        10 + k,
                        tuple(range(500 + k, 508 + k)),
                        float(1000 + s_idx),
                    )
                    for k in range(20)
                ]
                (sdir / "qhash_lru_v2.bin").write_bytes(
                    encode_ds41qhb2(items, replica_id=f"seed-ns-{s_idx:03d}")
                )
            qs = QHashStore(
                max_entries=10,
                persist_dir=str(qroot),
                replica_id="rep-main",
            )
            qs.sync_from_peers(force=True)
            self.assertLessEqual(len(qs._store), 10)
            self.assertLessEqual(sum(len(v) for v in qs._seed_entries.values()), 10)
            self.assertLessEqual(sum(len(v) for v in qs._seed_keys.values()), 10)

    def test_stamp_558_tenant_conflict_slotted_256_cap_and_ewma_off_6tok(self) -> None:
        """[R] #558 Stamp regressions:
        - #3: Conflicting direct tenant aliases & transport failures disable recall even when single_tenant=True.
        - #4: Slotted auto-widen registry refuses 257th widening instead of evicting pending rollback, and pops on rollback.
        - #5: EWMA-off (SPARK_V080_SPEC_EWMA=0) schedules exact 8cea148 6 tokens (not 7) on 6-token copy proposal with stale ring.
        """
        from spark_ds41_trellismx.cross_session_copy_hook import (
            TENANT_CONFLICT_SENTINEL,
            CrossSessionCopyBank,
            CrossSessionCopyConfig,
            install_cross_session_copy_hook,
            record_tenant_transport_failure,
        )
        from spark_ds41_trellismx.v080_online_spec_controller import (
            V080SpecEwmaConfig,
            install_v080_online_spec_controller_hook,
        )

        # ---- 1. [#3] Conflicting tenant aliases & transport failure fail closed even when single_tenant=True (WITH CPU tensor fixture active!) ----
        fake_t558 = types.ModuleType("torch")
        fake_t558.int32 = "int32"
        fake_t558.int64 = "int64"
        fake_t558.zeros = (
            lambda shape, dtype=None, device=None, pin_memory=False: _PureStdlibNDArray(
                [0]
                * (
                    shape[0]
                    if len(shape) == 1
                    else (
                        shape[0] * shape[1]
                        if len(shape) == 2
                        else shape[0] * shape[1] * shape[2]
                    )
                ),
                tuple(shape),
                int,
            )
        )
        fake_t558.arange = lambda a, b, dtype=None, device=None: _PureStdlibNDArray(
            list(range(int(a), int(b))), (int(b) - int(a),), int
        )
        fake_t558.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            is_current_stream_capturing=lambda: False,
            Event=lambda enable_timing=False: None,
        )
        setattr(
            _PureStdlibNDArray,
            "fill_",
            lambda self_a, v: [
                self_a._flat.__setitem__(i, int(v)) for i in range(len(self_a._flat))
            ],
        )
        setattr(
            _PureStdlibNDArray,
            "zero_",
            lambda self_a: [
                self_a._flat.__setitem__(i, 0) for i in range(len(self_a._flat))
            ],
        )
        setattr(
            _PureStdlibNDArray,
            "copy_",
            lambda self_a, src_a, non_blocking=False: [
                self_a._flat.__setitem__(i, int(src_a._flat[i]))
                for i in range(min(len(self_a._flat), len(src_a._flat)))
            ],
        )

        with mock.patch.dict(sys.modules, {"torch": fake_t558}):
            for map_before in (True, False):
                st_bank = CrossSessionCopyBank(
                    CrossSessionCopyConfig(enabled=True, single_tenant=True)
                )

                class _FD2:
                    def __init__(self, rs: Any) -> None:
                        self.req_states = rs
                        self.lookahead = 16
                        self.drafts = types.SimpleNamespace(device=None)

                    def add_request(self, _slot: int) -> None:
                        return None

                    def prepare_alloc(self, *a: Any, **k: Any) -> None:
                        return None

                    def propose(self, _i: Any, d: Any, c: Any) -> tuple[Any, Any, Any]:
                        return d, c, c

                class _FR2:
                    def __init__(self) -> None:
                        tok_np = _PureStdlibNDArray([0] * (4 * 32), (4, 32), int)
                        plen_np = _PureStdlibNDArray([0, 0, 0, 0], (4,), int)
                        self.req_states = types.SimpleNamespace(
                            max_num_reqs=4,
                            req_id_to_index={},
                            all_token_ids=types.SimpleNamespace(np=tok_np),
                            prefill_len=types.SimpleNamespace(np=plen_np),
                            total_len=types.SimpleNamespace(np=plen_np),
                        )
                        self.copy_drafter = _FD2(self.req_states)
                        self.sampler = None
                        self.speculator = None
                        self.speculative_config = None

                    def add_requests(self, sched_out: Any) -> None:
                        for si, nr in enumerate(sched_out.scheduled_new_reqs):
                            pt = list(nr.prefill_token_ids)
                            for j, tv in enumerate(pt):
                                self.req_states.all_token_ids.np[si, j] = tv
                            self.req_states.prefill_len.np[si] = len(pt)
                            if map_before:
                                self.req_states.req_id_to_index[nr.req_id] = si
                            self.copy_drafter.add_request(si)
                            if not map_before:
                                self.req_states.req_id_to_index[nr.req_id] = si

                    def _remove_request(self, req_id: str) -> None:
                        self.req_states.req_id_to_index.pop(req_id, None)

                self.assertTrue(
                    install_cross_session_copy_hook(
                        copy_drafter_cls=_FD2,
                        model_runner_cls=_FR2,
                        bank=st_bank,
                    )
                )
                r2 = _FR2()

                # Positive control: unscoped request in single_tenant=True DOES index 401..416 (proving CPU tensor fixture is active!)
                ok_st_req = types.SimpleNamespace(
                    req_id="req-ok-single-tenant",
                    prefill_token_ids=list(range(401, 417)),
                )
                r2.add_requests(types.SimpleNamespace(scheduled_new_reqs=[ok_st_req]))
                self.assertEqual(
                    st_bank.lookup_suffix(list(range(401, 409))),
                    tuple(range(409, 417)),
                )
                r2._remove_request("req-ok-single-tenant")

                conflict_req = types.SimpleNamespace(
                    req_id="req-alias-conflict",
                    prefill_token_ids=list(range(101, 117)),
                    authenticated_tenant_id="tenant/A",
                    tenant_id="tenant/B",
                )
                r2.add_requests(types.SimpleNamespace(scheduled_new_reqs=[conflict_req]))
                self.assertIsNone(st_bank.lookup_suffix(list(range(101, 109))))
                self.assertIsNone(
                    st_bank.lookup_suffix(list(range(101, 109)), tenant_id="tenant/A")
                )
                self.assertIsNone(
                    st_bank.lookup_suffix(list(range(101, 109)), tenant_id="tenant/B")
                )
                r2._remove_request("req-alias-conflict")

                sentinel_req = types.SimpleNamespace(
                    req_id="req-sched-conflict",
                    prefill_token_ids=list(range(201, 217)),
                )
                r2.add_requests(
                    types.SimpleNamespace(
                        scheduled_new_reqs=[sentinel_req],
                        spark_authenticated_tenants={
                            "req-sched-conflict": TENANT_CONFLICT_SENTINEL
                        },
                    )
                )
                self.assertIsNone(st_bank.lookup_suffix(list(range(201, 209))))
                r2._remove_request("req-sched-conflict")

                # [R] #562 #3: record_tenant_transport_failure MUST stay denied across BOTH extraction passes + attach_deferred_prompt!
                tf_rid = f"req-transport-fail-{int(map_before)}"
                record_tenant_transport_failure(tf_rid)
                tf_req = types.SimpleNamespace(
                    req_id=tf_rid,
                    prefill_token_ids=list(range(301, 317)),
                )
                r2.add_requests(types.SimpleNamespace(scheduled_new_reqs=[tf_req]))
                self.assertIsNone(
                    st_bank.lookup_suffix(list(range(301, 309))),
                    f"Transport-failed request leaked into single-tenant recall (map_before={map_before})!",
                )
                r2._remove_request(tf_rid)
                self.assertIsNone(st_bank.lookup_suffix(list(range(301, 309))))

        # Verify U/scheduler.py raises fail-closed RuntimeError if BOTH NewRequestData & SchedulerOutput reject attributes
        sched_src = (REPO_ROOT / "patches/v061_upstream/scheduler.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "Fail-closed: unable to serialize authoritative authenticated tenant",
            sched_src,
        )

        # ---- 2. [#4] Slotted 256-cap refuses widening instead of evicting pending rollback & consumes on rollback ----
        class _SlottedCfg558:
            __slots__ = (
                "method",
                "num_speculative_tokens",
                "max_supported_draft_steps",
                "target_model_config",
                "scheduler_config",
                "compilation_config",
            )

            def __init__(self, cg_sizes: list[int]) -> None:
                self.method = "dspark"
                self.num_speculative_tokens = 5
                self.max_supported_draft_steps = 7
                self.target_model_config = types.SimpleNamespace(max_model_len=32768)
                self.scheduler_config = types.SimpleNamespace(
                    max_num_batched_tokens=8192, max_num_seqs=16
                )
                self.compilation_config = types.SimpleNamespace(
                    max_cudagraph_capture_size=max(cg_sizes),
                    cudagraph_capture_sizes=list(cg_sizes),
                )

        class _SlottedDSCfg558:
            @classmethod
            def resolve_num_speculative_tokens(cls, _s: Any) -> None:
                return None

            @classmethod
            def apply_options(cls, _s: Any) -> None:
                return None

        class _SlottedDSSpec558:
            MAX_SUPPORTED_DRAFT_STEPS = 7

            def _init_dynamic_draft_depth_state(self, _d: Any) -> None:
                return None

            def _choose_dynamic_draft_steps(self, *a: Any, **k: Any) -> int:
                return 5

        class _SlottedAV558:
            def _v080_spec_ewma_enabled(self) -> bool:
                return True

        self.assertTrue(
            install_v080_online_spec_controller_hook(
                dspark_cfg_cls=_SlottedDSCfg558,
                dspark_spec_cls=_SlottedDSSpec558,
                av_cls=_SlottedAV558,
                config=V080SpecEwmaConfig(enabled=True),
            )
        )
        live_slotted: list[_SlottedCfg558] = []
        s0 = _SlottedCfg558([1, 2, 4, 8, 16, 32])
        _SlottedDSCfg558.resolve_num_speculative_tokens(s0)
        self.assertEqual(s0.num_speculative_tokens, 7)
        live_slotted.append(s0)

        for _ in range(255):
            si = _SlottedCfg558([1, 2, 4, 8, 16, 32])
            _SlottedDSCfg558.resolve_num_speculative_tokens(si)
            self.assertEqual(si.num_speculative_tokens, 7)
            live_slotted.append(si)

        # 257th slotted object at capacity MUST refuse widening (stays 5) and MUST NOT evict s0!
        s_overflow = _SlottedCfg558([1, 2, 4, 8, 16, 32])
        _SlottedDSCfg558.resolve_num_speculative_tokens(s_overflow)
        self.assertEqual(s_overflow.num_speculative_tokens, 5)

        # s0 contracts CUDA graphs -> rolls back 7 -> 5 AND pops its slotted rollback entry!
        s0.compilation_config = types.SimpleNamespace(
            max_cudagraph_capture_size=8,
            cudagraph_capture_sizes=[1, 2, 4, 8],
        )
        _SlottedDSCfg558.apply_options(s0)
        self.assertEqual(s0.num_speculative_tokens, 5)

        # Because s0's rollback slot was popped, s_overflow can now widen 5 -> 7!
        _SlottedDSCfg558.resolve_num_speculative_tokens(s_overflow)
        self.assertEqual(s_overflow.num_speculative_tokens, 7)
        self.assertEqual(len(live_slotted), 256)
        # Clean up remaining 256 slotted rollback entries via apply_options
        for s_rem in live_slotted[1:] + [s_overflow]:
            _SlottedDSCfg558.apply_options(s_rem)

        # ---- 3. [#5] EWMA-off (SPARK_V080_SPEC_EWMA=0) schedules exact 8cea148 6 tokens (not 7 or 9) ----
        av_mod, fake_np, _, _, mk_tensor, tp_state = (
            _load_real_adaptive_verification_with_sim()
        )
        tp_state["world_size"] = 1
        tp_state["rank_in_group"] = 0
        req_states_558 = types.SimpleNamespace(
            max_num_reqs=4,
            num_speculative_steps=8,
            device=types.SimpleNamespace(type="cuda"),
            req_id_to_index={"r0": 0},
            num_computed_tokens_np=fake_np.array([64, 0, 0, 0], dtype=int),
            prefill_len=types.SimpleNamespace(
                np=fake_np.array([16, 0, 0, 0], dtype=int)
            ),
            draft_tokens=mk_tensor([-1] * (4 * 31), (4, 31), "int64", "cuda"),
        )
        qsl_558 = mk_tensor([0, 9], (2,), "int32", "cuda")
        with mock.patch.dict(os.environ, {"SPARK_V080_SPEC_EWMA": "0"}):
            mgr = av_mod.AdaptiveVerificationManager(
                req_states_558,
                qsl_558,
                num_bonus_tokens=1,
                max_total_logits=64,
                row_cost=0.035,
                planned_confidences=True,
                num_draft_steps=5,
                calibrated_confidence=True,
            )
        mgr._v080_spec_ewma = False
        mgr._stale_confidences[mgr._stale_idx].np[0] = [
            0.95,
            0.95,
            0.95,
            0.95,
            0.95,
            0.0,
            0.0,
            0.0,
        ]
        # Even if a provenance callback or >7-token copy proposal is present, EWMA-off MUST NOT
        # run provenance resolution or 0.95 confidence replacement -> exact 8cea148 6 tokens (1 + 5)!
        mgr._proposal_provenance_provider = lambda slots, gens: (
            fake_np.full(len(slots), 2, dtype=int),
            gens,
            fake_np.full(len(slots), 1, dtype=int),
        )
        total_off_6 = mgr.get_num_tokens(
            {"r0": 7},
            {"r0": [10, 11, 12, 13, 14, 15]},
            verification_step=2,
        )
        self.assertEqual(
            total_off_6,
            6,
            f"EWMA-off 6-token copy proposal must schedule exact 8cea148 6 tokens, got {total_off_6}",
        )
        total_off_8 = mgr.get_num_tokens(
            {"r0": 9},
            {"r0": [10, 11, 12, 13, 14, 15, 16, 17]},
            verification_step=2,
        )
        self.assertEqual(
            total_off_8,
            6,
            f"EWMA-off 8-token copy proposal must schedule exact 8cea148 6 tokens, got {total_off_8}",
        )

        # With SPARK_V080_SPEC_EWMA=1, active copy provenance replaces stale 0.0 tail with 0.95 -> 7 and 9!
        mgr._v080_spec_ewma = True
        total_on_6 = mgr.get_num_tokens(
            {"r0": 7},
            {"r0": [10, 11, 12, 13, 14, 15]},
            verification_step=2,
        )
        self.assertEqual(total_on_6, 7)
        total_on_8 = mgr.get_num_tokens(
            {"r0": 9},
            {"r0": [10, 11, 12, 13, 14, 15, 16, 17]},
            verification_step=2,
        )
        self.assertEqual(total_on_8, 9)

    def test_pure_stdlib_subprocess_without_numpy_or_torch(self) -> None:
        code = (
            "import sys, unittest\n"
            "sys.modules['numpy'] = None\n"
            "sys.modules['torch'] = None\n"
            f"sys.path.insert(0, {str(PATCHES_DIR)!r})\n"
            f"suite = unittest.defaultTestLoader.discover({str(REPO_ROOT / 'tests')!r}, pattern='test_v080_spec.py')\n"
            "res = unittest.TextTestRunner(verbosity=0).run(suite)\n"
            "sys.exit(0 if res.wasSuccessful() else 1)\n"
        )
        if sys.modules.get("numpy") is None and sys.modules.get("torch") is None:
            return
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Pure-stdlib subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
