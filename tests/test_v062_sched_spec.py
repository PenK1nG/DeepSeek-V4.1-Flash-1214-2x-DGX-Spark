#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib (+ optional real-Torch differential) offline CPU CI unit tests for v0.6.2 scheduler, spec decode & gateway.

Covers all initial v0.6.2 deliverables AND all Codex Astra Round 3 P0/P1 regression repros (#364/#366):
  1. ``copy_first_hook``:
     - P0: exception in ``orig_propose`` during stream capture is raised once (never double-invoked).
     - P0-7: ``SPARK_COPY_FIRST_PARTIAL`` defaults off (``0``).
     - P1: opt-in partial-batch ``_is_padding`` masking preserves/restores prior non-zero padding
       values & ``_padding_live``, requires confirmed mask execution before counting
       ``partial_dspark_steps``, and clears affected draft rows on exception unwind.
  2. ``scheduler_priority_hook`` + ``dynamic_mixed_prefill_hook``:
     - RAM prefix-blindness fix with active ``self.connector`` (zero NVMe connector I/O).
     - P0-2a: single shared ``_prefill_finishes_in_chunk`` predicate across probing & admission;
       1 waiting 4.5K-uncached request on ``LPTT=4096`` with 0 running requests NEVER self-yields!
     - P0-2b: unified ``_context_aware_chunk_threshold`` + ``_spark_context_aware_chunk_threshold``
       across ``SparkSchedulerMixin`` & ``Scheduler`` (waiting == running == 2048 at ``c_dec=3``).
     - P0-3: continuous ``_inflight_prefills`` KV reservation membership (never drops to 0 or
       admits 2 against cap 1) + explicit ``max_parallel_prefills=1`` when ``prefill_yield=True``.
     - P1: zero ``Request.__lt__`` mutation + valid heap root restoration after cache eviction.
     - P0-7 / #366: proactive ``SPARK_UMA_ADMISSION_FLOOR_MIB=1536`` switches ``_pause_state`` to
       ``PAUSED_NEW`` during ``schedule()`` when ``MemAvailable < 1536 MiB`` and active requests
       are running, restoring ``UNPAUSED`` on exit (never livelocking ``running=0``).
     - CPU 8-thread spin cap (``OMP_NUM_THREADS=1``, ``PASSIVE``, ``GOMP_SPINCOUNT=0``, interop=1).
  3. ``copy_drafter_dual_window_hook``:
     - P0-1a: ``id(tensor)`` registry never invokes multi-element tensor ``==`` ambiguity.
     - P0-1b: reverse ``cummin`` + single ``scatter_`` populates 100% of 4-way buckets (verified
       bit-for-bit against ``DualWindowHeadIndex`` on 40K tokens / 8,174 anchors when ``torch``
       is available!).
     - P0-1c: negative ``idx_mapping`` slot ``-1`` clamped & masked cleanly without ``IndexError``.
     - P0-1d / P0-7: ``SPARK_COPY_DRAFTER_DUAL_WINDOW`` defaults off (``0``); unpopulated / ``<16K``
       slots are never prematurely marked indexed; CPU-only TileLang ``AttributeError`` safe;
       zero eager ``torch`` import at module load.
  4. ``scripts/api_gateway_v062.py``:
     - P0-5: ``response.read1(65536)`` delivers chunked SSE event 1 BEFORE upstream generates event 2.
     - P2: same-port ``UPSTREAM_PORT == GATEWAY_PORT`` raises clean ``ValueError`` (set union fix).
     - Split-lane ``12/4/2/1`` semaphore isolation + named->int priority mapping.
"""

from __future__ import annotations

import heapq
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = ROOT / "patches"
SCRIPTS_DIR = ROOT / "scripts"
for _p in (str(PATCHES_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import api_gateway_v062  # noqa: E402
import spark_ds41_trellismx.copy_drafter_dual_window_hook as dw_mod  # noqa: E402
from spark_ds41_trellismx.copy_drafter_dual_window_hook import (  # noqa: E402
    DENSE_SCAN_LIMIT,
    DualWindowCopyConfig,
    DualWindowHeadIndex,
    HEAD_WINDOW_TOKENS,
    _DualWindowGpuTable,
    _eligible_slots_for_eager_head_index,
    _lookup_gpu_table,
    _register_gpu_table,
    compute_head_limit,
    install_copy_drafter_dual_window_hook,
    reset_copy_drafter_dual_window_stats,
    unpack_copy_score,
)
from spark_ds41_trellismx.copy_first_hook import (  # noqa: E402
    classify_copy_first_requests,
    get_copy_first_stats,
    install_copy_first_hook,
    reset_copy_first_stats,
)
from spark_ds41_trellismx.dynamic_mixed_prefill_hook import (  # noqa: E402
    DynamicMixedPrefillConfig,
    compute_dynamic_mixed_chunk_threshold,
    install_dynamic_mixed_prefill_hook,
)
from spark_ds41_trellismx.scheduler_priority_hook import (  # noqa: E402
    SchedulerPriorityConfig,
    apply_priority_aging_to_queue,
    compute_aged_priority,
    get_ram_cached_tokens,
    get_scheduler_priority_stats,
    install_cpu_thread_cap_hook,
    install_scheduler_priority_hook,
    reorder_waiting_intra_priority_by_cache,
    reset_scheduler_priority_stats,
)


class _Fake2DTensor:
    def __init__(self, rows: int, cols: int, init: float = 1.0) -> None:
        self.data = [[init] * cols for _ in range(rows)]

    def __getitem__(self, key):
        if isinstance(key, int):
            return _FakeRowView([self.data[key]])
        if isinstance(key, slice):
            return _FakeRowView(self.data[key])
        raise TypeError(f"Unsupported key {key!r}")


class _FakeRowView:
    def __init__(self, rows: list[list[float]]) -> None:
        self._rows = rows

    def fill_(self, val: float) -> None:
        for row in self._rows:
            for idx in range(len(row)):
                row[idx] = val

    def zero_(self) -> None:
        self.fill_(0.0)


class _Fake1DTensor:
    def __init__(self, values: list[int]) -> None:
        self.data = list(values)
        self.dtype = int

    def __getitem__(self, sl: slice):
        return _Fake1DSlice(self.data, sl)


class _Fake1DSlice:
    def __init__(self, buf: list[int], sl: slice) -> None:
        self._buf = buf
        self._sl = sl

    def fill_(self, val: int) -> None:
        start, stop, step = self._sl.indices(len(self._buf))
        for i in range(start, stop, step):
            self._buf[i] = int(val)


class TestV062CopyFirst(unittest.TestCase):
    def setUp(self) -> None:
        reset_copy_first_stats()

    def test_p0_orig_propose_exception_during_stream_capture_called_once(self) -> None:
        call_count = 0

        class BoomSpec:
            def __init__(self) -> None:
                self.speculative_config = types.SimpleNamespace(copy_drafts=object())
                self.num_speculative_steps = 5

            def propose(self, input_batch, num_speculative_tokens=None):
                nonlocal call_count
                call_count += 1
                raise RuntimeError("synthetic capture failure")

        self.assertTrue(install_copy_first_hook(BoomSpec))
        spec = BoomSpec()
        batch = types.SimpleNamespace(
            has_prefill=False, num_reqs=2, num_scheduled_tokens=[12, 12]
        )
        with mock.patch(
            "spark_ds41_trellismx.copy_first_hook._is_cuda_stream_capturing",
            return_value=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic capture failure"):
                spec.propose(batch, num_speculative_tokens=5)
        self.assertEqual(call_count, 1)

    def test_partial_batch_default_off_and_exact_restoration_when_opted_in(self) -> None:
        batch = types.SimpleNamespace(
            has_prefill=False,
            num_reqs=4,
            num_scheduled_tokens=[6, 15, 4, 22],
        )
        mode, copy_reqs, active_reqs = classify_copy_first_requests(batch, 5, 5)
        self.assertEqual(mode, "partial")
        self.assertEqual(copy_reqs, (1, 3))
        self.assertEqual(active_reqs, (0, 2))

        observed_padding: list[int] = []
        # Include pre-existing non-zero values (e.g. sentinel 7 in row 1, tail pad 1 at [20:25])
        initial_pad = [0] * 5 + [7, 0, 7, 0, 7] + [0] * 5 + [0] * 5 + [1] * 5

        class PartialSpec:
            def __init__(self) -> None:
                self.speculative_config = types.SimpleNamespace(copy_drafts=object())
                self.num_speculative_steps = 5
                self.step_query_per_req = 5
                self._is_padding = _Fake1DTensor(initial_pad)
                self._padding_live = 20
                self.draft_tokens = _Fake2DTensor(4, 5, init=99)
                self.draft_token_confidence_probs = _Fake2DTensor(4, 5, init=0.75)

            def propose(self, input_batch, num_speculative_tokens=None):
                observed_padding.clear()
                observed_padding.extend(self._is_padding.data)
                return self.draft_tokens[: input_batch.num_reqs]

        self.assertTrue(install_copy_first_hook(PartialSpec))
        spec = PartialSpec()

        # Default (SPARK_COPY_FIRST_PARTIAL unset -> 0): runs full DSpark without masking
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_COPY_FIRST_PARTIAL", None)
            spec.propose(batch, num_speculative_tokens=5)
        self.assertEqual(observed_padding, initial_pad)
        self.assertEqual(get_copy_first_stats().partial_dspark_steps, 0)
        self.assertEqual(get_copy_first_stats().full_dspark_steps, 1)

        # Opt-in SPARK_COPY_FIRST_PARTIAL=1: masks rows 1 & 3 and restores EXACT prior values + _padding_live!
        with mock.patch.dict(os.environ, {"SPARK_COPY_FIRST_PARTIAL": "1"}, clear=False):
            spec.propose(batch, num_speculative_tokens=5)
        self.assertEqual(observed_padding[0:5], [0] * 5)
        self.assertEqual(observed_padding[5:10], [1] * 5)
        self.assertEqual(observed_padding[10:15], [0] * 5)
        self.assertEqual(observed_padding[15:20], [1] * 5)
        self.assertEqual(observed_padding[20:25], [1] * 5)
        # Exact restoration of [7, 0, 7, 0, 7] and tail [1]*5 and _padding_live == 20!
        self.assertEqual(spec._is_padding.data, initial_pad)
        self.assertEqual(spec._padding_live, 20)
        self.assertEqual(spec.draft_tokens.data[0], [99] * 5)
        self.assertEqual(spec.draft_tokens.data[1], [-1] * 5)
        self.assertEqual(spec.draft_tokens.data[3], [-1] * 5)
        self.assertEqual(get_copy_first_stats().partial_dspark_steps, 1)
        self.assertEqual(get_copy_first_stats().masked_copy_reqs, 2)

    def test_partial_batch_exception_clears_affected_drafts_and_unexecuted_hook_not_counted(self) -> None:
        batch = types.SimpleNamespace(
            has_prefill=False, num_reqs=2, num_scheduled_tokens=[12, 5]
        )

        # Case A: tilelang_inputs.padding_rows exists but propose never invokes it -> confirmed=False!
        fake_ti = types.ModuleType("spark_ds41.sampling.tilelang_inputs")
        fake_ti.padding_rows = lambda is_p, live, clear_upto: None  # type: ignore[attr-defined]
        fake_pkg = types.ModuleType("spark_ds41")
        fake_samp = types.ModuleType("spark_ds41.sampling")
        fake_samp.tilelang_inputs = fake_ti  # type: ignore[attr-defined]

        class UncalledPaddingSpec:
            def __init__(self) -> None:
                self.speculative_config = types.SimpleNamespace(copy_drafts=object())
                self.num_speculative_steps = 5
                self.step_query_per_req = 5
                self._is_padding = _Fake1DTensor([0] * 10)
                self._padding_live = 10
                self.draft_tokens = _Fake2DTensor(2, 5, init=42)
                self.draft_token_confidence_probs = _Fake2DTensor(2, 5, init=0.8)

            def propose(self, input_batch, num_speculative_tokens=None):
                # Does NOT call tilelang_inputs.padding_rows!
                return self.draft_tokens[:2]

        with mock.patch.dict(
            sys.modules,
            {
                "spark_ds41": fake_pkg,
                "spark_ds41.sampling": fake_samp,
                "spark_ds41.sampling.tilelang_inputs": fake_ti,
            },
        ), mock.patch.dict(os.environ, {"SPARK_COPY_FIRST_PARTIAL": "1"}, clear=False):
            self.assertTrue(install_copy_first_hook(UncalledPaddingSpec))
            sp1 = UncalledPaddingSpec()
            sp1.propose(batch, num_speculative_tokens=5)
            self.assertEqual(sp1._padding_live, 10)
            self.assertEqual(get_copy_first_stats().partial_dspark_steps, 0)
            self.assertEqual(get_copy_first_stats().full_dspark_steps, 1)

        # Case B: exception AFTER `_wrapped_padding_rows` executes still restores `_padding_live` (never leaves -1)
        #         AND clears copy_reqs draft rows!
        def _real_padding_cb(is_p, live, clear_upto):
            for idx in range(min(live, len(is_p.data))):
                is_p.data[idx] = 0
            for idx in range(live, min(clear_upto, len(is_p.data))):
                is_p.data[idx] = 1

        fake_ti2 = types.ModuleType("spark_ds41.sampling.tilelang_inputs")
        fake_ti2.padding_rows = _real_padding_cb  # type: ignore[attr-defined]
        fake_samp2 = types.ModuleType("spark_ds41.sampling")
        fake_samp2.tilelang_inputs = fake_ti2  # type: ignore[attr-defined]

        class FailingPartialSpec:
            def __init__(self) -> None:
                self.speculative_config = types.SimpleNamespace(copy_drafts=object())
                self.num_speculative_steps = 5
                self.step_query_per_req = 5
                self._is_padding = _Fake1DTensor([0] * 10 + [1] * 5)
                self._padding_live = 10
                self.draft_tokens = _Fake2DTensor(2, 5, init=77)
                self.draft_token_confidence_probs = _Fake2DTensor(2, 5, init=0.9)

            def propose(self, input_batch, num_speculative_tokens=None):
                fake_ti2.padding_rows(self._is_padding, 10, 15)
                # Crash BEFORE setting self._padding_live = 10 (leaving it at -1 unless finally restores!)
                raise RuntimeError("mid-forward error")

        with mock.patch.dict(
            sys.modules,
            {
                "spark_ds41": fake_pkg,
                "spark_ds41.sampling": fake_samp2,
                "spark_ds41.sampling.tilelang_inputs": fake_ti2,
            },
        ), mock.patch.dict(os.environ, {"SPARK_COPY_FIRST_PARTIAL": "1"}, clear=False):
            self.assertTrue(install_copy_first_hook(FailingPartialSpec))
            sp2 = FailingPartialSpec()
            with self.assertRaisesRegex(RuntimeError, "mid-forward error"):
                sp2.propose(batch, num_speculative_tokens=5)
            self.assertEqual(sp2._padding_live, 10, "Original _padding_live must be restored on exception!")
            self.assertEqual(sp2._is_padding.data, [0] * 10 + [1] * 5)
            self.assertEqual(sp2.draft_tokens.data[0], [-1] * 5)
            self.assertEqual(sp2.draft_token_confidence_probs.data[0], [0.0] * 5)
            self.assertEqual(sp2.draft_tokens.data[1], [77] * 5)


class _FakeReq:
    def __init__(
        self,
        request_id: str,
        num_tokens: int,
        *,
        priority: int = 0,
        arrival_time: float = 0.0,
        num_computed_tokens: int = 0,
        is_prefill_chunk: bool = False,
        status_name: str = "WAITING",
    ) -> None:
        self.request_id = request_id
        self.num_tokens = num_tokens
        self.priority = priority
        self.arrival_time = arrival_time
        self.num_computed_tokens = num_computed_tokens
        self.is_prefill_chunk = is_prefill_chunk
        self.status = types.SimpleNamespace(name=status_name)
        self.num_output_placeholders = 0
        self.num_stale_output_tokens = 0
        self.drop_stale_output = False
        self.next_decode_eligible_step = 0

    def __lt__(self, other: "_FakeReq") -> bool:
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.arrival_time < other.arrival_time


class _FakePriorityQueue:
    def __init__(self, reqs: list[_FakeReq] | None = None) -> None:
        self._heap: list[_FakeReq] = []
        self.tally: int = 0
        for r in reqs or ():
            self.add_request(r)

    def add_request(self, req: _FakeReq) -> None:
        heapq.heappush(self._heap, req)
        self.tally += 1

    def pop_request(self) -> _FakeReq:
        req = heapq.heappop(self._heap)
        self.tally -= 1
        return req

    def remove_request(self, req: _FakeReq) -> None:
        self._heap.remove(req)
        heapq.heapify(self._heap)
        self.tally -= 1

    def peek_request(self) -> _FakeReq:
        return self._heap[0]

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self):
        return iter(sorted(self._heap))


class TestV062SchedulerPriorityHook(unittest.TestCase):
    def setUp(self) -> None:
        reset_scheduler_priority_stats()

    def test_p0_2_no_self_yield_and_ram_prefix_blindness_fix_and_p0_3_continuous_reservation(self) -> None:
        connector_calls = 0

        class PoisonConnector:
            def get_num_new_matched_tokens(self, *args, **kwargs):
                nonlocal connector_calls
                connector_calls += 1
                raise AssertionError("connector must NEVER be touched during RAM prefix lookup")

        ram_hits = {"chat-87k-4500rem": 82900, "chat-87k-3500rem": 83900, "router-1.5k": 0}

        class FakeKVMgr:
            boundary_checkpoints = None

            def get_computed_blocks(self, req: _FakeReq):
                return ([], ram_hits.get(req.request_id, 0))

        class FakeScheduler:
            def __init__(self) -> None:
                self.connector = PoisonConnector()
                self.kv_cache_manager = FakeKVMgr()
                self.policy = types.SimpleNamespace(name="PRIORITY")
                self._pause_state = types.SimpleNamespace(name="UNPAUSED")
                self._prefill_segments_cfg = types.SimpleNamespace(
                    enabled=True, min_tokens=2048, max_interleave_steps=1
                )
                self.prefill_yield = True
                self.max_parallel_prefills = 0  # Simulates U/mixin.py:153 None -> 0 fallback!
                self.max_num_running_reqs = 10
                self.max_num_active_reqs = 10
                self.num_waiting_for_streaming_input = 0
                self.current_step = 0
                self.running: list[_FakeReq] = []
                self.skipped_waiting: list[_FakeReq] = []
                self.kv_holding_waiting: list[_FakeReq] = []
                self.waiting = _FakePriorityQueue()
                self.requests: dict[str, _FakeReq] = {}
                self._paused_prefill = None
                self._inflight_prefills: set[_FakeReq] = set()

            def _spark_init_scheduler(self) -> None:
                pass

            def _prefill_segments_enabled(self) -> bool:
                return True

            def _needs_no_more_steps(self, _req: _FakeReq) -> bool:
                return False

            def _ec_transfer_pending(self, _req: _FakeReq, _n: int) -> bool:
                return False

            def _prefill_finishes_in_chunk(
                self, computed: int, num_tokens: int, _num_dec: int = 0
            ) -> bool:
                # LPTT = 4096 single-set threshold
                return (num_tokens - computed) <= 4096

            def _spark_has_runnable_non_paused(self, _paused) -> bool:
                return False

            def _spark_has_long_prefill_candidate(self) -> bool:
                return False

            def _spark_has_waiting_short_for_segments(self) -> bool:
                return False

            def _short_prefill_waiting(
                self, _now: float, scan: int = 16, num_runnable_decodes: int = 0
            ) -> bool:
                return False

            def _spark_begin_prefill_segment_step(self, _budget: int) -> str:
                return "resume"

            def _spark_begin_step_yield(self, _lptt: int, _budget: int):
                short_w = bool(self.waiting) and self._short_prefill_waiting(1.0)
                return (1.0, False, short_w, short_w, 0)

            def schedule(self):
                return (
                    list(self.running),
                    len(self._inflight_prefills),
                    self._pause_state.name,
                )

        cfg = SchedulerPriorityConfig(enabled=True, uma_admission_floor_mib=0)
        self.assertTrue(install_scheduler_priority_hook(FakeScheduler, config=cfg))
        sched = FakeScheduler()
        sched._spark_init_scheduler()
        # P0-3: max_parallel_prefills explicitly established as 1 when prefill_yield=True!
        self.assertEqual(sched.max_parallel_prefills, 1)

        # P0-2a Repro 1: Single waiting 4,500-uncached request (87.4K - 82.9K = 4.5K > LPTT 4096), 0 running:
        # MUST NOT classify as short_waiting and MUST NOT arm yield_long!
        chat_4500 = _FakeReq("chat-87k-4500rem", 87400, priority=0, arrival_time=10.0)
        sched.waiting.add_request(chat_4500)
        sched.requests[chat_4500.request_id] = chat_4500
        self.assertEqual(get_ram_cached_tokens(sched, chat_4500), 82900)
        self.assertFalse(sched._short_prefill_waiting(1.0))
        _, _, short_w0, yield_long0, _ = sched._spark_begin_step_yield(4096, 4224)
        self.assertFalse(short_w0)
        self.assertFalse(yield_long0)
        self.assertEqual(connector_calls, 0)

        # P0-2a Repro 2: Even when a genuinely short 3,500-uncached request (<= 4096) is waiting
        # with 0 running requests, _spark_begin_step_yield MUST NOT set yield_long=True!
        sched.waiting = _FakePriorityQueue()
        chat_3500 = _FakeReq("chat-87k-3500rem", 87400, priority=0, arrival_time=10.5)
        sched.waiting.add_request(chat_3500)
        sched.requests[chat_3500.request_id] = chat_3500
        self.assertTrue(sched._short_prefill_waiting(1.0))
        _, _, short_w_idle, yield_long_idle, _ = sched._spark_begin_step_yield(4096, 4224)
        self.assertFalse(short_w_idle)
        self.assertFalse(yield_long_idle)

        # P0-3 Repro: Now compact (+10, 36.5K) IS in-flight (`len(_inflight_prefills) == 1`):
        # (a) If the only waiting request is multi-chunk `chat_4500` (>4096, blocked by max_parallel_prefills=1),
        #     compact MUST NOT dead-yield AND `_inflight_prefills` MUST keep `len == 1` continuously!
        compact_req = _FakeReq(
            "compact-36k",
            36500,
            priority=10,
            arrival_time=5.0,
            num_computed_tokens=4096,
            is_prefill_chunk=True,
            status_name="RUNNING",
        )
        sched.running = [compact_req]
        sched._inflight_prefills = {compact_req}
        sched.requests[compact_req.request_id] = compact_req
        sched.waiting = _FakePriorityQueue([chat_4500])
        _, _, _, yield_for_multichunk, _ = sched._spark_begin_step_yield(4096, 4224)
        self.assertFalse(yield_for_multichunk)
        _, inflight_visible, _ = sched.schedule()
        self.assertEqual(inflight_visible, 1, "KV reservation membership must stay continuous (1)")

        # (b) When single-chunk router (-10, 1.5K < 2048) arrives, BOTH segment interleave AND chunk yield fire,
        #     while `_inflight_prefills` STILL remains 1!
        router_req = _FakeReq("router-1.5k", 1500, priority=-10, arrival_time=11.0)
        sched.requests[router_req.request_id] = router_req
        sched.waiting.add_request(router_req)
        sched._paused_prefill = types.SimpleNamespace(
            req_id="compact-36k", interleaved_steps=1
        )
        self.assertEqual(sched._spark_begin_prefill_segment_step(4224), "interleave")
        sched._paused_prefill = None
        _, _, short_w_r, yield_long_r, _ = sched._spark_begin_step_yield(4096, 4224)
        self.assertTrue(short_w_r)
        self.assertTrue(yield_long_r)
        _, inflight_visible_r, _ = sched.schedule()
        self.assertEqual(inflight_visible_r, 1)

    def test_lab_382_force_start_priority_defer_and_solo_background_segmentation(self) -> None:
        """Reproduces both #382 live GB10 silicon priority-preemption regressions:
        1. `force_start=True` with 1 active decode + running `compact (+10)` + waiting `chat (0, 2.5K uncached)`:
           running `compact (+10)` defers in `_spark_plan_prefill_segment` even under `force_start=True` so
           waiting `chat (0)` immediately takes the forced-start segment slot, WITHOUT starving `compact (+10)`
           when `waiting` is empty!
        2. Solo `compact (+10)` starting Chunk 0 at `c_dec=0` returns `True` from
           `_spark_has_concurrent_work_for_segments` (so Chunk 0 is segmented across `[2..38]`),
           while solo foreground `chat (0)` returns `False` (preserving unsegmented 6,450+ tok/s cold prefill).
        """
        ram_hits = {"chat-66k-2505rem": 63744}

        class SegmentSimScheduler:
            def __init__(self) -> None:
                self.connector = object()
                self.kv_cache_manager = types.SimpleNamespace(
                    boundary_checkpoints=None,
                    get_computed_blocks=lambda req: ([], ram_hits.get(req.request_id, 0)),
                )
                self.policy = types.SimpleNamespace(name="PRIORITY")
                self._pause_state = types.SimpleNamespace(name="UNPAUSED")
                self._prefill_segments_cfg = types.SimpleNamespace(
                    enabled=True, min_tokens=2048, max_interleave_steps=1
                )
                self.prefill_yield = True
                self.max_parallel_prefills = 1
                self.max_num_running_reqs = 10
                self.max_num_active_reqs = 10
                self.num_waiting_for_streaming_input = 0
                self.current_step = 0
                self.running: list[_FakeReq] = []
                self.skipped_waiting: list[_FakeReq] = []
                self.kv_holding_waiting: list[_FakeReq] = []
                self.waiting = _FakePriorityQueue()
                self.requests: dict[str, _FakeReq] = {}
                self._paused_prefill = None
                self._inflight_prefills: set[_FakeReq] = set()

            def _prefill_segments_enabled(self) -> bool:
                return True

            def _needs_no_more_steps(self, _req: _FakeReq) -> bool:
                return False

            def _ec_transfer_pending(self, _req: _FakeReq, _n: int) -> bool:
                return False

            def _prefill_finishes_in_chunk(
                self, computed: int, num_tokens: int, num_dec: int = 0
            ) -> bool:
                thr = 4096 if num_dec > 0 else 8192
                return (num_tokens - computed) <= thr

            def _spark_has_concurrent_work_for_segments(
                self,
                request: _FakeReq,
                *,
                has_other_scheduled: bool,
                num_runnable_decodes: int,
            ) -> bool:
                if has_other_scheduled or num_runnable_decodes > 0:
                    return True
                return any(o.request_id != request.request_id for o in self.running) or bool(
                    self.waiting
                )

            def _spark_plan_prefill_segment(
                self,
                request: _FakeReq,
                num_computed_tokens: int,
                num_new_tokens: int,
                *,
                is_prefill: bool,
                has_other_scheduled: bool,
                num_runnable_decodes: int,
                force_start: bool,
                seg_mode: str,
            ):
                del num_computed_tokens
                if seg_mode == "disabled" or not is_prefill or num_new_tokens < 2048:
                    return ("normal", False, ())
                if seg_mode == "normal" and not self._spark_has_concurrent_work_for_segments(
                    request,
                    has_other_scheduled=has_other_scheduled,
                    num_runnable_decodes=num_runnable_decodes,
                ):
                    return ("normal", False, ())
                segs = ((0, 2), (2, 4))
                if has_other_scheduled or (not force_start and num_runnable_decodes > 0):
                    return ("defer", False, segs)
                return ("start", False, segs)

        cfg = SchedulerPriorityConfig(enabled=True, uma_admission_floor_mib=0)
        self.assertTrue(install_scheduler_priority_hook(SegmentSimScheduler, config=cfg))
        s = SegmentSimScheduler()

        # Issue #2: Solo Chunk 0 at c_dec=0 (empty running & waiting):
        solo_compact = _FakeReq("solo-compact", 30000, priority=10)
        solo_chat = _FakeReq("solo-chat", 30000, priority=0)
        # Background compact (+10) segments Chunk 0 ("start") so arriving router (-10) preempts in ~60 ms!
        self.assertTrue(
            s._spark_has_concurrent_work_for_segments(
                solo_compact, has_other_scheduled=False, num_runnable_decodes=0
            )
        )
        self.assertEqual(
            s._spark_plan_prefill_segment(
                solo_compact,
                0,
                8192,
                is_prefill=True,
                has_other_scheduled=False,
                num_runnable_decodes=0,
                force_start=False,
                seg_mode="normal",
            )[0],
            "start",
        )
        # Foreground chat (0) solo stays unsegmented ("normal") for full 6,450+ tok/s speed!
        self.assertFalse(
            s._spark_has_concurrent_work_for_segments(
                solo_chat, has_other_scheduled=False, num_runnable_decodes=0
            )
        )
        self.assertEqual(
            s._spark_plan_prefill_segment(
                solo_chat,
                0,
                8192,
                is_prefill=True,
                has_other_scheduled=False,
                num_runnable_decodes=0,
                force_start=False,
                seg_mode="normal",
            )[0],
            "normal",
        )

        # Issue #1: Active decode D0 (prio=0) + running compact (+10) + waiting chat (0, 2,505 uncached) on force_start=True!
        dec_req = _FakeReq("dec-0", 1000, priority=0, num_computed_tokens=1000, is_prefill_chunk=False, status_name="RUNNING")
        compact_run = _FakeReq("compact-30k", 30000, priority=10, num_computed_tokens=8192, is_prefill_chunk=True, status_name="RUNNING")
        chat_wait = _FakeReq("chat-66k-2505rem", 66249, priority=0, arrival_time=12.0)
        s.running = [dec_req, compact_run]
        s._inflight_prefills = {compact_run}
        s.requests = {
            dec_req.request_id: dec_req,
            compact_run.request_id: compact_run,
            chat_wait.request_id: chat_wait,
        }
        s.waiting.add_request(chat_wait)

        # Even with force_start=True, running compact (+10) MUST defer so waiting chat (0) takes the slot!
        act_compact, _, _ = s._spark_plan_prefill_segment(
            compact_run,
            8192,
            4096,
            is_prefill=True,
            has_other_scheduled=False,
            num_runnable_decodes=1,
            force_start=True,
            seg_mode="normal",
        )
        self.assertEqual(act_compact, "defer")

        # Waiting chat (0, not yet in self.running) immediately gets "start" under force_start=True!
        act_chat, _, _ = s._spark_plan_prefill_segment(
            chat_wait,
            63744,
            2505,
            is_prefill=True,
            has_other_scheduled=False,
            num_runnable_decodes=1,
            force_start=True,
            seg_mode="normal",
        )
        self.assertEqual(act_chat, "start")

        # Starvation guard: once waiting is empty (only dec-0 + compact-30k in running),
        # force_start=True MUST allow compact-30k to "start" (zero starvation under decode)!
        s.waiting.pop_request()
        act_compact_no_wait, _, _ = s._spark_plan_prefill_segment(
            compact_run,
            8192,
            4096,
            is_prefill=True,
            has_other_scheduled=False,
            num_runnable_decodes=1,
            force_start=True,
            seg_mode="normal",
        )
        self.assertEqual(act_compact_no_wait, "start")

    def test_lab_386_aligned_boundary_straddling_priority_preemption_and_invariants(self) -> None:
        """Verifies #386 boundary-straddling priority preemption under `align_prefill_chunks=True`,
        `prefix_replay_tokens=128`, and `max_parallel_prefills=1`:
        1. `Case D` (`c_dec=0`, `19,456` cached -> `19,328` post-replay -> room `5,248`, `5,133` uncached ->
           `5,261 > 5,248` by 13 tok) preempts `cmp (+10)` immediately and runs both chunks (5,248 + 13)
           to completion while keeping `cmp (+10)` continuously in `_inflight_prefills` (P0-3 KV reservation).
        2. `c_dec=1` (`79,360` cached -> room `2,688`, `4,978` uncached `prio=0` chat) preempts `cmp (+10)`
           on the very next forced-start step and finishes all chunks ahead of `cmp (+10)`.
        3. Equal/lower-priority multi-chunk requests NEVER bypass `max_parallel_prefills=1` (including
           behind a skipped head request), `_paused_prefill` mid-carry NEVER starts a 2nd multi-chunk prefill,
           exact `8192`-multiple prefix hits honor `128` CED replay, and KV-full (`prefill_kv_stopped=True`)
           backs off cleanly for 1 chunk without 0-token deadlock or livelock.
        """

        class AlignedUpstreamSimScheduler:
            def __init__(self) -> None:
                self.policy = types.SimpleNamespace(name="PRIORITY")
                self.prefill_yield = True
                self.prefill_yield_limit_s = 10.0
                self.max_parallel_prefills = 1
                self.max_num_running_reqs = 10
                self.max_num_active_reqs = 10
                self.num_waiting_for_streaming_input = 0
                self.prefix_replay_tokens = 128
                self._pause_state = types.SimpleNamespace(name="UNPAUSED")
                self._prefill_segments_cfg = types.SimpleNamespace(
                    min_tokens=2048,
                    max_interleave_steps=1,
                )
                self.scheduler_config = types.SimpleNamespace(
                    align_prefill_chunks=True,
                    long_prefill_token_threshold=8192,
                )
                self._paused_prefill = None
                self._prefill_segment_defer_steps = 0
                self._prefill_yield_since: dict[str, float] = {}
                self.prefill_kv_stopped = False
                self.current_step = 0
                self.running: list[_FakeReq] = []
                self.waiting = _FakePriorityQueue()
                self.skipped_waiting: list[_FakeReq] = []
                self.kv_holding_waiting: list[_FakeReq] = []
                self.async_kv_waiting = _FakePriorityQueue()
                self._inflight_prefills: set[_FakeReq] = set()
                self.requests: dict[str, _FakeReq] = {}
                self.cache_hits: dict[str, int] = {}
                self.kv_fail_ids: set[str] = set()
                self.async_skip_ids: set[str] = set()
                self.kv_cache_manager = types.SimpleNamespace(
                    boundary_checkpoints=None,
                    coordinator=types.SimpleNamespace(prefix_replay_tokens=0),
                    get_computed_blocks=lambda req: (
                        [],
                        self.cache_hits.get(req.request_id, 0),
                    ),
                )

            def _needs_no_more_steps(self, _req: _FakeReq) -> bool:
                return False

            def _ec_transfer_pending(self, _req: _FakeReq, _n: int) -> bool:
                return False

            def _prefill_segments_enabled(self) -> bool:
                return True

            def _chunk_threshold(self, num_runnable_decodes: int) -> int:
                return 4096 if num_runnable_decodes >= 1 else 8192

            def _aligned_prefill_chunk(
                self,
                num_computed_tokens: int,
                remaining: int,
                num_runnable_decodes: int = 0,
            ) -> int:
                thr = self._chunk_threshold(num_runnable_decodes)
                room = thr - (num_computed_tokens % thr)
                return min(remaining, room)

            def _prefill_finishes_in_chunk(
                self,
                num_computed_tokens: int,
                num_tokens: int,
                num_runnable_decodes: int = 0,
            ) -> bool:
                rem = num_tokens - num_computed_tokens
                if rem <= 0:
                    return True
                return (
                    self._aligned_prefill_chunk(
                        num_computed_tokens, rem, num_runnable_decodes
                    )
                    >= rem
                )

            def _spark_has_waiting_short_for_segments(self) -> bool:
                return False

            def _spark_has_long_prefill_candidate(self) -> bool:
                return True

            def _short_prefill_waiting(
                self, now: float, scan: int = 16, num_runnable_decodes: int = 0
            ) -> bool:
                return False

            def _spark_should_force_start_prefill_segment(self, seg_mode: str) -> bool:
                if seg_mode != "normal":
                    return False
                if self._spark_has_waiting_short_for_segments():
                    return False
                return (
                    self._prefill_segment_defer_steps
                    >= self._prefill_segments_cfg.max_interleave_steps
                    and self._spark_has_long_prefill_candidate()
                )

            def _spark_has_concurrent_work_for_segments(
                self,
                request: _FakeReq,
                *,
                has_other_scheduled: bool,
                num_runnable_decodes: int,
            ) -> bool:
                if has_other_scheduled or num_runnable_decodes > 0:
                    return True
                if any(r.request_id != request.request_id for r in self.running):
                    return True
                return len(self.waiting) > 0

            def _spark_begin_prefill_segment_step(self, _budget: int) -> str:
                return "resume" if self._paused_prefill is not None else "normal"

            def _spark_plan_prefill_segment(
                self,
                request: _FakeReq,
                num_computed_tokens: int,
                num_new_tokens: int,
                *,
                is_prefill: bool,
                has_other_scheduled: bool,
                num_runnable_decodes: int,
                force_start: bool,
                seg_mode: str,
            ):
                if seg_mode == "disabled" or not is_prefill:
                    return ("normal", False, ())
                if num_new_tokens < self._prefill_segments_cfg.min_tokens:
                    return ("normal", False, ())
                if seg_mode == "normal" and not self._spark_has_concurrent_work_for_segments(
                    request,
                    has_other_scheduled=has_other_scheduled,
                    num_runnable_decodes=num_runnable_decodes,
                ):
                    return ("normal", False, ())
                segs = ((0, 20), (20, 40))
                if seg_mode == "interleave":
                    return ("defer", False, segs)
                if has_other_scheduled or (
                    not force_start
                    and num_runnable_decodes > 0
                    and self._prefill_segment_defer_steps
                    < self._prefill_segments_cfg.max_interleave_steps
                ):
                    return ("defer", False, segs)
                return ("start", False, segs)

            def _spark_begin_step_yield(self, _lptt: int, _budget: int):
                num_dec = sum(1 for r in self.running if not r.is_prefill_chunk)
                short_w = bool(self.waiting) and self._short_prefill_waiting(
                    0.0, num_runnable_decodes=num_dec
                )
                return (1.0, False, short_w, short_w, num_dec)

            def schedule(self):
                seg_mode = self._spark_begin_prefill_segment_step(8320)
                if seg_mode == "resume":
                    p = self._paused_prefill
                    req = self.requests[p.req_id]
                    req.num_computed_tokens += p.chunk_tokens
                    self._paused_prefill = None
                    if req.num_computed_tokens >= req.num_tokens:
                        req.is_prefill_chunk = False
                        self._inflight_prefills.discard(req)
                    return types.SimpleNamespace(
                        num_scheduled_tokens={req.request_id: p.chunk_tokens},
                        scheduled_new_reqs=[],
                        finished_req_ids=set(),
                        preempted_req_ids=set(),
                        prefill_layer_segment=(20, 40),
                    )

                _, interleave_due, short_waiting, yield_long, num_dec = (
                    self._spark_begin_step_yield(8192, 8320)
                )
                force_start = self._spark_should_force_start_prefill_segment(seg_mode)
                num_scheduled_tokens: dict[str, int] = {}
                scheduled_new_reqs: list[_FakeReq] = []
                deferred_long: list[_FakeReq] = []
                seg_started = False
                seg_deferred_long = False
                seg_slice = None
                admitted_short = False

                def _run_running() -> None:
                    nonlocal seg_started, seg_deferred_long, seg_slice
                    for r in list(self.running):
                        if r.request_id in num_scheduled_tokens:
                            continue
                        if force_start and not r.is_prefill_chunk:
                            continue
                        if (
                            yield_long
                            and not force_start
                            and r.is_prefill_chunk
                            and r not in deferred_long
                            and not self._prefill_finishes_in_chunk(
                                r.num_computed_tokens, r.num_tokens, num_dec
                            )
                        ):
                            deferred_long.append(r)
                            continue
                        if not r.is_prefill_chunk:
                            num_scheduled_tokens[r.request_id] = 1
                            continue
                        rem = r.num_tokens - r.num_computed_tokens
                        n_new = self._aligned_prefill_chunk(
                            r.num_computed_tokens, rem, num_dec
                        )
                        act, _, segs = self._spark_plan_prefill_segment(
                            r,
                            r.num_computed_tokens,
                            n_new,
                            is_prefill=True,
                            has_other_scheduled=bool(num_scheduled_tokens),
                            num_runnable_decodes=num_dec,
                            force_start=force_start,
                            seg_mode=seg_mode,
                        )
                        if act == "defer":
                            seg_deferred_long = True
                            continue
                        num_scheduled_tokens[r.request_id] = n_new
                        if act == "start":
                            self._paused_prefill = types.SimpleNamespace(
                                req_id=r.request_id,
                                chunk_tokens=n_new,
                                interleaved_steps=0,
                            )
                            self._prefill_segment_defer_steps = 0
                            self._inflight_prefills.add(r)
                            seg_started = True
                            seg_slice = segs[0]
                            break
                        r.num_computed_tokens += n_new
                        if r.num_computed_tokens >= r.num_tokens:
                            r.is_prefill_chunk = False
                            self._inflight_prefills.discard(r)

                _run_running()

                stopped_on_kv = False
                skipped_w: list[_FakeReq] = []
                while self.waiting and not seg_started:
                    w = self.waiting.peek_request()
                    hit = self.cache_hits.get(w.request_id, 0)
                    coord_rep = int(
                        getattr(self.kv_cache_manager.coordinator, "prefix_replay_tokens", 0)
                        or 0
                    )
                    unrewound = max(0, self.prefix_replay_tokens - coord_rep)
                    comp = max(0, hit - unrewound) if hit > 0 else 0
                    is_short = self._prefill_finishes_in_chunk(comp, w.num_tokens, num_dec)
                    # Upstream Gate A (`U/scheduler.py:1695`)
                    if (
                        self.max_parallel_prefills > 0
                        and not is_short
                        and len(self._inflight_prefills) >= self.max_parallel_prefills
                    ):
                        skipped_w.append(self.waiting.pop_request())
                        continue
                    # Upstream Gate B (`U/scheduler.py:1702`)
                    if yield_long and not force_start and not is_short:
                        skipped_w.append(self.waiting.pop_request())
                        continue
                    rem = w.num_tokens - comp
                    n_new = self._aligned_prefill_chunk(comp, rem, num_dec)
                    is_async = w.request_id in self.async_skip_ids
                    act, _, segs = self._spark_plan_prefill_segment(
                        w,
                        comp,
                        n_new,
                        is_prefill=(not is_async and n_new > 1),
                        has_other_scheduled=bool(num_scheduled_tokens),
                        num_runnable_decodes=num_dec,
                        force_start=force_start,
                        seg_mode=seg_mode,
                    )
                    if act == "defer":
                        seg_deferred_long = True
                        skipped_w.append(self.waiting.pop_request())
                        continue
                    if w.request_id in self.kv_fail_ids:
                        stopped_on_kv = True
                        break
                    if is_async:
                        skipped_w.append(self.waiting.pop_request())
                        continue
                    self.waiting.pop_request()
                    w.status = types.SimpleNamespace(name="RUNNING")
                    w.num_computed_tokens = comp
                    self.running.append(w)
                    scheduled_new_reqs.append(w)
                    admitted_short = admitted_short or yield_long
                    num_scheduled_tokens[w.request_id] = n_new
                    if comp + n_new < w.num_tokens:
                        w.is_prefill_chunk = True
                        self._inflight_prefills.add(w)
                    if act == "start":
                        self._paused_prefill = types.SimpleNamespace(
                            req_id=w.request_id,
                            chunk_tokens=n_new,
                            interleaved_steps=0,
                        )
                        self._prefill_segment_defer_steps = 0
                        w.is_prefill_chunk = True
                        self._inflight_prefills.add(w)
                        seg_started = True
                        seg_slice = segs[0]
                        break
                    w.num_computed_tokens += n_new
                    if w.num_computed_tokens >= w.num_tokens:
                        w.is_prefill_chunk = False
                        self._inflight_prefills.discard(w)

                for item in reversed(skipped_w):
                    self.waiting.add_request(item)
                self.prefill_kv_stopped = stopped_on_kv

                if force_start and not seg_started and not num_scheduled_tokens:
                    self._prefill_segment_defer_steps = 0
                    force_start = False
                    _run_running()

                if (
                    deferred_long
                    and not seg_started
                    and not interleave_due
                    and not admitted_short
                ):
                    yield_long = False
                    _run_running()

                if seg_mode == "interleave":
                    if sum(num_scheduled_tokens.values()) > 0 and self._paused_prefill is not None:
                        self._paused_prefill.interleaved_steps += 1
                elif seg_mode == "normal" and not seg_started:
                    if seg_deferred_long and sum(num_scheduled_tokens.values()) > 0:
                        self._prefill_segment_defer_steps += 1
                    elif not seg_deferred_long:
                        self._prefill_segment_defer_steps = 0

                return types.SimpleNamespace(
                    num_scheduled_tokens=num_scheduled_tokens,
                    scheduled_new_reqs=scheduled_new_reqs,
                    finished_req_ids=set(),
                    preempted_req_ids=set(),
                    prefill_layer_segment=seg_slice,
                )

        cfg = SchedulerPriorityConfig(enabled=True, uma_admission_floor_mib=0)
        self.assertTrue(install_scheduler_priority_hook(AlignedUpstreamSimScheduler, config=cfg))
        import time as _time

        now_t = _time.time()

        # --- 5. Exact 8192-multiple prefix + 128 CED replay parity ---
        s_ced = AlignedUpstreamSimScheduler()
        r_ced = _FakeReq("chat-16384-hit", 18384, priority=0, arrival_time=now_t)
        s_ced.cache_hits[r_ced.request_id] = 16384  # 16384 - 128 = 16256 -> room = 128 < 2128!
        s_ced.waiting.add_request(r_ced)
        self.assertFalse(s_ced._short_prefill_waiting(0.0, num_runnable_decodes=0))

        # --- 1. Case D (c_dec=0): 19,456 cached -> 19,328 post-replay -> room 5,248; 5,133 uncached (+128=5,261 -> 5,248 + 13)! ---
        s = AlignedUpstreamSimScheduler()
        cmp_req = _FakeReq(
            "cmp-50k",
            50900,
            priority=10,
            arrival_time=now_t,
            num_computed_tokens=8192,
            is_prefill_chunk=True,
            status_name="RUNNING",
        )
        chat_d = _FakeReq("chat-case-d", 19456 + 5133, priority=0, arrival_time=now_t + 0.1)
        s.running = [cmp_req]
        s._inflight_prefills = {cmp_req}
        s.requests = {cmp_req.request_id: cmp_req, chat_d.request_id: chat_d}
        s.cache_hits[chat_d.request_id] = 19456
        s.waiting.add_request(chat_d)

        # Step 1: chat-case-d IMMEDIATELY preempts cmp-50k and starts Chunk 0 (5,248 tokens)!
        out1 = s.schedule()
        self.assertEqual(s.max_parallel_prefills, 1, "max_parallel_prefills must restore to 1 after schedule()!")
        self.assertEqual(out1.num_scheduled_tokens, {"chat-case-d": 5248})
        # P0-3 invariant: cmp-50k was NEVER removed from _inflight_prefills!
        self.assertEqual(s._inflight_prefills, {cmp_req, chat_d})

        # Step 2: chat-case-d finishes Segment 1 of Chunk 0 (resume)
        out2 = s.schedule()
        self.assertEqual(out2.num_scheduled_tokens, {"chat-case-d": 5248})
        self.assertTrue(chat_d.is_prefill_chunk)

        # --- 3a. Equal- & lower-priority waiting requests CANNOT bypass max_parallel_prefills=1 while {cmp, chat_d} are in-flight! ---
        chat_b = _FakeReq("chat-equal-b", 19456 + 6000, priority=0, arrival_time=now_t + 0.2)
        cmp_b = _FakeReq("cmp-lower-b", 30000, priority=10, arrival_time=now_t + 0.3)
        s.cache_hits[chat_b.request_id] = 19456
        s.requests[chat_b.request_id] = chat_b
        s.requests[cmp_b.request_id] = cmp_b
        s.waiting.add_request(chat_b)
        s.waiting.add_request(cmp_b)

        # Step 3: chat-case-d runs its 13-token Chunk 1 PURELY (cmp-50k does NOT piggyback; chat_b & cmp_b stay in waiting!)
        out3 = s.schedule()
        self.assertEqual(out3.num_scheduled_tokens, {"chat-case-d": 13})
        self.assertFalse(chat_d.is_prefill_chunk, "chat-case-d finished prefill ahead of cmp-50k!")
        self.assertEqual(cmp_req.num_computed_tokens, 8192, "cmp-50k did not steal a single chunk ahead of chat-case-d!")
        self.assertEqual(len(s.waiting), 2)

        # --- 3b. Skipped-head sneak guard + 4. Paused-carry invariant ---
        s2 = AlignedUpstreamSimScheduler()
        cmp2 = _FakeReq("cmp2", 40000, priority=10, arrival_time=now_t, num_computed_tokens=8192, is_prefill_chunk=True, status_name="RUNNING")
        chat_async = _FakeReq("chat-async-head", 19456 + 6000, priority=0, arrival_time=now_t + 0.1)
        cmp_sneak = _FakeReq("cmp-sneak-tail", 30000, priority=10, arrival_time=now_t + 0.2)
        s2.running = [cmp2]
        s2._inflight_prefills = {cmp2}
        s2.cache_hits[chat_async.request_id] = 19456
        s2.async_skip_ids.add(chat_async.request_id)
        s2.requests = {cmp2.request_id: cmp2, chat_async.request_id: chat_async, cmp_sneak.request_id: cmp_sneak}
        s2.waiting.add_request(chat_async)
        s2.waiting.add_request(cmp_sneak)
        out_sneak = s2.schedule()
        self.assertEqual(cmp_sneak.priority, 10)
        self.assertNotIn("cmp-sneak-tail", out_sneak.num_scheduled_tokens, "Lower-priority tail waiting req must NEVER sneak through!")
        self.assertEqual(out_sneak.num_scheduled_tokens, {"cmp2": 8192}, "Fallback ran cmp2 cleanly with zero 0-token deadlock!")

        # Paused carry active (`_paused_prefill is not None`): `s2` now has `cmp2` in `_paused_prefill` -> next step resumes `cmp2`!
        s2.async_skip_ids.clear()
        self.assertIsNotNone(s2._paused_prefill)
        out_resume = s2.schedule()
        self.assertEqual(out_resume.num_scheduled_tokens, {"cmp2": 8192})

        # --- 2. c_dec=1 + 87K boundary-straddling chat (79,360 cached -> room 2,688, 4,978 uncached) ---
        s3 = AlignedUpstreamSimScheduler()
        dec1 = _FakeReq("dec-active", 1000, priority=0, arrival_time=now_t, num_computed_tokens=1000, is_prefill_chunk=False, status_name="RUNNING")
        cmp3 = _FakeReq("cmp3", 50000, priority=10, arrival_time=now_t, num_computed_tokens=8192, is_prefill_chunk=True, status_name="RUNNING")
        chat_87k = _FakeReq("chat-87k", 79360 + 4978, priority=0, arrival_time=now_t + 0.1)
        s3.running = [dec1, cmp3]
        s3._inflight_prefills = {cmp3}
        s3.cache_hits[chat_87k.request_id] = 79360
        s3.requests = {dec1.request_id: dec1, cmp3.request_id: cmp3, chat_87k.request_id: chat_87k}
        s3.waiting.add_request(chat_87k)

        # Step A: decode runs 1 step; Step B (`force_start=True`): chat-87k preempts cmp3!
        out_a = s3.schedule()
        self.assertEqual(out_a.num_scheduled_tokens, {"dec-active": 1})
        out_b = s3.schedule()
        self.assertIn("chat-87k", out_b.num_scheduled_tokens)
        self.assertEqual(cmp3.num_computed_tokens, 8192)
        # Run until chat-87k completes prefill -> verify cmp3 still at 8192!
        for _ in range(10):
            if not chat_87k.is_prefill_chunk:
                break
            s3.schedule()
        self.assertFalse(chat_87k.is_prefill_chunk)
        self.assertEqual(cmp3.num_computed_tokens, 8192, "chat-87k completed all chunks before cmp3 ran another chunk!")

        # --- 6. KV-exhaustion backoff (`prefill_kv_stopped=True` under `c_dec=1`) ---
        s4 = AlignedUpstreamSimScheduler()
        dec4 = _FakeReq("dec4", 1000, priority=0, arrival_time=now_t, num_computed_tokens=1000, is_prefill_chunk=False, status_name="RUNNING")
        cmp4 = _FakeReq("cmp4", 24576, priority=10, arrival_time=now_t, num_computed_tokens=8192, is_prefill_chunk=True, status_name="RUNNING")
        chat_kv_full = _FakeReq("chat-kv-full", 79360 + 4978, priority=0, arrival_time=now_t + 0.1)
        s4.running = [dec4, cmp4]
        s4._inflight_prefills = {cmp4}
        s4.cache_hits[chat_kv_full.request_id] = 79360
        s4.kv_fail_ids.add(chat_kv_full.request_id)
        s4.requests = {dec4.request_id: dec4, cmp4.request_id: cmp4, chat_kv_full.request_id: chat_kv_full}
        s4.waiting.add_request(chat_kv_full)

        # Even though chat-kv-full fails allocate_slots (`prefill_kv_stopped=True`), zero 0-token step occurs
        # AND cmp4 starts & finishes a full chunk (after bounded decode interleaves) to free KV!
        for _ in range(8):
            st = s4.schedule()
            self.assertGreater(sum(st.num_scheduled_tokens.values()), 0, "Zero-token deadlock detected!")
        self.assertEqual(cmp4.num_computed_tokens, 8192 + 4096, "KV-blocked backoff must allow cmp4 to advance and free KV!")

        # --- 7. Astra #392 P0: Short (<2048) KV-blocked `-10` router vs `<2048` (`512` tok left) `+10` compact ---
        s5 = AlignedUpstreamSimScheduler()
        cmp_512 = _FakeReq(
            "cmp-512-left",
            8704,
            priority=10,
            arrival_time=now_t,
            num_computed_tokens=8192,
            is_prefill_chunk=True,
            status_name="RUNNING",
        )
        rtr_kv_blocked = _FakeReq("rtr-1024-kv-full", 1024, priority=-10, arrival_time=now_t + 0.1)
        s5.running = [cmp_512]
        s5._inflight_prefills = {cmp_512}
        s5.kv_fail_ids.add(rtr_kv_blocked.request_id)
        s5.requests = {cmp_512.request_id: cmp_512, rtr_kv_blocked.request_id: rtr_kv_blocked}
        s5.waiting.add_request(rtr_kv_blocked)
        # Step 1 tries rtr-1024 (KV full -> arms `_spark_kv_blocked_backoff=True`), Step 2 MUST advance cmp-512-left!
        s5.schedule()
        out_s5_2 = s5.schedule()
        self.assertEqual(out_s5_2.num_scheduled_tokens, {"cmp-512-left": 512})
        self.assertFalse(cmp_512.is_prefill_chunk)

        # --- 8. Astra #392 P1-A: Boundary-straddling `< min_tokens` short chat (`9,000` tok, `8,192` hit -> `936` rem) ---
        s6 = AlignedUpstreamSimScheduler()
        dec6 = _FakeReq("dec6", 1000, priority=0, arrival_time=now_t, num_computed_tokens=1000, is_prefill_chunk=False, status_name="RUNNING")
        cmp6 = _FakeReq("cmp6", 30000, priority=10, arrival_time=now_t, num_computed_tokens=8192, is_prefill_chunk=True, status_name="RUNNING")
        chat_9k = _FakeReq("chat-9000-straddle", 9000, priority=0, arrival_time=now_t + 0.1)
        s6.running = [dec6, cmp6]
        s6._inflight_prefills = {cmp6}
        s6.cache_hits[chat_9k.request_id] = 8192  # 8192 - 128 = 8064 -> room = 128 < 936 (< 2048)!
        s6.requests = {dec6.request_id: dec6, cmp6.request_id: cmp6, chat_9k.request_id: chat_9k}
        s6.waiting.add_request(chat_9k)
        self.assertFalse(
            s6._spark_has_waiting_short_for_segments(),
            "Boundary-straddling <2048 chat MUST NOT suppress force_start!",
        )
        s6.schedule()  # Step 1: decode step
        out_s6_2 = s6.schedule()  # Step 2: force_start=True -> chat-9000-straddle admitted immediately!
        self.assertIn("chat-9000-straddle", out_s6_2.num_scheduled_tokens)

        # --- 9. Astra #392 P1-B: `coordinator.prefix_replay_tokens == 128` zero double-subtraction ---
        s7 = AlignedUpstreamSimScheduler()
        s7.kv_cache_manager.coordinator.prefix_replay_tokens = 128
        cmp7 = _FakeReq("cmp7-eq", 30000, priority=0, arrival_time=now_t, num_computed_tokens=8192, is_prefill_chunk=True, status_name="RUNNING")
        chat_9500 = _FakeReq("chat-9500-coord128", 9500, priority=0, arrival_time=now_t + 0.1)
        s7.running = [cmp7]
        s7._inflight_prefills = {cmp7}
        s7.cache_hits[chat_9500.request_id] = 8192  # coordinator already rewound -> unrewound=0 -> computed=8192, rem=1308 <= 8192!
        s7.requests = {cmp7.request_id: cmp7, chat_9500.request_id: chat_9500}
        s7.waiting.add_request(chat_9500)
        self.assertTrue(
            s7._short_prefill_waiting(0.0, num_runnable_decodes=0),
            "With coordinator.prefix_replay_tokens=128, 8192 hit + 1308 rem finishes in 1 chunk!",
        )

    def test_p1_heap_integrity_after_cache_eviction_and_zero_lt_mutation(self) -> None:
        orig_lt = _FakeReq.__lt__
        r_ctrl = _FakeReq("ctrl", 1200, priority=-10, arrival_time=100.0)
        r_chat_cold = _FakeReq("chat-cold", 50000, priority=0, arrival_time=100.0)
        r_chat_warm = _FakeReq("chat-warm", 50000, priority=0, arrival_time=101.0)
        r_bg = _FakeReq("bg-compact", 36000, priority=10, arrival_time=1.0)

        q = _FakePriorityQueue([r_bg, r_chat_cold, r_chat_warm, r_ctrl])
        self.assertEqual(compute_aged_priority(10, 95.0, 30.0), 7)
        self.assertEqual(compute_aged_priority(10, 999.0, 30.0), 0)
        self.assertEqual(compute_aged_priority(-10, 999.0, 30.0), -10)
        self.assertEqual(apply_priority_aging_to_queue(q, now=100.0, aging_s=30.0), 1)
        self.assertEqual(r_bg.priority, 7)

        hits = {"ctrl": 0, "chat-cold": 0, "chat-warm": 40960, "bg-compact": 30720}
        fake_sched = types.SimpleNamespace(
            waiting=q,
            kv_cache_manager=types.SimpleNamespace(
                boundary_checkpoints=None,
                get_computed_blocks=lambda req: ([], hits[req.request_id]),
            ),
        )
        self.assertTrue(reorder_waiting_intra_priority_by_cache(fake_sched, window=8))
        # Global __lt__ on _FakeReq was NEVER mutated!
        self.assertIs(_FakeReq.__lt__, orig_lt)

        # Pop ctrl (-10) first -> now priority=0 is root, and peek_request() picks non-root chat-warm
        self.assertEqual(q.pop_request().request_id, "ctrl")
        self.assertEqual(q.tally, len(q))
        self.assertEqual(q.peek_request().request_id, "chat-warm")

        # Verify popping non-root chat-warm delegates through remove_request() and keeps tally == len(q)!
        q_tally_check = _FakePriorityQueue([r_chat_cold, r_chat_warm])
        fake_sched_tally = types.SimpleNamespace(
            waiting=q_tally_check,
            kv_cache_manager=fake_sched.kv_cache_manager,
        )
        self.assertTrue(reorder_waiting_intra_priority_by_cache(fake_sched_tally, window=8))
        self.assertEqual(q_tally_check.pop_request().request_id, "chat-warm")
        self.assertEqual(len(q_tally_check), 1)
        self.assertEqual(q_tally_check.tally, 1, "Non-root pop must preserve queue tally bookkeeping!")

        # Now simulate KV cache eviction of chat-warm BEFORE chat-warm is popped!
        hits["chat-warm"] = 0
        self.assertFalse(reorder_waiting_intra_priority_by_cache(fake_sched, window=8))
        # Stale-root regression guard: peek_request() MUST immediately revert to chat-cold (arrival 100.0 < 101.0)!
        self.assertEqual(q.peek_request().request_id, "chat-cold")
        popped_rest = [q.pop_request().request_id for _ in range(3)]
        self.assertEqual(popped_rest, ["chat-cold", "chat-warm", "bg-compact"])
        self.assertEqual(q.tally, 0)

    def test_proactive_uma_admission_floor_covers_async_preserves_paused_all_and_reclaims_idle(self) -> None:
        observed_states: list[str] = []
        impose_paused_all = False

        class UmaSched:
            def __init__(self) -> None:
                self.policy = types.SimpleNamespace(name="PRIORITY")
                self._pause_state = types.SimpleNamespace(name="UNPAUSED")
                self.running: list[_FakeReq] = []
                self.kv_holding_waiting: list[_FakeReq] = []
                self.waiting = _FakePriorityQueue()
                self.async_kv_waiting = _FakePriorityQueue()
                self.skipped_waiting: list[_FakeReq] = []
                self.grammar_compile_error_reqs: dict[str, object] = {}
                self.requests: dict[str, _FakeReq] = {}

            def schedule(self):
                observed_states.append(self._pause_state.name)
                if impose_paused_all:
                    self._pause_state = types.SimpleNamespace(name="PAUSED_ALL")
                return self._pause_state.name

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            # 1,331,200 kB = 1300.0 MiB (< 1536 MiB admission floor!)
            tf.write("MemTotal:       127598592 kB\nMemAvailable:    1331200 kB\n")
            meminfo_path = tf.name

        try:
            cfg = SchedulerPriorityConfig(
                enabled=True,
                uma_admission_floor_mib=1536,
                uma_probe_ttl_s=0.0,
                uma_reclaim_cooldown_s=0.0,
                uma_idle_max_defer_steps=2,
                uma_idle_shed_timeout_s=10.0,
            )
            self.assertTrue(install_scheduler_priority_hook(UmaSched, config=cfg))
            s = UmaSched()
            with mock.patch.dict(
                os.environ, {"SPARK_UMA_MEMINFO_PATH": meminfo_path}, clear=False
            ):
                # (a) Async-only waiting (`waiting` empty, `async_kv_waiting` non-empty) + active running:
                #     MUST shed (`PAUSED_NEW`), never bypass!
                s.running.append(_FakeReq("r1", 2048, status_name="RUNNING"))
                async_req = _FakeReq("async-w1", 4096, priority=10)
                s.async_kv_waiting.add_request(async_req)
                s.requests[async_req.request_id] = async_req
                s.schedule()
                self.assertEqual(observed_states[-1], "PAUSED_NEW")
                self.assertEqual(s._pause_state.name, "UNPAUSED")

                # (b) Externally imposed `PAUSED_ALL` during `orig_schedule()` MUST NOT be overwritten!
                impose_paused_all = True
                s.schedule()
                self.assertEqual(observed_states[-1], "PAUSED_NEW")
                self.assertEqual(s._pause_state.name, "PAUSED_ALL")
                impose_paused_all = False
                s._pause_state = types.SimpleNamespace(name="UNPAUSED")

                # (c) Idle (`running == 0`) below 1536 MiB: triggers bounded reclaim, holds `PAUSED_NEW`
                #     (never blindly admits below floor!), and boundedly rejects queued req on step 2!
                s.running.clear()
                s.schedule()
                self.assertEqual(observed_states[-1], "PAUSED_NEW")
                self.assertGreaterEqual(get_scheduler_priority_stats().uma_idle_reclaims, 1)
                self.assertEqual(len(s.async_kv_waiting), 1)

                s.schedule()
                self.assertEqual(observed_states[-1], "PAUSED_NEW")
                self.assertEqual(get_scheduler_priority_stats().uma_idle_rejections, 1)
                self.assertEqual(len(s.async_kv_waiting), 0)
                self.assertIn("async-w1", s.grammar_compile_error_reqs)
        finally:
            os.unlink(meminfo_path)

    def test_cpu_thread_cap_overrides_8_thread_spin(self) -> None:
        torch_threads: list[int] = []
        interop_threads: list[int] = []

        fake_torch = types.ModuleType("torch")
        fake_torch.set_num_threads = lambda n: torch_threads.append(int(n))  # type: ignore[attr-defined]
        fake_torch.get_num_interop_threads = lambda: 4  # type: ignore[attr-defined]
        fake_torch.set_num_interop_threads = lambda n: interop_threads.append(int(n))  # type: ignore[attr-defined]

        fake_cpu_mod = types.ModuleType("fake_cpu_affinity")
        fake_cpu_mod._set_torch_threads = lambda n: fake_torch.set_num_threads(n)  # type: ignore[attr-defined]
        fake_cpu_mod._configure_omp_environment = lambda n=None, *, force_threads=False: None  # type: ignore[attr-defined]

        with mock.patch.dict(
            os.environ, {"OMP_NUM_THREADS": "1"}, clear=False
        ), mock.patch.dict(sys.modules, {"torch": fake_torch}):
            import spark_ds41_trellismx.scheduler_priority_hook as sph

            sph._INTEROP_SET_DONE = False
            self.assertTrue(install_cpu_thread_cap_hook(fake_cpu_mod))
            fake_cpu_mod._set_torch_threads(8)
            self.assertEqual(os.environ.get("OMP_WAIT_POLICY"), "PASSIVE")
            self.assertEqual(os.environ.get("GOMP_SPINCOUNT"), "0")

        self.assertEqual(torch_threads[-1], 1)
        self.assertEqual(interop_threads, [1])
        self.assertGreaterEqual(get_scheduler_priority_stats().torch_thread_caps, 1)


class TestV062DualWindowCopyDrafter(unittest.TestCase):
    def setUp(self) -> None:
        reset_copy_drafter_dual_window_stats()

    def test_default_off_and_ambiguous_tensor_eq_registry_and_unpopulated_slot_guard(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_COPY_DRAFTER_DUAL_WINDOW", None)
            self.assertFalse(DualWindowCopyConfig.from_env().enabled)

        # P0-1a: Object whose __eq__ raises PyTorch's multi-element Tensor ambiguity error
        class AmbiguousTensorStub:
            def __eq__(self, other):
                raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")

        t1 = AmbiguousTensorStub()
        t2 = AmbiguousTensorStub()
        sentinel_tbl = object()
        _register_gpu_table(t1, sentinel_tbl)  # type: ignore[arg-type]
        self.assertIs(_lookup_gpu_table(t1), sentinel_tbl)
        self.assertIsNone(_lookup_gpu_table(t2))

        # P0-1d: Partially prefilled (<16K) or inactive slots are NEVER marked eligible for head indexing
        fake_gpu_tbl = types.SimpleNamespace(
            max_reqs=4,
            is_slot_indexed_for_current_gen=lambda _s: False,
        )
        fake_drafter = types.SimpleNamespace(
            req_states=types.SimpleNamespace(
                req_id_to_index={"r0": 0, "r1": 1},
                num_computed_tokens_np=[4096, 40000, 99999, 0],  # slot 0 only at 4K; slot 2 inactive!
            ),
            _slots_needing_index=lambda: None,
        )
        ready = _eligible_slots_for_eager_head_index(
            fake_drafter, fake_gpu_tbl, DualWindowCopyConfig(enabled=True)  # type: ignore[arg-type]
        )
        self.assertEqual(ready, [1])

        # Round-4 P1-Dual-Window: empty active_map `{}` with stale `_slots_needing_index` MUST return `[]`!
        stale_drafter = types.SimpleNamespace(
            req_states=types.SimpleNamespace(
                req_id_to_index={},
                num_computed_tokens_np=[40000, 50000, 0, 0],
            ),
            _slots_needing_index=lambda: [0, 1],
        )
        self.assertEqual(
            _eligible_slots_for_eager_head_index(
                stale_drafter, fake_gpu_tbl, DualWindowCopyConfig(enabled=True)  # type: ignore[arg-type]
            ),
            [],
        )

    def test_64k_prompt_matches_10_token_tool_schema_in_head_window(self) -> None:
        idx = DualWindowHeadIndex(max_reqs=10, config=DualWindowCopyConfig(enabled=True))
        self.assertEqual(idx.table_bytes, 5 * 1024 * 1024)

        tokens = [1000 + (i * 7919) % 50000 for i in range(65536)]
        pattern_10 = [900001 + k for k in range(10)]
        continuation_31 = [910000 + k for k in range(31)]
        plant_start = 1991
        plant_end = plant_start + 10  # 2001 (odd -> delta=1!)
        tokens[plant_start:plant_end] = pattern_10
        tokens[plant_end : plant_end + 31] = continuation_31
        tokens.extend(pattern_10)

        score, run, source_end = idx.match_slot(
            0, tokens, len(tokens), min_match=8, lookahead=31
        )
        self.assertGreater(score, 0)
        self.assertEqual((run, source_end), (10, plant_end))
        self.assertEqual(unpack_copy_score(score, 31), (10, plant_end))

    def test_strict_head_gap_boundary_never_crosses_16384(self) -> None:
        idx = DualWindowHeadIndex(max_reqs=4, config=DualWindowCopyConfig(enabled=True))
        self.assertEqual(compute_head_limit(DENSE_SCAN_LIMIT), 0)
        self.assertEqual(compute_head_limit(65536), HEAD_WINDOW_TOKENS)

        tokens = [2000 + (i * 6151) % 40000 for i in range(65536)]
        cross_pattern = [880000 + k for k in range(12)]
        bad_end = HEAD_WINDOW_TOKENS - 14
        tokens[bad_end - 12 : bad_end] = cross_pattern
        tokens.extend(cross_pattern)
        self.assertEqual(
            idx.match_slot(0, tokens, len(tokens), min_match=8, lookahead=31),
            (-1, 0, -1),
        )

    def test_slot_generation_reset_isolates_reused_slots(self) -> None:
        idx = DualWindowHeadIndex(max_reqs=2, config=DualWindowCopyConfig(enabled=True))
        req_a = [3000 + (i * 4999) % 30000 for i in range(40000)]
        secret_pattern = [770000 + k for k in range(11)]
        req_a[500:511] = secret_pattern
        req_a.extend(secret_pattern)
        _, run_a, _ = idx.match_slot(0, req_a, len(req_a), min_match=8, lookahead=31)
        self.assertEqual(run_a, 11)

        self.assertEqual(idx.reset_slot(0), 2)
        req_b = [4000 + (i * 3571) % 30000 for i in range(40000)]
        req_b.extend(secret_pattern)
        self.assertEqual(
            idx.match_slot(0, req_b, len(req_b), min_match=8, lookahead=31),
            (-1, 0, -1),
        )

    def test_torch_gpu_table_differential_parity_40k_and_negative_slot_guard(self) -> None:
        """P0-1 Differential Test: verifies _DualWindowGpuTable matches DualWindowHeadIndex
        across all 32,768x4 entries on a 40K prompt (8,174 anchors) AND handles idx_mapping=-1!"""
        torch_mod = dw_mod._get_torch()
        if torch_mod is None:
            return  # Covered under normal python3 run; skipped when sys.modules['torch'] = None

        cfg = DualWindowCopyConfig(enabled=True)
        py_idx = DualWindowHeadIndex(max_reqs=3, config=cfg)
        gpu_tbl = _DualWindowGpuTable(max_reqs=3, device=torch_mod.device("cpu"), config=cfg)

        # Register & lookup on a real multi-element torch.Tensor
        dummy_ht = torch_mod.zeros((3, 128), dtype=torch_mod.int32)
        _register_gpu_table(dummy_ht, gpu_tbl)
        self.assertIs(_lookup_gpu_table(dummy_ht), gpu_tbl)

        tokens = [1000 + (i * 7919) % 50000 for i in range(40000)]
        pattern_10 = [900001 + k for k in range(10)]
        tokens[1991:2001] = pattern_10
        tokens.extend(pattern_10)
        seq_len = len(tokens)

        py_score, py_run, py_end = py_idx.match_slot(
            0, tokens, seq_len, min_match=8, lookahead=31
        )
        self.assertEqual((py_run, py_end), (10, 2001))

        history = torch_mod.zeros((3, seq_len + 64), dtype=torch_mod.int64)
        history[0, :seq_len] = torch_mod.tensor(tokens, dtype=torch_mod.int64)
        total_len = torch_mod.tensor([seq_len, 5000, 0], dtype=torch_mod.int32)

        gpu_tbl.maybe_index_slots_eager([0], history, lookahead=31)

        # Bit-for-bit bucket table parity across all 32,768 * 4 = 131,072 entries!
        py_flat = [w for bkt in py_idx._table[0] for w in bkt]
        gpu_flat = gpu_tbl.table[0].reshape(-1).tolist()
        self.assertGreater(sum(1 for x in py_flat if x != 0), 7000)
        self.assertEqual(gpu_flat, py_flat)

        # Probe batch with valid slot 0 AND negative incomplete-prefill slot -1!
        idx_mapping = torch_mod.tensor([0, -1], dtype=torch_mod.int64)
        sources = torch_mod.full((2, 32), -1, dtype=torch_mod.int64)
        gpu_tbl.probe_and_merge_gpu(
            idx_mapping, history, total_len, sources, min_match=8, lookahead=31
        )
        self.assertEqual(int(sources[0].max().item()), py_score)
        self.assertEqual(int(sources[1].max().item()), -1)

        # Reset slot 0 -> generation bumps to 2 and stale match disappears
        gpu_tbl.on_slots_reset([0])
        sources2 = torch_mod.full((1, 32), -1, dtype=torch_mod.int64)
        gpu_tbl.probe_and_merge_gpu(
            torch_mod.tensor([0], dtype=torch_mod.int64),
            history,
            total_len,
            sources2,
            min_match=8,
            lookahead=31,
        )
        self.assertEqual(int(sources2[0].max().item()), -1)

    def test_cpu_only_tilelang_attribute_error_on_import_returns_false_cleanly(self) -> None:
        from spark_ds41_trellismx.attach_ledger import get_attach_ledger

        class _TileLangAttrErrorFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
            _TARGETS = {
                "spark_ds41",
                "spark_ds41.sampling",
                "spark_ds41.sampling.copy_drafts",
                "spark_ds41.sampling.tilelang_copy",
                "spark_ds41.spec_decode",
                "spark_ds41.spec_decode.copy_drafts",
                "spark_ds41.spec_decode.tilelang_copy",
            }

            def find_spec(self, fullname, path, target=None):
                if fullname in self._TARGETS:
                    is_pkg = fullname in (
                        "spark_ds41",
                        "spark_ds41.sampling",
                        "spark_ds41.spec_decode",
                    )
                    return importlib.machinery.ModuleSpec(
                        fullname, self, is_package=is_pkg
                    )
                return None

            def create_module(self, spec):
                return None

            def exec_module(self, module):
                if module.__name__.endswith(("copy_drafts", "tilelang_copy")):
                    raise AttributeError(
                        "'NoneType' object has no attribute 'PassConfigKey'"
                    )

        finder = _TileLangAttrErrorFinder()
        prev_installed = dw_mod._HOOK_INSTALLED
        saved_mods = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k == "spark_ds41" or k.startswith("spark_ds41.")
        }
        sys.meta_path.insert(0, finder)
        try:
            dw_mod._HOOK_INSTALLED = False
            ok = install_copy_drafter_dual_window_hook(
                config=DualWindowCopyConfig(enabled=True)
            )
            self.assertFalse(ok)
            snap = get_attach_ledger().snapshot()
            self.assertEqual(snap["hooks"][dw_mod.HOOK_NAME]["status"], "off")
        finally:
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)
            for k in list(sys.modules):
                if k == "spark_ds41" or k.startswith("spark_ds41."):
                    sys.modules.pop(k, None)
            sys.modules.update(saved_mods)
            dw_mod._HOOK_INSTALLED = prev_installed

    def test_no_eager_torch_import_at_module_load(self) -> None:
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(PATCHES_DIR)!r})\n"
            "import spark_ds41_trellismx.copy_drafter_dual_window_hook as dw\n"
            "import spark_ds41_trellismx.scheduler_priority_hook as sp\n"
            "assert 'torch' not in sys.modules, f'torch eagerly loaded: {sys.modules.get(\"torch\")}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Eager torch import detected:\n{proc.stderr}")


class TestV062DynamicMixedPrefillAndGateway(unittest.TestCase):
    def test_p0_2_unified_waiting_and_running_dynamic_mixed_prefill(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in (
                "SPARK_DYNAMIC_MIXED_PREFILL",
                "SPARK_MIXED_PREFILL_CHUNK",
                "SPARK_MIXED_PREFILL_HIGH_C",
                "SPARK_MIXED_PREFILL_CHUNK_HIGH_C",
            ):
                os.environ.pop(k, None)
            cfg = DynamicMixedPrefillConfig.from_env()
        self.assertEqual(compute_dynamic_mixed_chunk_threshold(8192, 0, cfg), 8192)
        self.assertEqual(compute_dynamic_mixed_chunk_threshold(8192, 2, cfg), 4096)
        self.assertEqual(compute_dynamic_mixed_chunk_threshold(8192, 3, cfg), 2048)

        # Mirror vendored U/mixin.py + U/scheduler.py MRO where `_aligned_prefill_chunk`
        # calls `FakeMixin._context_aware_chunk_threshold(self, ...)` directly!
        class FakeMixin:
            def _context_aware_chunk_threshold(
                self, num_computed_tokens: int, num_runnable_decodes: int = 0
            ) -> int:
                del num_computed_tokens, num_runnable_decodes
                return 8192

            def _aligned_prefill_chunk(
                self, num_computed_tokens: int, num_new_tokens: int, num_dec: int = 0
            ) -> int:
                thr = FakeMixin._context_aware_chunk_threshold(
                    self, num_computed_tokens, num_dec
                )
                return min(num_new_tokens, thr - num_computed_tokens % thr)

            def _spark_context_aware_chunk_threshold(
                self, request, base_threshold: int, num_runnable_decodes: int
            ) -> int:
                del request, num_runnable_decodes
                return base_threshold

        class FakeSubScheduler(FakeMixin):
            pass

        self.assertTrue(
            install_dynamic_mixed_prefill_hook(FakeSubScheduler, config=cfg)
        )
        s = FakeSubScheduler()
        # At c_dec=3: waiting, aligned, and running ALL agree on 2048!
        self.assertEqual(s._context_aware_chunk_threshold(0, 3), 2048)
        self.assertEqual(s._aligned_prefill_chunk(0, 8192, 3), 2048)
        self.assertEqual(s._spark_context_aware_chunk_threshold(None, 8192, 3), 2048)

    def test_api_gateway_v062_offline_self_test_including_streaming_sse(self) -> None:
        self.assertEqual(api_gateway_v062.run_offline_self_test(), 0)

    def test_pure_stdlib_import_with_numpy_and_torch_blocked(self) -> None:
        code = (
            "import sys\n"
            "sys.modules['numpy'] = None\n"
            "sys.modules['torch'] = None\n"
            f"sys.path.insert(0, {str(PATCHES_DIR)!r})\n"
            f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
            "import spark_ds41_trellismx.copy_first_hook as cf\n"
            "import spark_ds41_trellismx.dynamic_mixed_prefill_hook as dmp\n"
            "import spark_ds41_trellismx.scheduler_priority_hook as sp\n"
            "import spark_ds41_trellismx.copy_drafter_dual_window_hook as dw\n"
            "import api_gateway_v062 as gw\n"
            "assert cf.classify_copy_first_requests("
            "type('B', (), {'has_prefill': False, 'num_reqs': 2, 'num_scheduled_tokens': [12, 5]})(), 5, 5"
            ") == ('partial', (0,), (1,))\n"
            "idx = dw.DualWindowHeadIndex(max_reqs=2)\n"
            "assert idx.table_bytes == 1048576\n"
            "assert sp.compute_aged_priority(10, 65.0, 30.0) == 8\n"
            "assert gw.classify_request_priority({'priority': 'task.router'}) == (-10, 'control')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Pure-stdlib blocked-numpy/torch import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
