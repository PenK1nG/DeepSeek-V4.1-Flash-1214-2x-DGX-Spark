# SPDX-License-Identifier: Apache-2.0
"""v0.6.2 Scheduler Priority, RAM Prefix-Blindness Fix, Intra-Priority Cache Tie-Break & CPU Thread Cap Hook.

Solves four production latency & CPU bottlenecks with 100% pure-stdlib CPU CI safety
and strict KV reservation & priority-heap invariants:

1. **RAM Prefix-Blindness Fix (`SparkSchedulerMixin`)**:
   Stock ``SparkSchedulerMixin`` gates ``kv_cache_manager.get_computed_blocks(req)[1]``
   behind ``getattr(self, "connector", None) is None`` in:
     - ``_spark_has_runnable_non_paused``
     - ``_spark_has_long_prefill_candidate``
     - ``_spark_has_waiting_short_for_segments``
     - ``_short_prefill_waiting``
   ``kv_cache_manager.get_computed_blocks`` / ``get_num_cached_tokens`` consults
   ONLY the in-RAM block hash table (zero NVMe or HTTP peer I/O; connector hits
   remain provisional), so dropping ``self.connector is None`` restores exact
   uncached-token accounting (e.g. 87.4K prompt with 82.9K RAM cached -> 4.5K
   uncached) while using the **single shared ``_prefill_finishes_in_chunk``
   predicate** across probing and admission (zero self-yield risk!).

2. **Native Integer ``priority`` Preemption Without Violating KV Reservations**:
   Under ``--scheduling-policy priority`` (smaller integer = higher priority:
   ``-10`` control/router, ``0`` interactive chat, ``+5`` prewarm, ``+10`` background
   compact):
     - Preempts a paused lower-priority prefill at the very next 2-layer segment
       boundary (``_spark_begin_prefill_segment_step -> "interleave"``) when a
       distinct higher-priority decode or ``< min_tokens`` unsegmented short
       prefill can run immediately.
     - Preempts an unpaused lower-priority multi-chunk prefill at the next chunk
       boundary (``_spark_begin_step_yield -> yield_long=True``) **only** when a
       distinct higher-priority runnable or admissible request can legally enter
       on this step without violating ``max_parallel_prefills``.
     - Preserves ``self._inflight_prefills`` membership continuously (never
       removing in-flight prefills from ``_inflight_prefills``, keeping
       ``_inflight_prefill_reserved_blocks()`` 100% exact) and explicitly enforces
       ``self.max_parallel_prefills >= 1`` when ``prefill_yield`` is active
       (fixing ``mixin.py:153``'s ``None -> 0`` fallback when ``--prefill-yield short``
       omits ``--max-parallel-prefills`` on CLI).

3. **Anti-Starvation Priority Aging + Heap-Safe Intra-Priority Cache Tie-Break**:
   - ``SPARK_PRIORITY_AGING_S`` (default ``30``s): ages waiting requests by ``-1``
     priority unit every ``aging_s`` waited (clamping positive background priorities
     at ``0`` and ``0`` interactive requests at ``-5``, never overtaking ``-10``
     control) and immediately re-heapifies ``PriorityRequestQueue``.
   - Intra-priority prefix-cache tie-breaking wraps ``waiting.peek_request`` /
     ``pop_request`` with a 1-step per-priority preference map while keeping
     ``waiting._heap`` a **100% pure, valid ``(priority, arrival_time)`` min-heap
     at all times** (zero global ``Request.__lt__`` mutation and zero stale-root
     corruption!).

4. **CPU 8-Thread OpenMP/PyTorch Spin Fix (`spark_ds41.worker.cpu_affinity`)**:
   Overrides late ``_set_torch_threads(8)`` in ``promote_worker_main_for_startup``
   to honor ``OMP_NUM_THREADS`` (e.g. ``1``), enforces ``OMP_WAIT_POLICY=PASSIVE``
   and ``GOMP_SPINCOUNT=0``, and calls ``torch.set_num_interop_threads(1)`` once.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
import gc
import heapq
import itertools
import logging
import os
import sys
import time
import types
from typing import Any

from .attach_ledger import record_hook_status

logger = logging.getLogger(__name__)

HOOK_NAME = "scheduler_priority_hook"
_HOOK_INSTALLED: bool = False
_CPU_HOOK_INSTALLED: bool = False
_INTEROP_SET_DONE: bool = False

_PATCHED_SCHED_ATTR = "_ds41_1214_sched_priority_patched"
_PATCHED_CPU_ATTR = "_ds41_1214_cpu_thread_cap_patched"
_PATCHED_QUEUE_ATTR = "_ds41_1214_queue_cache_tiebreak_patched"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class SchedulerPriorityConfig:
    """Configuration knobs for ``scheduler_priority_hook``."""

    enabled: bool = True
    fix_ram_prefix_blindness: bool = True
    priority_preemption: bool = True
    priority_aging_s: float = 30.0
    cache_tiebreak_window: int = 8
    max_priority_segment_interleaves: int = 4
    default_max_parallel_prefills_on_yield: int = 1
    max_preempting_parallel_prefills: int = 3
    uma_admission_floor_mib: int = 1536
    uma_alloc_per_1k_tok_mib: float = 32.0
    uma_probe_ttl_s: float = 0.05
    uma_reclaim_cooldown_s: float = 0.5
    uma_idle_max_defer_steps: int = 4
    uma_idle_shed_timeout_s: float = 2.0
    cap_torch_threads: bool = True
    priority_fairness: bool = False
    max_priority_yield_streak: int = 6
    fg_control_tie_wait_s: float = 12.0

    @classmethod
    def from_env(cls) -> "SchedulerPriorityConfig":
        return cls(
            enabled=_env_bool("SPARK_SCHEDULER_PRIORITY_HOOK", True),
            fix_ram_prefix_blindness=_env_bool("SPARK_FIX_RAM_PREFIX_BLINDNESS", True),
            priority_preemption=_env_bool("SPARK_PRIORITY_PREEMPTION", True),
            priority_aging_s=max(0.0, _env_float("SPARK_PRIORITY_AGING_S", 30.0)),
            cache_tiebreak_window=max(
                0, _env_int("SPARK_PRIORITY_CACHE_WINDOW", 8)
            ),
            max_priority_segment_interleaves=max(
                1, _env_int("SPARK_MAX_PRIORITY_SEGMENT_INTERLEAVES", 4)
            ),
            default_max_parallel_prefills_on_yield=max(
                0, _env_int("MAX_PARALLEL_PREFILLS", 1)
            ),
            max_preempting_parallel_prefills=max(
                1, _env_int("SPARK_MAX_PREEMPTING_PARALLEL_prefills".upper(), 3)
            ),
            uma_admission_floor_mib=max(
                0, _env_int("SPARK_UMA_ADMISSION_FLOOR_MIB", 1536)
            ),
            uma_alloc_per_1k_tok_mib=max(
                0.0, _env_float("SPARK_UMA_ADMISSION_PER_1K_TOK_MIB", 32.0)
            ),
            uma_probe_ttl_s=max(
                0.0, _env_float("SPARK_UMA_ADMISSION_PROBE_TTL_S", 0.05)
            ),
            uma_reclaim_cooldown_s=max(
                0.0, _env_float("SPARK_UMA_RECLAIM_COOLDOWN_S", 0.5)
            ),
            uma_idle_max_defer_steps=max(
                1, _env_int("SPARK_UMA_IDLE_MAX_DEFER_STEPS", 4)
            ),
            uma_idle_shed_timeout_s=max(
                0.0, _env_float("SPARK_UMA_IDLE_SHED_TIMEOUT_S", 2.0)
            ),
            cap_torch_threads=_env_bool("SPARK_CAP_TORCH_THREADS", True),
            priority_fairness=_env_bool("SPARK_V071_PRIORITY_FAIRNESS", False),
            max_priority_yield_streak=max(
                1, _env_int("SPARK_V071_MAX_PRIORITY_YIELD_STREAK", 6)
            ),
            fg_control_tie_wait_s=max(
                0.0, _env_float("SPARK_V071_FG_CONTROL_TIE_WAIT_S", 12.0)
            ),
        )


@dataclass
class SchedulerPriorityStats:
    ram_prefix_lookups: int = 0
    ram_prefix_hits: int = 0
    segment_priority_preemptions: int = 0
    chunk_priority_preemptions: int = 0
    force_start_priority_defers: int = 0
    parallel_prefill_priority_preemptions: int = 0
    background_solo_segmentations: int = 0
    aged_promotions: int = 0
    priority_fairness_grants: int = 0
    intra_priority_reorders: int = 0
    uma_admission_deferrals: int = 0
    uma_idle_reclaims: int = 0
    uma_idle_rejections: int = 0
    torch_thread_caps: int = 0


_STATS = SchedulerPriorityStats()
_UMA_CACHE: tuple[float, float | None] = (-1.0, None)


def get_scheduler_priority_stats() -> SchedulerPriorityStats:
    return _STATS


def reset_scheduler_priority_stats() -> None:
    global _UMA_CACHE
    _STATS.ram_prefix_lookups = 0
    _STATS.ram_prefix_hits = 0
    _STATS.segment_priority_preemptions = 0
    _STATS.chunk_priority_preemptions = 0
    _STATS.force_start_priority_defers = 0
    _STATS.parallel_prefill_priority_preemptions = 0
    _STATS.background_solo_segmentations = 0
    _STATS.aged_promotions = 0
    _STATS.priority_fairness_grants = 0
    _STATS.intra_priority_reorders = 0
    _STATS.uma_admission_deferrals = 0
    _STATS.uma_idle_reclaims = 0
    _STATS.uma_idle_rejections = 0
    _STATS.torch_thread_caps = 0
    _UMA_CACHE = (-1.0, None)


def read_host_mem_available_mib(
    meminfo_path: str | None = None,
    *,
    ttl_s: float = 0.05,
    force_refresh: bool = False,
) -> float | None:
    """Read host ``/proc/meminfo`` ``MemAvailable`` in MiB (cached for ``ttl_s``; ``None`` if unavailable)."""
    global _UMA_CACHE
    explicit_path = meminfo_path or os.environ.get("SPARK_UMA_MEMINFO_PATH", "").strip()
    use_cache = not explicit_path and ttl_s > 0.0 and not force_refresh
    now_mono = time.monotonic()
    if use_cache:
        cached_at, cached_val = _UMA_CACHE
        if cached_at >= 0.0 and (now_mono - cached_at) <= ttl_s:
            return cached_val

    path = explicit_path or "/proc/meminfo"
    avail_mib: float | None = None
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_mib = int(parts[1]) / 1024.0
                    break
    except OSError:
        avail_mib = None

    if not explicit_path:
        _UMA_CACHE = (now_mono, avail_mib)
    return avail_mib


def _resolve_paused_new_state(cur_pause_state: Any) -> Any:
    """Return ``PauseState.PAUSED_NEW`` matching ``cur_pause_state``'s enum type (or unique stand-in)."""
    enum_cls = type(cur_pause_state)
    paused_new = getattr(enum_cls, "PAUSED_NEW", None)
    if paused_new is not None:
        return paused_new
    return types.SimpleNamespace(name="PAUSED_NEW")


def _has_any_new_admission_queue(scheduler: Any) -> bool:
    """Check EVERY waiting/async-load admission queue consulted by ``Scheduler.schedule()``."""
    return any(
        bool(getattr(scheduler, q_attr, None))
        for q_attr in ("waiting", "async_kv_waiting", "skipped_waiting")
    )


def _attempt_idle_uma_reclaim(scheduler: Any, cfg: SchedulerPriorityConfig) -> None:
    """Bounded idle memory recovery (Python cyclic GC + Torch CUDA caching allocator + glibc malloc_trim)."""
    now_mono = time.monotonic()
    last_reclaim = float(getattr(scheduler, "_spark_last_uma_reclaim_mono", -1e9) or -1e9)
    if cfg.uma_reclaim_cooldown_s > 0.0 and (now_mono - last_reclaim) < cfg.uma_reclaim_cooldown_s:
        return
    with contextlib.suppress(AttributeError, TypeError):
        setattr(scheduler, "_spark_last_uma_reclaim_mono", now_mono)
    _STATS.uma_idle_reclaims += 1
    with contextlib.suppress(Exception):
        gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        with contextlib.suppress(Exception):
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            libc = ctypes.CDLL("libc.so.6")
            if hasattr(libc, "malloc_trim"):
                libc.malloc_trim(0)


def _make_uma_request_error(avail_mib: float, floor_mib: int) -> Any:
    msg = (
        f"GB10 UMA MemAvailable ({avail_mib:.0f} MiB) remained below admission floor "
        f"({floor_mib} MiB) while idle after bounded memory reclaim; shedding queued request."
    )
    try:
        from vllm.v1.engine import RequestError as _ReqErr

        return _ReqErr(code="resource_exhausted", message=msg)
    except Exception:
        return types.SimpleNamespace(code="resource_exhausted", message=msg)


def _reject_one_waiting_on_uma_floor(
    scheduler: Any,
    avail_mib: float,
    floor_mib: int,
) -> str | None:
    """Boundedly reject the lowest-urgency queued request when idle UMA stays trapped below floor."""
    victim: Any = None
    victim_queue: Any = None
    victim_key: tuple[int, float] | None = None
    for q_attr in ("waiting", "async_kv_waiting", "skipped_waiting"):
        queue = getattr(scheduler, q_attr, None)
        if not queue:
            continue
        heap_list = getattr(queue, "_heap", None)
        iterable = heap_list if isinstance(heap_list, list) else queue
        for req in iterable:
            # Prefer shedding highest integer priority (+10 background) first, latest arrival tie-break
            key = (
                int(getattr(req, "priority", 0) or 0),
                float(getattr(req, "arrival_time", 0.0) or 0.0),
            )
            if victim_key is None or key > victim_key:
                victim = req
                victim_queue = queue
                victim_key = key

    if victim is None or victim_queue is None:
        return None

    req_id = str(getattr(victim, "request_id", ""))
    err_obj = _make_uma_request_error(avail_mib, floor_mib)
    rejected_ledger = getattr(scheduler, "_spark_uma_rejected_reqs", None)
    if not isinstance(rejected_ledger, dict):
        rejected_ledger = {}
        with contextlib.suppress(AttributeError, TypeError):
            setattr(scheduler, "_spark_uma_rejected_reqs", rejected_ledger)
    rejected_ledger[req_id] = err_obj

    err_dict = getattr(scheduler, "grammar_compile_error_reqs", None)
    has_live_finish = callable(getattr(scheduler, "update_from_output", None))
    if isinstance(err_dict, dict) and has_live_finish:
        # Real vLLM Scheduler drains `grammar_compile_error_reqs` in `update_from_output`,
        # calling `finish_requests(..., FINISHED_ERROR)` and emitting typed `EngineCoreOutput`.
        err_dict[req_id] = err_obj
    else:
        if isinstance(err_dict, dict):
            err_dict[req_id] = err_obj
        rem_fn = getattr(victim_queue, "remove_request", None)
        if callable(rem_fn):
            rem_fn(victim)
        else:
            pop_fn = getattr(victim_queue, "pop_request", None)
            if callable(pop_fn) and getattr(victim_queue, "peek_request", lambda: None)() is victim:
                pop_fn()
        reqs_map = getattr(scheduler, "requests", None)
        if isinstance(reqs_map, dict):
            reqs_map.pop(req_id, None)

    _STATS.uma_idle_rejections += 1
    return req_id


def _is_priority_policy(scheduler: Any) -> bool:
    policy = getattr(scheduler, "policy", None)
    if policy is None:
        return False
    if isinstance(policy, str):
        return policy.strip().lower() == "priority"
    name = getattr(policy, "name", "") or getattr(policy, "value", "")
    return str(name).strip().lower() == "priority"


def _is_waiting_or_preempted(req: Any) -> bool:
    status = getattr(req, "status", None)
    if status is None:
        return True
    name = getattr(status, "name", None)
    if name is not None:
        return name in ("WAITING", "PREEMPTED")
    return str(status).upper().endswith(("WAITING", "PREEMPTED"))


def _is_plain_waiting(req: Any) -> bool:
    if int(getattr(req, "num_computed_tokens", 0) or 0) != 0:
        return False
    status = getattr(req, "status", None)
    if status is None:
        return True
    name = getattr(status, "name", None)
    if name is not None:
        return name == "WAITING"
    return str(status).upper().endswith("WAITING")


def get_ram_cached_tokens(scheduler: Any, req: Any) -> int:
    """Return local RAM prefix-cached tokens for ``req`` without touching ``connector``.

    Safe even when ``scheduler.connector`` (e.g. ``OffloadingConnector``) is active:
    queries ONLY ``kv_cache_manager``'s in-memory block table when
    ``boundary_checkpoints is None`` (zero NVMe or HTTP peer I/O).
    """
    computed = int(getattr(req, "num_computed_tokens", 0) or 0)
    if computed > 0:
        return computed
    kv_mgr = getattr(scheduler, "kv_cache_manager", None)
    if kv_mgr is None:
        return 0
    if getattr(kv_mgr, "boundary_checkpoints", None) is not None:
        return 0
    _STATS.ram_prefix_lookups += 1
    get_blocks = getattr(kv_mgr, "get_computed_blocks", None)
    if callable(get_blocks):
        res = get_blocks(req)
        if isinstance(res, tuple) and len(res) >= 2:
            hit = max(0, int(res[1] or 0))
            if hit > 0:
                _STATS.ram_prefix_hits += 1
            return hit
    get_num_cached = getattr(kv_mgr, "get_num_cached_tokens", None)
    if callable(get_num_cached):
        hit = max(0, int(get_num_cached(req) or 0))
        if hit > 0:
            _STATS.ram_prefix_hits += 1
        return hit
    return 0


def _get_effective_waiting_computed_tokens(scheduler: Any, req: Any) -> int:
    """Return post-replay ``num_computed_tokens`` matching ``U/scheduler.py:1568-1676``.

    For fresh local RAM hits (``req.num_computed_tokens == 0``, ``num_external_computed_tokens == 0``),
    ``kv_cache_manager.coordinator`` may have already rewound ``coordinator.prefix_replay_tokens``,
    so upstream subtracts only ``unrewound_replay_tokens = max(0, prefix_replay_tokens - coordinator_replay_tokens)``
    (dropping hits ``<= unrewound_replay_tokens`` to ``0``).
    """
    raw_computed = int(getattr(req, "num_computed_tokens", 0) or 0)
    if raw_computed > 0:
        return raw_computed
    hit = get_ram_cached_tokens(scheduler, req)
    if hit <= 0:
        return 0
    prefix_replay = max(0, int(getattr(scheduler, "prefix_replay_tokens", 0) or 0))
    kv_mgr = getattr(scheduler, "kv_cache_manager", None)
    coord = getattr(kv_mgr, "coordinator", None) if kv_mgr is not None else None
    coord_replay = max(0, int(getattr(coord, "prefix_replay_tokens", 0) or 0))
    unrewound_replay = max(0, prefix_replay - coord_replay)
    if unrewound_replay <= 0:
        return hit
    return max(0, hit - unrewound_replay)


def _get_or_stamp_base_priority(req: Any) -> int:
    """Return ``req``'s original arrival priority (stamping ``_spark_base_priority`` on first view)."""
    cur_prio = int(getattr(req, "priority", 0) or 0)
    if not hasattr(req, "_spark_base_priority"):
        with contextlib.suppress(AttributeError, TypeError):
            setattr(req, "_spark_base_priority", cur_prio)
    return int(getattr(req, "_spark_base_priority", cur_prio))


def _is_foreground_fairness_eligible(req: Any) -> bool:
    """Return True for non-control interactive foreground requests (``-10 < base_priority <= 0``)."""
    base = _get_or_stamp_base_priority(req)
    return -10 < base <= 0


def compute_aged_priority(
    base_priority: int,
    waited_s: float,
    aging_s: float,
) -> int:
    """Compute anti-starvation effective integer priority without overtaking control ``-10``."""
    base = int(base_priority)
    if aging_s <= 0.0 or waited_s < aging_s or base < 0:
        return base
    steps = int(waited_s // aging_s)
    if steps <= 0:
        return base
    floor = 0 if base > 0 else -5
    return max(floor, base - steps)


def apply_priority_aging_to_queue(
    waiting_queue: Any,
    now: float,
    aging_s: float,
) -> int:
    """Update ``req.priority`` in ``waiting_queue`` for aged requests and re-heapify immediately."""
    if aging_s <= 0.0 or not waiting_queue:
        return 0
    changed = 0
    items = getattr(waiting_queue, "_heap", None)
    iterable = items if isinstance(items, list) else waiting_queue
    for req in iterable:
        cur_prio = int(getattr(req, "priority", 0) or 0)
        if not hasattr(req, "_spark_base_priority"):
            try:
                setattr(req, "_spark_base_priority", cur_prio)
            except AttributeError:
                continue
        base_prio = int(getattr(req, "_spark_base_priority", cur_prio))
        arrival = getattr(req, "arrival_time", None)
        if arrival is None:
            continue
        waited_s = max(0.0, float(now) - float(arrival))
        new_prio = compute_aged_priority(base_prio, waited_s, aging_s)
        if new_prio != cur_prio:
            try:
                req.priority = new_prio
                changed += 1
            except AttributeError:
                continue
    if changed > 0:
        _STATS.aged_promotions += changed
        if isinstance(items, list):
            heapq.heapify(items)
    return changed


def _install_heap_queue_cache_overlay(waiting: Any) -> bool:
    """Idempotently wrap ``waiting.peek_request`` & ``pop_request`` without touching ``Request.__lt__``.

    ``waiting._heap`` remains a 100% pure, valid ``(priority, arrival_time)`` min-heap
    before, during, and after every operation.
    """
    if getattr(waiting, _PATCHED_QUEUE_ATTR, False):
        return True
    orig_peek = getattr(waiting, "peek_request", None)
    orig_pop = getattr(waiting, "pop_request", None)
    if not (callable(orig_peek) and callable(orig_pop)):
        return False

    def _select_preferred_for_root(q_self: Any) -> Any | None:
        heap_list = getattr(q_self, "_heap", None)
        if not isinstance(heap_list, list) or not heap_list:
            return None
        pref_map: dict[int, list[Any]] | None = getattr(
            q_self, "_spark_preferred_by_prio", None
        )
        if not pref_map:
            return None
        root = heap_list[0]
        top_prio = int(getattr(root, "priority", 0) or 0)
        prefs = pref_map.get(top_prio)
        if not prefs:
            return None
        while prefs:
            cand = prefs[0]
            is_valid_waiter = _is_plain_waiting(cand) or (
                bool(getattr(cand, "_spark_fairness_overlay_active", False))
                and _is_waiting_or_preempted(cand)
            )
            if (
                int(getattr(cand, "priority", 0) or 0) == top_prio
                and is_valid_waiter
                and any(item is cand for item in heap_list)
            ):
                return cand
            prefs.pop(0)
        pref_map.pop(top_prio, None)
        return None

    def _wrapped_peek(q_self: Any) -> Any:
        chosen = _select_preferred_for_root(q_self)
        if chosen is not None:
            return chosen
        return orig_peek()

    def _wrapped_pop(q_self: Any) -> Any:
        chosen = _select_preferred_for_root(q_self)
        heap_list = getattr(q_self, "_heap", None)
        if chosen is None or not isinstance(heap_list, list) or not heap_list:
            return orig_pop()
        top_prio = int(getattr(chosen, "priority", 0) or 0)
        pref_map = getattr(q_self, "_spark_preferred_by_prio", None)
        if isinstance(pref_map, dict) and top_prio in pref_map:
            pref_map[top_prio] = [r for r in pref_map[top_prio] if r is not chosen]
            if not pref_map[top_prio]:
                pref_map.pop(top_prio, None)
        if chosen is heap_list[0]:
            return orig_pop()
        orig_remove = getattr(q_self, "remove_request", None)
        if callable(orig_remove):
            # P1-1 Fix: delegate non-root removal through upstream `remove_request()` so
            # queue tallies / bookkeeping callbacks stay 100% synchronized with `len(_heap)`!
            orig_remove(chosen)
            return chosen
        for idx, item in enumerate(heap_list):
            if item is chosen:
                last = heap_list.pop()
                if idx < len(heap_list):
                    heap_list[idx] = last
                    heapq.heapify(heap_list)
                return chosen
        return orig_pop()

    try:
        setattr(waiting, "_spark_preferred_by_prio", {})
        setattr(waiting, "peek_request", types.MethodType(_wrapped_peek, waiting))
        setattr(waiting, "pop_request", types.MethodType(_wrapped_pop, waiting))
        setattr(waiting, _PATCHED_QUEUE_ATTR, True)
        return True
    except (AttributeError, TypeError):
        return False


def reorder_waiting_intra_priority_by_cache(
    scheduler: Any,
    *,
    window: int = 8,
) -> bool:
    """Order equal-priority ``WAITING`` requests in the top ``window`` by deepest RAM cached prefix.

    Never mutates ``Request.__lt__`` and never leaves ``waiting._heap`` unheapified!
    When cache hits vanish or tie, ``_spark_preferred_by_prio`` is cleared to ``{}``,
    immediately restoring pure ``(priority, arrival_time)`` heap root semantics.
    """
    waiting = getattr(scheduler, "waiting", None)
    if waiting is None:
        return False

    heap_list = getattr(waiting, "_heap", None)
    if isinstance(heap_list, list):
        with contextlib.suppress(AttributeError, TypeError):
            setattr(waiting, "_spark_preferred_by_prio", {})
        if window < 2 or len(heap_list) < 2:
            return False
        kv_mgr = getattr(scheduler, "kv_cache_manager", None)
        if kv_mgr is None:
            return False
        if not _install_heap_queue_cache_overlay(waiting):
            return False

        top_candidates = heapq.nsmallest(
            min(window, len(heap_list)),
            heap_list,
            key=lambda r: (
                int(getattr(r, "priority", 0) or 0),
                float(getattr(r, "arrival_time", 0.0) or 0.0),
            ),
        )
        by_prio: dict[int, list[tuple[int, float, int, Any]]] = {}
        for idx, req in enumerate(top_candidates):
            if not _is_plain_waiting(req):
                continue
            prio = int(getattr(req, "priority", 0) or 0)
            cached = get_ram_cached_tokens(scheduler, req)
            arr = float(getattr(req, "arrival_time", 0.0) or 0.0)
            by_prio.setdefault(prio, []).append((cached, arr, idx, req))

        pref_map: dict[int, list[Any]] = {}
        reordered_any = False
        for prio, group in by_prio.items():
            if len(group) < 2:
                continue
            arrival_order = [entry[3] for entry in sorted(group, key=lambda x: (x[1], x[2]))]
            cache_order = [
                entry[3] for entry in sorted(group, key=lambda x: (-x[0], x[1], x[2]))
            ]
            if any(a is not b for a, b in zip(arrival_order, cache_order)):
                pref_map[prio] = cache_order
                reordered_any = True

        setattr(waiting, "_spark_preferred_by_prio", pref_map)
        if reordered_any:
            _STATS.intra_priority_reorders += 1
        return reordered_any

    # Sequence / deque / FCFSRequestQueue path
    if window < 2 or len(waiting) < 2 or getattr(scheduler, "kv_cache_manager", None) is None:
        return False
    head = list(itertools.islice(waiting, window))
    slots = [i for i, req in enumerate(head) if _is_plain_waiting(req)]
    if len(slots) < 2:
        return False
    cached = {i: get_ram_cached_tokens(scheduler, head[i]) for i in slots}
    reordered = list(head)
    changed = False
    run_start = 0
    while run_start < len(slots):
        base_p = int(getattr(head[slots[run_start]], "priority", 0) or 0)
        run_end = run_start + 1
        while (
            run_end < len(slots)
            and int(getattr(head[slots[run_end]], "priority", 0) or 0) == base_p
        ):
            run_end += 1
        group_slots = slots[run_start:run_end]
        if len(group_slots) >= 2:
            order = sorted(group_slots, key=lambda idx: (-cached[idx], idx))
            if order != group_slots:
                changed = True
                for dst_slot, src_slot in zip(group_slots, order):
                    reordered[dst_slot] = head[src_slot]
        run_start = run_end
    if not changed:
        return False

    remove_requests = getattr(waiting, "remove_requests", None)
    prepend_request = getattr(waiting, "prepend_request", None)
    if callable(remove_requests) and callable(prepend_request):
        remove_requests(head)
        for req in reversed(reordered):
            prepend_request(req)
        _STATS.intra_priority_reorders += 1
        return True
    if isinstance(waiting, list):
        waiting[: len(reordered)] = reordered
        _STATS.intra_priority_reorders += 1
        return True
    return False


def estimate_waiting_admission_headroom_mib(
    scheduler: Any,
    cfg: SchedulerPriorityConfig | None = None,
) -> float:
    """Estimate transient GB10 UMA headroom (MiB) needed to admit the next waiting request.

    Projects the incoming chunk's uncached token footprint (clamped to
    ``max_num_scheduled_tokens`` / ``max_num_batched_tokens``) using
    ``cfg.uma_alloc_per_1k_tok_mib`` (scaled to 25% when a prefill chunk is
    already active on the shared workspace pool), ensuring ``avail_mib - projected_mib``
    stays above ``cfg.uma_admission_floor_mib`` (default 1,536 MiB; set 2,048 MiB with UMA-Saver strip modes).
    """
    eff_cfg = cfg or SchedulerPriorityConfig.from_env()
    rate = float(getattr(eff_cfg, "uma_alloc_per_1k_tok_mib", 32.0) or 0.0)
    if rate <= 0.0:
        return 0.0
    step_budget = int(
        getattr(
            scheduler,
            "max_num_scheduled_tokens",
            getattr(scheduler, "max_num_batched_tokens", 8320),
        )
        or 8320
    )
    step_budget = max(256, step_budget)
    cand_req: Any = None
    for q_name in ("waiting", "async_kv_waiting", "skipped_waiting"):
        q = getattr(scheduler, q_name, None)
        if not q:
            continue
        peek_fn = getattr(q, "peek_request", None)
        if callable(peek_fn):
            with contextlib.suppress(Exception):
                cand_req = peek_fn()
        if cand_req is None:
            heap_list = getattr(q, "_heap", None)
            if isinstance(heap_list, list) and heap_list:
                cand_req = heap_list[0]
            else:
                for item in q:
                    cand_req = item
                    break
        if cand_req is not None:
            break
    if cand_req is None:
        return 0.0
    num_tokens = max(0, int(getattr(cand_req, "num_tokens", 0) or 0))
    if num_tokens <= 0:
        return 0.0
    computed = _get_effective_waiting_computed_tokens(scheduler, cand_req)
    uncached = max(0, num_tokens - computed)
    if uncached <= 0:
        uncached = min(256, num_tokens)
    chunk_tokens = min(uncached, step_budget)
    has_active_prefill = any(
        getattr(r, "is_prefill_chunk", False)
        for r in getattr(scheduler, "running", ())
    )
    eff_rate = rate * (0.25 if has_active_prefill else 1.0)
    return round((float(chunk_tokens) / 1024.0) * eff_rate, 2)


def _admission_is_open(scheduler: Any) -> bool:
    pause_state = getattr(scheduler, "_pause_state", None)
    unpaused = getattr(pause_state, "name", "UNPAUSED") == "UNPAUSED"
    max_active = int(
        getattr(
            scheduler,
            "max_num_active_reqs",
            getattr(scheduler, "max_num_running_reqs", 10),
        )
        or 10
    )
    running = getattr(scheduler, "running", ())
    streaming_wait = int(
        getattr(scheduler, "num_waiting_for_streaming_input", 0) or 0
    )
    return unpaused and (len(running) + streaming_wait) < max_active


def _iter_waiting_candidates(scheduler: Any, scan: int = 16):
    checked = 0
    queues = (
        getattr(scheduler, "kv_holding_waiting", ()),
        getattr(scheduler, "skipped_waiting", ()),
        getattr(scheduler, "waiting", ()),
    )
    for queue in queues:
        if not queue:
            continue
        heap_list = getattr(queue, "_heap", None)
        iterable = (
            heapq.nsmallest(min(scan, len(heap_list)), heap_list)
            if isinstance(heap_list, list)
            else queue
        )
        for req in iterable:
            if checked >= scan:
                return
            checked += 1
            if not _is_waiting_or_preempted(req):
                continue
            if getattr(req, "num_stale_output_tokens", 0) and not getattr(
                req, "drop_stale_output", False
            ):
                continue
            yield req


def _get_base_max_parallel_prefills(scheduler: Any) -> int:
    override_base = getattr(scheduler, "_spark_base_max_parallel_prefills", None)
    if override_base is not None:
        return int(override_base or 0)
    return int(getattr(scheduler, "max_parallel_prefills", 0) or 0)


def _count_runnable_decodes(scheduler: Any) -> int:
    needs_no_more = getattr(scheduler, "_needs_no_more_steps", lambda _r: False)
    cur_step = int(getattr(scheduler, "current_step", 0) or 0)
    return sum(
        1
        for r in getattr(scheduler, "running", ())
        if not getattr(r, "is_prefill_chunk", False)
        and not needs_no_more(r)
        and cur_step >= int(getattr(r, "next_decode_eligible_step", 0) or 0)
    )


def _can_priority_preempt_inflight_cap(
    scheduler: Any,
    waiting_req: Any,
    cfg: SchedulerPriorityConfig,
) -> bool:
    """Return True when multi-chunk ``waiting_req`` can preempt lower-priority ``_inflight_prefills``.

    Preserves both critical engine invariants:
    1. **Continuous KV block reservations (P0-3)**: NEVER removes any request from
       ``self._inflight_prefills``; enforces a strict per-priority-tier cap of
       ``base_max_par`` (e.g. ``1``) in-flight prefill(s) with ``priority <= waiting_req.priority``
       and an overall cap of ``cfg.max_preempting_parallel_prefills``.
    2. **Single paused-carry-slot invariant**: NEVER elevates ``max_parallel_prefills`` while
       ``self._paused_prefill is not None`` (mid-segment GPU carry).
    """
    if not cfg.priority_preemption or not _is_priority_policy(scheduler):
        return False
    if getattr(scheduler, "_paused_prefill", None) is not None:
        return False
    if getattr(scheduler, "_spark_kv_blocked_backoff", False):
        return False
    base_max_par = _get_base_max_parallel_prefills(scheduler)
    if base_max_par <= 0:
        return True
    inflight = getattr(scheduler, "_inflight_prefills", ())
    if len(inflight) < base_max_par:
        return True
    max_total = max(base_max_par, int(cfg.max_preempting_parallel_prefills))
    if len(inflight) >= max_total:
        return False
    w_prio = int(getattr(waiting_req, "priority", 0) or 0)
    same_or_higher = sum(
        1
        for inf_req in inflight
        if int(getattr(inf_req, "priority", 0) or 0) <= w_prio
    )
    return same_or_higher < base_max_par


def _waiting_can_admit_under_parallel_prefill_cap(
    scheduler: Any,
    req: Any,
    computed: int,
    num_runnable_decodes: int,
    *,
    for_paused_carry: bool,
    allow_priority_inflight_preempt: bool = True,
    config: SchedulerPriorityConfig | None = None,
) -> bool:
    """Return True only when ``req`` can actually be admitted on this step without
    starting a 2nd GPU carry slot or violating per-priority ``max_parallel_prefills``."""
    num_tokens = int(getattr(req, "num_tokens", 0) or 0)
    remaining = num_tokens - computed
    if remaining <= 0:
        return False
    seg_cfg = getattr(scheduler, "_prefill_segments_cfg", None)
    min_tokens = int(getattr(seg_cfg, "min_tokens", 0) or 0)

    if for_paused_carry:
        segments_on = (
            callable(getattr(scheduler, "_prefill_segments_enabled", None))
            and scheduler._prefill_segments_enabled()
        )
        if segments_on:
            return min_tokens > 0 and remaining < min_tokens

    # Use the SINGLE shared `_prefill_finishes_in_chunk` predicate used by `U/scheduler.py:1682`!
    finishes_fn = getattr(scheduler, "_prefill_finishes_in_chunk", None)
    is_single_chunk = bool(
        callable(finishes_fn) and finishes_fn(computed, num_tokens, num_runnable_decodes)
    )
    if is_single_chunk:
        return True

    if for_paused_carry:
        return False

    base_max_par = _get_base_max_parallel_prefills(scheduler)
    inflight = getattr(scheduler, "_inflight_prefills", ())
    if base_max_par <= 0 or len(inflight) < base_max_par:
        return True
    if allow_priority_inflight_preempt:
        cfg = config or SchedulerPriorityConfig.from_env()
        if _can_priority_preempt_inflight_cap(scheduler, req, cfg):
            return True
    return False


def should_preempt_prefill_for_priority(
    scheduler: Any,
    active_prefill_req: Any,
    *,
    for_paused_carry: bool = False,
    num_runnable_decodes: int = 0,
    allow_multi_chunk_waiting: bool = True,
    config: SchedulerPriorityConfig | None = None,
) -> bool:
    """Return True when a DISTINCT eligible higher-priority request can run immediately."""
    cfg = config or SchedulerPriorityConfig.from_env()
    if not cfg.priority_preemption or not _is_priority_policy(scheduler):
        return False
    active_prio = int(getattr(active_prefill_req, "priority", 0) or 0)
    active_id = getattr(active_prefill_req, "request_id", None)
    needs_no_more = getattr(scheduler, "_needs_no_more_steps", lambda _r: False)
    ec_pending = getattr(scheduler, "_ec_transfer_pending", lambda _r, _n: False)
    cur_step = int(getattr(scheduler, "current_step", 0) or 0)

    # 1. Distinct higher-priority runnable request already in self.running
    for req in getattr(scheduler, "running", ()):
        if req is active_prefill_req or getattr(req, "request_id", None) == active_id:
            continue
        if int(getattr(req, "priority", 0) or 0) >= active_prio:
            continue
        if needs_no_more(req):
            continue
        if cur_step < int(getattr(req, "next_decode_eligible_step", 0) or 0):
            continue
        out_ph = int(getattr(req, "num_output_placeholders", 0) or 0)
        comp = int(getattr(req, "num_computed_tokens", 0) or 0)
        if ec_pending(req, comp - out_ph):
            continue
        if not getattr(req, "is_prefill_chunk", False):
            return True
        if not for_paused_carry:
            return True
        seg_cfg = getattr(scheduler, "_prefill_segments_cfg", None)
        min_tokens = int(getattr(seg_cfg, "min_tokens", 0) or 0)
        if min_tokens > 0 and 0 < (int(req.num_tokens) - comp) < min_tokens:
            return True

    # 2. Distinct higher-priority admissible waiting request
    # P0 (#392): Honor `_spark_kv_blocked_backoff` BEFORE scanning waiting candidates (including
    # single-chunk short waiters!) while preserving running-request priority checks above.
    if not _admission_is_open(scheduler) or getattr(
        scheduler, "_spark_kv_blocked_backoff", False
    ):
        return False
    finishes_fn = getattr(scheduler, "_prefill_finishes_in_chunk", None)
    for req in _iter_waiting_candidates(scheduler, scan=16):
        if req is active_prefill_req or getattr(req, "request_id", None) == active_id:
            continue
        if int(getattr(req, "priority", 0) or 0) >= active_prio:
            continue
        comp = _get_effective_waiting_computed_tokens(scheduler, req)
        if not allow_multi_chunk_waiting:
            num_tokens = int(getattr(req, "num_tokens", 0) or 0)
            if not (
                callable(finishes_fn)
                and finishes_fn(comp, num_tokens, num_runnable_decodes)
            ):
                continue
        if _waiting_can_admit_under_parallel_prefill_cap(
            scheduler,
            req,
            comp,
            num_runnable_decodes,
            for_paused_carry=for_paused_carry,
            config=cfg,
        ):
            return True
    return False


def _has_higher_priority_admissible_prefill_for_segment_slot(
    scheduler: Any,
    active_prefill_req: Any,
    *,
    num_runnable_decodes: int = 0,
    config: SchedulerPriorityConfig | None = None,
) -> bool:
    """Return True when a higher-priority *prefill* (not an already-running decode) should
    take the ``_spark_plan_prefill_segment`` slot ahead of ``active_prefill_req``.

    Crucially ignores running decode requests so ``force_start=True`` still allows a
    background ``+10`` prefill to advance by one 2-layer segment when ``waiting`` has
    no higher-priority admissible prefill (zero background starvation under decode!).
    """
    cfg = config or SchedulerPriorityConfig.from_env()
    if not cfg.priority_preemption or not _is_priority_policy(scheduler):
        return False
    running = getattr(scheduler, "running", ())
    if active_prefill_req not in running:
        return False

    active_prio = int(getattr(active_prefill_req, "priority", 0) or 0)
    active_id = getattr(active_prefill_req, "request_id", None)
    needs_no_more = getattr(scheduler, "_needs_no_more_steps", lambda _r: False)
    ec_pending = getattr(scheduler, "_ec_transfer_pending", lambda _r, _n: False)

    for req in running:
        if req is active_prefill_req or getattr(req, "request_id", None) == active_id:
            continue
        if not getattr(req, "is_prefill_chunk", False):
            continue
        if int(getattr(req, "priority", 0) or 0) >= active_prio:
            continue
        if needs_no_more(req):
            continue
        out_ph = int(getattr(req, "num_output_placeholders", 0) or 0)
        comp = int(getattr(req, "num_computed_tokens", 0) or 0)
        if ec_pending(req, comp - out_ph):
            continue
        return True

    if not _admission_is_open(scheduler) or getattr(
        scheduler, "_spark_kv_blocked_backoff", False
    ):
        return False
    for req in _iter_waiting_candidates(scheduler, scan=16):
        if req is active_prefill_req or getattr(req, "request_id", None) == active_id:
            continue
        if int(getattr(req, "priority", 0) or 0) >= active_prio:
            continue
        comp = _get_effective_waiting_computed_tokens(scheduler, req)
        if _waiting_can_admit_under_parallel_prefill_cap(
            scheduler,
            req,
            comp,
            num_runnable_decodes,
            for_paused_carry=False,
            config=cfg,
        ):
            return True
    return False


def _get_fairness_wait_since(req: Any, default_now: float) -> float:
    """Return wall-clock timestamp since ``req`` last received foreground prefill service."""
    since = getattr(req, "_spark_fairness_wait_since", None)
    if since is not None:
        return float(since)
    arr = getattr(req, "arrival_time", None)
    return float(arr) if arr is not None else float(default_now)


def _select_foreground_fairness_grant(
    scheduler: Any,
    now_wall: float,
    cfg: SchedulerPriorityConfig,
) -> tuple[Any | None, bool]:
    """Select the oldest-unserved eligible foreground prefill for one ``-10`` overlay turn.

    Returns ``(granted_req_or_None, has_any_eligible_fg_prefill)``.
    Under ``SPARK_V071_PRIORITY_FAIRNESS=1``:
      - Guarantees one eligible foreground segment/chunk after ``cfg.max_priority_yield_streak``
        consecutive priority yields OR ``cfg.fg_control_tie_wait_s`` seconds waiting since
        arrival / last prefill service.
      - Strictly preserves ``_paused_prefill`` single-carry-slot semantics,
        ``_inflight_prefills`` KV reservations, ``_spark_kv_blocked_backoff``,
        ``prefill_hold``, and external / UMA pause states (``PAUSED_ALL`` / ``PAUSED_NEW``).
    """
    if not cfg.priority_fairness or not _is_priority_policy(scheduler):
        return None, False

    pause_state = getattr(scheduler, "_pause_state", None)
    if getattr(pause_state, "name", "UNPAUSED") == "PAUSED_ALL":
        return None, False
    if bool(getattr(getattr(scheduler, "prefill_hold", None), "hold", False)):
        return None, False

    streak = int(getattr(scheduler, "_spark_priority_yield_streak", 0) or 0)
    tie_wait_s = float(cfg.fg_control_tie_wait_s)
    streak_due = streak >= int(cfg.max_priority_yield_streak)
    needs_no_more = getattr(scheduler, "_needs_no_more_steps", lambda _r: False)
    ec_pending = getattr(scheduler, "_ec_transfer_pending", lambda _r, _n: False)
    num_dec = _count_runnable_decodes(scheduler)
    running_reqs = getattr(scheduler, "running", ()) or ()

    paused = getattr(scheduler, "_paused_prefill", None)
    if paused is not None:
        paused_req = getattr(scheduler, "requests", {}).get(paused.req_id)
        if (
            paused_req is not None
            and paused_req in running_reqs
            and not needs_no_more(paused_req)
            and _is_foreground_fairness_eligible(paused_req)
        ):
            out_ph_p = int(getattr(paused_req, "num_output_placeholders", 0) or 0)
            comp_p = int(getattr(paused_req, "num_computed_tokens", 0) or 0)
            if not ec_pending(paused_req, comp_p - out_ph_p):
                since_p = _get_fairness_wait_since(paused_req, float(now_wall))
                waited = max(0.0, float(now_wall) - since_p)
                if streak_due or (tie_wait_s >= 0.0 and waited >= tie_wait_s):
                    return paused_req, True
                return None, True

    candidates: list[tuple[float, float, int, Any]] = []
    has_any_fg = False
    seq_idx = 0

    if paused is None:
        for req in running_reqs:
            if not getattr(req, "is_prefill_chunk", False):
                continue
            if not _is_foreground_fairness_eligible(req):
                continue
            if needs_no_more(req):
                continue
            out_ph = int(getattr(req, "num_output_placeholders", 0) or 0)
            comp = int(getattr(req, "num_computed_tokens", 0) or 0)
            if ec_pending(req, comp - out_ph):
                continue
            has_any_fg = True
            arr = getattr(req, "arrival_time", None)
            arr_f = float(arr) if arr is not None else float(now_wall)
            since_f = _get_fairness_wait_since(req, float(now_wall))
            waited = max(0.0, float(now_wall) - since_f)
            if streak_due or (tie_wait_s >= 0.0 and waited >= tie_wait_s):
                candidates.append((since_f, arr_f, seq_idx, req))
            seq_idx += 1

    if _admission_is_open(scheduler) and not getattr(
        scheduler, "_spark_kv_blocked_backoff", False
    ):
        for queue in (
            getattr(scheduler, "kv_holding_waiting", ()),
            getattr(scheduler, "skipped_waiting", ()),
            getattr(scheduler, "waiting", ()),
        ):
            if not queue:
                continue
            heap_list = getattr(queue, "_heap", None)
            iterable = heap_list if isinstance(heap_list, list) else queue
            for req in iterable:
                if not _is_waiting_or_preempted(req):
                    continue
                if getattr(req, "num_stale_output_tokens", 0) and not getattr(
                    req, "drop_stale_output", False
                ):
                    continue
                if not _is_foreground_fairness_eligible(req):
                    continue
                comp = _get_effective_waiting_computed_tokens(scheduler, req)
                if not _waiting_can_admit_under_parallel_prefill_cap(
                    scheduler,
                    req,
                    comp,
                    num_dec,
                    for_paused_carry=(paused is not None),
                    config=cfg,
                ):
                    continue
                has_any_fg = True
                arr = getattr(req, "arrival_time", None)
                arr_f = float(arr) if arr is not None else float(now_wall)
                since_f = _get_fairness_wait_since(req, float(now_wall))
                waited = max(0.0, float(now_wall) - since_f)
                if streak_due or (tie_wait_s >= 0.0 and waited >= tie_wait_s):
                    candidates.append((since_f, arr_f, seq_idx, req))
                seq_idx += 1

    if not candidates:
        return None, has_any_fg
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][3], True


def _ensure_effective_max_parallel_prefills(
    scheduler: Any, cfg: SchedulerPriorityConfig
) -> None:
    """Fix ``U/mixin.py:153-156`` ``None -> 0`` fallback when ``--prefill-yield short`` omits ``--max-parallel-prefills``."""
    if cfg.default_max_parallel_prefills_on_yield <= 0:
        return
    if not getattr(scheduler, "prefill_yield", False):
        return
    cur_max_par = getattr(scheduler, "max_parallel_prefills", None)
    if cur_max_par is None or int(cur_max_par) <= 0:
        with contextlib.suppress(AttributeError, TypeError):
            scheduler.max_parallel_prefills = int(
                cfg.default_max_parallel_prefills_on_yield
            )


def install_cpu_thread_cap_hook(
    cpu_affinity_mod: Any | None = None,
    *,
    config: SchedulerPriorityConfig | None = None,
) -> bool:
    """Cap PyTorch intraop threads to ``OMP_NUM_THREADS`` and set passive OpenMP + interop=1."""
    global _CPU_HOOK_INSTALLED, _INTEROP_SET_DONE

    cfg = config or SchedulerPriorityConfig.from_env()
    if not cfg.enabled or not cfg.cap_torch_threads:
        return False

    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")

    def _effective_thread_cap(requested: int) -> int:
        raw_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
        if raw_omp.isdigit() and int(raw_omp) >= 1:
            return max(1, min(int(requested), int(raw_omp)))
        return max(1, int(requested))

    def _apply_torch_caps_if_loaded(requested: int | None = None) -> None:
        global _INTEROP_SET_DONE
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return
        raw_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
        target_threads: int | None = None
        if requested is not None:
            target_threads = _effective_thread_cap(requested)
        elif raw_omp.isdigit() and int(raw_omp) >= 1:
            target_threads = int(raw_omp)
        if target_threads is not None and hasattr(torch_mod, "set_num_threads"):
            with contextlib.suppress(Exception):
                torch_mod.set_num_threads(int(target_threads))
                _STATS.torch_thread_caps += 1
        if not _INTEROP_SET_DONE and hasattr(torch_mod, "set_num_interop_threads"):
            try:
                cur_interop = (
                    int(torch_mod.get_num_interop_threads())
                    if hasattr(torch_mod, "get_num_interop_threads")
                    else None
                )
                if cur_interop != 1:
                    torch_mod.set_num_interop_threads(1)
                _INTEROP_SET_DONE = True
            except RuntimeError:
                _INTEROP_SET_DONE = True
            except Exception:
                pass

    _apply_torch_caps_if_loaded()

    mod = cpu_affinity_mod
    is_default = mod is None
    if is_default:
        if _CPU_HOOK_INSTALLED:
            return True
        try:
            import spark_ds41.worker.cpu_affinity as _ca_mod

            mod = _ca_mod
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False

    if getattr(mod, _PATCHED_CPU_ATTR, False):
        if is_default:
            _CPU_HOOK_INSTALLED = True
        return True

    orig_set_torch = getattr(mod, "_set_torch_threads", None)
    if callable(orig_set_torch):

        def _wrapped_set_torch_threads(num_threads: int) -> None:
            if int(num_threads) < 1:
                return
            os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
            os.environ.setdefault("GOMP_SPINCOUNT", "0")
            capped = _effective_thread_cap(int(num_threads))
            orig_set_torch(capped)
            _STATS.torch_thread_caps += 1
            _apply_torch_caps_if_loaded(capped)

        setattr(mod, "_set_torch_threads", _wrapped_set_torch_threads)

    orig_cfg_omp = getattr(mod, "_configure_omp_environment", None)
    if callable(orig_cfg_omp):

        def _wrapped_configure_omp(
            num_threads: int | None = None,
            *,
            force_threads: bool = False,
        ) -> None:
            os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
            os.environ.setdefault("GOMP_SPINCOUNT", "0")
            capped = (
                _effective_thread_cap(int(num_threads))
                if (num_threads is not None and int(num_threads) >= 1)
                else num_threads
            )
            orig_cfg_omp(capped, force_threads=force_threads)

        setattr(mod, "_configure_omp_environment", _wrapped_configure_omp)

    setattr(mod, _PATCHED_CPU_ATTR, True)
    if is_default:
        _CPU_HOOK_INSTALLED = True
    return True


def install_scheduler_priority_hook(
    scheduler_cls: Any | None = None,
    *,
    cpu_affinity_mod: Any | None = None,
    config: SchedulerPriorityConfig | None = None,
) -> bool:
    """Idempotently patch ``Scheduler`` / ``SparkSchedulerMixin`` and ``cpu_affinity``."""
    global _HOOK_INSTALLED

    cfg = config or SchedulerPriorityConfig.from_env()
    if not cfg.enabled:
        record_hook_status(
            HOOK_NAME,
            "idle",
            reason="SPARK_SCHEDULER_PRIORITY_HOOK=0",
        )
        return False

    cpu_ok = install_cpu_thread_cap_hook(cpu_affinity_mod, config=cfg)

    is_default = scheduler_cls is None
    if is_default:
        if _HOOK_INSTALLED:
            return True
        for mod_name, attr_name in (
            ("vllm.v1.core.sched.scheduler", "Scheduler"),
            ("spark_ds41.scheduler.mixin", "SparkSchedulerMixin"),
        ):
            try:
                mod = __import__(mod_name, fromlist=[attr_name])
                cls = getattr(mod, attr_name, None)
                if cls is not None:
                    scheduler_cls = cls
                    break
            except (ImportError, AttributeError, RuntimeError, OSError):
                continue
        if scheduler_cls is None:
            if cpu_ok:
                record_hook_status(
                    HOOK_NAME,
                    "on",
                    detail={"cpu_thread_cap_only": True},
                )
                return True
            record_hook_status(
                HOOK_NAME,
                "off",
                reason="vLLM Scheduler / SparkSchedulerMixin not importable",
                fix="Run inside EngineCore / Worker container",
            )
            return False

    if getattr(scheduler_cls, _PATCHED_SCHED_ATTR, False):
        if is_default:
            _HOOK_INSTALLED = True
        record_hook_status(HOOK_NAME, "on", detail={"cpu_thread_cap": cpu_ok})
        return True

    patched_any = False

    # 0. Wrap `_spark_init_scheduler` to establish explicit max_parallel_prefills >= 1 under prefill_yield
    orig_spark_init = getattr(scheduler_cls, "_spark_init_scheduler", None)
    if callable(orig_spark_init):

        def _wrapped_spark_init_scheduler(self: Any, *args: Any, **kwargs: Any) -> Any:
            res = orig_spark_init(self, *args, **kwargs)
            _ensure_effective_max_parallel_prefills(self, cfg)
            return res

        setattr(scheduler_cls, "_spark_init_scheduler", _wrapped_spark_init_scheduler)
        patched_any = True

    # 1. Fix RAM Prefix Blindness across all 4 SparkSchedulerMixin lookup methods
    #    using the SINGLE shared `_prefill_finishes_in_chunk` predicate (zero self-yield!)
    if cfg.fix_ram_prefix_blindness:
        if hasattr(scheduler_cls, "_spark_has_runnable_non_paused"):

            def _patched_has_runnable_non_paused(self: Any, paused: Any) -> bool:
                seg_cfg = getattr(self, "_prefill_segments_cfg", None)
                min_tokens = int(getattr(seg_cfg, "min_tokens", 0) or 0)
                needs_no_more = getattr(self, "_needs_no_more_steps", lambda _r: False)
                ec_pending = getattr(self, "_ec_transfer_pending", lambda _r, _n: False)
                cur_step = int(getattr(self, "current_step", 0) or 0)
                for req in getattr(self, "running", ()):
                    if req.request_id == paused.req_id:
                        continue
                    if needs_no_more(req):
                        continue
                    if cur_step < int(getattr(req, "next_decode_eligible_step", 0) or 0):
                        continue
                    if ec_pending(
                        req,
                        req.num_computed_tokens
                        - int(getattr(req, "num_output_placeholders", 0) or 0),
                    ):
                        continue
                    if not req.is_prefill_chunk:
                        return True
                    remaining = req.num_tokens - req.num_computed_tokens
                    if 0 < remaining < min_tokens:
                        return True
                if not _admission_is_open(self):
                    return False
                num_dec = _count_runnable_decodes(self)
                finishes_fn = getattr(self, "_prefill_finishes_in_chunk", None)
                for req in _iter_waiting_candidates(self, scan=16):
                    if req.request_id == paused.req_id:
                        continue
                    computed = _get_effective_waiting_computed_tokens(self, req)
                    remaining = req.num_tokens - computed
                    if 0 < remaining < min_tokens and (
                        not callable(finishes_fn)
                        or finishes_fn(computed, req.num_tokens, num_dec)
                    ):
                        return True
                return False

            setattr(
                scheduler_cls,
                "_spark_has_runnable_non_paused",
                _patched_has_runnable_non_paused,
            )
            patched_any = True

        if hasattr(scheduler_cls, "_spark_has_long_prefill_candidate"):

            def _patched_has_long_prefill_candidate(self: Any) -> bool:
                seg_cfg = getattr(self, "_prefill_segments_cfg", None)
                min_tokens = int(getattr(seg_cfg, "min_tokens", 0) or 0)
                needs_no_more = getattr(self, "_needs_no_more_steps", lambda _r: False)
                for req in getattr(self, "running", ()):
                    if not req.is_prefill_chunk:
                        continue
                    if needs_no_more(req):
                        continue
                    if req.num_tokens - req.num_computed_tokens >= min_tokens:
                        return True
                if not _admission_is_open(self):
                    return False
                num_dec = _count_runnable_decodes(self)
                finishes_fn = getattr(self, "_prefill_finishes_in_chunk", None)
                for req in _iter_waiting_candidates(self, scan=16):
                    computed = _get_effective_waiting_computed_tokens(self, req)
                    rem = req.num_tokens - computed
                    if rem >= min_tokens or (
                        rem > 0
                        and callable(finishes_fn)
                        and not finishes_fn(computed, req.num_tokens, num_dec)
                    ):
                        return True
                return False

            setattr(
                scheduler_cls,
                "_spark_has_long_prefill_candidate",
                _patched_has_long_prefill_candidate,
            )
            patched_any = True

        if hasattr(scheduler_cls, "_spark_has_waiting_short_for_segments"):

            def _patched_has_waiting_short_for_segments(self: Any) -> bool:
                seg_cfg = getattr(self, "_prefill_segments_cfg", None)
                min_tokens = int(getattr(seg_cfg, "min_tokens", 0) or 0)
                if not _admission_is_open(self):
                    return False
                paused = getattr(self, "_paused_prefill", None)
                paused_id = getattr(paused, "req_id", None)
                num_dec = _count_runnable_decodes(self)
                finishes_fn = getattr(self, "_prefill_finishes_in_chunk", None)
                for req in _iter_waiting_candidates(self, scan=16):
                    if paused_id is not None and req.request_id == paused_id:
                        continue
                    computed = _get_effective_waiting_computed_tokens(self, req)
                    # P1 (#392): A `< min_tokens` tail that crosses an aligned chunk boundary
                    # (`not _prefill_finishes_in_chunk`) is rejected by Gate B (`U/scheduler.py:1702`)
                    # unless `force_start=True`, so it MUST NOT suppress `force_start`!
                    if 0 < req.num_tokens - computed < min_tokens and (
                        not callable(finishes_fn)
                        or finishes_fn(computed, req.num_tokens, num_dec)
                    ):
                        return True
                return False

            setattr(
                scheduler_cls,
                "_spark_has_waiting_short_for_segments",
                _patched_has_waiting_short_for_segments,
            )
            patched_any = True

        if hasattr(scheduler_cls, "_short_prefill_waiting"):

            def _patched_short_prefill_waiting(
                self: Any,
                now: float,
                scan: int = 16,
                num_runnable_decodes: int = 0,
            ) -> bool:
                del now
                checked = 0
                queues = (
                    getattr(self, "skipped_waiting", ()),
                    getattr(self, "waiting", ()),
                )
                for queue in queues:
                    if not queue:
                        continue
                    heap_list = getattr(queue, "_heap", None)
                    iterable = (
                        heapq.nsmallest(min(scan, len(heap_list)), heap_list)
                        if isinstance(heap_list, list)
                        else queue
                    )
                    for req in iterable:
                        if checked >= scan:
                            return False
                        checked += 1
                        if not _is_waiting_or_preempted(req):
                            continue
                        computed = _get_effective_waiting_computed_tokens(self, req)
                        # Strict single shared predicate with `U/scheduler.py:1682` (`_is_short_wait`)
                        if self._prefill_finishes_in_chunk(
                            computed, req.num_tokens, num_runnable_decodes
                        ):
                            return True
                return False

            setattr(
                scheduler_cls,
                "_short_prefill_waiting",
                _patched_short_prefill_waiting,
            )
            patched_any = True

    # 2. Layer-segment priority preemption (`_spark_begin_prefill_segment_step`)
    orig_seg_begin = getattr(scheduler_cls, "_spark_begin_prefill_segment_step", None)
    if cfg.priority_preemption and callable(orig_seg_begin):

        def _wrapped_begin_prefill_segment_step(self: Any, token_budget: int) -> str:
            mode = orig_seg_begin(self, token_budget)
            if mode in ("disabled", "normal"):
                return mode
            paused = getattr(self, "_paused_prefill", None)
            if paused is None:
                return mode
            paused_req = getattr(self, "requests", {}).get(paused.req_id)
            if paused_req is None or paused_req not in (
                getattr(self, "running", ()) or ()
            ):
                return mode
            grant_req = getattr(self, "_spark_fairness_grant_req", None)
            if (
                grant_req is not None
                and getattr(grant_req, "request_id", None) == paused.req_id
                and int(token_budget) > 0
                and not bool(getattr(getattr(self, "prefill_hold", None), "hold", False))
                and getattr(getattr(self, "_pause_state", None), "name", "UNPAUSED")
                != "PAUSED_ALL"
            ):
                return "resume"
            if mode != "resume":
                return mode
            if (
                int(getattr(paused, "interleaved_steps", 0) or 0)
                >= cfg.max_priority_segment_interleaves
            ):
                return mode
            if should_preempt_prefill_for_priority(
                self,
                paused_req,
                for_paused_carry=True,
                config=cfg,
            ):
                with contextlib.suppress(AttributeError, TypeError):
                    setattr(self, "_spark_step_had_priority_yield", True)
                _STATS.segment_priority_preemptions += 1
                return "interleave"
            return mode

        setattr(
            scheduler_cls,
            "_spark_begin_prefill_segment_step",
            _wrapped_begin_prefill_segment_step,
        )
        patched_any = True

    # 2b. Solo background (`priority > 0`) segmentation + `force_start=True` priority deferral (#382)
    orig_has_concurrent = getattr(
        scheduler_cls, "_spark_has_concurrent_work_for_segments", None
    )
    if cfg.priority_preemption and callable(orig_has_concurrent):

        def _wrapped_has_concurrent_work_for_segments(
            self: Any,
            request: Any,
            *,
            has_other_scheduled: bool,
            num_runnable_decodes: int,
        ) -> bool:
            if orig_has_concurrent(
                self,
                request,
                has_other_scheduled=has_other_scheduled,
                num_runnable_decodes=num_runnable_decodes,
            ):
                return True
            # Low-priority background requests (`priority > 0`, e.g. +10 compact / +5 prewarm)
            # always run segmented across `[2..38]` even when starting solo (`c_dec=0`) so any
            # arriving `-10` router or `0` chat preempts within ~60 ms instead of 1.25s!
            if _is_priority_policy(self) and int(getattr(request, "priority", 0) or 0) > 0:
                _STATS.background_solo_segmentations += 1
                return True
            return False

        setattr(
            scheduler_cls,
            "_spark_has_concurrent_work_for_segments",
            _wrapped_has_concurrent_work_for_segments,
        )
        patched_any = True

    orig_force_start = getattr(
        scheduler_cls, "_spark_should_force_start_prefill_segment", None
    )
    if cfg.priority_preemption and callable(orig_force_start):

        def _wrapped_should_force_start_prefill_segment(
            self: Any, seg_mode: str
        ) -> bool:
            if seg_mode == "normal" and _is_priority_policy(self):
                grant_req = getattr(self, "_spark_fairness_grant_req", None)
                if grant_req is not None and getattr(self, "_paused_prefill", None) is None:
                    segments_on = (
                        callable(getattr(self, "_prefill_segments_enabled", None))
                        and self._prefill_segments_enabled()
                    )
                    if segments_on:
                        finishes_fn = getattr(self, "_prefill_finishes_in_chunk", None)
                        num_dec = _count_runnable_decodes(self)
                        comp = (
                            int(getattr(grant_req, "num_computed_tokens", 0) or 0)
                            if grant_req in getattr(self, "running", ())
                            else _get_effective_waiting_computed_tokens(self, grant_req)
                        )
                        g_tok = int(getattr(grant_req, "num_tokens", 0) or 0)
                        is_single = bool(
                            callable(finishes_fn) and finishes_fn(comp, g_tok, num_dec)
                        )
                        if not is_single and g_tok > comp:
                            return True
            if orig_force_start(self, seg_mode):
                return True
            if seg_mode != "normal" or not _is_priority_policy(self):
                return False
            wait_short_fn = getattr(self, "_spark_has_waiting_short_for_segments", None)
            if callable(wait_short_fn) and wait_short_fn():
                return False
            # When c_dec == 0 (no runnable decode in self.running), setting force_start=True
            # when a higher-priority waiting prefill preempts a lower-priority running prefill
            # bypasses U/scheduler.py:1702's `_spark_yield_long` gate AND activates
            # U/scheduler.py:2161's automatic fallback if `allocate_slots` returns None (KV full).
            if _count_runnable_decodes(self) > 0:
                return False
            for r in getattr(self, "running", ()):
                if not getattr(r, "is_prefill_chunk", False):
                    continue
                if _has_higher_priority_admissible_prefill_for_segment_slot(
                    self, r, num_runnable_decodes=0, config=cfg
                ):
                    return True
            return False

        setattr(
            scheduler_cls,
            "_spark_should_force_start_prefill_segment",
            _wrapped_should_force_start_prefill_segment,
        )
        patched_any = True

    orig_plan_segment = getattr(scheduler_cls, "_spark_plan_prefill_segment", None)
    if cfg.priority_preemption and callable(orig_plan_segment):

        def _wrapped_plan_prefill_segment(
            self: Any,
            request: Any,
            num_computed_tokens: int,
            num_new_tokens: int,
            *,
            is_prefill: bool,
            has_other_scheduled: bool,
            num_runnable_decodes: int,
            force_start: bool,
            seg_mode: str,
        ) -> tuple[str, bool, tuple[tuple[int, int], ...]]:
            running = getattr(self, "running", ())
            if request in running:
                if seg_mode == "normal" and is_prefill:
                    # Keep higher-priority final stub chunks (< min_tokens) pure: prevent a
                    # trailing lower-priority background prefill from piggybacking onto the step.
                    req_prio = int(getattr(request, "priority", 0) or 0)
                    if has_other_scheduled and req_prio > 0 and _is_priority_policy(self):
                        if any(
                            r is not request
                            and int(getattr(r, "priority", 0) or 0) < req_prio
                            for r in running
                        ):
                            return "defer", False, ()

                    # Guard against double-deferral on U/scheduler.py:2168's KV-full fallback pass:
                    # if this request already deferred once in the current `schedule()` step and
                    # `WAITING` failed to admit (`not num_scheduled_tokens`), let it advance now!
                    deferred_set = getattr(self, "_spark_prio_deferred_this_step", None)
                    req_id = getattr(request, "request_id", None)
                    already_deferred = (
                        isinstance(deferred_set, set)
                        and req_id is not None
                        and req_id in deferred_set
                    )
                    if (
                        not already_deferred
                        and _has_higher_priority_admissible_prefill_for_segment_slot(
                            self,
                            request,
                            num_runnable_decodes=num_runnable_decodes,
                            config=cfg,
                        )
                    ):
                        if isinstance(deferred_set, set) and req_id is not None:
                            deferred_set.add(req_id)
                        with contextlib.suppress(AttributeError, TypeError):
                            setattr(self, "_spark_step_had_priority_yield", True)
                        _STATS.force_start_priority_defers += 1
                        return "defer", False, ()
            elif getattr(self, "_spark_base_max_parallel_prefills", None) is not None:
                # Per-request waiting guard when `self.max_parallel_prefills` was temporarily
                # elevated for a higher-priority boundary-straddling prefill: prevent a trailing
                # lower- or equal-priority multi-chunk waiting request from sneaking through if
                # the head request was skipped mid-loop (e.g. `load_kv_async` / encoder cap).
                finishes_fn = getattr(self, "_prefill_finishes_in_chunk", None)
                req_tokens = int(getattr(request, "num_tokens", 0) or 0)
                is_single = bool(
                    callable(finishes_fn)
                    and finishes_fn(num_computed_tokens, req_tokens, num_runnable_decodes)
                )
                if not is_single and not _waiting_can_admit_under_parallel_prefill_cap(
                    self,
                    request,
                    num_computed_tokens,
                    num_runnable_decodes,
                    for_paused_carry=(seg_mode == "interleave"),
                    config=cfg,
                ):
                    return "defer", False, ()

            return orig_plan_segment(
                self,
                request,
                num_computed_tokens,
                num_new_tokens,
                is_prefill=is_prefill,
                has_other_scheduled=has_other_scheduled,
                num_runnable_decodes=num_runnable_decodes,
                force_start=force_start,
                seg_mode=seg_mode,
            )

        setattr(
            scheduler_cls,
            "_spark_plan_prefill_segment",
            _wrapped_plan_prefill_segment,
        )
        patched_any = True

    # 3. Step-yield priority preemption (`_spark_begin_step_yield`) — NEVER yields without an in-flight prefill
    #    and a `yield_long`-compatible beneficiary (running decode or single-chunk waiting prefill; multi-chunk
    #    waiting prefills preempt via `_wrapped_plan_prefill_segment` so `U/scheduler.py:1702` never blocks them!)
    orig_step_yield = getattr(scheduler_cls, "_spark_begin_step_yield", None)
    if callable(orig_step_yield):

        def _wrapped_begin_step_yield(
            self: Any,
            long_prefill_threshold: int,
            token_budget: int,
        ) -> tuple[float, bool, bool, bool, int]:
            _ensure_effective_max_parallel_prefills(self, cfg)
            yield_now, interleave_due, short_wait, yield_long, num_dec = orig_step_yield(
                self, long_prefill_threshold, token_budget
            )
            has_inflight_long = bool(getattr(self, "_inflight_prefills", None)) or any(
                getattr(r, "is_prefill_chunk", False)
                for r in getattr(self, "running", ())
            )
            # P0-2 Fix: if there is NO in-flight prefill in `running` / `_inflight_prefills`,
            # NEVER arm `yield_long` (prevents a waiting request from yielding to itself!).
            if not has_inflight_long:
                return yield_now, False, False, False, num_dec

            grant_req = getattr(self, "_spark_fairness_grant_req", None)
            if (
                grant_req is not None
                and getattr(self, "_paused_prefill", None) is None
                and _is_priority_policy(self)
            ):
                finishes_fn = getattr(self, "_prefill_finishes_in_chunk", None)
                comp = (
                    int(getattr(grant_req, "num_computed_tokens", 0) or 0)
                    if grant_req in getattr(self, "running", ())
                    else _get_effective_waiting_computed_tokens(self, grant_req)
                )
                g_tok = int(getattr(grant_req, "num_tokens", 0) or 0)
                is_single = bool(
                    callable(finishes_fn) and finishes_fn(comp, g_tok, num_dec)
                )
                if is_single:
                    return yield_now, interleave_due, True, yield_long, num_dec
                segments_on = (
                    callable(getattr(self, "_prefill_segments_enabled", None))
                    and self._prefill_segments_enabled()
                )
                if not segments_on:
                    return yield_now, False, False, False, num_dec

            if not yield_long and cfg.priority_preemption and _is_priority_policy(self):
                paused = getattr(self, "_paused_prefill", None)
                for req in getattr(self, "running", ()):
                    if not getattr(req, "is_prefill_chunk", False):
                        continue
                    if paused is not None and req.request_id == paused.req_id:
                        continue
                    if should_preempt_prefill_for_priority(
                        self,
                        req,
                        for_paused_carry=False,
                        num_runnable_decodes=num_dec,
                        allow_multi_chunk_waiting=False,
                        config=cfg,
                    ):
                        if yield_now <= 0.0:
                            yield_now = time.monotonic()
                        short_wait = True
                        yield_long = True
                        with contextlib.suppress(AttributeError, TypeError):
                            setattr(self, "_spark_step_had_priority_yield", True)
                        _STATS.chunk_priority_preemptions += 1
                        break
            return yield_now, interleave_due, short_wait, yield_long, num_dec

        setattr(scheduler_cls, "_spark_begin_step_yield", _wrapped_begin_step_yield)
        patched_any = True

    # 4. Wrap `schedule()` for aging, heap-safe intra-priority cache tie-break, & running prefill priority order
    #    (P0-3: NEVER mutates `self._inflight_prefills`, preserving continuous KV block reservations!)
    orig_schedule = getattr(scheduler_cls, "schedule", None)
    if callable(orig_schedule):

        def _wrapped_schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
            _ensure_effective_max_parallel_prefills(self, cfg)
            is_prio = _is_priority_policy(self)
            now_wall = time.time()
            for r_cur in getattr(self, "running", ()):
                _get_or_stamp_base_priority(r_cur)
            if is_prio and cfg.priority_aging_s > 0.0:
                apply_priority_aging_to_queue(
                    getattr(self, "waiting", None),
                    now_wall,
                    cfg.priority_aging_s,
                )
            elif is_prio and cfg.priority_fairness:
                w_q = getattr(self, "waiting", None)
                w_items = getattr(w_q, "_heap", None)
                for r_w in (w_items if isinstance(w_items, list) else (w_q or ())):
                    _get_or_stamp_base_priority(r_w)
            if is_prio and cfg.cache_tiebreak_window >= 2:
                reorder_waiting_intra_priority_by_cache(
                    self, window=cfg.cache_tiebreak_window
                )

            # v0.7.1-S2 (`SPARK_V071_PRIORITY_FAIRNESS=1`): bounded priority yielding
            # (`max_priority_yield_streak=6` OR `fg_control_tie_wait_s=12.0`s since last
            # prefill service) via an oldest-unserved effective `-10` overlay on at most ONE
            # eligible foreground prefill. EVERY priority, heap, `max_parallel_prefills`,
            # and `_pause_state` mutation executes strictly inside `try:` so `finally:`
            # restores all 3 waiting queues (`kv_holding_waiting`, `skipped_waiting`, `waiting`)
            # and scheduler invariants unconditionally even on mid-setup exceptions.
            fairness_queue_attrs = (
                "kv_holding_waiting",
                "skipped_waiting",
                "waiting",
            )
            fg_grant_req: Any = None
            has_any_fg_prefill = False
            saved_fg_prio: int | None = None
            fg_overlay_prio: int | None = None
            fg_reordered_seq_backups: dict[str, list[Any]] = {}
            saved_max_par = int(getattr(self, "max_parallel_prefills", 0) or 0)
            did_elevate_max_par = False
            saved_pause_state = getattr(self, "_pause_state", None)
            injected_pause_state: Any = None
            did_uma_pause_new = False
            prio_deferred_this_step: set[str] = set()

            if is_prio and cfg.priority_fairness:
                for q_attr_s in ("kv_holding_waiting", "skipped_waiting"):
                    q_s = getattr(self, q_attr_s, None)
                    if not q_s:
                        continue
                    hp_s = getattr(q_s, "_heap", None)
                    for r_s in hp_s if isinstance(hp_s, list) else q_s:
                        _get_or_stamp_base_priority(r_s)

            try:
                with contextlib.suppress(AttributeError, TypeError):
                    setattr(self, "_spark_fairness_grant_req", None)
                    setattr(self, "_spark_step_had_priority_yield", False)
                    setattr(
                        self, "_spark_prio_deferred_this_step", prio_deferred_this_step
                    )
                    setattr(self, "_spark_base_max_parallel_prefills", None)

                if is_prio and cfg.priority_fairness:
                    fg_grant_req, has_any_fg_prefill = _select_foreground_fairness_grant(
                        self, now_wall, cfg
                    )
                    if fg_grant_req is not None:
                        saved_fg_prio = int(getattr(fg_grant_req, "priority", 0) or 0)
                        top_ctrl_prio = -10
                        for q_attr_c in fairness_queue_attrs:
                            q_c = getattr(self, q_attr_c, None)
                            if not q_c:
                                continue
                            hp_c = getattr(q_c, "_heap", None)
                            if isinstance(hp_c, list) and hp_c:
                                top_ctrl_prio = min(
                                    top_ctrl_prio,
                                    int(getattr(hp_c[0], "priority", 0) or 0),
                                )
                            elif isinstance(q_c, list) and q_c:
                                top_ctrl_prio = min(
                                    top_ctrl_prio,
                                    min(
                                        int(getattr(item, "priority", 0) or 0)
                                        for item in q_c
                                    ),
                                )
                        for r_run in getattr(self, "running", ()):
                            top_ctrl_prio = min(
                                top_ctrl_prio,
                                int(getattr(r_run, "priority", 0) or 0),
                            )
                        fg_overlay_prio = min(-10, top_ctrl_prio)
                        with contextlib.suppress(AttributeError, TypeError):
                            fg_grant_req.priority = fg_overlay_prio
                            setattr(fg_grant_req, "_spark_fairness_overlay_active", True)
                            setattr(self, "_spark_fairness_grant_req", fg_grant_req)
                        for q_attr_o in fairness_queue_attrs:
                            q_o = getattr(self, q_attr_o, None)
                            if q_o is None:
                                continue
                            hp_o = getattr(q_o, "_heap", None)
                            if isinstance(hp_o, list):
                                if any(item is fg_grant_req for item in hp_o):
                                    heapq.heapify(hp_o)
                                    if _install_heap_queue_cache_overlay(q_o):
                                        pref_map = getattr(
                                            q_o, "_spark_preferred_by_prio", None
                                        )
                                        if not isinstance(pref_map, dict):
                                            pref_map = {}
                                            setattr(
                                                q_o,
                                                "_spark_preferred_by_prio",
                                                pref_map,
                                            )
                                        existing_prefs = [
                                            r
                                            for r in pref_map.get(fg_overlay_prio, ())
                                            if r is not fg_grant_req
                                        ]
                                        pref_map[fg_overlay_prio] = [
                                            fg_grant_req,
                                            *existing_prefs,
                                        ]
                            elif isinstance(q_o, list) and any(
                                item is fg_grant_req for item in q_o
                            ):
                                fg_reordered_seq_backups[q_attr_o] = list(q_o)
                                q_o[:] = [
                                    fg_grant_req,
                                    *(
                                        item
                                        for item in q_o
                                        if item is not fg_grant_req
                                    ),
                                ]

                if (
                    is_prio
                    and cfg.priority_preemption
                    and getattr(self, "_paused_prefill", None) is None
                ):
                    running = getattr(self, "running", None)
                    if isinstance(running, list) and len(running) >= 2:
                        prefill_positions = [
                            idx
                            for idx, r in enumerate(running)
                            if getattr(r, "is_prefill_chunk", False)
                        ]
                        if len(prefill_positions) >= 2:
                            ordered_pf = sorted(
                                (running[idx] for idx in prefill_positions),
                                key=lambda r: (
                                    0
                                    if (fg_grant_req is not None and r is fg_grant_req)
                                    else 1,
                                    int(getattr(r, "priority", 0) or 0),
                                    float(getattr(r, "arrival_time", 0.0) or 0.0),
                                ),
                            )
                            for pos, pf_req in zip(prefill_positions, ordered_pf):
                                running[pos] = pf_req

                # Step-scoped priority preemption of `max_parallel_prefills == 1` (#386):
                # Without removing lower-priority holders from `self._inflight_prefills`
                # (preserving P0-3 KV reservations) and ONLY when `_paused_prefill is None`,
                # temporarily elevate `self.max_parallel_prefills` by +1 for this step if a
                # strictly higher-priority waiting prefill satisfies `_can_priority_preempt_inflight_cap`.
                inflight_now = getattr(self, "_inflight_prefills", ())
                if (
                    is_prio
                    and cfg.priority_preemption
                    and saved_max_par > 0
                    and len(inflight_now) >= saved_max_par
                    and getattr(self, "_paused_prefill", None) is None
                    and not getattr(self, "_spark_kv_blocked_backoff", False)
                    and _admission_is_open(self)
                ):
                    num_dec_now = _count_runnable_decodes(self)
                    finishes_fn = getattr(self, "_prefill_finishes_in_chunk", None)
                    for w_req in _iter_waiting_candidates(self, scan=16):
                        comp = _get_effective_waiting_computed_tokens(self, w_req)
                        w_tokens = int(getattr(w_req, "num_tokens", 0) or 0)
                        is_single = bool(
                            callable(finishes_fn)
                            and finishes_fn(comp, w_tokens, num_dec_now)
                        )
                        if not is_single and _can_priority_preempt_inflight_cap(
                            self, w_req, cfg
                        ):
                            with contextlib.suppress(AttributeError, TypeError):
                                setattr(
                                    self,
                                    "_spark_base_max_parallel_prefills",
                                    saved_max_par,
                                )
                                self.max_parallel_prefills = len(inflight_now) + 1
                                did_elevate_max_par = True
                                _STATS.parallel_prefill_priority_preemptions += 1
                            break

                # Proactive GB10 UMA waiting-admission shedding gate (`SPARK_UMA_ADMISSION_FLOOR_MIB`):
                saved_pause_state = getattr(self, "_pause_state", None)
                if (
                    cfg.uma_admission_floor_mib > 0
                    and saved_pause_state is not None
                    and getattr(saved_pause_state, "name", "UNPAUSED") == "UNPAUSED"
                    and _has_any_new_admission_queue(self)
                ):
                    projected_mib = estimate_waiting_admission_headroom_mib(self, cfg)
                    required_floor_mib = float(cfg.uma_admission_floor_mib) + projected_mib
                    avail_mib = read_host_mem_available_mib(ttl_s=cfg.uma_probe_ttl_s)
                    if avail_mib is not None and avail_mib < required_floor_mib:
                        has_active_work = bool(getattr(self, "running", None)) or bool(
                            getattr(self, "kv_holding_waiting", None)
                        )
                        if not has_active_work:
                            _attempt_idle_uma_reclaim(self, cfg)
                            avail_mib = read_host_mem_available_mib(
                                ttl_s=0.0, force_refresh=True
                            )

                        if avail_mib is not None and avail_mib < required_floor_mib:
                            if not has_active_work:
                                now_mono = time.monotonic()
                                streak = (
                                    int(
                                        getattr(self, "_spark_uma_idle_defer_streak", 0)
                                        or 0
                                    )
                                    + 1
                                )
                                since = getattr(self, "_spark_uma_idle_since", None)
                                if since is None:
                                    since = now_mono
                                with contextlib.suppress(AttributeError, TypeError):
                                    setattr(self, "_spark_uma_idle_defer_streak", streak)
                                    setattr(self, "_spark_uma_idle_since", since)
                                timed_out = (
                                    cfg.uma_idle_shed_timeout_s > 0.0
                                    and (now_mono - float(since))
                                    >= cfg.uma_idle_shed_timeout_s
                                )
                                if streak >= cfg.uma_idle_max_defer_steps or timed_out:
                                    _reject_one_waiting_on_uma_floor(
                                        self, avail_mib, int(round(required_floor_mib))
                                    )
                                    with contextlib.suppress(AttributeError, TypeError):
                                        setattr(self, "_spark_uma_idle_defer_streak", 0)
                                        setattr(self, "_spark_uma_idle_since", None)
                            else:
                                with contextlib.suppress(AttributeError, TypeError):
                                    setattr(self, "_spark_uma_idle_defer_streak", 0)
                                    setattr(self, "_spark_uma_idle_since", None)

                            with contextlib.suppress(AttributeError, TypeError):
                                injected_pause_state = _resolve_paused_new_state(
                                    saved_pause_state
                                )
                                self._pause_state = injected_pause_state
                                did_uma_pause_new = True
                                _STATS.uma_admission_deferrals += 1
                        else:
                            with contextlib.suppress(AttributeError, TypeError):
                                setattr(self, "_spark_uma_idle_defer_streak", 0)
                                setattr(self, "_spark_uma_idle_since", None)
                    else:
                        with contextlib.suppress(AttributeError, TypeError):
                            setattr(self, "_spark_uma_idle_defer_streak", 0)
                            setattr(self, "_spark_uma_idle_since", None)

                was_prefill_ids = {
                    getattr(r, "request_id", None)
                    for r in getattr(self, "running", ())
                    if getattr(r, "is_prefill_chunk", False)
                }
                pre_step_base_prios: dict[str, int] = {}
                if is_prio and cfg.priority_fairness:
                    for r_p in getattr(self, "running", ()):
                        rid_p = getattr(r_p, "request_id", None)
                        if rid_p is not None:
                            pre_step_base_prios[str(rid_p)] = _get_or_stamp_base_priority(
                                r_p
                            )
                    for q_attr_p in fairness_queue_attrs:
                        q_p = getattr(self, q_attr_p, None)
                        if not q_p:
                            continue
                        hp_p = getattr(q_p, "_heap", None)
                        for r_p in hp_p if isinstance(hp_p, list) else q_p:
                            rid_p = getattr(r_p, "request_id", None)
                            if rid_p is not None:
                                pre_step_base_prios[str(rid_p)] = (
                                    _get_or_stamp_base_priority(r_p)
                                )

                out = orig_schedule(self, *args, **kwargs)
                if is_prio and cfg.priority_preemption:
                    if prio_deferred_this_step and bool(
                        getattr(self, "prefill_kv_stopped", False)
                    ) and not bool(getattr(out, "scheduled_new_reqs", None)):
                        # Waiting higher-priority candidate failed `allocate_slots` (KV full):
                        # arm 1-chunk backoff until a prefill chunk advances or KV frees up.
                        with contextlib.suppress(AttributeError, TypeError):
                            setattr(self, "_spark_kv_blocked_backoff", True)
                    elif getattr(self, "_spark_kv_blocked_backoff", False):
                        sched_map = getattr(out, "num_scheduled_tokens", None) or {}
                        reqs_map = getattr(self, "requests", None) or {}
                        prefill_advanced = (
                            getattr(out, "prefill_layer_segment", None) is not None
                            or bool(getattr(out, "scheduled_new_reqs", None))
                            or any(rid in was_prefill_ids for rid in sched_map)
                            or any(
                                getattr(reqs_map.get(rid), "is_prefill_chunk", False)
                                for rid in sched_map
                            )
                            or any(
                                getattr(r, "is_prefill_chunk", False)
                                and getattr(r, "request_id", None) in sched_map
                                for r in getattr(self, "running", ())
                            )
                        )
                        kv_freed = bool(getattr(out, "finished_req_ids", None)) or bool(
                            getattr(out, "preempted_req_ids", None)
                        )
                        if (
                            prefill_advanced
                            or kv_freed
                            or not _has_any_new_admission_queue(self)
                        ):
                            with contextlib.suppress(AttributeError, TypeError):
                                setattr(self, "_spark_kv_blocked_backoff", False)
                if is_prio and cfg.priority_fairness:
                    sched_map = getattr(out, "num_scheduled_tokens", None) or {}
                    reqs_map = getattr(self, "requests", None) or {}
                    new_reqs = getattr(out, "scheduled_new_reqs", None) or ()
                    new_ids = {
                        getattr(nr, "req_id", getattr(nr, "request_id", None))
                        for nr in new_reqs
                    }
                    fg_id = (
                        getattr(fg_grant_req, "request_id", None)
                        if fg_grant_req is not None
                        else None
                    )
                    grant_scheduled = bool(
                        fg_id is not None
                        and (
                            int(sched_map.get(fg_id, 0) or 0) > 0
                            or fg_id in new_ids
                        )
                    )
                    if grant_scheduled and fg_grant_req is not None:
                        with contextlib.suppress(AttributeError, TypeError):
                            setattr(
                                fg_grant_req,
                                "_spark_fairness_wait_since",
                                float(now_wall),
                            )
                    any_fg_prefill_scheduled = grant_scheduled
                    for rid, n_tok in sched_map.items():
                        if int(n_tok or 0) <= 0:
                            continue
                        r_obj = (
                            reqs_map.get(rid)
                            if isinstance(reqs_map, dict)
                            else None
                        )
                        if r_obj is None:
                            for cand_r in getattr(self, "running", ()):
                                if getattr(cand_r, "request_id", None) == rid:
                                    r_obj = cand_r
                                    break
                        if r_obj is not None and _is_foreground_fairness_eligible(
                            r_obj
                        ):
                            if (
                                rid in was_prefill_ids
                                or rid in new_ids
                                or getattr(r_obj, "is_prefill_chunk", False)
                                or getattr(out, "prefill_layer_segment", None)
                                is not None
                            ):
                                any_fg_prefill_scheduled = True
                                with contextlib.suppress(AttributeError, TypeError):
                                    setattr(
                                        r_obj,
                                        "_spark_fairness_wait_since",
                                        float(now_wall),
                                    )
                    if grant_scheduled:
                        _STATS.priority_fairness_grants += 1
                    if any_fg_prefill_scheduled or not has_any_fg_prefill:
                        with contextlib.suppress(AttributeError, TypeError):
                            setattr(self, "_spark_priority_yield_streak", 0)
                    else:
                        control_scheduled = False
                        for rid, n_tok in sched_map.items():
                            if int(n_tok or 0) <= 0:
                                continue
                            base_p = pre_step_base_prios.get(str(rid))
                            if base_p is None:
                                r_obj = (
                                    reqs_map.get(rid)
                                    if isinstance(reqs_map, dict)
                                    else None
                                )
                                if r_obj is not None:
                                    base_p = _get_or_stamp_base_priority(r_obj)
                            if base_p is not None and base_p <= -10:
                                control_scheduled = True
                                break
                        if control_scheduled or bool(
                            getattr(self, "_spark_step_had_priority_yield", False)
                        ):
                            prev_streak = int(
                                getattr(self, "_spark_priority_yield_streak", 0) or 0
                            )
                            with contextlib.suppress(AttributeError, TypeError):
                                setattr(
                                    self,
                                    "_spark_priority_yield_streak",
                                    prev_streak + 1,
                                )
                return out
            finally:
                if fg_grant_req is not None and saved_fg_prio is not None:
                    with contextlib.suppress(AttributeError, TypeError):
                        fg_grant_req.priority = saved_fg_prio
                        setattr(fg_grant_req, "_spark_fairness_overlay_active", False)
                    for q_attr_f in fairness_queue_attrs:
                        q_f = getattr(self, q_attr_f, None)
                        if q_f is None:
                            continue
                        hp_f = getattr(q_f, "_heap", None)
                        if isinstance(hp_f, list):
                            pref_map = getattr(q_f, "_spark_preferred_by_prio", None)
                            if (
                                isinstance(pref_map, dict)
                                and fg_overlay_prio in pref_map
                            ):
                                pref_map[fg_overlay_prio] = [
                                    r
                                    for r in pref_map[fg_overlay_prio]
                                    if r is not fg_grant_req
                                ]
                                if not pref_map[fg_overlay_prio]:
                                    pref_map.pop(fg_overlay_prio, None)
                            if any(item is fg_grant_req for item in hp_f):
                                heapq.heapify(hp_f)
                        elif (
                            isinstance(q_f, list)
                            and q_attr_f in fg_reordered_seq_backups
                            and any(item is fg_grant_req for item in q_f)
                        ):
                            backup_seq = fg_reordered_seq_backups[q_attr_f]
                            live_ids = {id(item) for item in q_f}
                            q_f[:] = [
                                item
                                for item in backup_seq
                                if id(item) in live_ids
                            ]
                if did_elevate_max_par:
                    with contextlib.suppress(AttributeError, TypeError):
                        self.max_parallel_prefills = saved_max_par
                with contextlib.suppress(AttributeError, TypeError):
                    setattr(self, "_spark_base_max_parallel_prefills", None)
                    setattr(self, "_spark_prio_deferred_this_step", None)
                    setattr(self, "_spark_fairness_grant_req", None)
                    setattr(self, "_spark_step_had_priority_yield", False)
                if (
                    did_uma_pause_new
                    and getattr(self, "_pause_state", None) is injected_pause_state
                ):
                    with contextlib.suppress(AttributeError, TypeError):
                        self._pause_state = saved_pause_state

        setattr(scheduler_cls, "schedule", _wrapped_schedule)
        patched_any = True

    if not patched_any and not cpu_ok:
        record_hook_status(
            HOOK_NAME,
            "off",
            reason="Target Scheduler methods not found",
            fix="Verify spark-ds41f v0.6.x Scheduler is installed",
        )
        return False

    setattr(scheduler_cls, _PATCHED_SCHED_ATTR, True)
    if is_default:
        _HOOK_INSTALLED = True

    record_hook_status(
        HOOK_NAME,
        "on",
        detail={
            "fix_ram_prefix_blindness": cfg.fix_ram_prefix_blindness,
            "priority_preemption": cfg.priority_preemption,
            "priority_aging_s": cfg.priority_aging_s,
            "priority_fairness": cfg.priority_fairness,
            "max_priority_yield_streak": cfg.max_priority_yield_streak,
            "fg_control_tie_wait_s": cfg.fg_control_tie_wait_s,
            "cache_tiebreak_window": cfg.cache_tiebreak_window,
            "uma_admission_floor_mib": cfg.uma_admission_floor_mib,
            "cpu_thread_cap": cpu_ok,
        },
    )
    logger.info(
        "Installed scheduler_priority_hook (ram_prefix_fix=%s, priority_preempt=%s, aging_s=%.1f, cache_window=%d, cpu_cap=%s)",
        cfg.fix_ram_prefix_blindness,
        cfg.priority_preemption,
        cfg.priority_aging_s,
        cfg.cache_tiebreak_window,
        cpu_ok,
    )
    return True
