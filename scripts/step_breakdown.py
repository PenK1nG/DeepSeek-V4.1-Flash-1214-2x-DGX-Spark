#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank PyTorch profiler Chrome trace decode-step analyzer for 2x DGX Spark.

Segments multi-rank Chrome traces (``.json`` / ``.json.gz``) by verify CUDA graph
replays and computes exact interval-union timing metrics per decode step:
  - Wall time, GPU busy time, and host-dispatch / sync idle bubble
  - GPU compute breakdown (MoE TrellisMX/b12x, DSA/MLA Attention, Dense/GEMM/LM-Head,
    DSpark/SpecDecode, Memcpy/Memset, Elementwise/Other)
  - RoCEv2 / SparkNet / NCCL AllReduce & AllGather total, overlapped, and
    **critical-path exposed communication** (exact set-difference ``comm \\ compute``)
  - Auxiliary-stream compute overlap (e.g. ``shared_experts`` || routed MoE)
  - Cross-rank (TP=2..N) step skew (wall, compute, comm) and straggler rank detection

Outputs ``breakdown.json`` and ``breakdown.md`` (stdlib-only, zero GPU required).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile
from typing import Any

SCHEMA_VERSION = 1

DEFAULT_VERIFY_GRAPH_PATTERN = (
    r"(?:cudaGraphLaunch|hipGraphLaunch|cudagraph|verify_graph|decode_step|"
    r"CUDAGraph|graph_replay)"
)

_COMM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "roce_allreduce",
        re.compile(r"sparknet|roce.*all_?reduce|all_?reduce.*roce|rdma.*reduce", re.I),
    ),
    (
        "nccl_allreduce",
        re.compile(r"nccl.*all_?reduce|allreduce|custom_all_reduce|pynccl.*reduce", re.I),
    ),
    (
        "allgather",
        re.compile(r"all_?gather|reduce_?scatter|broadcast|sendrecv|nccl.*gather|sparknet.*gather", re.I),
    ),
    (
        "other_comm",
        re.compile(r"\bnccl\b|\broce\b|nvshmem|rccl|p2p_?comm|all_?to_?all", re.I),
    ),
)

_COMPUTE_BUCKETS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "moe_trellismx",
        re.compile(
            r"trellismx|b12x|p8_?grouped|p8_?mixed|cold_m16|fused_moe|expert_budget|"
            r"routed_expert|shared_expert|moe_|swiglu|topk_gating",
            re.I,
        ),
    ),
    (
        "attention_dsa",
        re.compile(
            r"tilelang|flash_?attn|flashinfer|mla_|csa2|dsa_|sparse_indexer|"
            r"paged_attn|attention|rotary|rope_|kv_cache|reshape_and_cache",
            re.I,
        ),
    ),
    (
        "dense_gemm",
        re.compile(
            r"gemm|cutlass|cublas|nvjet|lm_head|mxfp8|fp8_linear|hadamard|"
            r"dequant|quantize|matmul|mm_|bmm_",
            re.I,
        ),
    ),
    (
        "spec_decode_dspark",
        re.compile(
            r"dspark|mtp_|copy_draft|device_merge|spec_decode|rejection_sample|"
            r"verify_tokens|eagle_draft",
            re.I,
        ),
    ),
    (
        "memcpy_memset",
        re.compile(r"memcpy|memset|dtoh|htod|dtod|dma_copy", re.I),
    ),
)

_GPU_CAT_HINTS = frozenset(
    {
        "kernel",
        "gpu_memcpy",
        "gpu_memset",
        "cuda_kernel",
        "gpu_kernel",
        "nccl",
        "roce",
    }
)
_CPU_LAUNCH_CATS = frozenset(
    {
        "cuda_runtime",
        "cpu_op",
        "user_annotation",
        "python_function",
        "runtime",
        "gpu_user_annotation",
    }
)

_RANK_RE = re.compile(r"(?:rank|tp|worker|node|gpu)[_\-]?(\d+)", re.I)


def infer_rank_from_path(path: Path, fallback_idx: int) -> int:
    m = _RANK_RE.search(path.name)
    if m:
        return int(m.group(1))
    m2 = _RANK_RE.search(str(path.parent))
    if m2:
        return int(m2.group(1))
    return fallback_idx


def load_chrome_trace(path: Path) -> list[dict[str, Any]]:
    """Load Chrome trace events from ``.json`` or ``.json.gz``."""
    if path.suffix == ".gz" or path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            data = json.load(fh)
    else:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            data = json.load(fh)

    if isinstance(data, dict):
        events = data.get("traceEvents") or data.get("events") or []
    elif isinstance(data, list):
        events = data
    else:
        events = []

    return _normalize_duration_events(events)


def _normalize_duration_events(raw_events: list[Any]) -> list[dict[str, Any]]:
    """Convert ``X`` complete events and paired ``B``/``E`` events into normalized records."""
    normalized: list[dict[str, Any]] = []
    open_stacks: dict[tuple[Any, Any, str], list[dict[str, Any]]] = {}

    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        ph = str(ev.get("ph", ""))
        ts = ev.get("ts")
        if ts is None:
            continue
        try:
            ts_f = float(ts)
        except (TypeError, ValueError):
            continue

        if ph == "X":
            dur = ev.get("dur")
            if dur is None:
                continue
            try:
                dur_f = float(dur)
            except (TypeError, ValueError):
                continue
            if dur_f < 0.0:
                continue
            args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
            normalized.append(
                {
                    "name": str(ev.get("name", "")),
                    "cat": str(ev.get("cat", "")).lower(),
                    "ts": ts_f,
                    "end": ts_f + dur_f,
                    "dur": dur_f,
                    "pid": ev.get("pid"),
                    "tid": ev.get("tid"),
                    "stream": args.get("stream", ev.get("tid")),
                    "correlation": args.get("correlation", args.get("External id")),
                    "args": args,
                }
            )
        elif ph == "B":
            key = (ev.get("pid"), ev.get("tid"), str(ev.get("name", "")))
            open_stacks.setdefault(key, []).append(ev)
        elif ph == "E":
            key = (ev.get("pid"), ev.get("tid"), str(ev.get("name", "")))
            stack = open_stacks.get(key)
            if not stack:
                continue
            start_ev = stack.pop()
            start_ts = float(start_ev["ts"])
            dur_f = max(0.0, ts_f - start_ts)
            args = start_ev.get("args") if isinstance(start_ev.get("args"), dict) else {}
            normalized.append(
                {
                    "name": str(start_ev.get("name", "")),
                    "cat": str(start_ev.get("cat", "")).lower(),
                    "ts": start_ts,
                    "end": start_ts + dur_f,
                    "dur": dur_f,
                    "pid": start_ev.get("pid"),
                    "tid": start_ev.get("tid"),
                    "stream": args.get("stream", start_ev.get("tid")),
                    "correlation": args.get("correlation", args.get("External id")),
                    "args": args,
                }
            )
    normalized.sort(key=lambda e: (e["ts"], e["end"]))
    return normalized


def classify_gpu_event(ev: dict[str, Any]) -> tuple[str, str]:
    """Return ``(top_category, sub_bucket)`` for a GPU event.

    ``top_category`` is either ``"comm"`` or ``"compute"``.
    """
    name = ev["name"]
    cat = ev["cat"]
    if cat in ("gpu_memcpy", "gpu_memset"):
        return "compute", "memcpy_memset"
    for sub, rx in _COMM_PATTERNS:
        if rx.search(name) or (cat in ("nccl", "roce") and sub == "other_comm"):
            return "comm", sub
    for bucket, rx in _COMPUTE_BUCKETS:
        if rx.search(name):
            return "compute", bucket
    return "compute", "elementwise_other"


def _is_gpu_event(ev: dict[str, Any]) -> bool:
    cat = ev["cat"]
    if cat in _GPU_CAT_HINTS:
        return True
    if cat in _CPU_LAUNCH_CATS:
        return False
    args = ev.get("args") or {}
    if "device" in args and "stream" in args:
        return True
    return False


def union_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping ``[start, end]`` intervals in O(N log N)."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return []
    valid.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[float]] = [[valid[0][0], valid[0][1]]]
    for s, e in valid[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(a, b) for a, b in merged]


def interval_total(intervals: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in union_intervals(intervals))


def subtract_intervals(
    a_intervals: list[tuple[float, float]],
    b_intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Exact set difference ``A \\ B`` for 1D intervals (e.g. exposed comm = comm \\ compute)."""
    a_merged = union_intervals(a_intervals)
    b_merged = union_intervals(b_intervals)
    if not a_merged or not b_merged:
        return a_merged

    result: list[tuple[float, float]] = []
    bi = 0
    nb = len(b_merged)
    for a_s, a_e in a_merged:
        cur_s = a_s
        while bi < nb and b_merged[bi][1] <= cur_s:
            bi += 1
        j = bi
        while j < nb and b_merged[j][0] < a_e:
            b_s, b_e = b_merged[j]
            if b_s > cur_s:
                result.append((cur_s, min(b_s, a_e)))
            cur_s = max(cur_s, b_e)
            if cur_s >= a_e:
                break
            j += 1
        if cur_s < a_e:
            result.append((cur_s, a_e))
    return result


def _segment_steps_by_verify_graph(
    events: list[dict[str, Any]],
    gpu_events: list[dict[str, Any]],
    *,
    verify_pattern: re.Pattern[str],
    min_step_us: float,
    merge_gap_us: float,
) -> list[dict[str, Any]]:
    """Segment decode steps anchored on verify CUDA graph launches or annotations.

    Strategy:
      1. Find CPU/annotation anchor events matching ``verify_pattern`` (e.g.
         ``cudaGraphLaunch`` or ``verify_graph``).
      2. If anchors carry ``correlation`` IDs linked to GPU kernels, map each anchor
         to the full ``[min_ts, max_end]`` GPU kernel span of that graph replay.
      3. Merge sub-graphs belonging to the same decode step (if separated by less
         than ``merge_gap_us`` or if explicit ``decode_step`` annotations wrap them)
         OR treat each primary verify graph anchor >= ``min_step_us`` as a step.
      4. Fallback when no explicit launch anchors exist: cluster GPU kernels by
         inter-step gaps > ``max(merge_gap_us, 1500.0)`` µs.
    """
    corr_to_gpu: dict[Any, list[dict[str, Any]]] = {}
    for g in gpu_events:
        c = g.get("correlation")
        if c is not None:
            corr_to_gpu.setdefault(c, []).append(g)

    # Prefer explicit user_annotation step spans if present (e.g. "decode_step" / "verify_step")
    explicit_step_re = re.compile(r"decode_step|verify_step|step_\d+", re.I)
    explicit_anchors = [
        e
        for e in events
        if e["cat"] in ("user_annotation", "gpu_user_annotation", "cpu_op")
        and explicit_step_re.search(e["name"])
        and e["dur"] >= min_step_us
    ]
    if explicit_anchors:
        windows = [
            {
                "anchor": a["name"],
                "start_us": a["ts"],
                "end_us": a["end"],
                "source": "annotation",
            }
            for a in explicit_anchors
        ]
        return _bind_gpu_spans_to_windows(windows, gpu_events)

    # Next: CUDA graph launch anchors (cudaGraphLaunch / CUDAGraph replay)
    graph_anchors = [
        e
        for e in events
        if not _is_gpu_event(e) and verify_pattern.search(e["name"])
    ]
    if graph_anchors:
        raw_spans: list[tuple[float, float, str]] = []
        for a in graph_anchors:
            c = a.get("correlation")
            linked = corr_to_gpu.get(c) if c is not None else None
            if linked:
                g_start = min(g["ts"] for g in linked)
                g_end = max(g["end"] for g in linked)
                raw_spans.append((min(a["ts"], g_start), max(a["end"], g_end), a["name"]))
            else:
                raw_spans.append((a["ts"], a["end"], a["name"]))

        # If anchors are very short CPU launch stubs without correlations, define
        # consecutive windows [anchor_i.ts, anchor_{i+1}.ts] clipped to GPU kernels.
        has_gpu_extent = any((e - s) >= min_step_us for s, e, _ in raw_spans)
        if not has_gpu_extent and len(raw_spans) >= 2:
            windows = []
            max_gpu_end = max((g["end"] for g in gpu_events), default=raw_spans[-1][1])
            for idx, (s, _, aname) in enumerate(raw_spans):
                nxt = raw_spans[idx + 1][0] if idx + 1 < len(raw_spans) else max_gpu_end
                if nxt - s >= min_step_us:
                    windows.append(
                        {
                            "anchor": aname,
                            "start_us": s,
                            "end_us": nxt,
                            "source": "graph_launch_interval",
                        }
                    )
            if windows:
                return _bind_gpu_spans_to_windows(windows, gpu_events)

        # Filter to primary verify-graph spans (merge tightly coupled sub-graphs within merge_gap_us)
        raw_spans.sort(key=lambda x: x[0])
        merged_windows: list[dict[str, Any]] = []
        for s, e, aname in raw_spans:
            if merged_windows and s - merged_windows[-1]["end_us"] <= merge_gap_us:
                merged_windows[-1]["end_us"] = max(merged_windows[-1]["end_us"], e)
            else:
                merged_windows.append(
                    {
                        "anchor": aname,
                        "start_us": s,
                        "end_us": e,
                        "source": "verify_cuda_graph",
                    }
                )

        filtered = [w for w in merged_windows if (w["end_us"] - w["start_us"]) >= min_step_us]
        if filtered:
            return _bind_gpu_spans_to_windows(filtered, gpu_events)

    # Pure GPU fallback: cluster GPU kernel bursts separated by idle gaps
    if not gpu_events:
        return []
    gap_thresh = max(merge_gap_us, 1500.0)
    clusters: list[dict[str, Any]] = []
    cur_s = gpu_events[0]["ts"]
    cur_e = gpu_events[0]["end"]
    for g in gpu_events[1:]:
        if g["ts"] - cur_e > gap_thresh:
            if cur_e - cur_s >= min_step_us:
                clusters.append(
                    {
                        "anchor": "gpu_burst",
                        "start_us": cur_s,
                        "end_us": cur_e,
                        "source": "gpu_gap_cluster",
                    }
                )
            cur_s = g["ts"]
            cur_e = g["end"]
        else:
            cur_e = max(cur_e, g["end"])
    if cur_e - cur_s >= min_step_us:
        clusters.append(
            {
                "anchor": "gpu_burst",
                "start_us": cur_s,
                "end_us": cur_e,
                "source": "gpu_gap_cluster",
            }
        )
    return _bind_gpu_spans_to_windows(clusters, gpu_events)


def _bind_gpu_spans_to_windows(
    windows: list[dict[str, Any]],
    gpu_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach overlapping GPU events (clipped cleanly to step window) to each step."""
    bound: list[dict[str, Any]] = []
    g_idx = 0
    n_gpu = len(gpu_events)
    for step_idx, win in enumerate(windows):
        ws = win["start_us"]
        we = win["end_us"]
        while g_idx < n_gpu and gpu_events[g_idx]["end"] <= ws:
            g_idx += 1
        step_gpu: list[dict[str, Any]] = []
        j = g_idx
        while j < n_gpu and gpu_events[j]["ts"] < we:
            g = gpu_events[j]
            cs = max(ws, g["ts"])
            ce = min(we, g["end"])
            if ce > cs:
                clipped = dict(g)
                clipped["ts"] = cs
                clipped["end"] = ce
                clipped["dur"] = ce - cs
                step_gpu.append(clipped)
            j += 1
        bound.append(
            {
                "step_index": step_idx,
                "anchor": win["anchor"],
                "source": win["source"],
                "start_us": ws,
                "end_us": we,
                "gpu_events": step_gpu,
            }
        )
    return bound


def compute_step_metrics(step: dict[str, Any]) -> dict[str, Any]:
    """Compute exact interval-union wall, compute, comm, exposed-comm & bubble metrics (ms)."""
    wall_us = max(0.0, step["end_us"] - step["start_us"])
    all_intervals: list[tuple[float, float]] = []
    compute_intervals: list[tuple[float, float]] = []
    comm_intervals: list[tuple[float, float]] = []
    bucket_intervals: dict[str, list[tuple[float, float]]] = {}
    comm_sub_intervals: dict[str, list[tuple[float, float]]] = {}
    compute_raw_sum_us = 0.0
    kernel_totals_us: dict[str, float] = {}

    for g in step["gpu_events"]:
        iv = (g["ts"], g["end"])
        all_intervals.append(iv)
        top, sub = classify_gpu_event(g)
        kernel_totals_us[g["name"]] = kernel_totals_us.get(g["name"], 0.0) + g["dur"]
        if top == "comm":
            comm_intervals.append(iv)
            comm_sub_intervals.setdefault(sub, []).append(iv)
            bucket_intervals.setdefault("comm_roce_nccl", []).append(iv)
        else:
            compute_intervals.append(iv)
            compute_raw_sum_us += g["dur"]
            bucket_intervals.setdefault(sub, []).append(iv)

    gpu_busy_us = interval_total(all_intervals)
    compute_us = interval_total(compute_intervals)
    comm_total_us = interval_total(comm_intervals)
    comm_exposed_us = interval_total(subtract_intervals(comm_intervals, compute_intervals))
    comm_overlapped_us = max(0.0, comm_total_us - comm_exposed_us)
    idle_bubble_us = max(0.0, wall_us - gpu_busy_us)
    aux_overlap_us = max(0.0, compute_raw_sum_us - compute_us)

    buckets_ms = {
        k: round(interval_total(v) / 1000.0, 4)
        for k, v in sorted(bucket_intervals.items())
    }
    comm_sub_ms = {
        k: round(interval_total(v) / 1000.0, 4)
        for k, v in sorted(comm_sub_intervals.items())
    }

    return {
        "step_index": step["step_index"],
        "anchor": step["anchor"],
        "source": step["source"],
        "start_ms": round(step["start_us"] / 1000.0, 4),
        "end_ms": round(step["end_us"] / 1000.0, 4),
        "wall_ms": round(wall_us / 1000.0, 4),
        "gpu_busy_ms": round(gpu_busy_us / 1000.0, 4),
        "gpu_idle_bubble_ms": round(idle_bubble_us / 1000.0, 4),
        "compute_ms": round(compute_us / 1000.0, 4),
        "comm_total_ms": round(comm_total_us / 1000.0, 4),
        "comm_exposed_ms": round(comm_exposed_us / 1000.0, 4),
        "comm_overlapped_ms": round(comm_overlapped_us / 1000.0, 4),
        "aux_stream_overlap_ms": round(aux_overlap_us / 1000.0, 4),
        "comm_exposed_pct": round((comm_exposed_us / wall_us * 100.0) if wall_us > 0 else 0.0, 2),
        "compute_pct": round((compute_us / wall_us * 100.0) if wall_us > 0 else 0.0, 2),
        "idle_bubble_pct": round((idle_bubble_us / wall_us * 100.0) if wall_us > 0 else 0.0, 2),
        "kernel_count": len(step["gpu_events"]),
        "buckets_ms": buckets_ms,
        "comm_breakdown_ms": comm_sub_ms,
        "_kernel_totals_us": kernel_totals_us,
    }


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _summarize_scalar(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(statistics.fmean(vals), 4),
        "p50": round(_pct(vals, 0.50), 4),
        "p95": round(_pct(vals, 0.95), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def analyze_rank_trace(
    trace_path: Path,
    rank: int,
    *,
    verify_pattern: re.Pattern[str],
    min_step_ms: float = 0.5,
    merge_gap_ms: float = 0.4,
    skip_warmup: int = 1,
) -> dict[str, Any]:
    events = load_chrome_trace(trace_path)
    gpu_events = [e for e in events if _is_gpu_event(e)]
    steps_raw = _segment_steps_by_verify_graph(
        events,
        gpu_events,
        verify_pattern=verify_pattern,
        min_step_us=min_step_ms * 1000.0,
        merge_gap_us=merge_gap_ms * 1000.0,
    )
    all_metrics = [compute_step_metrics(s) for s in steps_raw]
    # Keep at least 1 steady step when trace has fewer steps than skip_warmup+1
    actual_skip = min(skip_warmup, max(0, len(all_metrics) - 1))
    steady = all_metrics[actual_skip:]

    agg_kernels_us: dict[str, float] = {}
    all_bucket_names: set[str] = set()
    all_comm_subs: set[str] = set()
    for m in steady:
        for kn, dur_us in m.pop("_kernel_totals_us").items():
            agg_kernels_us[kn] = agg_kernels_us.get(kn, 0.0) + dur_us
        all_bucket_names.update(m["buckets_ms"].keys())
        all_comm_subs.update(m["comm_breakdown_ms"].keys())
    for m in all_metrics[:actual_skip]:
        m.pop("_kernel_totals_us", None)

    n_steady = max(1, len(steady))
    top_kernels = [
        {"name": kn, "mean_ms_per_step": round(tot_us / 1000.0 / n_steady, 4)}
        for kn, tot_us in sorted(agg_kernels_us.items(), key=lambda kv: kv[1], reverse=True)[:10]
    ]

    bucket_means = {
        b: round(statistics.fmean([m["buckets_ms"].get(b, 0.0) for m in steady]), 4)
        if steady
        else 0.0
        for b in sorted(all_bucket_names)
    }
    comm_sub_means = {
        b: round(statistics.fmean([m["comm_breakdown_ms"].get(b, 0.0) for m in steady]), 4)
        if steady
        else 0.0
        for b in sorted(all_comm_subs)
    }

    summary = {
        "steps_total": len(all_metrics),
        "steps_warmup_skipped": actual_skip,
        "steps_steady": len(steady),
        "wall_ms": _summarize_scalar([m["wall_ms"] for m in steady]),
        "gpu_busy_ms": _summarize_scalar([m["gpu_busy_ms"] for m in steady]),
        "gpu_idle_bubble_ms": _summarize_scalar([m["gpu_idle_bubble_ms"] for m in steady]),
        "compute_ms": _summarize_scalar([m["compute_ms"] for m in steady]),
        "comm_total_ms": _summarize_scalar([m["comm_total_ms"] for m in steady]),
        "comm_exposed_ms": _summarize_scalar([m["comm_exposed_ms"] for m in steady]),
        "comm_overlapped_ms": _summarize_scalar([m["comm_overlapped_ms"] for m in steady]),
        "aux_stream_overlap_ms": _summarize_scalar([m["aux_stream_overlap_ms"] for m in steady]),
        "buckets_mean_ms": bucket_means,
        "comm_breakdown_mean_ms": comm_sub_means,
    }
    wall_mean = summary["wall_ms"]["mean"]
    summary["shares_pct"] = {
        "compute": round(summary["compute_ms"]["mean"] / wall_mean * 100.0, 2) if wall_mean > 0 else 0.0,
        "comm_exposed": round(summary["comm_exposed_ms"]["mean"] / wall_mean * 100.0, 2) if wall_mean > 0 else 0.0,
        "idle_bubble": round(summary["gpu_idle_bubble_ms"]["mean"] / wall_mean * 100.0, 2) if wall_mean > 0 else 0.0,
        "comm_overlap_efficiency": (
            round(
                summary["comm_overlapped_ms"]["mean"]
                / summary["comm_total_ms"]["mean"]
                * 100.0,
                2,
            )
            if summary["comm_total_ms"]["mean"] > 0
            else 0.0
        ),
    }

    return {
        "rank": rank,
        "trace_file": str(trace_path),
        "events_total": len(events),
        "gpu_events_total": len(gpu_events),
        "summary": summary,
        "top_kernels": top_kernels,
        "steady_steps": steady,
    }


def analyze_traces(
    trace_paths: list[Path],
    *,
    verify_pattern_str: str = DEFAULT_VERIFY_GRAPH_PATTERN,
    min_step_ms: float = 0.5,
    merge_gap_ms: float = 0.4,
    skip_warmup: int = 1,
) -> dict[str, Any]:
    """Analyze 1..N rank Chrome traces and compute cross-rank skew & critical-path summary."""
    rx = re.compile(verify_pattern_str, re.I)
    rank_pairs: list[tuple[int, Path]] = []
    seen_ranks: set[int] = set()
    for idx, p in enumerate(trace_paths):
        r = infer_rank_from_path(p, idx)
        while r in seen_ranks:
            r += 1
        seen_ranks.add(r)
        rank_pairs.append((r, p))
    rank_pairs.sort(key=lambda x: x[0])

    ranks = [
        analyze_rank_trace(
            p,
            r,
            verify_pattern=rx,
            min_step_ms=min_step_ms,
            merge_gap_ms=merge_gap_ms,
            skip_warmup=skip_warmup,
        )
        for r, p in rank_pairs
    ]

    # Cross-rank step alignment & skew analysis
    min_steady = min((len(r["steady_steps"]) for r in ranks), default=0)
    aligned_steps: list[dict[str, Any]] = []
    straggler_counts: dict[int, int] = {r["rank"]: 0 for r in ranks}

    for i in range(min_steady):
        per_rank = [(r["rank"], r["steady_steps"][i]) for r in ranks]
        walls = [m["wall_ms"] for _, m in per_rank]
        computes = [m["compute_ms"] for _, m in per_rank]
        comms = [m["comm_total_ms"] for _, m in per_rank]
        exposed = [m["comm_exposed_ms"] for _, m in per_rank]
        straggler_rank = max(per_rank, key=lambda rm: rm[1]["wall_ms"])[0]
        straggler_counts[straggler_rank] = straggler_counts.get(straggler_rank, 0) + 1
        aligned_steps.append(
            {
                "aligned_step": i,
                "critical_wall_ms": round(max(walls), 4),
                "wall_skew_ms": round(max(walls) - min(walls), 4),
                "compute_skew_ms": round(max(computes) - min(computes), 4),
                "comm_skew_ms": round(max(comms) - min(comms), 4),
                "max_comm_exposed_ms": round(max(exposed), 4),
                "straggler_rank": straggler_rank,
            }
        )

    dominant_straggler = (
        max(straggler_counts.items(), key=lambda kv: kv[1])[0]
        if aligned_steps
        else None
    )

    cluster_summary = {
        "num_ranks": len(ranks),
        "aligned_steady_steps": min_steady,
        "critical_wall_ms": _summarize_scalar([s["critical_wall_ms"] for s in aligned_steps]),
        "wall_skew_ms": _summarize_scalar([s["wall_skew_ms"] for s in aligned_steps]),
        "compute_skew_ms": _summarize_scalar([s["compute_skew_ms"] for s in aligned_steps]),
        "comm_skew_ms": _summarize_scalar([s["comm_skew_ms"] for s in aligned_steps]),
        "max_comm_exposed_ms": _summarize_scalar([s["max_comm_exposed_ms"] for s in aligned_steps]),
        "dominant_straggler_rank": dominant_straggler,
        "straggler_counts": {str(k): v for k, v in sorted(straggler_counts.items())},
    }

    # Actionable bottleneck diagnosis
    diagnoses: list[str] = []
    if ranks and min_steady > 0:
        crit_wall = cluster_summary["critical_wall_ms"]["mean"]
        mean_exp = cluster_summary["max_comm_exposed_ms"]["mean"]
        mean_skew = cluster_summary["wall_skew_ms"]["mean"]
        mean_bubble = statistics.fmean(
            [r["summary"]["gpu_idle_bubble_ms"]["mean"] for r in ranks]
        )
        mean_comp = statistics.fmean([r["summary"]["compute_ms"]["mean"] for r in ranks])
        if crit_wall > 0:
            if mean_exp / crit_wall >= 0.20:
                diagnoses.append(
                    f"Communication-exposed ({mean_exp:.2f} ms = {mean_exp/crit_wall*100:.1f}% of step): "
                    "verify dual-rail CX7 RoCEv2 + SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES."
                )
            if mean_bubble / crit_wall >= 0.12:
                diagnoses.append(
                    f"Host/dispatch bubble ({mean_bubble:.2f} ms = {mean_bubble/crit_wall*100:.1f}% of step): "
                    "check for accidental .cpu()/.item() host syncs or CPU governor throttling."
                )
            if len(ranks) > 1 and mean_skew / crit_wall >= 0.05:
                diagnoses.append(
                    f"Multi-rank skew ({mean_skew:.2f} ms = {mean_skew/crit_wall*100:.1f}%, "
                    f"straggler=rank {dominant_straggler}): verify matched nvidia-smi -lgc clocks & off-node APIServer."
                )
            if not diagnoses:
                diagnoses.append(
                    f"Compute-bound healthy step (compute={mean_comp:.2f} ms / wall={crit_wall:.2f} ms, "
                    f"exposed comm={mean_exp:.2f} ms, skew={mean_skew:.2f} ms)."
                )
    else:
        diagnoses.append("No decode steps matched the verify CUDA graph pattern; adjust --verify-pattern or --min-step-ms.")

    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "step_breakdown",
        "config": {
            "verify_pattern": verify_pattern_str,
            "min_step_ms": min_step_ms,
            "merge_gap_ms": merge_gap_ms,
            "skip_warmup": skip_warmup,
        },
        "cluster_summary": cluster_summary,
        "diagnosis": diagnoses,
        "ranks": ranks,
        "aligned_steps": aligned_steps,
    }


def render_markdown(report: dict[str, Any]) -> str:
    cs = report["cluster_summary"]
    lines: list[str] = [
        "# Decode Step Breakdown (Multi-Rank Chrome Trace)",
        "",
        f"- **Ranks Analyzed:** `{cs['num_ranks']}` | **Aligned Steady Steps:** `{cs['aligned_steady_steps']}`",
        f"- **Critical-Path Step Wall:** mean **`{cs['critical_wall_ms']['mean']:.2f} ms`** (p50 `{cs['critical_wall_ms']['p50']:.2f}`, p95 `{cs['critical_wall_ms']['p95']:.2f}`)",
        f"- **Critical-Path Exposed Comm (RoCE/NCCL \\ Compute):** mean **`{cs['max_comm_exposed_ms']['mean']:.2f} ms`** (p95 `{cs['max_comm_exposed_ms']['p95']:.2f}`)",
        f"- **Cross-Rank Wall Skew:** mean **`{cs['wall_skew_ms']['mean']:.2f} ms`** (compute skew `{cs['compute_skew_ms']['mean']:.2f} ms`, comm skew `{cs['comm_skew_ms']['mean']:.2f} ms`, dominant straggler: `rank {cs['dominant_straggler_rank']}`)",
        "",
        "## Bottleneck Diagnosis",
        "",
    ]
    for d in report["diagnosis"]:
        lines.append(f"- {d}")

    lines.extend(
        [
            "",
            "## Per-Rank Steady Step Summary (ms)",
            "",
            "| Rank | Steady Steps | Wall | GPU Busy | Compute | Comm Total | Exposed Comm | Overlapped Comm | Aux Overlap | Host Bubble |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in report["ranks"]:
        s = r["summary"]
        lines.append(
            f"| rank {r['rank']} | {s['steps_steady']} | "
            f"{s['wall_ms']['mean']:.2f} | {s['gpu_busy_ms']['mean']:.2f} | "
            f"{s['compute_ms']['mean']:.2f} ({s['shares_pct']['compute']:.1f}%) | "
            f"{s['comm_total_ms']['mean']:.2f} | "
            f"**{s['comm_exposed_ms']['mean']:.2f}** ({s['shares_pct']['comm_exposed']:.1f}%) | "
            f"{s['comm_overlapped_ms']['mean']:.2f} ({s['shares_pct']['comm_overlap_efficiency']:.0f}%) | "
            f"{s['aux_stream_overlap_ms']['mean']:.2f} | "
            f"{s['gpu_idle_bubble_ms']['mean']:.2f} ({s['shares_pct']['idle_bubble']:.1f}%) |"
        )

    # Category breakdown table
    all_buckets: set[str] = set()
    for r in report["ranks"]:
        all_buckets.update(r["summary"]["buckets_mean_ms"].keys())
    if all_buckets:
        lines.extend(["", "## Kernel Category Breakdown (Mean ms / Step)", ""])
        header = "| Category | " + " | ".join(f"rank {r['rank']}" for r in report["ranks"]) + " |"
        sep = "|---|" + "|".join("---:" for _ in report["ranks"]) + "|"
        lines.extend([header, sep])
        for b in sorted(all_buckets):
            vals = " | ".join(
                f"{r['summary']['buckets_mean_ms'].get(b, 0.0):.3f}"
                for r in report["ranks"]
            )
            lines.append(f"| `{b}` | {vals} |")

    # Top kernels for rank 0
    if report["ranks"] and report["ranks"][0]["top_kernels"]:
        lines.extend(
            [
                "",
                f"## Top Kernels (Rank {report['ranks'][0]['rank']}, Mean ms / Step)",
                "",
                "| Kernel | Mean ms / Step |",
                "|---|---:|",
            ]
        )
        for tk in report["ranks"][0]["top_kernels"]:
            lines.append(f"| `{tk['name']}` | {tk['mean_ms_per_step']:.3f} |")

    lines.append("")
    return "\n".join(lines)


def _discover_traces(inputs: list[Path]) -> list[Path]:
    found: list[Path] = []
    for p in inputs:
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            for cand in sorted(p.iterdir()):
                if cand.is_file() and (
                    cand.name.endswith(".json") or cand.name.endswith(".json.gz")
                ):
                    if cand.name == "breakdown.json":
                        continue
                    found.append(cand)
    return found


def run_offline_self_test() -> int:
    """Synthesize a realistic 2-rank trace (gzip + plain JSON) and verify exact metrics."""
    def _build_rank_trace(rank: int, extra_moe_us: float) -> dict[str, Any]:
        evs: list[dict[str, Any]] = []
        # 4 decode steps (step 0 = warmup, steps 1..3 = steady)
        for step in range(4):
            base = 100_000.0 + step * 60_000.0
            corr = 1000 + step
            # CPU verify graph launch stub
            evs.append(
                {
                    "name": "cudaGraphLaunch",
                    "cat": "cuda_runtime",
                    "ph": "X",
                    "ts": base,
                    "dur": 250.0,
                    "pid": 100 + rank,
                    "tid": 1,
                    "args": {"correlation": corr},
                }
            )
            # 1,000 us host bubble before first GPU kernel
            t0 = base + 1_000.0
            # Attention (stream 7): 6,000 us
            evs.append(
                {
                    "name": "tilelang_dsa_sparse_attention_bf16",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": t0,
                    "dur": 6_000.0,
                    "pid": 0,
                    "tid": 7,
                    "args": {"stream": 7, "device": 0, "correlation": corr},
                }
            )
            # MoE routed kernel (stream 7): 20,000 + extra_moe_us
            t1 = t0 + 6_000.0
            moe_dur = 20_000.0 + extra_moe_us
            evs.append(
                {
                    "name": "b12x_p8_grouped_rp2_trellismx_k3",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": t1,
                    "dur": moe_dur,
                    "pid": 0,
                    "tid": 7,
                    "args": {"stream": 7, "device": 0, "correlation": corr},
                }
            )
            # Overlapped aux_stream shared_experts (stream 8): 4,000 us fully inside MoE
            evs.append(
                {
                    "name": "shared_expert_gemm_bf16",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": t1 + 1_000.0,
                    "dur": 4_000.0,
                    "pid": 0,
                    "tid": 8,
                    "args": {"stream": 8, "device": 0, "correlation": corr},
                }
            )
            # SparkNet RoCEv2 AllReduce (stream 9): 5,000 us total -> 2,000 us overlapped with MoE, 3,000 us exposed!
            ar_start = t1 + moe_dur - 2_000.0
            evs.append(
                {
                    "name": "sparknet_roce_allreduce_bf16",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": ar_start,
                    "dur": 5_000.0,
                    "pid": 0,
                    "tid": 9,
                    "args": {"stream": 9, "device": 0, "correlation": corr},
                }
            )
            # MXFP8 lm_head + DSpark verify (stream 7): 2,000 us after AllReduce
            t2 = ar_start + 5_000.0
            evs.append(
                {
                    "name": "mxfp8_lm_head_gemm",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": t2,
                    "dur": 1_500.0,
                    "pid": 0,
                    "tid": 7,
                    "args": {"stream": 7, "device": 0, "correlation": corr},
                }
            )
            evs.append(
                {
                    "name": "dspark_verify_tokens_k5",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": t2 + 1_500.0,
                    "dur": 500.0,
                    "pid": 0,
                    "tid": 7,
                    "args": {"stream": 7, "device": 0, "correlation": corr},
                }
            )
        return {"traceEvents": evs}

    with tempfile.TemporaryDirectory(prefix="step_breakdown_test_") as td:
        root = Path(td)
        p0 = root / "trace_rank0.json.gz"
        p1 = root / "trace_rank1.json"
        with gzip.open(p0, "wt", encoding="utf-8") as fh:
            json.dump(_build_rank_trace(0, extra_moe_us=0.0), fh)
        p1.write_text(json.dumps(_build_rank_trace(1, extra_moe_us=2_500.0)), encoding="utf-8")

        rep = analyze_traces([p0, p1], skip_warmup=1)
        cs = rep["cluster_summary"]
        assert cs["num_ranks"] == 2, cs
        assert cs["aligned_steady_steps"] == 3, cs
        assert cs["dominant_straggler_rank"] == 1, cs

        r0 = rep["ranks"][0]["summary"]
        r1 = rep["ranks"][1]["summary"]
        # Rank 0 expected:
        #   wall = 1.0 (bubble) + 6.0 (attn) + 20.0 (moe) + 3.0 (exposed AR) + 2.0 (lm_head+dspark) = 32.0 ms
        #   compute = 6 + 20 + 2 = 28.0 ms; comm_total = 5.0 ms; comm_exposed = 3.0 ms; comm_overlapped = 2.0 ms
        #   aux_stream_overlap = 4.0 ms; gpu_idle_bubble = 1.0 ms
        assert abs(r0["wall_ms"]["mean"] - 32.0) < 1e-3, r0["wall_ms"]
        assert abs(r0["compute_ms"]["mean"] - 28.0) < 1e-3, r0["compute_ms"]
        assert abs(r0["comm_total_ms"]["mean"] - 5.0) < 1e-3, r0["comm_total_ms"]
        assert abs(r0["comm_exposed_ms"]["mean"] - 3.0) < 1e-3, r0["comm_exposed_ms"]
        assert abs(r0["comm_overlapped_ms"]["mean"] - 2.0) < 1e-3, r0["comm_overlapped_ms"]
        assert abs(r0["aux_stream_overlap_ms"]["mean"] - 4.0) < 1e-3, r0["aux_stream_overlap_ms"]
        assert abs(r0["gpu_idle_bubble_ms"]["mean"] - 1.0) < 1e-3, r0["gpu_idle_bubble_ms"]

        # Rank 1 has +2.5 ms MoE -> wall = 34.5 ms, skew = 2.5 ms
        assert abs(r1["wall_ms"]["mean"] - 34.5) < 1e-3, r1["wall_ms"]
        assert abs(cs["wall_skew_ms"]["mean"] - 2.5) < 1e-3, cs["wall_skew_ms"]
        assert abs(cs["compute_skew_ms"]["mean"] - 2.5) < 1e-3, cs["compute_skew_ms"]

        md = render_markdown(rep)
        out_json = root / "breakdown.json"
        out_md = root / "breakdown.md"
        out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        out_md.write_text(md, encoding="utf-8")
        assert out_json.is_file() and out_md.is_file()
        assert "Exposed Comm" in md and "rank 1" in md

    print("step_breakdown.py --offline-self-test PASS")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-rank PyTorch profiler Chrome trace decode-step analyzer."
    )
    p.add_argument(
        "traces",
        nargs="*",
        type=Path,
        help="Trace files (.json / .json.gz) or directory containing rank traces.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write breakdown.json and breakdown.md.",
    )
    p.add_argument(
        "--verify-pattern",
        default=DEFAULT_VERIFY_GRAPH_PATTERN,
        help="Regex matching verify CUDA graph launch or step annotation events.",
    )
    p.add_argument(
        "--min-step-ms",
        type=float,
        default=0.5,
        help="Minimum decode step duration in ms (default: 0.5).",
    )
    p.add_argument(
        "--merge-gap-ms",
        type=float,
        default=0.4,
        help="Merge adjacent graph launches separated by <= this gap in ms (default: 0.4).",
    )
    p.add_argument(
        "--skip-warmup",
        type=int,
        default=1,
        help="Number of initial warmup steps to exclude from steady averages (default: 1).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON report to stdout instead of Markdown.",
    )
    p.add_argument(
        "--offline-self-test",
        action="store_true",
        help="Run synthetic 2-rank Chrome trace offline self-test and exit.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.offline_self_test:
        return run_offline_self_test()

    trace_files = _discover_traces(args.traces)
    if not trace_files:
        print(
            "ERROR: provide one or more Chrome trace files (.json / .json.gz) or a directory.",
            file=sys.stderr,
        )
        return 2

    rep = analyze_traces(
        trace_files,
        verify_pattern_str=args.verify_pattern,
        min_step_ms=args.min_step_ms,
        merge_gap_ms=args.merge_gap_ms,
        skip_warmup=args.skip_warmup,
    )
    md = render_markdown(rep)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "breakdown.json").write_text(
            json.dumps(rep, indent=2) + "\n", encoding="utf-8"
        )
        (args.out_dir / "breakdown.md").write_text(md, encoding="utf-8")

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
