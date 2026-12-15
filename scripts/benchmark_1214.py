#!/usr/bin/env python3
"""Apples-to-apples benchmark harness for DeepSeek-V4.1-Flash-1214 on 2x DGX Spark.

Covers:
  - All 11 exact baseline cases measured on the 1017 EXL3 2.9 bpw deployment
    (Suite A single-stream scaling + Suite B/C concurrency c=1..32, cached=0)
  - High-concurrency saturation cases (c=64, c=128) where Chained/Tree DSpark
    amortizes NVMe cold-expert bandwidth across the batch
  - Multi-turn APC (Automatic Prefix Caching / SWA Bounded Replay) agent
    workloads (c=16 and c=32 sharing an 8,192-token coding prefix + unique
    256-token turn delta)

Outputs:
  - Raw JSON report (every request's TTFT, prefill, decode, tokens, cached
    tokens, errors, MTP delta, and head MemAvailable)
  - Dated Markdown table under results/RESULTS-YYYY-MM-DD.md with side-by-side
    comparison against the measured 2026-12-14 1017 baseline

Usage:
  python3 scripts/benchmark_1214.py --base-url http://127.0.0.1:8001/v1 \\
      --model deepseek-v4.1-flash-1214 --suite full
  ./start.sh bench --suite baseline
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import pathlib
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Exact measured 2026-12-14 live 1017 baseline on 2x DGX Spark (head + worker)
# TensorFold native + EXL3 2.9 bpw EAQ-v1, direct 127.0.0.1:8001, err=0, cached=0
# ---------------------------------------------------------------------------
BASELINE_1017: dict[str, dict[str, Any]] = {
    "c1_in512_out256_nothink": {
        "concurrency": 1,
        "avg_in": 588,
        "avg_out": 256,
        "ttft_min": 0.565,
        "ttft_med": 0.565,
        "ttft_max": 0.565,
        "eff_prefill_tps": 1040.0,
        "user_decode_med_tps": 66.0,
        "agg_e2e_out_tps": 57.8,
        "agg_decode_win_tps": 66.2,
        "wall_s": 4.43,
        "mtp_acc_pct": 69.3,
    },
    "c1_in512_out256_think_t1": {
        "concurrency": 1,
        "avg_in": 618,
        "avg_out": 256,
        "ttft_min": 0.545,
        "ttft_med": 0.545,
        "ttft_max": 0.545,
        "eff_prefill_tps": 1135.0,
        "user_decode_med_tps": 70.5,
        "agg_e2e_out_tps": 61.5,
        "agg_decode_win_tps": 70.7,
        "wall_s": 4.16,
        "mtp_acc_pct": 64.7,
    },
    "c1_in2048_out256_nothink": {
        "concurrency": 1,
        "avg_in": 2131,
        "avg_out": 256,
        "ttft_min": 1.236,
        "ttft_med": 1.236,
        "ttft_max": 1.236,
        "eff_prefill_tps": 1724.0,
        "user_decode_med_tps": 64.4,
        "agg_e2e_out_tps": 49.3,
        "agg_decode_win_tps": 64.6,
        "wall_s": 5.20,
        "mtp_acc_pct": 62.0,
    },
    "c1_in4096_out512_nothink": {
        "concurrency": 1,
        "avg_in": 4275,
        "avg_out": 512,
        "ttft_min": 2.009,
        "ttft_med": 2.009,
        "ttft_max": 2.009,
        "eff_prefill_tps": 2128.0,
        "user_decode_med_tps": 67.1,
        "agg_e2e_out_tps": 53.2,
        "agg_decode_win_tps": 67.3,
        "wall_s": 9.62,
        "mtp_acc_pct": 64.1,
    },
    "c1_in16384_out256_nothink": {
        "concurrency": 1,
        "avg_in": 16954,
        "avg_out": 256,
        "ttft_min": 8.633,
        "ttft_med": 8.633,
        "ttft_max": 8.633,
        "eff_prefill_tps": 1964.0,
        "user_decode_med_tps": 56.1,
        "agg_e2e_out_tps": 19.4,
        "agg_decode_win_tps": 56.3,
        "wall_s": 13.18,
        "mtp_acc_pct": 55.8,
    },
    "c4_in2048_out256_nothink": {
        "concurrency": 4,
        "avg_in": 2153,
        "avg_out": 256,
        "ttft_min": 2.05,
        "ttft_med": 5.87,
        "ttft_max": 9.68,
        "eff_prefill_tps": 890.0,
        "user_decode_med_tps": 34.2,
        "agg_e2e_out_tps": 65.4,
        "agg_decode_win_tps": 75.3,
        "wall_s": 15.65,
        "mtp_acc_pct": 65.3,
    },
    "c8_in2048_out256_nothink": {
        "concurrency": 8,
        "avg_in": 2139,
        "avg_out": 256,
        "ttft_min": 2.06,
        "ttft_med": 15.13,
        "ttft_max": 28.05,
        "eff_prefill_tps": 610.0,
        "user_decode_med_tps": 23.2,
        "agg_e2e_out_tps": 59.0,
        "agg_decode_win_tps": 62.8,
        "wall_s": 34.69,
        "mtp_acc_pct": 67.2,
    },
    "c16_in2048_out256_nothink": {
        "concurrency": 16,
        "avg_in": 2141,
        "avg_out": 256,
        "ttft_min": 3.86,
        "ttft_med": 31.53,
        "ttft_max": 58.30,
        "eff_prefill_tps": 588.0,
        "user_decode_med_tps": 25.3,
        "agg_e2e_out_tps": 63.1,
        "agg_decode_win_tps": 67.0,
        "wall_s": 64.96,
        "mtp_acc_pct": 68.3,
    },
    "c32_in2048_out256_nothink": {
        "concurrency": 32,
        "avg_in": 2157,
        "avg_out": 256,
        "ttft_min": 2.52,
        "ttft_med": 57.86,
        "ttft_max": 111.07,
        "eff_prefill_tps": 621.0,
        "user_decode_med_tps": 26.7,
        "agg_e2e_out_tps": 70.0,
        "agg_decode_win_tps": 71.6,
        "wall_s": 117.00,
        "mtp_acc_pct": 67.2,
    },
    "c16_in512_out256_nothink": {
        "concurrency": 16,
        "avg_in": 585,
        "avg_out": 256,
        "ttft_min": 0.53,
        "ttft_med": 5.08,
        "ttft_max": 9.89,
        "eff_prefill_tps": 947.0,
        "user_decode_med_tps": 10.4,
        "agg_e2e_out_tps": 135.1,
        "agg_decode_win_tps": 137.5,
        "wall_s": 30.32,
        "mtp_acc_pct": 80.7,
    },
    "c8_in4096_out256_nothink": {
        "concurrency": 8,
        "avg_in": 4257,
        "avg_out": 256,
        "ttft_min": 3.37,
        "ttft_med": 17.17,
        "ttft_max": 31.99,
        "eff_prefill_tps": 1065.0,
        "user_decode_med_tps": 21.4,
        "agg_e2e_out_tps": 52.8,
        "agg_decode_win_tps": 57.9,
        "wall_s": 38.76,
        "mtp_acc_pct": 68.8,
    },
}


@dataclass(frozen=True)
class BenchCase:
    name: str
    concurrency: int
    prompt_tokens: int
    max_tokens: int
    thinking: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    shared_prefix_tokens: int = 0  # >0 enables multi-turn APC shared-prefix workload
    suite_group: str = "baseline"


ALL_CASES: tuple[BenchCase, ...] = (
    # --- Suite A: Single-Request (c=1) Scaling (exact 1017 baseline cases 1-5) ---
    BenchCase("c1_in512_out256_nothink", 1, 512, 256, False, 0.0, 1.0, 0, "baseline_a"),
    BenchCase("c1_in512_out256_think_t1", 1, 512, 256, True, 1.0, 0.95, 0, "baseline_a"),
    BenchCase("c1_in2048_out256_nothink", 1, 2048, 256, False, 0.0, 1.0, 0, "baseline_a"),
    BenchCase("c1_in4096_out512_nothink", 1, 4096, 512, False, 0.0, 1.0, 0, "baseline_a"),
    BenchCase("c1_in16384_out256_nothink", 1, 16384, 256, False, 0.0, 1.0, 0, "baseline_a"),
    # --- Suite B & C: Multi-Concurrency Scaling c=4..32 (exact 1017 baseline cases 6-11) ---
    BenchCase("c4_in2048_out256_nothink", 4, 2048, 256, False, 0.0, 1.0, 0, "baseline_bc"),
    BenchCase("c8_in2048_out256_nothink", 8, 2048, 256, False, 0.0, 1.0, 0, "baseline_bc"),
    BenchCase("c16_in2048_out256_nothink", 16, 2048, 256, False, 0.0, 1.0, 0, "baseline_bc"),
    BenchCase("c32_in2048_out256_nothink", 32, 2048, 256, False, 0.0, 1.0, 0, "baseline_bc"),
    BenchCase("c16_in512_out256_nothink", 16, 512, 256, False, 0.0, 1.0, 0, "baseline_bc"),
    BenchCase("c8_in4096_out256_nothink", 8, 4096, 256, False, 0.0, 1.0, 0, "baseline_bc"),
    # --- Suite D: High-Concurrency Saturation (c=64, c=128) ---
    BenchCase("c64_in2048_out256_nothink", 64, 2048, 256, False, 0.0, 1.0, 0, "high_c"),
    BenchCase("c128_in2048_out256_nothink", 128, 2048, 256, False, 0.0, 1.0, 0, "high_c"),
    # --- Suite E: Multi-Turn APC Shared-Prefix Agent Workloads ---
    BenchCase("c16_apc_in8192_delta256_out256", 16, 256, 256, False, 0.0, 1.0, 8192, "apc"),
    BenchCase("c32_apc_in8192_delta256_out256", 32, 256, 256, False, 0.0, 1.0, 8192, "apc"),
)


def select_cases(suite: str, case_filter: str = "") -> list[BenchCase]:
    if suite == "baseline":
        cases = [c for c in ALL_CASES if c.suite_group.startswith("baseline")]
    elif suite == "quick":
        wanted = {
            "c1_in512_out256_nothink",
            "c1_in2048_out256_nothink",
            "c16_in2048_out256_nothink",
            "c16_apc_in8192_delta256_out256",
        }
        cases = [c for c in ALL_CASES if c.name in wanted]
    elif suite == "apc":
        cases = [c for c in ALL_CASES if c.suite_group == "apc"]
    elif suite == "high_c":
        cases = [c for c in ALL_CASES if c.suite_group == "high_c"]
    elif suite == "full":
        cases = list(ALL_CASES)
    else:
        raise ValueError(f"Unknown suite '{suite}'")

    if case_filter:
        pat = re.compile(case_filter)
        cases = [c for c in cases if pat.search(c.name)]
    return cases


# ---------------------------------------------------------------------------
# Salted technical prose generator (guarantees cached_tokens == 0 on cold runs)
# ---------------------------------------------------------------------------
_TOPICS = (
    "PCIe Gen5 queue depth tuning for direct NVMe streams on unified memory",
    "ConnectX-7 dual-rail RoCEv2 MTU 9000 collective latency and congestion control",
    "OCP MXFP4 block-32 E8M0 scale swizzling for Blackwell 128x4 SfAtom tiles",
    "Manifold-constrained hyper-connection Sinkhorn normalization stability in FP32",
    "Asymmetric encoder-decoder KV compression with SWA bounded replay",
    "Two-wave split MoE scheduling overlapping hot UMA experts with io_uring reads",
    "Semi-autoregressive DSpark Markov refinement and rejection sampling bounds",
    "Conditional Engram n-gram hashing across disjoint prime table buckets",
)


def make_salted_prose(target_tokens: int, salt: str, tokens_per_block: float = 24.0) -> str:
    """Generate unique technical prose deterministically from salt."""
    n_blocks = max(1, int(round(target_tokens / max(1.0, tokens_per_block))))
    lines = [f"[BenchSession salt={salt} target_tokens={target_tokens}]"]
    for i in range(n_blocks):
        digest = hashlib.sha256(f"{salt}:{i}".encode("utf-8")).hexdigest()
        topic = _TOPICS[int(digest[:2], 16) % len(_TOPICS)]
        lines.append(
            f"Segment {i:05d} (id={digest[:10]}): Analyze {topic}; "
            f"measured checksum {digest[10:18]} latency {int(digest[18:20], 16)}us."
        )
    return "\n".join(lines) + "\n"


def read_local_mem_available_gib() -> Optional[float]:
    meminfo = pathlib.Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return round(int(parts[1]) / (1024.0 * 1024.0), 2)
    return None


def _headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def _http_post_json(url: str, body: dict[str, Any], api_key: str, timeout: float = 120.0) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_mtp_counters(base_url: str, api_key: str) -> tuple[Optional[float], Optional[float]]:
    """Read Prometheus draft & accepted token counters (best-effort across vLLM/TensorFold)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    req = urllib.request.Request(f"{root}/metrics", headers=_headers(api_key))
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return None, None

    accepted = None
    draft = None
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line.strip())
        if not m:
            continue
        name, raw_val = m.group(1), m.group(2)
        try:
            val = float(raw_val)
        except ValueError:
            continue
        lname = name.lower()
        if "spec_decode_num_accepted_tokens" in lname or "mtp_accepted_tokens" in lname:
            accepted = (accepted or 0.0) + val
        elif "spec_decode_num_draft_tokens" in lname or "mtp_draft_tokens" in lname:
            draft = (draft or 0.0) + val
    return accepted, draft


def calibrate_prompt(
    base_url: str,
    model: str,
    target_tokens: int,
    salt: str,
    api_key: str,
) -> str:
    """Calibrate salted prose length using /tokenize when exposed, else heuristic."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    text = make_salted_prose(target_tokens, salt)
    tok_url = f"{root}/tokenize"
    try:
        resp = _http_post_json(tok_url, {"model": model, "prompt": text}, api_key, timeout=30.0)
        count = int(resp.get("count") or len(resp.get("tokens") or []))
        if count > 0:
            # One refinement pass to land within ~3% of target_tokens
            if abs(count - target_tokens) / max(1, target_tokens) > 0.05:
                est_tpb = count / max(1, text.count("\n") - 1)
                text = make_salted_prose(target_tokens, salt, tokens_per_block=est_tpb)
    except Exception:  # noqa: BLE001
        pass
    return text


def stream_request(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    case: BenchCase,
    api_key: str,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": case.max_tokens,
        "temperature": case.temperature,
        "top_p": case.top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
        "chat_template_kwargs": {
            "thinking": case.thinking,
            "enable_thinking": case.thinking,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )

    t0 = time.perf_counter()
    t_first: Optional[float] = None
    usage: dict[str, Any] = {}
    chunks = 0
    error_msg: Optional[str] = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if (
                        t_first is None
                        and (
                            delta.get("content")
                            or delta.get("reasoning_content")
                            or delta.get("reasoning")
                        )
                    ):
                        t_first = time.perf_counter()
                    if (
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("reasoning")
                    ):
                        chunks += 1
    except Exception as exc:  # noqa: BLE001
        error_msg = str(exc)

    t_end = time.perf_counter()
    wall_s = max(1e-6, t_end - t0)
    ttft_s = (t_first - t0) if t_first is not None else wall_s
    decode_s = max(1e-6, t_end - (t_first if t_first is not None else t0))

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or chunks)
    ptd = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(ptd.get("cached_tokens") or usage.get("cached_tokens") or 0)

    user_decode_tps = (completion_tokens / decode_s) if (error_msg is None and completion_tokens > 0) else 0.0
    prefill_tps = (prompt_tokens / max(1e-6, ttft_s)) if (error_msg is None and prompt_tokens > 0) else 0.0

    return {
        "ok": error_msg is None,
        "error": error_msg,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 4),
        "wall_s": round(wall_s, 4),
        "decode_s": round(decode_s, 4),
        "prefill_tps": round(prefill_tps, 2),
        "user_decode_tps": round(user_decode_tps, 2),
        "t_start": t0,
        "t_first": t_first or t_end,
        "t_end": t_end,
    }


def summarize_case(
    case: BenchCase,
    requests: list[dict[str, Any]],
    wall_s: float,
    *,
    mtp_acc_pct: Optional[float] = None,
    head_mem_avail_gib: Optional[float] = None,
) -> dict[str, Any]:
    """Aggregate per-request timings into the exact 1017-compatible summary schema."""
    ok_reqs = [r for r in requests if r.get("ok")]
    err_count = len(requests) - len(ok_reqs)

    if not ok_reqs:
        return {
            "name": case.name,
            "suite_group": case.suite_group,
            "concurrency": case.concurrency,
            "errors": err_count,
            "avg_in": 0,
            "avg_cached": 0,
            "avg_out": 0,
            "ttft_min": 0.0,
            "ttft_med": 0.0,
            "ttft_max": 0.0,
            "eff_prefill_tps": 0.0,
            "user_decode_med_tps": 0.0,
            "agg_e2e_out_tps": 0.0,
            "agg_decode_win_tps": 0.0,
            "wall_s": round(wall_s, 3),
            "mtp_acc_pct": mtp_acc_pct,
            "head_mem_avail_gib": head_mem_avail_gib,
            "requests": requests,
        }

    sum_in = sum(r["prompt_tokens"] for r in ok_reqs)
    sum_cached = sum(r.get("cached_tokens", 0) for r in ok_reqs)
    sum_out = sum(r["completion_tokens"] for r in ok_reqs)
    ttfts = [r["ttft_s"] for r in ok_reqs]
    dec_rates = [r["user_decode_tps"] for r in ok_reqs]

    ttft_min = min(ttfts)
    ttft_med = statistics.median(ttfts)
    ttft_max = max(ttfts)

    # Effective cluster prefill = sum(prompt_tokens) / max(ttft) (matches #17 definition)
    eff_prefill_tps = sum_in / max(1e-6, ttft_max)
    agg_e2e_out_tps = sum_out / max(1e-6, wall_s)

    # Decode window = earliest first-token -> latest final-token across batch
    first_tok_min = min(r.get("t_first", 0.0) for r in ok_reqs)
    end_tok_max = max(r.get("t_end", wall_s) for r in ok_reqs)
    dec_win_s = max(1e-6, end_tok_max - first_tok_min)
    agg_decode_win_tps = sum_out / dec_win_s

    return {
        "name": case.name,
        "suite_group": case.suite_group,
        "concurrency": case.concurrency,
        "errors": err_count,
        "avg_in": round(sum_in / len(ok_reqs)),
        "avg_cached": round(sum_cached / len(ok_reqs)),
        "avg_out": round(sum_out / len(ok_reqs)),
        "ttft_min": round(ttft_min, 3),
        "ttft_med": round(ttft_med, 3),
        "ttft_max": round(ttft_max, 3),
        "eff_prefill_tps": round(eff_prefill_tps, 1),
        "user_decode_med_tps": round(statistics.median(dec_rates), 1),
        "agg_e2e_out_tps": round(agg_e2e_out_tps, 1),
        "agg_decode_win_tps": round(agg_decode_win_tps, 1),
        "wall_s": round(wall_s, 2),
        "mtp_acc_pct": round(mtp_acc_pct, 1) if mtp_acc_pct is not None else None,
        "head_mem_avail_gib": head_mem_avail_gib,
        "requests": [
            {k: v for k, v in r.items() if k not in ("t_start", "t_first", "t_end")}
            for r in requests
        ],
    }


async def run_case_live(
    base_url: str,
    model: str,
    case: BenchCase,
    run_salt: str,
    api_key: str,
    timeout: float,
) -> dict[str, Any]:
    instruction = (
        "\nWrite a detailed technical summary of the notes above, continuing smoothly "
        "until the token limit is reached."
    )
    messages_list: list[list[dict[str, Any]]] = []

    if case.shared_prefix_tokens > 0:
        shared_prefix = calibrate_prompt(
            base_url,
            model,
            case.shared_prefix_tokens,
            f"{run_salt}:{case.name}:shared",
            api_key,
        )
        # Warm the shared prefix once (turn 0) so APC/SWA Bounded Replay is populated
        warm_case = BenchCase(
            f"{case.name}_warmup", 1, case.shared_prefix_tokens, 8, False, 0.0, 1.0, 0, "warmup"
        )
        await asyncio.to_thread(
            stream_request,
            base_url,
            model,
            [
                {"role": "system", "content": shared_prefix},
                {"role": "user", "content": "Acknowledge workspace context briefly."},
            ],
            warm_case,
            api_key,
            timeout,
        )
        for idx in range(case.concurrency):
            delta = calibrate_prompt(
                base_url,
                model,
                case.prompt_tokens,
                f"{run_salt}:{case.name}:r{idx}",
                api_key,
            )
            messages_list.append(
                [
                    {"role": "system", "content": shared_prefix},
                    {"role": "user", "content": delta + instruction},
                ]
            )
    else:
        for idx in range(case.concurrency):
            prompt = calibrate_prompt(
                base_url,
                model,
                case.prompt_tokens,
                f"{run_salt}:{case.name}:r{idx}",
                api_key,
            )
            messages_list.append([{"role": "user", "content": prompt + instruction}])

    acc0, dr0 = fetch_mtp_counters(base_url, api_key)
    t_wall0 = time.perf_counter()
    results = await asyncio.gather(
        *[
            asyncio.to_thread(stream_request, base_url, model, msgs, case, api_key, timeout)
            for msgs in messages_list
        ]
    )
    wall_s = time.perf_counter() - t_wall0
    acc1, dr1 = fetch_mtp_counters(base_url, api_key)

    mtp_pct: Optional[float] = None
    if acc0 is not None and dr0 is not None and acc1 is not None and dr1 is not None:
        d_acc = acc1 - acc0
        d_dr = dr1 - dr0
        if d_dr > 0:
            mtp_pct = 100.0 * d_acc / d_dr

    return summarize_case(
        case,
        list(results),
        wall_s,
        mtp_acc_pct=mtp_pct,
        head_mem_avail_gib=read_local_mem_available_gib(),
    )


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a dated Mia-style Markdown table with side-by-side 1017 speedup ratios."""
    date_str = report.get("date", datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    lines = [
        f"# Benchmark Results — {date_str}",
        "",
        f"- **Model:** `{report['model']}`",
        f"- **Endpoint:** `{report['base_url']}`",
        f"- **Suite:** `{report['suite']}`",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        "",
        "## Live 1214 Measurements vs. 1017 EXL3 Baseline",
        "",
        "| Case | Conc | Avg In (Cached) | Avg Out | TTFT Min / Med / Max (s) | Eff. Prefill (tok/s) | vs 1017 Prefill | User Decode Med (tok/s) | Agg E2E / Dec-Win (tok/s) | vs 1017 Agg | Wall (s) | MTP Acc | Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report["cases"]:
        b = BASELINE_1017.get(c["name"])
        if b and b["eff_prefill_tps"] > 0:
            pf_ratio = f"{c['eff_prefill_tps'] / b['eff_prefill_tps']:.2f}×"
        else:
            pf_ratio = "—"
        if b and b["agg_e2e_out_tps"] > 0:
            agg_ratio = f"{c['agg_e2e_out_tps'] / b['agg_e2e_out_tps']:.2f}×"
        else:
            agg_ratio = "—"
        mtp_str = f"{c['mtp_acc_pct']:.1f}%" if c.get("mtp_acc_pct") is not None else "n/a"
        in_cell = f"{c['avg_in']:,} ({c.get('avg_cached', 0):,})"
        lines.append(
            f"| `{c['name']}` | {c['concurrency']} | {in_cell} | {c['avg_out']} | "
            f"{c['ttft_min']:.2f} / **{c['ttft_med']:.2f}** / {c['ttft_max']:.2f} | "
            f"{c['eff_prefill_tps']:,.1f} | {pf_ratio} | **{c['user_decode_med_tps']:.1f}** | "
            f"**{c['agg_e2e_out_tps']:.1f}** / {c['agg_decode_win_tps']:.1f} | {agg_ratio} | "
            f"{c['wall_s']:.2f} | {mtp_str} | {c['errors']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_offline_self_test() -> int:
    """CPU-only verification of case matrix, summarizer, and Markdown renderer."""
    assert len(select_cases("baseline")) == 11, "baseline suite must match all 11 #17 cases"
    assert len(select_cases("full")) == 15, "full suite must include 11 baseline + c64/c128 + 2 APC"
    for c in select_cases("baseline"):
        assert c.name in BASELINE_1017, f"missing 1017 baseline reference for {c.name}"

    sample_case = select_cases("baseline")[7]  # c16_in2048_out256_nothink
    fake_reqs = [
        {
            "ok": True,
            "error": None,
            "prompt_tokens": 2140,
            "cached_tokens": 0,
            "completion_tokens": 256,
            "ttft_s": 2.0 + 0.05 * i,
            "wall_s": 14.0,
            "decode_s": 12.0 - 0.05 * i,
            "prefill_tps": 1000.0,
            "user_decode_tps": 21.5,
            "t_start": 0.0,
            "t_first": 2.0 + 0.05 * i,
            "t_end": 14.0,
        }
        for i in range(16)
    ]
    summary = summarize_case(sample_case, fake_reqs, wall_s=14.0, mtp_acc_pct=71.2)
    assert summary["errors"] == 0
    assert summary["avg_in"] == 2140
    assert summary["eff_prefill_tps"] > 12000.0
    md = render_markdown_report(
        {
            "date": "2026-12-14",
            "timestamp_utc": "2026-12-14T00:00:00Z",
            "model": "deepseek-v4.1-flash-1214",
            "base_url": "http://127.0.0.1:8001/v1",
            "suite": "offline-self-test",
            "cases": [summary],
        }
    )
    assert "c16_in2048_out256_nothink" in md and "×" in md
    print("benchmark_1214 offline self-test: PASS (15 cases, 11 baseline refs, renderer OK)")
    return 0


async def _run_async(args: argparse.Namespace) -> int:
    cases = select_cases(args.suite, args.filter)
    if not cases:
        print("No benchmark cases matched.", file=sys.stderr)
        return 1

    now = datetime.now(timezone.utc)
    date_str = now.strftime("%Y-%m-%d")
    results_dir = pathlib.Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = pathlib.Path(args.output) if args.output else results_dir / f"bench-1214-{date_str}.json"
    md_path = pathlib.Path(args.markdown) if args.markdown else results_dir / f"RESULTS-{date_str}.md"

    run_salt = args.salt or f"1214-{int(now.timestamp())}"
    report: dict[str, Any] = {
        "date": date_str,
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": args.model,
        "base_url": args.base_url,
        "suite": args.suite,
        "salt": run_salt,
        "cases": [],
    }

    for idx, case in enumerate(cases, start=1):
        print(
            f"[{idx}/{len(cases)}] Running {case.name} "
            f"(c={case.concurrency}, in={case.prompt_tokens}, shared={case.shared_prefix_tokens}, out={case.max_tokens})...",
            flush=True,
        )
        summary = await run_case_live(
            args.base_url, args.model, case, run_salt, args.api_key, args.timeout
        )
        report["cases"].append(summary)
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(render_markdown_report(report), encoding="utf-8")
        print(
            f"  -> TTFT med={summary['ttft_med']:.2f}s max={summary['ttft_max']:.2f}s | "
            f"eff_prefill={summary['eff_prefill_tps']:.1f} t/s | "
            f"user_dec={summary['user_decode_med_tps']:.1f} t/s | "
            f"agg_e2e={summary['agg_e2e_out_tps']:.1f} t/s | err={summary['errors']}",
            flush=True,
        )

    print(f"\nSaved raw JSON: {json_path}")
    print(f"Saved Markdown: {md_path}")
    return 0 if all(c["errors"] == 0 for c in report["cases"]) else 1


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 2x DGX Spark Benchmark Suite")
    p.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    p.add_argument("--api-key", default="")
    p.add_argument(
        "--suite",
        choices=["baseline", "full", "quick", "high_c", "apc"],
        default="full",
        help="baseline=11 cases matching #17; full=11+c64+c128+2 APC",
    )
    p.add_argument("--filter", default="", help="Optional regex filter on case names")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--output", default="", help="Override JSON output path")
    p.add_argument("--markdown", default="", help="Override Markdown report path")
    p.add_argument("--salt", default="", help="Optional deterministic salt for prompts")
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--list-cases", action="store_true", help="Print selected cases and exit")
    p.add_argument("--offline-self-test", action="store_true", help="Run CPU-only self-test")
    args = p.parse_args(argv)

    if args.offline_self_test:
        return run_offline_self_test()

    if args.list_cases:
        for c in select_cases(args.suite, args.filter):
            print(json.dumps(asdict(c)))
        return 0

    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
