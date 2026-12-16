#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Automated business-workload ablation tuner for DeepSeek-V4.1-Flash-1214 (2x DGX Spark).

Evaluates v0.4.0 runtime feature combinations (zero-host-sync Cross-Session Recall +
qhash + non-greedy, Single-CTA Expert Budget p=0.95/0.90, Engram SLRU budgets, or
custom ``name:K=V`` arms) on real business JSONL prompts or built-in representative
workloads across concurrency levels.

Modes:
  - ``plan``:   Emit ablation matrix + per-arm env files (zero GPU / zero server).
  - ``run``:    Execute streaming SSE benchmark across arms & concurrencies -> ``results.json``.
  - ``report``: Score ``results.json`` -> ``report.md`` + ``best.env`` + ``best-profile.json``.
  - ``auto``:   End-to-end ``plan`` -> ``run`` -> ``report``.

Stdlib-only, zero GPU dependencies, includes full mock-server ``--offline-self-test``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SCHEMA_VERSION = 1

# Built-in feature catalog: arm_name -> {description, lossless, env}
FEATURE_CATALOG: dict[str, dict[str, Any]] = {
    "baseline": {
        "description": "v0.3.0 lossless baseline (CopyDrafter=31, MXFP8 lm_head, aux overlap, cross-session & expert-budget OFF)",
        "lossless": True,
        "env": {
            "SPARK_CROSS_SESSION_COPY": "0",
            "SPARK_CROSS_SESSION_QHASH": "0",
            "SPARK_CROSS_SESSION_NONGREEDY": "1",
            "SPARK_EXPERT_BUDGET": "0",
            "SPARK_EXPERT_BUDGET_P": "0.95",
        },
    },
    "cross_session_copy": {
        "description": "Zero-host-sync Cross-Session Recall + 4-level qhash + lossless non-greedy drafting (single-tenant)",
        "lossless": True,
        "env": {
            "SPARK_CROSS_SESSION_COPY": "1",
            "SPARK_CROSS_SESSION_QHASH": "1",
            "SPARK_CROSS_SESSION_NONGREEDY": "1",
            "SPARK_EXPERT_BUDGET": "0",
        },
    },
    "expert_budget_95": {
        "description": "Single-CTA batch hot-expert budget p=0.95 (CUDA-graph-safe opt-in)",
        "lossless": False,
        "env": {
            "SPARK_CROSS_SESSION_COPY": "0",
            "SPARK_EXPERT_BUDGET": "1",
            "SPARK_EXPERT_BUDGET_P": "0.95",
        },
    },
    "expert_budget_90": {
        "description": "Single-CTA batch hot-expert budget p=0.90 (higher speedup, opt-in)",
        "lossless": False,
        "env": {
            "SPARK_CROSS_SESSION_COPY": "0",
            "SPARK_EXPERT_BUDGET": "1",
            "SPARK_EXPERT_BUDGET_P": "0.90",
        },
    },
    "copy_plus_eb95": {
        "description": "Combined zero-sync Cross-Session Recall (qhash+nongreedy) + Expert Budget p=0.95",
        "lossless": False,
        "env": {
            "SPARK_CROSS_SESSION_COPY": "1",
            "SPARK_CROSS_SESSION_QHASH": "1",
            "SPARK_CROSS_SESSION_NONGREEDY": "1",
            "SPARK_EXPERT_BUDGET": "1",
            "SPARK_EXPERT_BUDGET_P": "0.95",
        },
    },
    "engram_slru_64": {
        "description": "Multimodal-friendly Engram SLRU budget 64 MiB (100% lossless)",
        "lossless": True,
        "env": {
            "SPARK_ENGRAM_SLRU": "1",
            "SPARK_ENGRAM_SLRU_BUDGET_MIB": "64",
            "SPARK_EXPERT_BUDGET": "0",
        },
    },
}

DEFAULT_FEATURES = "cross_session_copy,expert_budget_95,expert_budget_90,copy_plus_eb95"

# Built-in representative business workload (repeats structured patterns to exercise qhash + copy recall + reasoning)
BUILTIN_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "code_edit_1",
        "tag": "code_edit",
        "max_tokens": 192,
        "temperature": 0.0,
        "messages": [
            {
                "role": "system",
                "content": "You are a concise Python systems engineer. Return only valid updated code.",
            },
            {
                "role": "user",
                "content": (
                    "Refactor this rate limiter to use time.monotonic() and thread-safe Lock:\n"
                    "```python\n"
                    "class Bucket:\n"
                    "    def __init__(self, cap, rate):\n"
                    "        self.cap = cap\n"
                    "        self.rate = rate\n"
                    "        self.tokens = cap\n"
                    "    def allow(self, n=1):\n"
                    "        if self.tokens >= n:\n"
                    "            self.tokens -= n\n"
                    "            return True\n"
                    "        return False\n"
                    "```\n"
                ),
            },
        ],
    },
    {
        "id": "code_edit_2_repeat",
        "tag": "code_edit_repeat",
        "max_tokens": 192,
        "temperature": 0.0,
        "messages": [
            {
                "role": "system",
                "content": "You are a concise Python systems engineer. Return only valid updated code.",
            },
            {
                "role": "user",
                "content": (
                    "Refactor this rate limiter to use time.monotonic() and thread-safe Lock, "
                    "and add a burst_remaining() helper:\n"
                    "```python\n"
                    "class Bucket:\n"
                    "    def __init__(self, cap, rate):\n"
                    "        self.cap = cap\n"
                    "        self.rate = rate\n"
                    "        self.tokens = cap\n"
                    "    def allow(self, n=1):\n"
                    "        if self.tokens >= n:\n"
                    "            self.tokens -= n\n"
                    "            return True\n"
                    "        return False\n"
                    "```\n"
                ),
            },
        ],
    },
    {
        "id": "json_extract_1",
        "tag": "structured_template",
        "max_tokens": 160,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": "Extract fields as compact JSON with keys: service, severity, region, action.",
            },
            {
                "role": "user",
                "content": (
                    "Incident alert: RoCEv2 link flap on cluster-east rail-1 at 04:12 UTC; "
                    "severity=high; automatic failover kept latency nominal; inspect transceiver."
                ),
            },
        ],
    },
    {
        "id": "reasoning_1",
        "tag": "reasoning",
        "max_tokens": 256,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": (
                    "A 2-node TP=2 cluster has 273 GB/s unified memory bandwidth per node "
                    "and reads 22.8 GB of active MoE+dense weights per forward pass. "
                    "Compute the theoretical memory-bandwidth ceiling in forward passes per second "
                    "and show the exact arithmetic."
                ),
            }
        ],
    },
)


def parse_features(raw: str) -> list[dict[str, Any]]:
    """Parse ``--features`` into ordered arm definitions, always starting with ``baseline``."""
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    arms: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_arm(name: str, desc: str, lossless: bool, env: dict[str, str]) -> None:
        if name in seen:
            return
        seen.add(name)
        arms.append(
            {
                "name": name,
                "description": desc,
                "lossless": lossless,
                "env": dict(env),
            }
        )

    base = FEATURE_CATALOG["baseline"]
    _add_arm("baseline", base["description"], base["lossless"], base["env"])

    for tok in tokens:
        if tok == "baseline":
            continue
        if ":" in tok and "=" in tok:
            arm_name, kv_str = tok.split(":", 1)
            arm_name = arm_name.strip()
            env_map: dict[str, str] = {}
            for pair in kv_str.split(";"):
                pair = pair.strip()
                if not pair or "=" not in pair:
                    continue
                k, v = pair.split("=", 1)
                env_map[k.strip()] = v.strip()
            is_lossless = env_map.get("SPARK_EXPERT_BUDGET", "0") in ("0", "false", "off", "")
            _add_arm(arm_name, f"Custom arm ({kv_str})", is_lossless, env_map)
        elif tok in FEATURE_CATALOG:
            spec = FEATURE_CATALOG[tok]
            _add_arm(tok, spec["description"], spec["lossless"], spec["env"])
        else:
            known = ", ".join(sorted(FEATURE_CATALOG.keys()))
            raise ValueError(
                f"Unknown feature arm {tok!r}. Known arms: {known} (or custom name:K=V;K2=V2)."
            )
    return arms


def parse_concurrencies(raw: str) -> list[int]:
    vals: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        n = int(tok)
        if n < 1 or n > 64:
            raise ValueError(f"Concurrency must be in 1..64 (got {n})")
        if n not in vals:
            vals.append(n)
    if not vals:
        raise ValueError("At least one concurrency level is required.")
    return vals


def load_prompts(spec: str) -> list[dict[str, Any]]:
    """Load prompts from ``builtin`` or a JSONL file."""
    if spec.strip().lower() == "builtin":
        return [dict(p) for p in BUILTIN_PROMPTS]

    path = Path(spec)
    if not path.is_file():
        raise FileNotFoundError(f"Prompts file not found: {path}")

    prompts: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        if "messages" in obj and isinstance(obj["messages"], list):
            messages = obj["messages"]
        elif "prompt" in obj:
            messages = [{"role": "user", "content": str(obj["prompt"])}]
        else:
            raise ValueError(f"{path}:{line_no}: object must have 'messages' or 'prompt'")
        prompts.append(
            {
                "id": str(obj.get("id") or f"prompt_{line_no}"),
                "tag": str(obj.get("tag") or "business"),
                "messages": messages,
                "max_tokens": int(obj.get("max_tokens") or 192),
                "temperature": float(obj.get("temperature") or 0.0),
                "chat_template_kwargs": obj.get("chat_template_kwargs"),
            }
        )
    if not prompts:
        raise ValueError(f"No prompts loaded from {path}")
    return prompts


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


def _send_streaming_request(
    base_url: str,
    model: str,
    prompt_item: dict[str, Any],
    *,
    api_key: str = "",
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Execute one OpenAI SSE streaming chat completion and measure exact TTFT & decode rate."""
    url = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": prompt_item["messages"],
        "max_tokens": int(prompt_item.get("max_tokens", 192)),
        "temperature": float(prompt_item.get("temperature", 0.0)),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if prompt_item.get("chat_template_kwargs"):
        body["chat_template_kwargs"] = prompt_item["chat_template_kwargs"]

    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=payload, method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    t_start = time.perf_counter()
    t_first: float | None = None
    chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    finish_reason = ""
    error_msg = ""

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(
                        usage.get("completion_tokens") or completion_tokens
                    )
                    ptd = usage.get("prompt_tokens_details") or {}
                    cached_tokens = int(
                        ptd.get("cached_tokens") or usage.get("cached_tokens") or cached_tokens
                    )
                choices = ev.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}
                    tok_piece = (
                        (delta.get("content") or "")
                        + (delta.get("reasoning_content") or "")
                    )
                    if tok_piece:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks += 1
    except Exception as exc:
        error_msg = str(exc)

    t_end = time.perf_counter()
    elapsed_s = max(1e-6, t_end - t_start)
    ttft_s = max(1e-6, (t_first - t_start) if t_first is not None else elapsed_s)
    decode_s = max(1e-6, (t_end - t_first) if t_first is not None else elapsed_s)
    out_tokens = completion_tokens if completion_tokens > 0 else chunks
    user_decode_tps = (out_tokens / decode_s) if out_tokens > 0 else 0.0

    return {
        "prompt_id": prompt_item["id"],
        "tag": prompt_item.get("tag", "business"),
        "ok": not bool(error_msg) and finish_reason != "abort" and out_tokens > 0,
        "error": error_msg,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": out_tokens,
        "ttft_s": round(ttft_s, 4),
        "elapsed_s": round(elapsed_s, 4),
        "decode_s": round(decode_s, 4),
        "user_decode_tps": round(user_decode_tps, 2),
    }


def _wait_api_ready(base_url: str, *, api_key: str = "", timeout_s: float = 120.0) -> None:
    models_url = base_url.rstrip("/") + "/models"
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        req = urllib.request.Request(models_url, method="GET")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise TimeoutError(f"API at {models_url} did not become ready within {timeout_s}s: {last_err}")


def _fetch_spark_status_optional(base_url: str, *, api_key: str = "") -> dict[str, Any] | None:
    status_url = base_url.rstrip("/") + "/spark/status"
    req = urllib.request.Request(status_url, method="GET")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def _run_concurrency_cell(
    base_url: str,
    model: str,
    prompts: list[dict[str, Any]],
    concurrency: int,
    *,
    repeats: int,
    api_key: str,
    timeout_s: float,
) -> dict[str, Any]:
    total_reqs = max(concurrency, len(prompts) * repeats)
    schedule = [prompts[i % len(prompts)] for i in range(total_reqs)]

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                _send_streaming_request,
                base_url,
                model,
                item,
                api_key=api_key,
                timeout_s=timeout_s,
            )
            for item in schedule
        ]
        for fut in as_completed(futs):
            results.append(fut.result())
    wall_s = max(1e-6, time.perf_counter() - t0)

    ok_res = [r for r in results if r["ok"]]
    err_count = len(results) - len(ok_res)
    tot_out = sum(r["completion_tokens"] for r in ok_res)
    tot_in = sum(r["prompt_tokens"] for r in ok_res)
    tot_cached = sum(r["cached_tokens"] for r in ok_res)
    ttfts = [r["ttft_s"] for r in ok_res]
    user_tps = [r["user_decode_tps"] for r in ok_res]

    agg_tok_s = tot_out / wall_s if ok_res else 0.0
    return {
        "concurrency": concurrency,
        "requests_total": len(results),
        "requests_ok": len(ok_res),
        "errors": err_count,
        "error_rate": round(err_count / max(1, len(results)), 4),
        "wall_s": round(wall_s, 4),
        "prompt_tokens_total": tot_in,
        "cached_tokens_total": tot_cached,
        "completion_tokens_total": tot_out,
        "agg_tok_s": round(agg_tok_s, 2),
        "user_decode_tps_mean": round(statistics.fmean(user_tps), 2) if user_tps else 0.0,
        "user_decode_tps_p50": round(_pct(user_tps, 0.50), 2) if user_tps else 0.0,
        "ttft_p50_s": round(_pct(ttfts, 0.50), 4) if ttfts else 0.0,
        "ttft_p95_s": round(_pct(ttfts, 0.95), 4) if ttfts else 0.0,
        "requests": results,
    }


def build_plan(
    arms: list[dict[str, Any]],
    concurrencies: list[int],
    prompts: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_plans: list[dict[str, Any]] = []
    for arm in arms:
        env_path = out_dir / f"arm-{arm['name']}.env"
        lines = [
            f"# Spark Tune Arm: {arm['name']}",
            f"# Description: {arm['description']}",
            f"# Lossless: {arm['lossless']}",
        ]
        for k, v in sorted(arm["env"].items()):
            lines.append(f"{k}={v}")
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        arm_plans.append(
            {
                "name": arm["name"],
                "description": arm["description"],
                "lossless": arm["lossless"],
                "env": arm["env"],
                "env_file": str(env_path),
            }
        )

    plan = {
        "schema_version": SCHEMA_VERSION,
        "tool": "spark_tune",
        "base_url": base_url,
        "model": model,
        "concurrencies": concurrencies,
        "prompt_count": len(prompts),
        "arms": arm_plans,
    }
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def run_ablation(
    plan: dict[str, Any],
    prompts: list[dict[str, Any]],
    *,
    out_dir: Path,
    api_key: str = "",
    repeats: int = 1,
    warmup_reqs: int = 1,
    timeout_s: float = 180.0,
    restart_cmd: str = "",
    ready_timeout_s: float = 120.0,
) -> dict[str, Any]:
    base_url = plan["base_url"]
    model = plan["model"]
    concurrencies = plan["concurrencies"]
    arm_results: list[dict[str, Any]] = []

    for arm in plan["arms"]:
        if restart_cmd:
            cmd = restart_cmd.format(
                arm=arm["name"],
                env_file=arm["env_file"],
                out_dir=str(out_dir),
            )
            env = dict(os.environ)
            env.update(arm["env"])
            env["SPARK_TUNE_ARM"] = arm["name"]
            env["SPARK_TUNE_ENV_FILE"] = arm["env_file"]
            subprocess.run(cmd, shell=True, check=True, env=env)
            _wait_api_ready(base_url, api_key=api_key, timeout_s=ready_timeout_s)

        # Warmup requests (not scored)
        for w in range(max(0, warmup_reqs)):
            _send_streaming_request(
                base_url,
                model,
                prompts[w % len(prompts)],
                api_key=api_key,
                timeout_s=timeout_s,
            )

        cells: list[dict[str, Any]] = []
        for c in concurrencies:
            cells.append(
                _run_concurrency_cell(
                    base_url,
                    model,
                    prompts,
                    c,
                    repeats=repeats,
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
            )

        status_snap = _fetch_spark_status_optional(base_url, api_key=api_key)
        arm_results.append(
            {
                "name": arm["name"],
                "description": arm["description"],
                "lossless": arm["lossless"],
                "env": arm["env"],
                "cells": cells,
                "attach_status": status_snap,
            }
        )

    out = {
        "schema_version": SCHEMA_VERSION,
        "tool": "spark_tune",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": base_url,
        "model": model,
        "concurrencies": concurrencies,
        "prompt_count": len(prompts),
        "arms": arm_results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def score_and_report(
    results: dict[str, Any],
    *,
    out_dir: Path,
    objective: str = "balanced",
    lossless_only: bool = False,
) -> dict[str, Any]:
    """Score ablation arms vs baseline and write ``report.md``, ``best.env``, ``best-profile.json``."""
    arms = results.get("arms") or []
    if not arms:
        raise ValueError("No arms found in results.json")

    baseline_arm = next((a for a in arms if a["name"] == "baseline"), arms[0])
    base_by_c = {int(cell["concurrency"]): cell for cell in baseline_arm["cells"]}

    scored_arms: list[dict[str, Any]] = []
    for arm in arms:
        cells = arm["cells"]
        total_errors = sum(int(c["errors"]) for c in cells)
        agg_ratios: list[float] = []
        ttft_ratios: list[float] = []
        cell_deltas: list[dict[str, Any]] = []
        for c in cells:
            cc = int(c["concurrency"])
            bc = base_by_c.get(cc, c)
            base_agg = max(1e-6, float(bc["agg_tok_s"]))
            base_ttft = max(1e-6, float(bc["ttft_p50_s"]))
            agg_ratio = float(c["agg_tok_s"]) / base_agg
            ttft_speedup = base_ttft / max(1e-6, float(c["ttft_p50_s"]))
            agg_ratios.append(max(1e-6, agg_ratio))
            ttft_ratios.append(max(1e-6, ttft_speedup))
            cell_deltas.append(
                {
                    "concurrency": cc,
                    "agg_tok_s": c["agg_tok_s"],
                    "user_decode_tps_mean": c["user_decode_tps_mean"],
                    "ttft_p50_s": c["ttft_p50_s"],
                    "ttft_p95_s": c["ttft_p95_s"],
                    "errors": c["errors"],
                    "agg_delta_pct": round((agg_ratio - 1.0) * 100.0, 2),
                    "ttft_delta_pct": round(((float(c["ttft_p50_s"]) / base_ttft) - 1.0) * 100.0, 2),
                }
            )

        geomean_agg = math.exp(statistics.fmean(math.log(x) for x in agg_ratios))
        geomean_ttft_speedup = math.exp(statistics.fmean(math.log(x) for x in ttft_ratios))

        if objective == "throughput":
            score = geomean_agg
        elif objective == "ttft":
            score = geomean_ttft_speedup
        else:
            # Balanced: 70% throughput + 30% TTFT speedup (geometric mean)
            score = (geomean_agg ** 0.7) * (geomean_ttft_speedup ** 0.3)

        eligible = total_errors == 0 and (not lossless_only or bool(arm.get("lossless", False)))
        scored_arms.append(
            {
                "name": arm["name"],
                "description": arm.get("description", ""),
                "lossless": bool(arm.get("lossless", False)),
                "env": arm.get("env") or {},
                "eligible": eligible,
                "total_errors": total_errors,
                "geomean_agg_speedup": round(geomean_agg, 4),
                "geomean_ttft_speedup": round(geomean_ttft_speedup, 4),
                "score": round(score, 4),
                "cells": cell_deltas,
            }
        )

    eligible_arms = [a for a in scored_arms if a["eligible"]]
    winner = (
        max(eligible_arms, key=lambda a: (a["score"], a["lossless"]))
        if eligible_arms
        else scored_arms[0]
    )

    best_profile = {
        "schema_version": SCHEMA_VERSION,
        "tool": "spark_tune",
        "objective": objective,
        "lossless_only": lossless_only,
        "model": results.get("model", ""),
        "winner": {
            "name": winner["name"],
            "description": winner["description"],
            "lossless": winner["lossless"],
            "score": winner["score"],
            "geomean_agg_speedup": winner["geomean_agg_speedup"],
            "geomean_ttft_speedup": winner["geomean_ttft_speedup"],
            "env": winner["env"],
        },
        "arms": scored_arms,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "best-profile.json").write_text(
        json.dumps(best_profile, indent=2) + "\n", encoding="utf-8"
    )

    env_lines = [
        "# Generated by scripts/spark_tune.py — drop-in .env overrides",
        f"# Winner arm: {winner['name']} ({winner['description']})",
        f"# Objective: {objective} | Lossless: {winner['lossless']} | "
        f"Score: {winner['score']:.4f} (agg {winner['geomean_agg_speedup']:.3f}x, "
        f"ttft {winner['geomean_ttft_speedup']:.3f}x vs baseline)",
    ]
    for k, v in sorted(winner["env"].items()):
        env_lines.append(f"{k}={v}")
    (out_dir / "best.env").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    # Render Markdown report
    md_lines = [
        "# Spark Workload Ablation Report (`spark_tune.py`)",
        "",
        f"- **Model:** `{results.get('model', '')}` | **Objective:** `{objective}` | **Lossless-Only:** `{lossless_only}`",
        f"- **Concurrencies:** `{results.get('concurrencies', [])}` | **Prompts:** `{results.get('prompt_count', 0)}`",
        f"- **Recommended Winner:** **`{winner['name']}`** (lossless=`{winner['lossless']}`, "
        f"score **`{winner['score']:.3f}`**, agg **`{winner['geomean_agg_speedup']:.3f}×`**, "
        f"TTFT **`{winner['geomean_ttft_speedup']:.3f}×`** vs baseline)",
        "",
        "## Arm Ranking Summary",
        "",
        "| Arm | Lossless | Eligible | Errors | Geomean Agg | Geomean TTFT | Score |",
        "|---|:---:|:---:|---:|---:|---:|---:|",
    ]
    for a in sorted(scored_arms, key=lambda x: x["score"], reverse=True):
        star = " **WINNER**" if a["name"] == winner["name"] else ""
        md_lines.append(
            f"| `{a['name']}`{star} | {'yes' if a['lossless'] else 'no'} | "
            f"{'yes' if a['eligible'] else 'no'} | {a['total_errors']} | "
            f"{a['geomean_agg_speedup']:.3f}× | {a['geomean_ttft_speedup']:.3f}× | **{a['score']:.3f}** |"
        )

    md_lines.extend(
        [
            "",
            "## Per-Concurrency Measurements",
            "",
            "| Arm | c | Agg tok/s | Δ Agg | User tok/s | TTFT p50 | Δ TTFT | Errors |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a in scored_arms:
        for c in a["cells"]:
            md_lines.append(
                f"| `{a['name']}` | {c['concurrency']} | {c['agg_tok_s']:.1f} | "
                f"{c['agg_delta_pct']:+.1f}% | {c['user_decode_tps_mean']:.1f} | "
                f"{c['ttft_p50_s']:.3f}s | {c['ttft_delta_pct']:+.1f}% | {c['errors']} |"
            )

    md_lines.extend(["", "## Winning `best.env`", "", "```dotenv"])
    md_lines.extend(env_lines)
    md_lines.extend(["```", ""])
    (out_dir / "report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return best_profile


class _MockTuneServer(ThreadingHTTPServer):
    request_queue_size = 64
    allow_reuse_address = True


def run_offline_self_test() -> int:
    """Full end-to-end offline self-test with mock SSE server exercising all 4 modes."""
    with tempfile.TemporaryDirectory(prefix="spark_tune_test_") as td:
        root = Path(td)
        state_file = root / "active_arm.txt"
        state_file.write_text("baseline", encoding="utf-8")

        # Simulated per-arm (ttft_s, tok_delay_s, reported_tokens) with wide,
        # OS-scheduler-jitter-proof separation (copy_plus_eb95 >> cross_session_copy >> expert_budget_95 >> baseline).
        arm_profiles = {
            "baseline": (0.040, 0.0030, 4),
            "expert_budget_95": (0.028, 0.0020, 8),
            "cross_session_copy": (0.014, 0.0015, 16),
            "copy_plus_eb95": (0.004, 0.0005, 40),
        }

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "DeepSeek-V4.1-Flash-1214"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/v1/spark/status":
                    arm_name = state_file.read_text(encoding="utf-8").strip()
                    body = json.dumps(
                        {
                            "schema_version": 1,
                            "version": "v0.4.0",
                            "hooks": {"cross_session_copy_hook": {"status": "on" if "copy" in arm_name else "off"}},
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                arm_name = state_file.read_text(encoding="utf-8").strip()
                ttft, tok_delay, reported_toks = arm_profiles.get(arm_name, (0.040, 0.0030, 4))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(ttft)
                n_chunks = 6
                for i in range(n_chunks):
                    chunk = {
                        "choices": [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}]
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(tok_delay)
                final = {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 64, "completion_tokens": reported_toks},
                }
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        srv = _MockTuneServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            biz_jsonl = root / "biz.jsonl"
            biz_jsonl.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "b1", "prompt": "Write a healthcheck handler", "max_tokens": 16}),
                        json.dumps({"id": "b2", "messages": [{"role": "user", "content": "Summarize RoCEv2"}], "max_tokens": 16}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "tune_out"
            restart_cmd = f"printf '%s' '{{arm}}' > '{state_file}'"

            # Exercise auto mode end-to-end (plan -> run -> report)
            rc = main(
                [
                    "--mode",
                    "auto",
                    "--prompts",
                    str(biz_jsonl),
                    "--concurrency",
                    "1,2",
                    "--features",
                    "cross_session_copy,expert_budget_95,copy_plus_eb95",
                    "--base-url",
                    f"http://127.0.0.1:{port}/v1",
                    "--model",
                    "DeepSeek-V4.1-Flash-1214",
                    "--out-dir",
                    str(out_dir),
                    "--warmup-reqs",
                    "0",
                    "--restart-cmd",
                    restart_cmd,
                ]
            )
            assert rc == 0, rc
            assert (out_dir / "plan.json").is_file()
            assert (out_dir / "results.json").is_file()
            assert (out_dir / "report.md").is_file()
            assert (out_dir / "best.env").is_file()
            assert (out_dir / "best-profile.json").is_file()

            bp = json.loads((out_dir / "best-profile.json").read_text(encoding="utf-8"))
            assert bp["winner"]["name"] == "copy_plus_eb95", bp["winner"]
            assert bp["winner"]["geomean_agg_speedup"] > 1.2, bp["winner"]

            # Exercise report mode with --lossless-only -> must select cross_session_copy!
            lossless_dir = root / "lossless_out"
            rc2 = main(
                [
                    "--mode",
                    "report",
                    "--input-json",
                    str(out_dir / "results.json"),
                    "--out-dir",
                    str(lossless_dir),
                    "--lossless-only",
                ]
            )
            assert rc2 == 0, rc2
            bp2 = json.loads((lossless_dir / "best-profile.json").read_text(encoding="utf-8"))
            assert bp2["winner"]["name"] == "cross_session_copy", bp2["winner"]
            assert bp2["winner"]["lossless"] is True
            best_env_txt = (lossless_dir / "best.env").read_text(encoding="utf-8")
            assert "SPARK_CROSS_SESSION_COPY=1" in best_env_txt
            assert "SPARK_EXPERT_BUDGET=0" in best_env_txt

            # Exercise plan-only mode with builtin prompts
            plan_dir = root / "plan_out"
            rc3 = main(
                [
                    "--mode",
                    "plan",
                    "--prompts",
                    "builtin",
                    "--concurrency",
                    "1,4,8",
                    "--out-dir",
                    str(plan_dir),
                ]
            )
            assert rc3 == 0 and (plan_dir / "plan.json").is_file()
        finally:
            srv.shutdown()
            srv.server_close()

    print("spark_tune.py --offline-self-test PASS")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Automated business-workload ablation tuner for DeepSeek-V4.1-Flash-1214."
    )
    p.add_argument(
        "--mode",
        choices=("plan", "run", "report", "auto"),
        default="plan",
        help="Execution mode: plan | run | report | auto (default: plan).",
    )
    p.add_argument(
        "--prompts",
        default="builtin",
        help="Path to business JSONL prompts file or 'builtin' (default: builtin).",
    )
    p.add_argument(
        "--concurrency",
        default="1,4",
        help="Comma-separated concurrency levels to sweep (default: 1,4).",
    )
    p.add_argument(
        "--features",
        default=DEFAULT_FEATURES,
        help=(
            f"Comma-separated feature arms (default: {DEFAULT_FEATURES}; "
            "custom arms supported as name:K=V;K2=V2)."
        ),
    )
    p.add_argument(
        "--base-url",
        default="http://127.0.0.1:8001/v1",
        help="OpenAI-compatible base URL (default: http://127.0.0.1:8001/v1).",
    )
    p.add_argument(
        "--model",
        default="DeepSeek-V4.1-Flash-1214",
        help="Served model name.",
    )
    p.add_argument("--api-key", default="", help="Optional Bearer API key.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/tune-latest"),
        help="Output directory for plan.json, results.json, report.md, best.env, best-profile.json.",
    )
    p.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help="Existing results.json path for --mode report (default: <out-dir>/results.json).",
    )
    p.add_argument(
        "--objective",
        choices=("balanced", "throughput", "ttft"),
        default="balanced",
        help="Winner selection objective (default: balanced).",
    )
    p.add_argument(
        "--lossless-only",
        action="store_true",
        help="Restrict best.env / best-profile.json winner strictly to 100%% lossless arms.",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Prompt set repeats per concurrency cell (default: 1).",
    )
    p.add_argument(
        "--warmup-reqs",
        type=int,
        default=1,
        help="Unscored warmup requests per arm (default: 1).",
    )
    p.add_argument(
        "--timeout-s",
        type=float,
        default=180.0,
        help="Per-request HTTP timeout in seconds (default: 180).",
    )
    p.add_argument(
        "--restart-cmd",
        default="",
        help=(
            "Optional shell command run before each arm to apply env overrides "
            "(supports {arm}, {env_file}, {out_dir}; omitted = measure live server without restarting)."
        ),
    )
    p.add_argument(
        "--ready-timeout-s",
        type=float,
        default=120.0,
        help="Seconds to wait for /v1/models after --restart-cmd (default: 120).",
    )
    p.add_argument(
        "--offline-self-test",
        action="store_true",
        help="Run end-to-end mock-server offline self-test and exit.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.offline_self_test:
        return run_offline_self_test()

    if args.mode == "report":
        in_path = args.input_json or (args.out_dir / "results.json")
        results = json.loads(in_path.read_text(encoding="utf-8"))
        bp = score_and_report(
            results,
            out_dir=args.out_dir,
            objective=args.objective,
            lossless_only=args.lossless_only,
        )
        print(
            f"spark_tune report written to {args.out_dir} | "
            f"winner={bp['winner']['name']} (score={bp['winner']['score']:.3f})"
        )
        return 0

    arms = parse_features(args.features)
    concurrencies = parse_concurrencies(args.concurrency)
    prompts = load_prompts(args.prompts)
    plan = build_plan(
        arms,
        concurrencies,
        prompts,
        base_url=args.base_url,
        model=args.model,
        out_dir=args.out_dir,
    )

    if args.mode == "plan":
        print(
            f"spark_tune plan written to {args.out_dir / 'plan.json'} | "
            f"{len(arms)} arms x {len(concurrencies)} concurrencies x {len(prompts)} prompts"
        )
        for a in plan["arms"]:
            tag = "lossless" if a["lossless"] else "opt-in-lossy"
            print(f"  - {a['name']:<20} [{tag:<12}] {a['env_file']}")
        return 0

    results = run_ablation(
        plan,
        prompts,
        out_dir=args.out_dir,
        api_key=args.api_key,
        repeats=args.repeats,
        warmup_reqs=args.warmup_reqs,
        timeout_s=args.timeout_s,
        restart_cmd=args.restart_cmd,
        ready_timeout_s=args.ready_timeout_s,
    )

    if args.mode == "auto":
        bp = score_and_report(
            results,
            out_dir=args.out_dir,
            objective=args.objective,
            lossless_only=args.lossless_only,
        )
        print(
            f"spark_tune auto complete -> {args.out_dir} | "
            f"winner={bp['winner']['name']} (score={bp['winner']['score']:.3f}, "
            f"agg={bp['winner']['geomean_agg_speedup']:.3f}x)"
        )
    else:
        print(f"spark_tune run complete -> {args.out_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
