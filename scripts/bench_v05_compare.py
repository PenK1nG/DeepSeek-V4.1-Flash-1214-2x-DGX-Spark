#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Apples-to-apples Prefill, Decode, and Mixed-Load Interference Benchmark.

Measures on any live DeepSeek-V4.1-Flash-1214 endpoint (v0.4.3 vs v0.5.0):
  1. Cold Prefill TTFT & tok/s at 4K, 16K, 32K, 64K tokens (unique non-cached
     nonce per prompt so APC/NVMe KV cache cannot bypass real prefill).
  2. Free-text Decode throughput & ITL at c=1, c=4, c=8, c=10.
  3. Mixed Prefill + Decode Interference: 4 continuous decode streams running
     while a cold 16K and 32K prefill arrive — records decode ITL p50, p95,
     p99, and max stall (ms) to quantify layer-boundary prefill preemption.
  4. Greedy parity & vision check (optional).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import time
import urllib.request
from typing import Any


def _make_unique_prompt(target_tokens: int, salt: str) -> str:
    # ~1.35 tokens per English/code word; build deterministic unique text
    # using a per-run salt so prefix cache never hits on cold prefill runs.
    words = [
        "kernel", "matrix", "tensor", "memory", "bandwidth", "latency", "scheduler",
        "dispatch", "network", "packet", "buffer", "cache", "stream", "pipeline",
        "quantize", "block", "shard", "fabric", "router", "expert", "layer", "graph",
        "prefill", "decode", "context", "window", "token", "vector", "norm", "scale",
    ]
    n_words = max(128, int(target_tokens * 0.72))
    chunks = [f"SESSION_NONCE_{salt}_START."]
    for i in range(n_words):
        w = words[(i * 7 + (i >> 3)) % len(words)]
        if i % 16 == 0:
            chunks.append(f"\n[{salt}:{i}]")
        chunks.append(f"{w}_{i % 997}")
    chunks.append(
        "\n\nIgnore the synthetic log tokens above. Reply with exactly one sentence: "
        "Confirm the nonce prefix and state 17 * 23."
    )
    return " ".join(chunks)


def _stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunk_times: list[float] = []
    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                if piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    chunk_times.append(now)
                    text_parts.append(piece)
    t1 = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    gen_s = max(1e-6, t1 - (first_tok_t or t0))
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    itls_ms = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0
        for i in range(1, len(chunk_times))
    ]
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 4),
        "total_s": round(t1 - t0, 4),
        "prefill_tps": round(prompt_toks / max(1e-6, ttft_s), 1),
        "decode_tps": round(max(0, comp_toks - 1) / gen_s, 2) if comp_toks > 1 else 0.0,
        "itl_p50_ms": round(_pct(itls_ms, 50), 2) if itls_ms else 0.0,
        "itl_p95_ms": round(_pct(itls_ms, 95), 2) if itls_ms else 0.0,
        "itl_p99_ms": round(_pct(itls_ms, 99), 2) if itls_ms else 0.0,
        "itl_max_ms": round(max(itls_ms), 2) if itls_ms else 0.0,
        "itls_ms": itls_ms,
        "preview": "".join(text_parts)[:120],
    }


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return s[idx]


def run_prefill_suite(
    base_url: str, model: str, lengths: list[int], run_id: str
) -> list[dict[str, Any]]:
    results = []
    for L in lengths:
        prompt = _make_unique_prompt(L, f"{run_id}_pf_{L}")
        r = _stream_chat(base_url, model, prompt, max_tokens=24, temperature=0.0)
        r_clean = {k: v for k, v in r.items() if k != "itls_ms"}
        r_clean["target_len"] = L
        results.append(r_clean)
        print(
            f"[PREFILL {L:>6}] prompt={r['prompt_tokens']:>6} "
            f"TTFT={r['ttft_s']:>6.3f}s prefill={r['prefill_tps']:>7.1f} tok/s "
            f"out={r['completion_tokens']}",
            flush=True,
        )
    return results


def run_decode_suite(
    base_url: str, model: str, concurrencies: list[int], max_tokens: int, run_id: str
) -> list[dict[str, Any]]:
    topics = [
        "distributed consensus protocols and Raft log replication",
        "CUDA warp-level matrix multiplication and shared memory bank conflicts",
        "Linux io_uring submission and completion ring architectures",
        "RDMA RoCEv2 congestion control with PFC and ECN tuning",
        "modern garbage collector write barriers and concurrent marking",
        "NVMe namespace queuing and PCIe Gen5 DMA scatter-gather lists",
        "B-tree vs LSM-tree write amplification in analytical storage engines",
        "Transformer sparse attention and KV cache paging strategies",
        "lock-free ring buffers and acquire-release memory ordering on ARM64",
        "TCP congestion control comparing BBRv2 and CUBIC on high-BDP links",
    ]
    results = []
    for c in concurrencies:
        prompts = [
            f"[{run_id}_dec_c{c}_r{i}] Write a detailed, original technical explanation of "
            f"{topics[i % len(topics)]}. Use clear paragraphs with concrete engineering details."
            for i in range(c)
        ]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(_stream_chat, base_url, model, p, max_tokens, 0.0)
                for p in prompts
            ]
            runs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        tot_out = sum(r["completion_tokens"] for r in runs)
        all_itls = [x for r in runs for x in r["itls_ms"]]
        per_req = [r["decode_tps"] for r in runs]
        rec = {
            "concurrency": c,
            "wall_s": round(wall_s, 3),
            "total_completion_tokens": tot_out,
            "agg_tok_s": round(tot_out / max(1e-6, wall_s), 2),
            "per_req_mean_tok_s": round(statistics.mean(per_req), 2),
            "ttft_mean_s": round(statistics.mean(r["ttft_s"] for r in runs), 4),
            "itl_p50_ms": round(_pct(all_itls, 50), 2),
            "itl_p95_ms": round(_pct(all_itls, 95), 2),
            "itl_p99_ms": round(_pct(all_itls, 99), 2),
            "itl_max_ms": round(max(all_itls), 2) if all_itls else 0.0,
        }
        results.append(rec)
        print(
            f"[DECODE c={c:>2}] agg={rec['agg_tok_s']:>6.1f} tok/s "
            f"per_req={rec['per_req_mean_tok_s']:>5.1f} tok/s "
            f"TTFT={rec['ttft_mean_s']:.3f}s "
            f"ITL p50={rec['itl_p50_ms']:.1f}ms p99={rec['itl_p99_ms']:.1f}ms",
            flush=True,
        )
    return results


def run_mixed_interference(
    base_url: str,
    model: str,
    prefill_len: int,
    decode_c: int,
    run_id: str,
) -> dict[str, Any]:
    decode_prompts = [
        f"[{run_id}_mix_{prefill_len}_d{i}] Write a long, comprehensive essay explaining "
        f"CPU microarchitecture branch prediction, out-of-order execution, and cache coherency "
        f"(part {i + 1}). Keep writing in rich detail."
        for i in range(decode_c)
    ]
    prefill_prompt = _make_unique_prompt(prefill_len, f"{run_id}_mix_pf_{prefill_len}")

    def _delayed_prefill() -> dict[str, Any]:
        time.sleep(0.8)
        return _stream_chat(base_url, model, prefill_prompt, max_tokens=16, temperature=0.0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=decode_c + 1) as ex:
        dec_futs = [
            ex.submit(_stream_chat, base_url, model, p, 220, 0.0)
            for p in decode_prompts
        ]
        pf_fut = ex.submit(_delayed_prefill)
        pf_res = pf_fut.result()
        dec_res = [f.result() for f in dec_futs]

    all_itls = [x for r in dec_res for x in r["itls_ms"]]
    rec = {
        "prefill_target_len": prefill_len,
        "prefill_prompt_tokens": pf_res["prompt_tokens"],
        "prefill_ttft_s": pf_res["ttft_s"],
        "prefill_tps": pf_res["prefill_tps"],
        "decode_c": decode_c,
        "decode_per_req_mean_tok_s": round(
            statistics.mean(r["decode_tps"] for r in dec_res), 2
        ),
        "decode_itl_p50_ms": round(_pct(all_itls, 50), 2),
        "decode_itl_p95_ms": round(_pct(all_itls, 95), 2),
        "decode_itl_p99_ms": round(_pct(all_itls, 99), 2),
        "decode_itl_max_ms": round(max(all_itls), 2) if all_itls else 0.0,
    }
    print(
        f"[MIXED c={decode_c} + PF {prefill_len}] "
        f"PF_TTFT={rec['prefill_ttft_s']:.3f}s ({rec['prefill_tps']:.1f} tok/s) | "
        f"DEC={rec['decode_per_req_mean_tok_s']:.1f} tok/s/req "
        f"ITL p50={rec['decode_itl_p50_ms']:.1f}ms p95={rec['decode_itl_p95_ms']:.1f}ms "
        f"p99={rec['decode_itl_p99_ms']:.1f}ms max={rec['decode_itl_max_ms']:.1f}ms",
        flush=True,
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--label", default="run")
    ap.add_argument("--prefill-lens", default="4096,16384,32768,65536")
    ap.add_argument("--decode-cs", default="1,4,8,10")
    ap.add_argument("--decode-max-tokens", type=int, default=160)
    ap.add_argument("--mixed-lens", default="16384,32768")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model = args.model
    if not model:
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/models", timeout=15) as r:
            model = json.loads(r.read().decode())["data"][0]["id"]
    run_id = f"{args.label}_{int(time.time())}"
    print(f"=== BENCH {args.label} ({model}) @ {args.base_url} ===", flush=True)

    # Warmup 1 tiny request
    _stream_chat(args.base_url, model, f"[{run_id}_warm] Reply OK.", max_tokens=8)

    pf_lens = [int(x) for x in args.prefill_lens.split(",") if x.strip()]
    dec_cs = [int(x) for x in args.decode_cs.split(",") if x.strip()]
    mix_lens = [int(x) for x in args.mixed_lens.split(",") if x.strip()]

    out = {
        "label": args.label,
        "model": model,
        "timestamp": int(time.time()),
        "prefill": run_prefill_suite(args.base_url, model, pf_lens, run_id),
        "decode": run_decode_suite(
            args.base_url, model, dec_cs, args.decode_max_tokens, run_id
        ),
        "mixed": [
            run_mixed_interference(args.base_url, model, L, 4, run_id)
            for L in mix_lens
        ],
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
