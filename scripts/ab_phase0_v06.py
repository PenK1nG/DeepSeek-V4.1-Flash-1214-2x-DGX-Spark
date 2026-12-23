#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Phase-0 / v0.6.0 A/B Benchmark with Per-Workload Prometheus Deltas.

Measures fixed, non-timestamped prompt corpora (so Arm A and Arm B run the EXACT
same tokens and produce SHA-256 verifiable greedy outputs):
  - Warmup (2 x 32 tok, discarded)
  - c=1 Free-Text English (4 x 160 tok)
  - c=1 Free-Text Chinese (2 x 160 tok)
  - c=1 Technical Reasoning (2 x 160 tok)
  - c=1 Copy-Edit Code Refactor (2 x 160 tok)
  - c=4, c=8, c=10 Free-Text Decode (1 batch each x 160 tok)
  - Optional: Cold Prefill (13.5K, 54K, 108K) and Mixed (c=4 + 110K)

For every group, snapshots /metrics before and after to compute exact:
  - D_proposed = d(draft_tokens) / d(drafts)
  - D_verified = d(verified_tokens) / d(drafts)
  - Y_accepted = 1 + d(accepted_tokens) / d(drafts)
  - A_verified = d(accepted_tokens) / d(verified_tokens)
  - ms_per_step (exact for c=1 = sum(gen_s)*1000 / d(drafts))
  - per-position acceptance counts (pos 0..31)
  - full-output SHA-256 parity hashes
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import re
import statistics
import time
import urllib.request
from typing import Any

_METRIC_LINE_RE = re.compile(
    r'^(vllm:spec_decode_num_[a-z_]+)(?:\{([^}]*)\})?\s+([0-9eE.+\-]+)$'
)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return s[idx]


def scrape_spec_metrics(metrics_url: str) -> dict[str, Any]:
    with urllib.request.urlopen(metrics_url, timeout=15) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    out: dict[str, Any] = {
        "drafts": 0.0,
        "draft_tokens": 0.0,
        "verified_tokens": 0.0,
        "accepted_tokens": 0.0,
        "per_pos": {},
    }
    for line in text.splitlines():
        if not line.startswith("vllm:spec_decode_num_"):
            continue
        m = _METRIC_LINE_RE.match(line.strip())
        if not m:
            continue
        name, labels, val_s = m.group(1), m.group(2) or "", m.group(3)
        val = float(val_s)
        if name == "vllm:spec_decode_num_drafts_total":
            out["drafts"] += val
        elif name == "vllm:spec_decode_num_draft_tokens_total":
            out["draft_tokens"] += val
        elif name == "vllm:spec_decode_num_verified_tokens_total":
            out["verified_tokens"] += val
        elif name == "vllm:spec_decode_num_accepted_tokens_total":
            out["accepted_tokens"] += val
        elif name == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
            pm = re.search(r'position="(\d+)"', labels)
            if pm:
                pos = int(pm.group(1))
                out["per_pos"][pos] = out["per_pos"].get(pos, 0.0) + val
    return out


def diff_spec_metrics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    d_drafts = after["drafts"] - before["drafts"]
    d_draft_tok = after["draft_tokens"] - before["draft_tokens"]
    d_ver_tok = after["verified_tokens"] - before["verified_tokens"]
    d_acc_tok = after["accepted_tokens"] - before["accepted_tokens"]
    per_pos: dict[str, int] = {}
    all_pos = sorted(set(before["per_pos"]) | set(after["per_pos"]))
    for p in all_pos:
        dv = int(round(after["per_pos"].get(p, 0.0) - before["per_pos"].get(p, 0.0)))
        if dv > 0:
            per_pos[str(p)] = dv
    return {
        "d_drafts": int(round(d_drafts)),
        "d_draft_tokens": int(round(d_draft_tok)),
        "d_verified_tokens": int(round(d_ver_tok)),
        "d_accepted_tokens": int(round(d_acc_tok)),
        "D_proposed": round(d_draft_tok / d_drafts, 3) if d_drafts > 0 else 0.0,
        "D_verified": round(d_ver_tok / d_drafts, 3) if d_drafts > 0 else 0.0,
        "Y_accepted": round(1.0 + d_acc_tok / d_drafts, 3) if d_drafts > 0 else 0.0,
        "A_verified_pct": round(100.0 * d_acc_tok / d_ver_tok, 2) if d_ver_tok > 0 else 0.0,
        "per_pos": per_pos,
    }


def stream_chat(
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
    content_parts: list[str] = []
    reason_parts: list[str] = []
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
                c_piece = delta.get("content") or ""
                r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                piece = c_piece or r_piece
                if piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    chunk_times.append(now)
                    if c_piece:
                        content_parts.append(c_piece)
                    if r_piece:
                        reason_parts.append(r_piece)
    t1 = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    gen_s = max(1e-6, t1 - (first_tok_t or t0))
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    itls_ms = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0
        for i in range(1, len(chunk_times))
    ]
    full_text = "".join(reason_parts) + "\n---\n" + "".join(content_parts)
    sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(t1 - t0, 4),
        "prefill_tps": round(prompt_toks / max(1e-6, ttft_s), 1),
        "decode_tps": round(max(0, comp_toks - 1) / gen_s, 2) if comp_toks > 1 else 0.0,
        "itl_p50_ms": round(_pct(itls_ms, 50), 2) if itls_ms else 0.0,
        "itl_p95_ms": round(_pct(itls_ms, 95), 2) if itls_ms else 0.0,
        "itl_p99_ms": round(_pct(itls_ms, 99), 2) if itls_ms else 0.0,
        "itl_max_ms": round(max(itls_ms), 2) if itls_ms else 0.0,
        "itls_ms": itls_ms,
        "output_sha256": sha,
    }


COPY_SOURCE_CODE = '''\
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

@dataclass
class PageTableEntry:
    virtual_block: int
    physical_block: int
    ref_count: int = 1
    pinned: bool = False
    last_access_step: int = 0

class BlockAllocator:
    """Deterministic paged KV block allocator with LRU eviction."""

    def __init__(self, num_blocks: int, block_size: int = 256) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: List[int] = list(range(num_blocks - 1, -1, -1))
        self.entries: Dict[int, PageTableEntry] = {}
        self.prefix_index: Dict[Tuple[int, ...], int] = {}
        self.step_counter: int = 0

    def allocate(self, virtual_block: int, prefix_hash: Optional[Tuple[int, ...]] = None) -> int:
        self.step_counter += 1
        if prefix_hash is not None and prefix_hash in self.prefix_index:
            phys = self.prefix_index[prefix_hash]
            entry = self.entries[phys]
            entry.ref_count += 1
            entry.last_access_step = self.step_counter
            return phys
        if not self.free_blocks:
            self._evict_one()
        phys = self.free_blocks.pop()
        self.entries[phys] = PageTableEntry(
            virtual_block=virtual_block,
            physical_block=phys,
            ref_count=1,
            pinned=False,
            last_access_step=self.step_counter,
        )
        if prefix_hash is not None:
            self.prefix_index[prefix_hash] = phys
        return phys

    def release(self, physical_block: int) -> None:
        entry = self.entries.get(physical_block)
        if entry is None:
            raise KeyError(f"unknown physical block: {physical_block}")
        if entry.ref_count <= 0:
            raise RuntimeError(f"double free on physical block: {physical_block}")
        entry.ref_count -= 1
        entry.last_access_step = self.step_counter

    def _evict_one(self) -> None:
        victim: Optional[int] = None
        oldest = math.inf
        for phys, entry in self.entries.items():
            if entry.ref_count == 0 and not entry.pinned and entry.last_access_step < oldest:
                oldest = entry.last_access_step
                victim = phys
        if victim is None:
            raise MemoryError("no evictable KV cache blocks available")
        del self.entries[victim]
        self.prefix_index = {k: v for k, v in self.prefix_index.items() if v != victim}
        self.free_blocks.append(victim)
'''

CORPUS_C1: dict[str, list[str]] = {
    "c1_en": [
        "[PHASE0_EN_1] Write a detailed, original technical explanation of distributed consensus protocols and Raft log replication. Use clear paragraphs with concrete engineering details.",
        "[PHASE0_EN_2] Write a detailed, original technical explanation of CUDA warp-level matrix multiplication and shared memory bank conflicts. Include concrete layout and tiling details.",
        "[PHASE0_EN_3] Write a detailed, original technical explanation of Linux io_uring submission and completion ring architectures, memory barriers, and registered buffers.",
        "[PHASE0_EN_4] Write a detailed, original technical explanation of RDMA RoCEv2 congestion control with PFC, ECN, and DCQCN on 200GbE lossless fabrics.",
    ],
    "c1_zh": [
        "[PHASE0_ZH_1] 请详细阐述现代大语言模型推理引擎中 Continuous Batching 与 Chunked Prefill 调度的设计原理、显存碎片治理和尾延迟控制策略，分段落给出具体工程细节。",
        "[PHASE0_ZH_2] 请深入分析 MoE 混合专家模型在双机张量并行（TP=2）下 AllReduce 通信与计算重叠、L2 缓存局部性以及统一内存带宽瓶颈的工程优化方法。",
    ],
    "c1_tech": [
        "[PHASE0_TECH_1] Derive the exact arithmetic intensity and memory-bandwidth roofline for a grouped MoE layer with hidden=5120, intermediate=1152, topk=6, experts=384 at batch sizes M=1, M=16, M=64, and M=8192 on a 273 GB/s GPU. Show every formula and numerical step.",
        "[PHASE0_TECH_2] Design a lock-free single-producer single-consumer ring buffer in C++20 for ARM64 with explicit acquire/release memory ordering, cache-line padding against false sharing, and zero-copy batch commit semantics. Provide code and explain every memory barrier.",
    ],
    "c1_copy": [
        f"[PHASE0_COPY_1] Return the COMPLETE Python module below verbatim, making ONLY two surgical edits: (1) change default block_size from 256 to 128, and (2) add a `pin(self, physical_block: int) -> None` method right after `release`. Output ONLY the code.\n\n```python\n{COPY_SOURCE_CODE}\n```",
        f"[PHASE0_COPY_2] Return the COMPLETE Python module below verbatim, making ONLY two surgical edits: (1) rename `PageTableEntry` to `KVBlockEntry` everywhere, and (2) add a `num_free(self) -> int` helper method at the end. Output ONLY the code.\n\n```python\n{COPY_SOURCE_CODE}\n```",
    ],
}

MULTI_TOPICS = [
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


def _make_unique_prompt(target_tokens: int, salt: str) -> str:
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


def run_c1_group(
    base_url: str, metrics_url: str, model: str, name: str, prompts: list[str], max_tokens: int
) -> dict[str, Any]:
    m0 = scrape_spec_metrics(metrics_url)
    runs = []
    for p in prompts:
        runs.append(stream_chat(base_url, model, p, max_tokens=max_tokens, temperature=0.0))
    m1 = scrape_spec_metrics(metrics_url)
    spec = diff_spec_metrics(m0, m1)
    tot_gen_s = sum(r["gen_s"] for r in runs)
    tot_comp = sum(r["completion_tokens"] for r in runs)
    all_itls = [x for r in runs for x in r["itls_ms"]]
    ms_per_step = round(tot_gen_s * 1000.0 / spec["d_drafts"], 2) if spec["d_drafts"] > 0 else 0.0
    tps_mean = round(statistics.mean(r["decode_tps"] for r in runs), 2)
    tps_pooled = round(sum(max(0, r["completion_tokens"] - 1) for r in runs) / max(1e-6, tot_gen_s), 2)
    rec = {
        "group": name,
        "count": len(prompts),
        "total_comp_tokens": tot_comp,
        "decode_tps_mean": tps_mean,
        "decode_tps_pooled": tps_pooled,
        "ttft_mean_s": round(statistics.mean(r["ttft_s"] for r in runs), 4),
        "itl_p50_ms": round(_pct(all_itls, 50), 2),
        "itl_p99_ms": round(_pct(all_itls, 99), 2),
        "ms_per_step": ms_per_step,
        "spec": spec,
        "hashes": [r["output_sha256"] for r in runs],
        "per_prompt": [{k: v for k, v in r.items() if k != "itls_ms"} for r in runs],
    }
    print(
        f"[{name:<8}] tps={tps_pooled:>6.2f} (mean={tps_mean:>6.2f}) "
        f"TTFT={rec['ttft_mean_s']:.3f}s p50={rec['itl_p50_ms']:.1f}ms p99={rec['itl_p99_ms']:.1f}ms | "
        f"step={ms_per_step:>5.2f}ms D_prop={spec['D_proposed']:.2f} D_ver={spec['D_verified']:.2f} "
        f"Y={spec['Y_accepted']:.2f} A={spec['A_verified_pct']:.1f}% | sha={','.join(rec['hashes'])}",
        flush=True,
    )
    return rec


def run_multi_group(
    base_url: str, metrics_url: str, model: str, c: int, max_tokens: int, salt: str
) -> dict[str, Any]:
    prompts = [
        f"[{salt}_DEC_C{c}_R{i}] Write a detailed, original technical explanation of "
        f"{MULTI_TOPICS[i % len(MULTI_TOPICS)]}. Use clear paragraphs with concrete engineering details."
        for i in range(c)
    ]
    m0 = scrape_spec_metrics(metrics_url)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        runs = list(ex.map(lambda p: stream_chat(base_url, model, p, max_tokens, 0.0), prompts))
    wall_s = time.perf_counter() - t0
    m1 = scrape_spec_metrics(metrics_url)
    spec = diff_spec_metrics(m0, m1)
    tot_out = sum(r["completion_tokens"] for r in runs)
    all_itls = [x for r in runs for x in r["itls_ms"]]
    per_req = [r["decode_tps"] for r in runs]
    rec = {
        "concurrency": c,
        "wall_s": round(wall_s, 3),
        "total_comp_tokens": tot_out,
        "agg_tok_s": round(tot_out / max(1e-6, wall_s), 2),
        "per_req_mean_tok_s": round(statistics.mean(per_req), 2),
        "ttft_mean_s": round(statistics.mean(r["ttft_s"] for r in runs), 4),
        "itl_p50_ms": round(_pct(all_itls, 50), 2),
        "itl_p95_ms": round(_pct(all_itls, 95), 2),
        "itl_p99_ms": round(_pct(all_itls, 99), 2),
        "itl_max_ms": round(max(all_itls), 2) if all_itls else 0.0,
        "spec": spec,
        "hashes": [r["output_sha256"] for r in runs],
    }
    print(
        f"[MULTI c={c:>2}] agg={rec['agg_tok_s']:>6.1f} req={rec['per_req_mean_tok_s']:>5.1f} "
        f"TTFT={rec['ttft_mean_s']:.3f}s p50={rec['itl_p50_ms']:.1f}ms p99={rec['itl_p99_ms']:.1f}ms | "
        f"D_ver={spec['D_verified']:.2f} Y={spec['Y_accepted']:.2f} A={spec['A_verified_pct']:.1f}%",
        flush=True,
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--metrics-url", default="http://127.0.0.1:8001/metrics")
    ap.add_argument("--model", default="")
    ap.add_argument("--label", default="phase0")
    ap.add_argument("--salt", default="V06_FIXED")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--with-prefill", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model = args.model
    if not model:
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/models", timeout=15) as r:
            model = json.loads(r.read().decode())["data"][0]["id"]

    print(f"=== PHASE0 A/B [{args.label}] model={model} salt={args.salt} ===", flush=True)
    # 2 warmups (unique salt per run so prefix cache does not distort warmup)
    ts = int(time.time())
    for i in range(2):
        stream_chat(args.base_url, model, f"[WARM_{ts}_{i}] Briefly explain TCP three-way handshake.", max_tokens=32, temperature=0.0)

    c1_results = {}
    for gname, prompts in CORPUS_C1.items():
        # Prefix with run-unique cold nonce ONLY when desired; default uses fixed salt
        # Wait: to avoid APC hits across prompts in the SAME run, each prompt already has a unique header.
        # To avoid APC hits across Arm A vs Arm B on the SAME container (if not restarted), add --salt.
        # For clean restart Arm A vs Arm B, fixed salt guarantees 100% identical prompt tokens & hashes!
        adj_prompts = [f"[{args.salt}] {p}" for p in prompts]
        c1_results[gname] = run_c1_group(
            args.base_url, args.metrics_url, model, gname, adj_prompts, args.max_tokens
        )

    multi_results = {}
    for c in (4, 8, 10):
        multi_results[f"c{c}"] = run_multi_group(
            args.base_url, args.metrics_url, model, c, args.max_tokens, args.salt
        )

    out: dict[str, Any] = {
        "label": args.label,
        "model": model,
        "salt": args.salt,
        "timestamp": ts,
        "c1": c1_results,
        "multi": multi_results,
    }

    if args.with_prefill:
        pf_nonce = f"{args.salt}_{ts}"
        pf_res = []
        for L in (4096, 16384, 32768):
            r = stream_chat(args.base_url, model, _make_unique_prompt(L, f"{pf_nonce}_pf_{L}"), max_tokens=24, temperature=0.0)
            rc = {k: v for k, v in r.items() if k != "itls_ms"}
            rc["target_len"] = L
            pf_res.append(rc)
            print(f"[PREFILL {L:>6}] prompt={r['prompt_tokens']:>6} TTFT={r['ttft_s']:>6.3f}s prefill={r['prefill_tps']:>7.1f} tok/s", flush=True)
        out["prefill"] = pf_res

        # Mixed c=4 + 110K
        dec_prompts = [
            f"[{pf_nonce}_mix_d{i}] Write a long, comprehensive essay explaining CPU microarchitecture branch prediction, out-of-order execution, and cache coherency (part {i+1}). Keep writing in rich detail."
            for i in range(4)
        ]
        pf_prompt = _make_unique_prompt(32768, f"{pf_nonce}_mix_pf_32768")
        def _delayed_pf():
            time.sleep(0.8)
            return stream_chat(args.base_url, model, pf_prompt, max_tokens=16, temperature=0.0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            dec_futs = [ex.submit(stream_chat, args.base_url, model, p, 220, 0.0) for p in dec_prompts]
            pf_fut = ex.submit(_delayed_pf)
            pf_r = pf_fut.result()
            dec_rs = [f.result() for f in dec_futs]
        all_itls = [x for r in dec_rs for x in r["itls_ms"]]
        mix = {
            "prefill_prompt_tokens": pf_r["prompt_tokens"],
            "prefill_ttft_s": pf_r["ttft_s"],
            "prefill_tps": pf_r["prefill_tps"],
            "decode_per_req_mean_tok_s": round(statistics.mean(r["decode_tps"] for r in dec_rs), 2),
            "decode_itl_p50_ms": round(_pct(all_itls, 50), 2),
            "decode_itl_p95_ms": round(_pct(all_itls, 95), 2),
            "decode_itl_p99_ms": round(_pct(all_itls, 99), 2),
            "decode_itl_max_ms": round(max(all_itls), 2) if all_itls else 0.0,
        }
        print(
            f"[MIXED c=4+110K] PF={mix['prefill_tps']:.1f} tok/s ({mix['prefill_ttft_s']:.2f}s) | "
            f"DEC={mix['decode_per_req_mean_tok_s']:.1f} tok/s p50={mix['decode_itl_p50_ms']:.1f}ms "
            f"p99={mix['decode_itl_p99_ms']:.1f}ms max={mix['decode_itl_max_ms']:.1f}ms",
            flush=True,
        )
        out["mixed"] = mix

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
