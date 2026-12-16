#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Full-model calibration Hessian collector & held-out MoE evaluator for DeepSeek-V4.1-Flash-1214.

Collects full-rank, per-layer activation Hessians (`H_w13 [5120, 5120]` and router-weighted
SwiGLU `H_w2 [2304, 2304]`) across ALL 40 backbone layers (`L00..L39`, E=384, topk=6) AND all
3 DSpark/MTP draft layers (`mtp.0..2` / `L40..L42`, E=128, topk=3) on `N >= 16,384` diverse
calibration tokens (Python/C++/CUDA/Rust/TS code, math proofs, EN/ZH reasoning, long-context
retrieval, and V4.1 `<|DSML|>` parallel tool-call traces) for Block-32 rotated-basis LDLQ:

    python3 tools/quantize_trellismx.py --hessian-dir <dir> --hessian-mode auto --include-mtp

Supported workflow modes (`--mode`):
  1. `capture-serve`: Fix-F-safe (`torch` NOT imported before vLLM worker spawn) launcher that
     installs a lazy `sys.meta_path` hook on `TrellisMXTileLangHybridExperts.apply` (and
     `TileLangExperts.apply`) on TP rank 0 only, streaming exact post-Engram/Mega-mHC/CSA2
     `(x_bf16, topk_ids, topk_weights)` traces directly to NVMe (`< 25 MiB` extra UMA,
     `POSIX_FADV_DONTNEED`, gated by `.capture_state.json` so vLLM warmup is never captured).
  2. `drive-client`: Drives a `capture-serve` OpenAI `:8001` endpoint through 3 phases:
     (a) `backbone` (`16,384` diverse prefill tokens incl. 4K retrieval),
     (b) `mtp` (`16,384` live DSpark draft tokens via concurrent generation),
     (c) `heldout` (`2,048` disjoint held-out tokens for apples-to-apples A/B validation).
  3. `reduce-traces`: 2-Spark parallel (`--worker-rank 0/1 --num-workers 2`) GPU reducer that
     reads captured traces (`os.pread` + `POSIX_FADV_DONTNEED`), computes exact FP64 `H_w13`
     and native-MXFP4 router-weighted SwiGLU `H_w2` (with `argsort` expert bucketing), and
     atomically saves `layer_{00..42}.pt` + merged `manifest.json` (`~5-8 min` total on 2 Sparks).
  4. `eval-sidecars`: Evaluates Isotropic vs LDLQ sidecars against 100% native MXFP4 ground
     truth on disjoint real held-out activations (`W_SQNR`, `Out_SQNR`, `Out_Cos`, `CSF_exc`).
  5. `stream-forward` (default for backward compatibility): Standalone 1-layer-at-a-time
     streaming fallback (`< 12 GiB` peak UMA, exact `sqrtsoftplus` routing & `rms_norm_eps=1e-20`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import concurrent.futures
import hashlib
import importlib.abc
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import Any, Callable, Mapping
import urllib.error
import urllib.request

import numpy as np

if os.environ.get("DS41_HESSIAN_LAZY_TORCH") == "1":
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
else:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:  # Allow CPU-only --dry-run / Fix-F sitecustomize hook without torch
        torch = None  # type: ignore[assignment]
        F = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from tools.quantize_trellismx import (
        DEFAULT_GLOBAL_INTERMEDIATE,
        DEFAULT_HIDDEN_SIZE,
        DEFAULT_MTP_NUM_EXPERTS,
        DEFAULT_MTP_TOP_K,
        DEFAULT_NUM_EXPERTS,
        DEFAULT_NUM_LAYERS,
        DEFAULT_NUM_MTP_LAYERS,
        DEFAULT_TOP_K,
        DirectCheckpointReader,
        _E2M1_VALS,
        _fadvise_dontneed,
        _fdatasync_and_drop,
        decode_row_base_csf_plane,
        decode_trellis_matrix_torch,
        hadamard_cols,
        hadamard_rows,
        interleave_atom32_last,
        parse_layer_spec,
        rank_local_coupled_signs,
    )
except ModuleNotFoundError:
    import importlib.util as _ilu

    _q_path = Path(__file__).resolve().parent / "quantize_trellismx.py"
    _q_spec = _ilu.spec_from_file_location("_ds41_quantize_trellismx", _q_path)
    assert _q_spec is not None and _q_spec.loader is not None
    _q_mod = _ilu.module_from_spec(_q_spec)
    _q_spec.loader.exec_module(_q_mod)
    DEFAULT_GLOBAL_INTERMEDIATE = _q_mod.DEFAULT_GLOBAL_INTERMEDIATE
    DEFAULT_HIDDEN_SIZE = _q_mod.DEFAULT_HIDDEN_SIZE
    DEFAULT_MTP_NUM_EXPERTS = _q_mod.DEFAULT_MTP_NUM_EXPERTS
    DEFAULT_MTP_TOP_K = _q_mod.DEFAULT_MTP_TOP_K
    DEFAULT_NUM_EXPERTS = _q_mod.DEFAULT_NUM_EXPERTS
    DEFAULT_NUM_LAYERS = _q_mod.DEFAULT_NUM_LAYERS
    DEFAULT_NUM_MTP_LAYERS = _q_mod.DEFAULT_NUM_MTP_LAYERS
    DEFAULT_TOP_K = _q_mod.DEFAULT_TOP_K
    DirectCheckpointReader = _q_mod.DirectCheckpointReader
    _E2M1_VALS = _q_mod._E2M1_VALS
    _fadvise_dontneed = _q_mod._fadvise_dontneed
    _fdatasync_and_drop = _q_mod._fdatasync_and_drop
    decode_row_base_csf_plane = _q_mod.decode_row_base_csf_plane
    decode_trellis_matrix_torch = _q_mod.decode_trellis_matrix_torch
    hadamard_cols = _q_mod.hadamard_cols
    hadamard_rows = _q_mod.hadamard_rows
    interleave_atom32_last = _q_mod.interleave_atom32_last
    parse_layer_spec = _q_mod.parse_layer_spec
    rank_local_coupled_signs = _q_mod.rank_local_coupled_signs

HESSIAN_SCHEMA = "ds41-hessian-v2"
TRACE_MAGIC = b"DS41TRC1"
TRACE_HEADER_STRUCT = struct.Struct("<8sIIII8s")
TRACE_CHUNK_HDR = struct.Struct("<I")
DEFAULT_CALIB_TOKENS = 16384
DEFAULT_MTP_CALIB_TOKENS = 16384
DEFAULT_HELDOUT_TOKENS = 2048
DEFAULT_HELDOUT_LAYERS = (0, 1, 14, 20, 33, 39, 40, 41, 42)
DEFAULT_SEQ_LEN = 512

# ---------------------------------------------------------------------------
# Diverse multi-domain calibration corpus (8 domains, strictly disjoint from held-out)
# ---------------------------------------------------------------------------
CALIBRATION_DOMAINS: tuple[tuple[str, str], ...] = (
    (
        "cpp_cuda_systems",
        "__global__ void fused_h128_mxfp8(const __nv_bfloat16* x, uint8_t* fp8, uint8_t* ue8m0, int M, int K) {\n"
        "  int row = blockIdx.y; int blk = blockIdx.x; int lane = threadIdx.x & 31;\n"
        "  float v[4];\n"
        "  #pragma unroll\n"
        "  for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(x[row * K + blk * 128 + lane * 4 + i]);\n"
        "  // Stage 0-1 register butterflies followed by 5 warp XOR shuffles for normalized H128.\n"
        "  float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];\n"
        "  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;\n"
        "  for (int off = 1; off < 32; off <<= 1) {\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "      float peer = __shfl_xor_sync(0xffffffffu, v[i], off);\n"
        "      v[i] = ((lane & off) ? (peer - v[i]) : (v[i] + peer));\n"
        "    }\n"
        "  }\n"
        "  constexpr float inv_sqrt128 = 0.08838834764831845f;\n"
        "  #pragma unroll\n"
        "  for (int i = 0; i < 4; ++i) v[i] *= inv_sqrt128;\n"
        "}\n"
        "template <typename T, size_t Cap>\n"
        "class LockFreeRing {\n"
        "  static_assert((Cap & (Cap - 1)) == 0, \"power of two\");\n"
        "  alignas(64) std::atomic<size_t> head_{0};\n"
        "  alignas(64) std::atomic<size_t> tail_{0};\n"
        "  T buf_[Cap];\n"
        "public:\n"
        "  bool push(const T& val) noexcept {\n"
        "    size_t h = head_.load(std::memory_order_relaxed);\n"
        "    if (h - tail_.load(std::memory_order_acquire) >= Cap) return false;\n"
        "    buf_[h & (Cap - 1)] = val;\n"
        "    head_.store(h + 1, std::memory_order_release);\n"
        "    return true;\n"
        "  }\n"
        "};\n",
    ),
    (
        "python_algorithms",
        "def min_cost_max_flow(n: int, edges: list[tuple[int, int, int, int]], src: int, dst: int):\n"
        "    import heapq\n"
        "    adj = [[] for _ in range(n)]\n"
        "    for u, v, cap, cost in edges:\n"
        "        adj[u].append([v, cap, cost, len(adj[v])])\n"
        "        adj[v].append([u, 0, -cost, len(adj[u]) - 1])\n"
        "    pot = [0] * n\n"
        "    flow = total_cost = 0\n"
        "    while True:\n"
        "        dist = [10**18] * n; dist[src] = 0\n"
        "        parent = [(-1, -1)] * n\n"
        "        pq = [(0, src)]\n"
        "        while pq:\n"
        "            d, u = heapq.heappop(pq)\n"
        "            if d != dist[u]: continue\n"
        "            for ei, (v, cap, cost, _) in enumerate(adj[u]):\n"
        "                nd = d + cost + pot[u] - pot[v]\n"
        "                if cap > 0 and nd < dist[v]:\n"
        "                    dist[v] = nd; parent[v] = (u, ei); heapq.heappush(pq, (nd, v))\n"
        "        if dist[dst] == 10**18: break\n"
        "        for i in range(n):\n"
        "            if dist[i] < 10**18: pot[i] += dist[i]\n"
        "        push = 10**18; cur = dst\n"
        "        while cur != src:\n"
        "            u, ei = parent[cur]; push = min(push, adj[u][ei][1]); cur = u\n"
        "        flow += push; total_cost += push * pot[dst]; cur = dst\n"
        "        while cur != src:\n"
        "            u, ei = parent[cur]; rev = adj[u][ei][3]\n"
        "            adj[u][ei][1] -= push; adj[cur][rev][1] += push; cur = u\n"
        "    return flow, total_cost\n",
    ),
    (
        "rust_ts_systems",
        "use std::collections::HashMap;\n"
        "use std::sync::{Arc, RwLock};\n"
        "pub struct LruBlockTable<K: Eq + std::hash::Hash + Clone> {\n"
        "    cap: usize,\n"
        "    clock: u64,\n"
        "    entries: HashMap<K, (u64, u64, u32)>,\n"
        "}\n"
        "impl<K: Eq + std::hash::Hash + Clone> LruBlockTable<K> {\n"
        "    pub fn get_or_evict(&mut self, key: K, offset: u64, crc: u32) -> Option<(K, u64)> {\n"
        "        self.clock += 1;\n"
        "        if let Some(slot) = self.entries.get_mut(&key) {\n"
        "            slot.0 = self.clock;\n"
        "            return None;\n"
        "        }\n"
        "        let evicted = if self.entries.len() >= self.cap {\n"
        "            let victim = self.entries.iter().min_by_key(|(_, v)| v.0).map(|(k, v)| (k.clone(), v.1));\n"
        "            if let Some((ref vk, _)) = victim { self.entries.remove(vk); }\n"
        "            victim\n"
        "        } else { None };\n"
        "        self.entries.insert(key, (self.clock, offset, crc));\n"
        "        evicted\n"
        "    }\n"
        "}\n"
        "export async function* streamSseChunks(url: string, payload: Record<string, unknown>, signal?: AbortSignal) {\n"
        "  const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal });\n"
        "  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);\n"
        "  const decoder = new TextDecoder();\n"
        "  let pending = '';\n"
        "  for await (const chunk of res.body as unknown as AsyncIterable<Uint8Array>) {\n"
        "    pending += decoder.decode(chunk, { stream: true });\n"
        "    for (const line of pending.split('\\n')) {\n"
        "      if (line.startsWith('data: ') && line !== 'data: [DONE]') yield JSON.parse(line.slice(6));\n"
        "    }\n"
        "  }\n"
        "}\n",
    ),
    (
        "mathematics_proofs",
        "Theorem (LDLQ Rate-Distortion Optimality): Let H = E[x x^T] in R^{K x K} be symmetric positive\n"
        "definite with Cholesky factorization H = L D L^T where L is unit lower-triangular and D = diag(d_j).\n"
        "For any weight row w in R^K quantized sequentially from j = K-1 down to 0 with error feedback\n"
        "q_j = Q(w_j + sum_{i > j} (w_i - q_i) L_{i,j}), the expected squared output distortion satisfies\n"
        "E[||(w - q) x||_2^2] = sum_{j=0}^{K-1} d_j E[(u_j - Q(u_j))^2]. When the input covariance is\n"
        "estimated from N independent tokens, requiring N >= 2K ensures empirical H is well-conditioned\n"
        "and prevents nullspace error dumping into unobserved orthogonal directions.\n"
        "Lemma (Sinkhorn-Knopp Convergence): For any strictly positive matrix A in R_+^{m x m}, alternating\n"
        "row and column normalizations converge linearly in Hilbert's projective metric to a unique doubly\n"
        "stochastic matrix P = D_1 A D_2 with contraction factor tanh(Delta(A)/4) < 1.\n",
    ),
    (
        "chinese_reasoning",
        "在双机 NVIDIA DGX Spark (GB10, sm_121a, 243.38 GiB 统一内存, 双路 200GbE ConnectX-7 RoCEv2) 上\n"
        "部署 DeepSeek-V4.1-Flash-1214 (763.2B 总参数 / 554B 主干不含 Engram, 384 路由专家, top-6) 时，全常驻量化方案采用\n"
        "40 层主干与 3 层 MTP 草稿层 TrellisMX K=3 (procedural-mcg-alpha2 E4M3 + 1-bit 行基线 CSF 缩放)，\n"
        "所有稠密层、注意力、稀疏索引器、共享专家及 Engram N-gram 记忆表 100% 保持原生精度。\n"
        "通过基于真实全模型前向激活（含 Engram、Mega-mHC 与 CSA2 稀疏注意力）采集的满秩二阶海森矩阵 H = E[x x^T]\n"
        "执行 Block-32 旋转基 LDLQ 误差反馈量化，可在不增加任何比特数或推理延迟的前提下显著降低 MoE 输出均方误差，\n"
        "同时提高 DSpark 5-token 投机草稿接受率与长上下文代码/数学推理稳定性。\n",
    ),
    (
        "agentic_dsml",
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"run_command\">\n"
        "<｜DSML｜ parameter name=\"CommandLine\" string=\"true\">nvidia-smi --query-gpu=name,clocks.gr,memory.used --format=csv</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"read_file\">\n"
        "<｜DSML｜ parameter name=\"Path\" string=\"true\">tools/quantize_trellismx.py</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"StartLine\" string=\"false\">760</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"EndLine\" string=\"false\">850</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>\n"
        "Observation: NVIDIA GB10, 2510 MHz, 107240 MiB. Cholesky L factor verified unit lower-triangular.\n"
        "Next step: check dual-rail RoCEv2 counters, validate TrellisMX P8 SHA-256 digests, and run 512K NIAH.\n",
    ),
    (
        "english_reasoning",
        "When analyzing memory-bandwidth-bound MoE decoding vs compute-bound batched prefill, the arithmetic\n"
        "intensity crossover is determined by peak FP8 Tensor Core throughput divided by effective LPDDR5X\n"
        "bandwidth: on GB10 (196 TFLOPS / 212 GB/s), the ridge point is ~925 ops/byte (~300 tokens/expert\n"
        "at 3.04 bpw). Below the ridge point, cutting active routed weight bytes from 4.25 bpw to 3.04 bpw\n"
        "directly accelerates decode bandwidth by 1.40x while eliminating NVMe PCIe Gen5 stall latency.\n"
        "In distributed Raft consensus, a leader only commits entries from its own current term by counting\n"
        "replicas; prior-term entries are committed indirectly via the Log Matching Property once a current-term\n"
        "entry is replicated on a quorum, preventing Figure-8 safety violations after leader failover.\n",
    ),
    (
        "long_context_retrieval",
        "=== DISTRIBUTED TELEMETRY ARCHIVE ===\n"
        "Review the following chronological shard telemetry entries and extract the exact checksum, latency\n"
        "anomaly window, and root-cause subsystem for shard-019.\n"
        + "".join(
            f"[entry={i:03d}] shard-{i:03d} region=cluster-{(i % 4) + 1} p50={11.2 + (i % 7) * 0.4:.1f}ms "
            f"p99={24.5 + (i % 11) * 1.3:.1f}ms qps={4200 + i * 17} "
            f"checksum=sha256:{(i * 2654435761) & 0xFFFFFFFF:08x}{(i * 2246822519) & 0xFFFFFFFF:08x} "
            f"status={'DEGRADED_QUEUE_DEPTH' if i == 19 else 'NOMINAL'} "
            f"note={'io_uring submission ring saturation resolved after raising QD from 4 to 32' if i == 19 else 'steady state'}\n"
            for i in range(48)
        )
        + "Question: Which shard entered DEGRADED_QUEUE_DEPTH, what was its checksum, and what resolved it?\n"
        + "Answer: shard-019 entered DEGRADED_QUEUE_DEPTH; raising io_uring QD from 4 to 32 resolved it.\n",
    ),
)

# Strictly disjoint held-out validation domains (NEVER used during Hessian calibration!)
HELDOUT_DOMAINS: tuple[tuple[str, str], ...] = (
    (
        "heldout_go_sql",
        "package scheduler\n"
        "import (\"context\"; \"sync\"; \"time\")\n"
        "type TokenBucket struct { mu sync.Mutex; tokens, rate, burst float64; last time.Time }\n"
        "func (tb *TokenBucket) Allow(ctx context.Context, cost float64) bool {\n"
        "    tb.mu.Lock(); defer tb.mu.Unlock()\n"
        "    now := time.Now()\n"
        "    tb.tokens = min(tb.burst, tb.tokens + now.Sub(tb.last).Seconds()*tb.rate)\n"
        "    tb.last = now\n"
        "    if tb.tokens < cost { return false }\n"
        "    tb.tokens -= cost; return true\n"
        "}\n"
        "WITH ranked AS (\n"
        "  SELECT tenant_id, service_name, percentile_cont(0.99) WITHIN GROUP (ORDER BY duration_ms) AS p99_ms,\n"
        "         COUNT(*) AS req_cnt FROM rpc_spans WHERE ts >= NOW() - INTERVAL '15 minutes'\n"
        "  GROUP BY tenant_id, service_name\n"
        ") SELECT * FROM ranked WHERE req_cnt >= 1000 ORDER BY p99_ms DESC LIMIT 20;\n",
    ),
    (
        "heldout_geometry_zh",
        "设 (M, g) 为完备黎曼流形，若其截面曲率满足 K <= 0 且单连通（即 Cartan-Hadamard 流形），"
        "则指数映射 exp_p: T_p M -> M 在任意点 p 处均为整体微分同胚。证明要点：先由 Jacobi 场比较定理证明"
        "任意测地线上不存在共轭点，因而 exp_p 为局部微分同胚；再利用完备性与单连通性证明其为覆叠映射从而单射。\n"
        "在多目标组合优化中，Pareto 前沿上的任意弱有效解均可在凸性假设下通过正权重线性加权标量化获得；"
        "对于非凸离散前沿，则需采用切比雪夫（Chebyshev）无穷范数标量化以捕获凹陷区域的非支持有效解。\n",
    ),
    (
        "heldout_dsml_debug",
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"grep_search\">\n"
        "<｜DSML｜ parameter name=\"Query\" string=\"true\">def apply_rotary_emb</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"SearchPath\" string=\"true\">src/attention/</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>\n"
        "Diagnostic Summary: RoPE frequency scaling diverged beyond 64K positions when YaRN mscale was "
        "omitted from query normalization. Restoring sqrt(1 + 0.1 * ln(scale)) restored exact retrieval.\n",
    ),
    (
        "heldout_long_table",
        "=== QUARTERLY CAPACITY LEDGER (DISJOINT AUDIT) ===\n"
        + "".join(
            f"row={r:02d} rack=R{(r % 6) + 1} watts={140 + (r * 9) % 55} temp_c={46 + (r % 14)} "
            f"nvme_tbw={12.4 + r * 0.7:.1f} audit_code=AUD-{(r * 7919) % 99991:05d}\n"
            for r in range(32)
        )
        + "Summary: Extract the audit_code for row=23 and verify thermal headroom stays below 65C.\n",
    ),
)

# Diverse generation prompts used in Phase B to drive real live DSpark (mtp.0..2) drafting
MTP_GENERATION_PROMPTS: tuple[str, ...] = (
    "Write a self-contained Python implementation of Dinic's max-flow algorithm with level graph BFS, current-arc DFS, and a concise complexity proof.",
    "Implement a lock-free single-producer single-consumer ring buffer in C++20 with acquire/release atomics and explain cache-line false sharing mitigation.",
    "Write a Rust module implementing an LRU cache with generic keys, O(1) lookup, and unit tests using standard library types only.",
    "Derive the Cholesky LDLQ quantization error-feedback recurrence for minimizing tr((W-Q) H (W-Q)^T) and explain why rank-deficient empirical H degrades held-out error.",
    "请详细解释双机统一内存架构下大参数 MoE 模型在 Prefill 计算受限阶段与 Decode 带宽受限阶段的屋顶线（Roofline）分析，并推导批大小拐点。",
    "Explain Raft leader election, log replication, and the Figure-8 commitment rule with a concrete three-node failure timeline.",
    "Write a TypeScript async generator that parses Server-Sent Events (SSE) streams with exponential backoff retry and AbortSignal cancellation.",
    "Analyze why per-block power-of-two UE8M0 micro-scaling combined with orthogonal Hadamard rotation suppresses outlier channels in 3-bit trellis quantization.",
)


# ---------------------------------------------------------------------------
# Streaming FP64/FP32 Hessian Accumulator
# ---------------------------------------------------------------------------
def _tensor_sha256(t: torch.Tensor) -> str:
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


class LayerHessianAccumulator:
    """Exact streaming outer-product accumulator for one MoE layer's `H_w13` & `H_w2`.

    Accumulates `X^T X` in `float64` on CPU/GPU so summing `16,384+` tokens never suffers
    catastrophic FP32 cancellation, then exports symmetric FP32 `H_w13 [H, H]` & `H_w2 [I, I]`.
    """

    def __init__(
        self,
        layer: int,
        *,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        global_intermediate: int = DEFAULT_GLOBAL_INTERMEDIATE,
        device: str | torch.device = "cpu",
        w2_weight_power: float = 1.0,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to instantiate LayerHessianAccumulator.")
        self.layer = int(layer)
        self.hidden_size = int(hidden_size)
        self.global_intermediate = int(global_intermediate)
        self.device = torch.device(device)
        self.w2_weight_power = float(w2_weight_power)
        self._sum_h13 = torch.zeros((self.hidden_size, self.hidden_size), dtype=torch.float64, device=self.device)
        self._sum_h2 = torch.zeros(
            (self.global_intermediate, self.global_intermediate), dtype=torch.float64, device=self.device
        )
        self.num_tokens_w13: int = 0
        self.num_tokens_w2: float = 0.0

    def add_w13_inputs(self, x: torch.Tensor) -> None:
        """Accumulate `[N, H]` (or `[..., H]`) FFN input activations into `H_w13`."""
        x2d = x.detach().reshape(-1, self.hidden_size)
        if x2d.numel() == 0:
            return
        xf = x2d.to(dtype=torch.float32)
        gram = (xf.T @ xf).to(device=self.device, dtype=torch.float64)
        self._sum_h13.add_(gram)
        self.num_tokens_w13 += int(x2d.shape[0])

    def add_w2_inputs(self, act: torch.Tensor, route_weights: torch.Tensor | None = None) -> None:
        """Accumulate `[N, I_global]` SwiGLU intermediate activations into `H_w2`."""
        a2d = act.detach().reshape(-1, self.global_intermediate)
        if a2d.numel() == 0:
            return
        af = a2d.to(dtype=torch.float32)
        if route_weights is not None:
            w = route_weights.detach().reshape(-1).to(device=af.device, dtype=torch.float32).clamp(min=0.0)
            if self.w2_weight_power != 1.0:
                eff_w = torch.pow(w, self.w2_weight_power)
            else:
                eff_w = w
            w_sum = float(eff_w.sum().item())
            if w_sum <= 0.0:
                return
            af = af * torch.sqrt(eff_w).unsqueeze(-1)
            gram = (af.T @ af).to(device=self.device, dtype=torch.float64)
            self._sum_h2.add_(gram)
            self.num_tokens_w2 += w_sum
        else:
            gram = (af.T @ af).to(device=self.device, dtype=torch.float64)
            self._sum_h2.add_(gram)
            self.num_tokens_w2 += float(a2d.shape[0])

    def finalize(
        self,
        shrinkage: float = 0.0,
        *,
        source: str = "stream-forward",
        mtp_index: int | None = None,
        expert_token_counts: list[int] | None = None,
    ) -> dict[str, Any]:
        """Finalize normalized, exact-symmetric FP32 Hessians + conditioning diagnostics."""
        if self.num_tokens_w13 > 0:
            h13 = (self._sum_h13 / float(self.num_tokens_w13)).to(torch.float32).cpu()
            h13 = 0.5 * (h13 + h13.T)
        else:
            h13 = torch.eye(self.hidden_size, dtype=torch.float32)

        if self.num_tokens_w2 > 0.0:
            h2 = (self._sum_h2 / float(self.num_tokens_w2)).to(torch.float32).cpu()
            h2 = 0.5 * (h2 + h2.T)
        else:
            h2 = torch.eye(self.global_intermediate, dtype=torch.float32)

        if shrinkage > 0.0:
            alpha = min(max(float(shrinkage), 0.0), 1.0)
            mu13 = float(torch.diag(h13).mean().item())
            mu2 = float(torch.diag(h2).mean().item())
            h13 = (1.0 - alpha) * h13 + (alpha * max(mu13, 1e-6)) * torch.eye(self.hidden_size, dtype=torch.float32)
            h2 = (1.0 - alpha) * h2 + (alpha * max(mu2, 1e-6)) * torch.eye(
                self.global_intermediate, dtype=torch.float32
            )

        h13 = h13.contiguous()
        h2 = h2.contiguous()

        diag13 = torch.diag(h13)
        diag2 = torch.diag(h2)
        full_rank_w13 = self.num_tokens_w13 >= self.hidden_size
        full_rank_w2 = self.num_tokens_w2 > 0.0 and (
            self.num_tokens_w13 >= self.global_intermediate or self.num_tokens_w2 >= self.global_intermediate
        )

        payload: dict[str, Any] = {
            "schema": HESSIAN_SCHEMA,
            "source": source,
            "layer": self.layer,
            "hidden_size": self.hidden_size,
            "global_intermediate": self.global_intermediate,
            "w2_weight_power": self.w2_weight_power,
            "num_tokens_w13": int(self.num_tokens_w13),
            "num_tokens_w2": float(self.num_tokens_w2),
            "full_rank_w13": bool(full_rank_w13),
            "full_rank_w2": bool(full_rank_w2),
            "diag_mean_w13": float(diag13.mean().item()),
            "diag_max_w13": float(diag13.max().item()),
            "diag_mean_w2": float(diag2.mean().item()),
            "diag_max_w2": float(diag2.max().item()),
            "H_w13": h13,
            "H_w2": h2,
            "sha256_H_w13": _tensor_sha256(h13),
            "sha256_H_w2": _tensor_sha256(h2),
        }
        if mtp_index is not None:
            payload["mtp_index"] = int(mtp_index)
        if expert_token_counts is not None:
            payload["expert_token_counts"] = torch.tensor(expert_token_counts, dtype=torch.int64)
            payload["dead_experts"] = int(sum(1 for c in expert_token_counts if c == 0))
        return payload


def save_layer_hessian_atomic(path: Path, payload: Mapping[str, Any]) -> str:
    """Atomically write `layer_{L:02d}.pt` with `fdatasync` + `POSIX_FADV_DONTNEED`."""
    if torch is None:
        raise RuntimeError("PyTorch is required to save Hessian files.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".pt.tmp.{os.getpid()}")
    torch.save(dict(payload), str(tmp))
    fd = os.open(str(tmp), os.O_RDONLY)
    try:
        _fdatasync_and_drop(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    h = hashlib.sha256()
    fd = os.open(str(path), os.O_RDONLY)
    try:
        while True:
            chunk = os.read(fd, 4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
        _fadvise_dontneed(fd, 0, 0)
    finally:
        os.close(fd)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Zero-Page-Cache Binary Activation Trace Writer / Reader (`DS41TRC1`)
# ---------------------------------------------------------------------------
def trace_file_path(trace_dir: Path, layer_idx: int, *, heldout: bool = False) -> Path:
    prefix = "trace_heldout_layer" if heldout else "trace_layer"
    return Path(trace_dir) / f"{prefix}_{int(layer_idx):02d}.bin"


def append_activation_trace_chunk(
    path: Path,
    *,
    layer_idx: int,
    x_bf16_u16: np.ndarray,
    topk_ids_i16: np.ndarray,
    topk_weights_f32: np.ndarray,
) -> int:
    """Append one `(X_bf16, topk_ids, topk_weights)` chunk to `path` with `POSIX_FADV_DONTNEED`.

    Uses raw `os.write` so peak UMA stays `< 25 MiB` regardless of total captured tokens.
    Returns number of tokens written.
    """
    x_arr = np.ascontiguousarray(x_bf16_u16, dtype=np.uint16)
    ids_arr = np.ascontiguousarray(topk_ids_i16, dtype=np.int16)
    w_arr = np.ascontiguousarray(topk_weights_f32, dtype=np.float32)
    if x_arr.ndim != 2 or ids_arr.ndim != 2 or w_arr.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {x_arr.shape}, {ids_arr.shape}, {w_arr.shape}")
    m, hidden = x_arr.shape
    if m == 0:
        return 0
    if ids_arr.shape[0] != m or w_arr.shape != ids_arr.shape:
        raise ValueError(f"Mismatched shapes: x={x_arr.shape}, ids={ids_arr.shape}, w={w_arr.shape}")
    topk = ids_arr.shape[1]

    path.parent.mkdir(parents=True, exist_ok=True)
    need_header = (not path.is_file()) or path.stat().st_size == 0
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        if need_header:
            hdr = TRACE_HEADER_STRUCT.pack(TRACE_MAGIC, int(layer_idx), int(hidden), int(topk), 0, b"\x00" * 8)
            os.write(fd, hdr)
        payload = b"".join((TRACE_CHUNK_HDR.pack(m), x_arr.tobytes(), ids_arr.tobytes(), w_arr.tobytes()))
        mv = memoryview(payload)
        written = 0
        while written < len(payload):
            written += os.write(fd, mv[written:])
        _fadvise_dontneed(fd, 0, 0)
    finally:
        os.close(fd)
    return m


def read_activation_trace(
    path: Path,
    *,
    max_tokens: int | None = None,
) -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    """Read `DS41TRC1` trace via `os.pread` + `POSIX_FADV_DONTNEED`.

    Returns `(header_dict, x_u16 [N, H], topk_ids_i16 [N, topk], topk_weights_f32 [N, topk])`.
    Safely ignores any incomplete trailing chunk if a capture process was interrupted.
    """
    file_size = path.stat().st_size
    if file_size < TRACE_HEADER_STRUCT.size:
        raise ValueError(f"Trace file too small ({file_size} B): {path}")

    fd = os.open(str(path), os.O_RDONLY)
    try:
        raw_hdr = os.pread(fd, TRACE_HEADER_STRUCT.size, 0)
        magic, layer_idx, hidden, topk, flags, _ = TRACE_HEADER_STRUCT.unpack(raw_hdr)
        if magic != TRACE_MAGIC:
            raise ValueError(f"Invalid trace magic {magic!r} in {path}")

        x_chunks: list[np.ndarray] = []
        ids_chunks: list[np.ndarray] = []
        w_chunks: list[np.ndarray] = []
        total = 0
        offset = TRACE_HEADER_STRUCT.size

        while offset + TRACE_CHUNK_HDR.size <= file_size:
            raw_m = os.pread(fd, TRACE_CHUNK_HDR.size, offset)
            if len(raw_m) < TRACE_CHUNK_HDR.size:
                break
            (m,) = TRACE_CHUNK_HDR.unpack(raw_m)
            offset += TRACE_CHUNK_HDR.size
            x_bytes = m * hidden * 2
            ids_bytes = m * topk * 2
            w_bytes = m * topk * 4
            rec_bytes = x_bytes + ids_bytes + w_bytes
            if offset + rec_bytes > file_size:
                break
            raw_rec = os.pread(fd, rec_bytes, offset)
            offset += rec_bytes
            if len(raw_rec) < rec_bytes:
                break

            x_arr = np.frombuffer(raw_rec, dtype=np.uint16, count=m * hidden, offset=0).copy().reshape(m, hidden)
            ids_arr = (
                np.frombuffer(raw_rec, dtype=np.int16, count=m * topk, offset=x_bytes).copy().reshape(m, topk)
            )
            w_arr = (
                np.frombuffer(raw_rec, dtype=np.float32, count=m * topk, offset=x_bytes + ids_bytes)
                .copy()
                .reshape(m, topk)
            )
            if max_tokens is not None and total + m > max_tokens:
                take = max_tokens - total
                x_arr = x_arr[:take]
                ids_arr = ids_arr[:take]
                w_arr = w_arr[:take]
                m = take
            x_chunks.append(x_arr)
            ids_chunks.append(ids_arr)
            w_chunks.append(w_arr)
            total += m
            if max_tokens is not None and total >= max_tokens:
                break
    finally:
        _fadvise_dontneed(fd, 0, 0)
        os.close(fd)

    meta = {"layer": int(layer_idx), "hidden_size": int(hidden), "topk": int(topk), "flags": int(flags), "num_tokens": total}
    if not x_chunks:
        return (
            meta,
            np.empty((0, hidden), dtype=np.uint16),
            np.empty((0, topk), dtype=np.int16),
            np.empty((0, topk), dtype=np.float32),
        )
    return (
        meta,
        np.concatenate(x_chunks, axis=0),
        np.concatenate(ids_chunks, axis=0),
        np.concatenate(w_chunks, axis=0),
    )


# ---------------------------------------------------------------------------
# Fix-F-Safe Live Engine Activation Capture Hook (ZERO torch import at startup!)
# ---------------------------------------------------------------------------
class _EngineCaptureController:
    """State-file-gated, zero-UMA-bloat rank-0 trace capture controller."""

    def __init__(self, capture_dir: Path, *, capture_rank: int = 0) -> None:
        self.capture_dir = Path(capture_dir)
        self.capture_rank = int(capture_rank)
        self.state_file = self.capture_dir / ".capture_state.json"
        self.progress_file = self.capture_dir / "capture_progress.json"
        self._last_stat_t = 0.0
        self._last_mtime_ns = -1
        self._state: dict[str, Any] | None = None
        self._counts_calib: dict[int, int] = {}
        self._counts_heldout: dict[int, int] = {}
        self._last_progress_flush = 0.0

    def _refresh_state(self) -> dict[str, Any] | None:
        now = time.monotonic()
        if (now - self._last_stat_t) < 0.05:
            return self._state
        self._last_stat_t = now
        try:
            st = os.stat(self.state_file)
        except OSError:
            self._state = None
            self._last_mtime_ns = -1
            return None
        if st.st_mtime_ns != self._last_mtime_ns:
            try:
                self._state = json.loads(self.state_file.read_text(encoding="utf-8"))
                self._last_mtime_ns = st.st_mtime_ns
            except Exception:
                self._state = None
        return self._state

    def _flush_progress(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_progress_flush) < 0.5:
            return
        self._last_progress_flush = now
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "phase": (self._state or {}).get("phase", "off"),
            "backbone": {str(k): v for k, v in sorted(self._counts_calib.items()) if k < DEFAULT_NUM_LAYERS},
            "mtp": {str(k): v for k, v in sorted(self._counts_calib.items()) if k >= DEFAULT_NUM_LAYERS},
            "heldout": {str(k): v for k, v in sorted(self._counts_heldout.items())},
            "updated_at": round(time.time(), 3),
        }
        tmp = self.progress_file.with_suffix(f".json.tmp.{os.getpid()}")
        try:
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, self.progress_file)
        except OSError:
            pass

    def maybe_capture(
        self,
        *,
        layer_idx: int,
        tp_rank: int,
        hidden_states: Any,
        topk_ids: Any,
        topk_weights: Any,
        sp_resolver: Callable[[Any, int, int], Any] | None = None,
    ) -> int:
        if tp_rank != self.capture_rank:
            return 0
        state = self._refresh_state()
        if not state:
            return 0
        phase = str(state.get("phase", "off")).strip().lower()
        if phase == "off":
            return 0

        is_heldout = phase == "heldout"
        if phase == "backbone" and layer_idx >= DEFAULT_NUM_LAYERS:
            return 0
        if phase == "mtp" and layer_idx < DEFAULT_NUM_LAYERS:
            return 0
        allowed_layers = state.get("layers")
        if allowed_layers is not None and layer_idx not in allowed_layers:
            return 0

        max_tokens = int(state.get("max_tokens", DEFAULT_HELDOUT_TOKENS if is_heldout else DEFAULT_CALIB_TOKENS))
        counts = self._counts_heldout if is_heldout else self._counts_calib
        cur = counts.get(layer_idx, 0)
        if cur >= max_tokens:
            return 0

        m = int(hidden_states.shape[0])
        hidden = int(hidden_states.shape[1])
        if m <= 0:
            return 0

        # Resolve SP-prefill MXFP8 rows if spark_ds41 SP prefill is active (T >= 205)
        x_src = hidden_states
        if sp_resolver is not None:
            resolved = sp_resolver(hidden_states, m, hidden)
            if resolved is not None:
                x_src = resolved

        import torch as _t  # Lazy import strictly inside active worker forward pass

        # Exclude masked/padded rows (spark_ds41 marks excluded rows with expert_id = -1 / weight = 0)
        valid_mask = (topk_ids[:, 0] >= 0) & (topk_weights.to(_t.float32).sum(dim=-1) > 0.0)
        if not bool(valid_mask.all().item()):
            valid_idx = _t.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            if valid_idx.numel() == 0:
                return 0
            x_src = x_src.index_select(0, valid_idx)
            topk_ids = topk_ids.index_select(0, valid_idx)
            topk_weights = topk_weights.index_select(0, valid_idx)
            m = int(valid_idx.numel())

        take = min(m, max_tokens - cur)
        x_cpu = x_src[:take].detach().to(dtype=_t.bfloat16).contiguous().cpu()
        ids_cpu = topk_ids[:take].detach().to(dtype=_t.int16).contiguous().cpu()
        w_cpu = topk_weights[:take].detach().to(dtype=_t.float32).contiguous().cpu()

        written = append_activation_trace_chunk(
            trace_file_path(self.capture_dir, layer_idx, heldout=is_heldout),
            layer_idx=layer_idx,
            x_bf16_u16=x_cpu.view(_t.uint16).numpy(),
            topk_ids_i16=ids_cpu.numpy(),
            topk_weights_f32=w_cpu.numpy(),
        )
        counts[layer_idx] = cur + written
        self._flush_progress(force=(counts[layer_idx] >= max_tokens))
        return written


_TARGET_MOE_MODULES = frozenset(
    {
        "spark_ds41_trellismx.hybrid_moe",
        "patches.spark_ds41_trellismx.hybrid_moe",
    }
)


def _patch_hybrid_moe_module(mod: Any, controller: _EngineCaptureController) -> bool:
    cls = getattr(mod, "TrellisMXTileLangHybridExperts", None)
    if cls is None:
        return False
    if getattr(cls, "_ds41_hessian_capture_patched", False):
        return True
    orig_apply = cls.apply
    sp_resolver = getattr(mod, "_maybe_resolve_sp_prefill_mxfp8", None)

    def _wrapped_apply(
        self: Any,
        output: Any,
        hidden_states: Any,
        w1: Any = None,
        w2: Any = None,
        topk_weights: Any = None,
        topk_ids: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if topk_ids is not None and topk_weights is not None and hidden_states is not None:
            controller.maybe_capture(
                layer_idx=int(getattr(self, "layer_idx", -1)),
                tp_rank=int(getattr(self, "tp_rank", 0)),
                hidden_states=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                sp_resolver=sp_resolver,
            )
        return orig_apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, *args, **kwargs)

    cls.apply = _wrapped_apply
    cls._ds41_hessian_capture_patched = True
    cls._ds41_hessian_capture_orig_apply = orig_apply
    cls._ds41_hessian_capture_controller = controller
    return True


class _LazyMoECaptureLoader(importlib.abc.Loader):
    """Wraps an existing module loader to patch MoE `apply()` immediately after `exec_module`."""

    def __init__(self, inner_loader: Any, controller: _EngineCaptureController) -> None:
        self._inner = inner_loader
        self._controller = controller

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._inner, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: Any) -> None:
        self._inner.exec_module(module)
        _patch_hybrid_moe_module(module, self._controller)


class _LazyMoECaptureFinder(importlib.abc.MetaPathFinder):
    """Fix-F-safe `sys.meta_path` hook: never imports `torch` until the worker imports MoE."""

    def __init__(self, controller: _EngineCaptureController) -> None:
        self._controller = controller
        self._in_find = False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if self._in_find or fullname not in _TARGET_MOE_MODULES:
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                fn = getattr(finder, "find_spec", None)
                if not callable(fn):
                    continue
                spec = fn(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _LazyMoECaptureLoader(spec.loader, self._controller)
                    return spec
            return None
        finally:
            self._in_find = False


def install_engine_capture_hooks(
    capture_dir: Path | str | None = None,
    *,
    capture_rank: int | None = None,
) -> _EngineCaptureController | None:
    """Install Fix-F-safe lazy capture hooks (ZERO `torch` import on installation!)."""
    raw_dir = str(capture_dir) if capture_dir is not None else os.environ.get("DS41_HESSIAN_CAPTURE_DIR", "").strip()
    if not raw_dir:
        return None
    rank = (
        int(capture_rank)
        if capture_rank is not None
        else int(os.environ.get("DS41_HESSIAN_CAPTURE_RANK", "0").strip() or "0")
    )
    controller = _EngineCaptureController(Path(raw_dir), capture_rank=rank)

    # Patch already-loaded modules immediately (e.g. unit tests)
    for mod_name in _TARGET_MOE_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            _patch_hybrid_moe_module(mod, controller)

    # Register lazy MetaPathFinder for spawned vLLM worker subprocesses
    if not any(isinstance(f, _LazyMoECaptureFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _LazyMoECaptureFinder(controller))
    return controller


def launch_capture_serve(
    *,
    capture_dir: Path,
    capture_rank: int,
    command: list[str],
    dry_run: bool = False,
) -> int:
    """Launch `vllm serve ...` with Fix-F-safe `sitecustomize.py` capture injection."""
    if not command:
        raise SystemExit("--mode capture-serve requires a target command after `--`, e.g. `-- vllm serve /models/raw ...`")
    if command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("Empty command after `--` in --mode capture-serve")

    capture_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale state file so vLLM warmup / profile_run is NEVER captured
    state_file = capture_dir / ".capture_state.json"
    if state_file.is_file() and not dry_run:
        state_file.unlink()

    hook_dir = Path(tempfile.mkdtemp(prefix="ds41_hessian_hook_"))
    site_py = hook_dir / "sitecustomize.py"
    site_py.write_text(
        "import importlib.util, os, sys\n"
        "if os.environ.get('DS41_HESSIAN_CAPTURE_DIR'):\n"
        "    _repo = os.environ.get('DS41_HESSIAN_REPO_ROOT', '')\n"
        "    _ch_path = os.path.join(_repo, 'tools', 'collect_hessians.py')\n"
        "    if _repo and os.path.isfile(_ch_path):\n"
        "        _prev = os.environ.get('DS41_HESSIAN_LAZY_TORCH')\n"
        "        os.environ['DS41_HESSIAN_LAZY_TORCH'] = '1'\n"
        "        try:\n"
        "            if _repo not in sys.path:\n"
        "                sys.path.append(_repo)\n"
        "            _spec = importlib.util.spec_from_file_location('_ds41_hessian_capture', _ch_path)\n"
        "            if _spec is not None and _spec.loader is not None:\n"
        "                _mod = importlib.util.module_from_spec(_spec)\n"
        "                _spec.loader.exec_module(_mod)\n"
        "                _mod.install_engine_capture_hooks()\n"
        "        finally:\n"
        "            if _prev is None:\n"
        "                os.environ.pop('DS41_HESSIAN_LAZY_TORCH', None)\n"
        "            else:\n"
        "                os.environ['DS41_HESSIAN_LAZY_TORCH'] = _prev\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook_dir}:{prev_pp}" if prev_pp else str(hook_dir)
    env["DS41_HESSIAN_CAPTURE_DIR"] = str(capture_dir)
    env["DS41_HESSIAN_CAPTURE_RANK"] = str(capture_rank)
    env["DS41_HESSIAN_REPO_ROOT"] = str(REPO_ROOT)

    print(
        f"[collect_hessians:capture-serve] hook={site_py} capture_dir={capture_dir} "
        f"rank={capture_rank} cmd={' '.join(command[:6])}{' ...' if len(command) > 6 else ''}",
        flush=True,
    )
    if dry_run:
        site_py.unlink(missing_ok=True)
        hook_dir.rmdir()
        return 0
    os.execvpe(command[0], command, env)
    return 0


# ---------------------------------------------------------------------------
# Phase B/C/A OpenAI HTTP Calibration Traffic Driver (`--mode drive-client`)
# ---------------------------------------------------------------------------
def _write_capture_state(capture_dir: Path, payload: Mapping[str, Any] | None) -> None:
    state_file = capture_dir / ".capture_state.json"
    if payload is None:
        state_file.unlink(missing_ok=True)
        return
    capture_dir.mkdir(parents=True, exist_ok=True)
    tmp = state_file.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, state_file)


def _read_capture_progress(capture_dir: Path) -> dict[str, Any]:
    p = capture_dir / "capture_progress.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _post_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    api_key: str = "",
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def drive_calibration_client(
    *,
    base_url: str,
    model: str,
    capture_dir: Path,
    target_backbone_tokens: int = DEFAULT_CALIB_TOKENS,
    target_mtp_tokens: int = DEFAULT_MTP_CALIB_TOKENS,
    target_heldout_tokens: int = DEFAULT_HELDOUT_TOKENS,
    heldout_layers: list[int] | None = None,
    concurrency: int = 16,
    api_key: str = "",
    dataset_jsonl: Path | None = None,
    text_field: str = "text",
) -> dict[str, Any]:
    """Drive 3-phase full-model activation capture against a `capture-serve` vLLM endpoint."""
    if heldout_layers is None:
        heldout_layers = list(DEFAULT_HELDOUT_LAYERS)

    # Verify /health before activating capture
    health_url = base_url.rstrip("/") + "/health"
    with urllib.request.urlopen(health_url, timeout=15) as r:
        if r.status != 200:
            raise RuntimeError(f"Endpoint {health_url} unhealthy: HTTP {r.status}")

    calib_texts = build_calibration_texts(
        num_tokens=max(target_backbone_tokens * 2, 32768),
        dataset_jsonl=dataset_jsonl,
        text_field=text_field,
    )
    t_all = time.time()
    try:
        # Phase 1: Backbone L00..L39 diverse prefill capture (unique nonces defeat APC cache!)
        print(
            f"[drive-client] Phase 1/3: Capturing {target_backbone_tokens} real backbone tokens (L00..L39)...",
            flush=True,
        )
        _write_capture_state(
            capture_dir,
            {"phase": "backbone", "max_tokens": int(target_backbone_tokens)},
        )
        p_idx = 0
        round_no = 0
        while True:
            prog = _read_capture_progress(capture_dir).get("backbone", {})
            min_bb = min((int(prog.get(str(l), 0)) for l in range(DEFAULT_NUM_LAYERS)), default=0)
            if min_bb >= target_backbone_tokens:
                print(f"[drive-client] Phase 1 DONE: min backbone tokens = {min_bb}", flush=True)
                break
            # Build 4 diverse ~1.5K-2.5K char prompts per round (zero APC prefix hits via unique nonce!)
            batch_prompts: list[str] = []
            for k in range(4):
                pieces = [calib_texts[(p_idx + j) % len(calib_texts)] for j in range(3)]
                p_idx += 3
                nonce = f"[calib-bb-r{round_no:03d}-k{k}-{int(time.time() * 1000) % 1000000}]"
                batch_prompts.append(f"{nonce}\n" + "\n---\n".join(pieces) + "\nSummarize the key technical invariants in one word.")
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        _post_chat_completion,
                        base_url,
                        model,
                        pr,
                        max_tokens=1,
                        temperature=0.0,
                        api_key=api_key,
                    )
                    for pr in batch_prompts
                ]
                for fut in futs:
                    fut.result()
            round_no += 1
            if round_no > 200:
                raise RuntimeError(f"Phase 1 did not reach {target_backbone_tokens} tokens after 200 rounds (min={min_bb})")

        # Phase 2: MTP draft layers mtp.0..2 (L40..L42) live DSpark drafting capture
        if target_mtp_tokens > 0:
            print(
                f"[drive-client] Phase 2/3: Capturing {target_mtp_tokens} live DSpark draft tokens (mtp.0..2, c={concurrency})...",
                flush=True,
            )
            _write_capture_state(
                capture_dir,
                {"phase": "mtp", "max_tokens": int(target_mtp_tokens)},
            )
            mtp_round = 0
            while True:
                prog = _read_capture_progress(capture_dir).get("mtp", {})
                min_mtp = min(
                    (int(prog.get(str(DEFAULT_NUM_LAYERS + m), 0)) for m in range(DEFAULT_NUM_MTP_LAYERS)),
                    default=0,
                )
                if min_mtp >= target_mtp_tokens:
                    print(f"[drive-client] Phase 2 DONE: min MTP tokens = {min_mtp}", flush=True)
                    break
                prompts = [
                    f"[calib-mtp-r{mtp_round:02d}-s{i:02d}] {MTP_GENERATION_PROMPTS[(mtp_round * concurrency + i) % len(MTP_GENERATION_PROMPTS)]}"
                    for i in range(concurrency)
                ]
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                    futs = [
                        ex.submit(
                            _post_chat_completion,
                            base_url,
                            model,
                            pr,
                            max_tokens=320,
                            temperature=0.7,
                            api_key=api_key,
                        )
                        for pr in prompts
                    ]
                    for fut in futs:
                        fut.result()
                mtp_round += 1
                prog_now = _read_capture_progress(capture_dir).get("mtp", {})
                print(
                    f"[drive-client] Phase 2 round {mtp_round}: mtp counts = {prog_now}",
                    flush=True,
                )
                if mtp_round > 30:
                    raise RuntimeError(f"Phase 2 did not reach {target_mtp_tokens} MTP tokens after 30 rounds ({prog_now})")

        # Phase 3: Disjoint held-out validation traces (both backbone & MTP eval layers)
        if target_heldout_tokens > 0 and heldout_layers:
            print(
                f"[drive-client] Phase 3/3: Capturing {target_heldout_tokens} disjoint held-out tokens on layers {heldout_layers}...",
                flush=True,
            )
            _write_capture_state(
                capture_dir,
                {
                    "phase": "heldout",
                    "max_tokens": int(target_heldout_tokens),
                    "layers": [int(l) for l in heldout_layers],
                },
            )
            ho_texts = [body for _, body in HELDOUT_DOMAINS]
            ho_round = 0
            while True:
                prog = _read_capture_progress(capture_dir).get("heldout", {})
                min_ho = min((int(prog.get(str(l), 0)) for l in heldout_layers), default=0)
                if min_ho >= target_heldout_tokens:
                    print(f"[drive-client] Phase 3 DONE: min held-out tokens = {min_ho}", flush=True)
                    break
                want_mtp = any(l >= DEFAULT_NUM_LAYERS and int(prog.get(str(l), 0)) < target_heldout_tokens for l in heldout_layers)
                ho_conc = max(concurrency, 16) if want_mtp else 4
                ho_prompts = [
                    f"[heldout-r{ho_round:02d}-k{k}] {ho_texts[(ho_round * ho_conc + k) % len(ho_texts)]}\nProvide a concise technical analysis."
                    for k in range(ho_conc)
                ]
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(ho_prompts)) as ex:
                    futs = [
                        ex.submit(
                            _post_chat_completion,
                            base_url,
                            model,
                            pr,
                            max_tokens=160 if want_mtp else 1,
                            temperature=0.0,
                            api_key=api_key,
                        )
                        for pr in ho_prompts
                    ]
                    for fut in futs:
                        fut.result()
                ho_round += 1
                if ho_round > 40:
                    break
    finally:
        _write_capture_state(capture_dir, None)

    final_prog = _read_capture_progress(capture_dir)
    print(f"[drive-client] All phases finished in {time.time() - t_all:.1f}s.", flush=True)
    return final_prog


# ---------------------------------------------------------------------------
# PyTorch / vLLM forward-hook collector (library API preserved for backward compat)
# ---------------------------------------------------------------------------
class PyTorchHookHessianCollector:
    """Attach lightweight streaming hooks to live MoE modules to capture real `H_w13`/`H_w2`."""

    def __init__(
        self,
        out_dir: Path,
        *,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        global_intermediate: int = DEFAULT_GLOBAL_INTERMEDIATE,
        accum_device: str = "cpu",
        shrinkage: float = 0.0,
        w2_weight_power: float = 1.0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.hidden_size = int(hidden_size)
        self.global_intermediate = int(global_intermediate)
        self.accum_device = accum_device
        self.shrinkage = float(shrinkage)
        self.w2_weight_power = float(w2_weight_power)
        self._accumulators: dict[int, LayerHessianAccumulator] = {}
        self._handles: list[Any] = []

    def get_accumulator(self, layer: int) -> LayerHessianAccumulator:
        if layer not in self._accumulators:
            self._accumulators[layer] = LayerHessianAccumulator(
                layer,
                hidden_size=self.hidden_size,
                global_intermediate=self.global_intermediate,
                device=self.accum_device,
                w2_weight_power=self.w2_weight_power,
            )
        return self._accumulators[layer]

    def attach_w13_input_hook(
        self,
        layer: int,
        module: Any,
        extract_fn: Callable[[tuple[Any, ...]], torch.Tensor] | None = None,
    ) -> Any:
        acc = self.get_accumulator(layer)

        def _pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            x = extract_fn(inputs) if extract_fn is not None else inputs[0]
            if isinstance(x, torch.Tensor):
                acc.add_w13_inputs(x)

        handle = module.register_forward_pre_hook(_pre_hook)
        self._handles.append(handle)
        return handle

    def attach_w2_input_hook(
        self,
        layer: int,
        module: Any,
        extract_fn: Callable[[tuple[Any, ...]], tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    ) -> Any:
        acc = self.get_accumulator(layer)

        def _pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            if extract_fn is not None:
                act, rw = extract_fn(inputs)
            else:
                act, rw = inputs[0], None
            if isinstance(act, torch.Tensor):
                acc.add_w2_inputs(act, route_weights=rw)

        handle = module.register_forward_pre_hook(_pre_hook)
        self._handles.append(handle)
        return handle

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def save_all(self) -> dict[int, Path]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        written: dict[int, Path] = {}
        for layer, acc in sorted(self._accumulators.items()):
            payload = acc.finalize(shrinkage=self.shrinkage, source="pytorch-hook")
            out_path = self.out_dir / f"layer_{layer:02d}.pt"
            save_layer_hessian_atomic(out_path, payload)
            written[layer] = out_path
        return written


# ---------------------------------------------------------------------------
# Calibration token loader (diverse built-in corpus or user JSONL)
# ---------------------------------------------------------------------------
def build_calibration_texts(
    *,
    num_tokens: int = DEFAULT_CALIB_TOKENS,
    dataset_jsonl: Path | None = None,
    text_field: str = "text",
) -> list[str]:
    """Assemble diverse calibration texts covering code, math, EN/ZH, retrieval, and DSML traces."""
    texts: list[str] = []
    if dataset_jsonl is not None and dataset_jsonl.is_file():
        with open(dataset_jsonl, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    val = obj.get(text_field) if isinstance(obj, dict) else str(obj)
                    if isinstance(val, str) and val.strip():
                        texts.append(val)
                except json.JSONDecodeError:
                    texts.append(line)
    if not texts:
        texts = [body for _, body in CALIBRATION_DOMAINS]

    est_chars_needed = max(num_tokens * 5, 4096)
    if dataset_jsonl is not None and sum(len(t) for t in texts) >= est_chars_needed:
        return texts
    out: list[str] = []
    total_chars = 0
    salt = 0
    while total_chars < est_chars_needed:
        for idx, body in enumerate(texts):
            sample = body if salt == 0 else f"[sample={salt}:{idx}]\n{body}"
            out.append(sample)
            total_chars += len(sample)
            if total_chars >= est_chars_needed:
                break
        salt += 1
    return out


def tokenize_calibration_ids(
    model_dir: Path,
    texts: list[str],
    *,
    num_tokens: int = DEFAULT_CALIB_TOKENS,
    vocab_size: int = 129280,
) -> np.ndarray:
    """Tokenize calibration texts using model tokenizer (or deterministic fallback if unavailable)."""
    tok_json = model_dir / "tokenizer.json"
    ids: list[int] = []
    if tok_json.is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            tok = Tokenizer.from_file(str(tok_json))
            for txt in texts:
                enc = tok.encode(txt)
                ids.extend(enc.ids)
                if len(ids) >= num_tokens:
                    break
        except Exception:
            ids = []

    if len(ids) < num_tokens:
        for txt in texts:
            raw = txt.encode("utf-8")
            for i in range(0, len(raw), 2):
                b0 = raw[i]
                b1 = raw[i + 1] if (i + 1) < len(raw) else 0
                ids.append(((b0 * 257 + b1 + i * 13) % (vocab_size - 16)) + 8)
                if len(ids) >= num_tokens:
                    break
            if len(ids) >= num_tokens:
                break
    return np.asarray(ids[:num_tokens], dtype=np.int64)


# ---------------------------------------------------------------------------
# Direct single-tensor & w1/w3-only MXFP4 readers (strict os.pread + DONTNEED)
# ---------------------------------------------------------------------------
def _read_tensor_direct(
    reader: DirectCheckpointReader,
    key: str,
    device: torch.device,
) -> torch.Tensor | None:
    if key not in reader.weight_map:
        return None
    shard_name = reader.weight_map[key]
    p = reader.model_dir / shard_name
    if not p.is_file():
        return None
    base_off, hdr = reader._get_header(shard_name)
    meta = hdr[key]
    s, e = meta["data_offsets"]
    fd = os.open(str(p), os.O_RDONLY)
    try:
        raw = os.pread(fd, e - s, base_off + s)
    finally:
        _fadvise_dontneed(fd, base_off + s, e - s)
        os.close(fd)

    dt = meta["dtype"]
    shape = tuple(meta["shape"])
    if dt == "BF16":
        arr = np.frombuffer(raw, dtype=np.uint16).copy().reshape(shape)
        return torch.from_numpy(arr).view(torch.bfloat16).to(device=device)
    if dt == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).copy().reshape(shape)
        return torch.from_numpy(arr).to(device=device)
    if dt == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        return torch.from_numpy(arr).to(device=device)
    if dt == "U8":
        arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(shape)
        return torch.from_numpy(arr).to(device=device)
    raise ValueError(f"Unsupported safetensors dtype {dt!r} for {key}")


def _load_layer_w13_mxfp4(
    reader: DirectCheckpointReader,
    layer_idx: int,
    expert_ids: list[int],
    device: torch.device,
    *,
    prefix: str = "layers",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load & dequantize ONLY `(w1, w3)` MXFP4 routed experts (skips `w2` -> 33% less NVMe I/O!)."""
    e2m1 = torch.tensor(_E2M1_VALS, dtype=torch.float32, device=device)
    by_shard: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for idx, eid in enumerate(expert_ids):
        for proj in ("w1", "w3"):
            wk = f"{prefix}.{layer_idx}.ffn.experts.{eid}.{proj}.weight"
            sk = f"{prefix}.{layer_idx}.ffn.experts.{eid}.{proj}.scale"
            by_shard[reader.weight_map[wk]].append((idx, proj, wk))
            by_shard[reader.weight_map[sk]].append((idx, f"{proj}_s", sk))

    B = len(expert_ids)
    raw_store: dict[tuple[int, str], tuple[list[int], bytes]] = {}
    for shard_name, items in by_shard.items():
        base_off, hdr = reader._get_header(shard_name)
        p = reader.model_dir / shard_name
        fd = os.open(str(p), os.O_RDONLY)
        try:
            for idx, tag, key in items:
                meta = hdr[key]
                s, e = meta["data_offsets"]
                raw_store[(idx, tag)] = (meta["shape"], os.pread(fd, e - s, base_off + s))
        finally:
            _fadvise_dontneed(fd, 0, 0)
            os.close(fd)

    def decode_proj(proj: str) -> torch.Tensor:
        w_shape = raw_store[(0, proj)][0]
        s_shape = raw_store[(0, f"{proj}_s")][0]
        N, halfK = w_shape
        w_u8 = np.empty((B, N, halfK), dtype=np.uint8)
        s_u8 = np.empty((B, s_shape[0], s_shape[1]), dtype=np.uint8)
        for idx in range(B):
            w_u8[idx] = np.frombuffer(raw_store[(idx, proj)][1], dtype=np.uint8).reshape(N, halfK)
            s_u8[idx] = np.frombuffer(raw_store[(idx, f"{proj}_s")][1], dtype=np.uint8).reshape(s_shape)
        wt = torch.from_numpy(w_u8).to(device=device)
        st = torch.from_numpy(s_u8).to(device=device)
        out = torch.empty((B, N, halfK * 2), dtype=torch.float32, device=device)
        out[:, :, 0::2] = e2m1[(wt & 0xF).to(torch.long)]
        out[:, :, 1::2] = e2m1[((wt >> 4) & 0xF).to(torch.long)]
        sc = torch.ldexp(torch.ones_like(st, dtype=torch.float32), st.to(torch.int32) - 127)
        return (out.reshape(B, N, -1, 32) * sc.unsqueeze(-1)).reshape(B, N, halfK * 2)

    return decode_proj("w1"), decode_proj("w3")


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-20) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv_rms
    if weight is not None:
        y = y * weight.to(torch.float32)
    return y


def _bucket_routed_tokens(
    topk_ids: np.ndarray,
    topk_weights: np.ndarray,
    num_experts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bucket routed `(token_pos, weight)` pairs by expert ID in O(N*topk log(N*topk)).

    Returns `(sorted_tok_pos, sorted_weights, offsets[num_experts + 1])`.
    """
    n_tok, topk = topk_ids.shape
    flat_e = topk_ids.reshape(-1).astype(np.int64, copy=False)
    flat_w = topk_weights.reshape(-1).astype(np.float32, copy=False)
    flat_t = np.repeat(np.arange(n_tok, dtype=np.int64), topk)
    valid = (flat_e >= 0) & (flat_e < num_experts) & (flat_w > 0.0)
    flat_e = flat_e[valid]
    flat_w = flat_w[valid]
    flat_t = flat_t[valid]
    order = np.argsort(flat_e, kind="stable")
    sorted_e = flat_e[order]
    sorted_t = flat_t[order]
    sorted_w = flat_w[order]
    counts = np.bincount(sorted_e, minlength=num_experts)
    offsets = np.zeros(num_experts + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return sorted_t, sorted_w, offsets


def summarize_expert_heatmap_entry(
    layer: int,
    counts: list[int],
    *,
    hot_frac: float = 0.05,
    mtp_index: int | None = None,
) -> dict[str, Any]:
    """Compute per-layer routing frequency heatmap, Top-5% hot expert IDs, and Gini skew."""
    n_exp = len(counts)
    total = int(sum(counts))
    ranked = sorted(range(n_exp), key=lambda eid: (-counts[eid], eid))
    k5 = max(1, int(round(n_exp * hot_frac))) if n_exp > 0 else 0
    k10 = max(1, int(round(n_exp * 0.10))) if n_exp > 0 else 0
    top5_ids = ranked[:k5]
    top10_ids = ranked[:k10]
    top5_share = (sum(counts[e] for e in top5_ids) / float(total)) if total > 0 else 0.0
    top10_share = (sum(counts[e] for e in top10_ids) / float(total)) if total > 0 else 0.0
    if total > 0 and n_exp > 1:
        asc = sorted(counts)
        weighted = sum((i + 1) * c for i, c in enumerate(asc))
        gini = (2.0 * weighted) / (n_exp * total) - (n_exp + 1.0) / n_exp
    else:
        gini = 0.0
    entry: dict[str, Any] = {
        "layer": int(layer),
        "num_experts": n_exp,
        "total_assignments": total,
        "dead_experts": int(sum(1 for c in counts if c == 0)),
        "hot_frac": float(hot_frac),
        "top_5pct_experts": [int(e) for e in top5_ids],
        "top_5pct_share": round(top5_share, 5),
        "top_10pct_share": round(top10_share, 5),
        "gini": round(gini, 5),
        "counts": [int(c) for c in counts],
    }
    if mtp_index is not None:
        entry["mtp_index"] = int(mtp_index)
    return entry


def _update_expert_heatmap(
    *,
    output_dir: Path,
    heatmap_entries: dict[int, dict[str, Any]],
    worker_rank: int,
    num_workers: int,
) -> Path:
    """Atomically write & merge per-worker 43-layer expert activation frequency heatmaps."""
    if num_workers > 1 and heatmap_entries:
        wpath = output_dir / f"expert_heatmap-worker-{worker_rank}.json"
        wdata = {
            "schema": "ds41-expert-heatmap-v1",
            "worker_rank": worker_rank,
            "num_workers": num_workers,
            "layers": {str(k): v for k, v in sorted(heatmap_entries.items())},
        }
        tmp_w = wpath.with_suffix(f".json.tmp.{os.getpid()}")
        tmp_w.write_text(json.dumps(wdata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_w, wpath)

    hpath = output_dir / "expert_heatmap.json"
    merged: dict[str, Any] = json.loads(hpath.read_text(encoding="utf-8")) if hpath.is_file() else {}
    merged["schema"] = "ds41-expert-heatmap-v1"
    lmap = merged.setdefault("layers", {})
    for wp in sorted(output_dir.glob("expert_heatmap-worker-*.json")):
        try:
            wd = json.loads(wp.read_text(encoding="utf-8"))
            for k, v in wd.get("layers", {}).items():
                if isinstance(v, dict):
                    lmap[str(k)] = v
        except Exception:
            pass
    for k, v in heatmap_entries.items():
        lmap[str(k)] = v
    merged["num_layers_present"] = len(lmap)
    tmp_h = hpath.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_h.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_h, hpath)
    return hpath


# ---------------------------------------------------------------------------
# Mode 3: 2-Spark Parallel Trace -> Exact Full-Rank Hessian Reducer (`--mode reduce-traces`)
# ---------------------------------------------------------------------------
def reduce_traces_to_hessians(
    *,
    model_dir: Path,
    trace_dir: Path,
    output_dir: Path,
    layers: list[int],
    mtp_layers: list[int] | None = None,
    batch_tokens: int = 2048,
    expert_batch: int = 32,
    w2_weight_power: float = 2.0,
    shrinkage: float = 0.0,
    device_str: str = "cuda",
    resume: bool = True,
    worker_rank: int = 0,
    num_workers: int = 1,
) -> list[dict[str, Any]]:
    """Reduce captured real full-model activation traces into exact `H_w13` & `H_w2` `.pt` files."""
    if torch is None:
        raise RuntimeError("PyTorch is required for --mode reduce-traces.")

    dev = torch.device(device_str)
    reader = DirectCheckpointReader(model_dir)
    cfg_path = model_dir / "config.json"
    raw_cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    tcfg = raw_cfg.get("text_config", raw_cfg)
    hidden_size = int(tcfg.get("hidden_size", DEFAULT_HIDDEN_SIZE))
    global_inter = int(tcfg.get("moe_intermediate_size", DEFAULT_GLOBAL_INTERMEDIATE))
    num_experts_bb = int(tcfg.get("n_routed_experts", DEFAULT_NUM_EXPERTS))
    num_experts_mtp = int(tcfg.get("dspark_n_routed_experts", DEFAULT_MTP_NUM_EXPERTS))
    swiglu_limit = float(tcfg.get("swiglu_limit", 10.0))

    work_items: list[tuple[int, str, int, int, int | None]] = []
    for l in layers:
        work_items.append((l, "layers", l, num_experts_bb, None))
    for m_idx in (mtp_layers or []):
        work_items.append((DEFAULT_NUM_LAYERS + m_idx, "mtp", m_idx, num_experts_mtp, m_idx))

    if num_workers > 1:
        work_items = [item for idx, item in enumerate(work_items) if (idx % num_workers) == worker_rank]

    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    heatmap_entries: dict[int, dict[str, Any]] = {}

    for meta_layer, prefix, src_idx, n_exp, mtp_idx in work_items:
        out_path = output_dir / f"layer_{meta_layer:02d}.pt"
        tag = f"MTP{mtp_idx}/L{meta_layer:02d}" if mtp_idx is not None else f"L{meta_layer:02d}"
        if resume and out_path.is_file():
            print(f"[{tag}] Skipping (already exists): {out_path.name}", flush=True)
            summaries.append({"layer": meta_layer, "skipped": True, "file": out_path.name})
            continue

        tpath = trace_file_path(trace_dir, meta_layer, heldout=False)
        if not tpath.is_file():
            print(f"[{tag}] Missing trace file {tpath}; skipping.", flush=True)
            continue
        if not reader.has_layer_shard(src_idx, prefix=prefix):
            print(f"[{tag}] Source MXFP4 shard missing for {prefix}.{src_idx}; skipping.", flush=True)
            continue

        t0 = time.time()
        tmeta, x_u16, ids_i16, weights_f32 = read_activation_trace(tpath)
        n_tok = tmeta["num_tokens"]
        if n_tok == 0:
            print(f"[{tag}] Empty trace {tpath}; skipping.", flush=True)
            continue

        x_bf16_cpu = torch.from_numpy(x_u16).view(torch.bfloat16)
        acc = LayerHessianAccumulator(
            meta_layer,
            hidden_size=hidden_size,
            global_intermediate=global_inter,
            device=dev,
            w2_weight_power=w2_weight_power,
        )

        # 1. Exact FP64 H_w13 on GPU (< 0.1s), filtering out any masked/padded rows
        valid_rows = (ids_i16[:, 0] >= 0) & (weights_f32.sum(axis=-1) > 0.0)
        if not bool(valid_rows.all()):
            x_valid_cpu = x_bf16_cpu[torch.from_numpy(valid_rows)]
        else:
            x_valid_cpu = x_bf16_cpu
        for s in range(0, int(x_valid_cpu.shape[0]), batch_tokens):
            e = min(s + batch_tokens, int(x_valid_cpu.shape[0]))
            acc.add_w13_inputs(x_valid_cpu[s:e].to(dev))

        # 2. Pre-bucket tokens by expert ID once, then stream native MXFP4 (w1, w3) ONLY
        sorted_t, sorted_w, offsets = _bucket_routed_tokens(ids_i16, weights_f32, n_exp)
        expert_counts = [int(offsets[e + 1] - offsets[e]) for e in range(n_exp)]
        x_f32_gpu = x_bf16_cpu.to(dev, dtype=torch.float32) if dev.type == "cuda" else None

        for e0 in range(0, n_exp, expert_batch):
            e1 = min(e0 + expert_batch, n_exp)
            eids = [eid for eid in range(e0, e1) if expert_counts[eid] > 0]
            if not eids:
                continue
            w1_b, w3_b = _load_layer_w13_mxfp4(reader, src_idx, eids, dev, prefix=prefix)
            for local_i, eid in enumerate(eids):
                lo, hi = int(offsets[eid]), int(offsets[eid + 1])
                tok_idx = torch.from_numpy(sorted_t[lo:hi]).to(dev, dtype=torch.long)
                rw_e = torch.from_numpy(sorted_w[lo:hi]).to(dev, dtype=torch.float32)
                xn_e = x_f32_gpu[tok_idx] if x_f32_gpu is not None else x_bf16_cpu[tok_idx.cpu()].to(dev, dtype=torch.float32)
                g = (xn_e @ w1_b[local_i].T).clamp(max=swiglu_limit)
                u = (xn_e @ w3_b[local_i].T).clamp(-swiglu_limit, swiglu_limit)
                act = g * torch.sigmoid(g) * u
                acc.add_w2_inputs(act, route_weights=rw_e)
            del w1_b, w3_b
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        del x_f32_gpu, x_bf16_cpu
        payload = acc.finalize(
            shrinkage=shrinkage,
            source="engine-exact-v41-1214",
            mtp_index=mtp_idx,
            expert_token_counts=expert_counts,
        )
        file_sha = save_layer_hessian_atomic(out_path, payload)
        el = time.time() - t0
        stat: dict[str, Any] = {
            "layer": meta_layer,
            "skipped": False,
            "file": out_path.name,
            "file_sha256": file_sha,
            "source": "engine-exact-v41-1214",
            "w2_weight_power": w2_weight_power,
            "num_tokens_w13": payload["num_tokens_w13"],
            "num_tokens_w2": round(payload["num_tokens_w2"], 2),
            "full_rank_w13": payload["full_rank_w13"],
            "full_rank_w2": payload["full_rank_w2"],
            "dead_experts": payload.get("dead_experts", 0),
            "elapsed_s": round(el, 2),
        }
        if mtp_idx is not None:
            stat["mtp_index"] = mtp_idx
        hm_entry = summarize_expert_heatmap_entry(meta_layer, expert_counts, hot_frac=0.05, mtp_index=mtp_idx)
        heatmap_entries[meta_layer] = hm_entry
        stat["top_5pct_share"] = hm_entry["top_5pct_share"]
        stat["gini"] = hm_entry["gini"]
        summaries.append(stat)
        print(
            f"[{tag}] REDUCED -> {out_path.name} in {el:.1f}s | N_w13={stat['num_tokens_w13']} "
            f"(full_rank={stat['full_rank_w13']}) | N_w2={stat['num_tokens_w2']} "
            f"| dead_exp={stat['dead_experts']}/{n_exp} | top5%_share={hm_entry['top_5pct_share']:.3f} (gini={hm_entry['gini']:.3f})",
            flush=True,
        )

    _update_hessian_manifest(
        output_dir=output_dir,
        summaries=summaries,
        worker_rank=worker_rank,
        num_workers=num_workers,
        shrinkage=shrinkage,
        w2_weight_power=w2_weight_power,
    )
    if heatmap_entries:
        hm_path = _update_expert_heatmap(
            output_dir=output_dir,
            heatmap_entries=heatmap_entries,
            worker_rank=worker_rank,
            num_workers=num_workers,
        )
        print(f"[collect_hessians] Updated 43L expert heatmap: {hm_path}", flush=True)
    return summaries


def _update_hessian_manifest(
    *,
    output_dir: Path,
    summaries: list[dict[str, Any]],
    worker_rank: int,
    num_workers: int,
    shrinkage: float,
    w2_weight_power: float,
) -> None:
    if num_workers > 1:
        wpath = output_dir / f"manifest-worker-{worker_rank}.json"
        wdata = {
            "worker_rank": worker_rank,
            "num_workers": num_workers,
            "layers": {str(st["layer"]): st for st in summaries},
        }
        tmp_w = wpath.with_suffix(f".json.tmp.{os.getpid()}")
        tmp_w.write_text(json.dumps(wdata, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_w, wpath)

    mpath = output_dir / "manifest.json"
    manifest: dict[str, Any] = json.loads(mpath.read_text()) if mpath.is_file() else {}
    manifest["schema"] = HESSIAN_SCHEMA
    manifest["shrinkage"] = shrinkage
    manifest["w2_weight_power"] = w2_weight_power
    lmap = manifest.setdefault("layers", {})

    def _merge(k: str, entry: dict[str, Any]) -> None:
        if entry.get("skipped") and isinstance(lmap.get(k), dict) and not lmap[k].get("skipped"):
            return
        lmap[k] = entry

    for wp in sorted(output_dir.glob("manifest-worker-*.json")):
        try:
            wd = json.loads(wp.read_text())
            for k, v in wd.get("layers", {}).items():
                if isinstance(v, dict):
                    _merge(str(k), v)
        except Exception:
            pass
    for st in summaries:
        _merge(str(st["layer"]), st)

    tmp_m = mpath.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_m, mpath)


# ---------------------------------------------------------------------------
# Mode 5: Held-Out Real-Activation Sidecar A/B Evaluator (`--mode eval-sidecars`)
# ---------------------------------------------------------------------------
def _interleave_atom32_dim0(slot0: torch.Tensor, slot1: torch.Tensor) -> torch.Tensor:
    orig = slot0.shape
    I, K = orig[-2], orig[-1]
    lead = orig[:-2]
    blocks = I // 32
    stacked = torch.stack(
        (slot0.reshape(*lead, blocks, 32, K), slot1.reshape(*lead, blocks, 32, K)), dim=-3
    )
    return stacked.reshape(*lead, 2 * I, K).contiguous()


def unrotate_expert_weights_coupled(
    wg_rot: torch.Tensor,
    wu_rot: torch.Tensor,
    wd_rot: torch.Tensor,
    *,
    gate_up_suh: torch.Tensor,
    down_svh: torch.Tensor,
    gate_svh: torch.Tensor,
    up_svh: torch.Tensor,
    down_suh: torch.Tensor,
    pre_signs: torch.Tensor,
    post_signs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact algebraic inverse of `rotate_expert_weights_coupled` for bit-exact MoE evaluation."""
    single = wg_rot.ndim == 2
    if single:
        wg_rot = wg_rot.unsqueeze(0)
        wu_rot = wu_rot.unsqueeze(0)
        wd_rot = wd_rot.unsqueeze(0)
        gate_svh = gate_svh.unsqueeze(0)
        up_svh = up_svh.unsqueeze(0)
        down_suh = down_suh.unsqueeze(0)

    B, I, H = wg_rot.shape
    suh = gate_up_suh.to(torch.float32).view(1, 1, H)
    d_svh = down_svh.to(torch.float32).view(1, H, 1)
    g_svh = gate_svh.to(torch.float32)
    u_svh = up_svh.to(torch.float32)
    d_suh = down_suh.to(torch.float32).view(B, 1, I)
    pre_s = pre_signs.to(torch.float32).view(1, 2 * I, 1)
    post_s = post_signs.to(torch.float32).view(1, 1, I)

    # Inverse intermediate N-axis coupled rotation
    w_pre = _interleave_atom32_dim0(wg_rot, wu_rot)
    scale_raw = interleave_atom32_last(g_svh, u_svh).unsqueeze(-1)
    w_inter = hadamard_cols(hadamard_cols(w_pre, 128) * scale_raw, 128) * pre_s
    wg_k = w_inter[:, 0::2, :]
    wu_k = w_inter[:, 1::2, :]

    # Inverse input K-axis rotation
    w_gate = hadamard_rows(hadamard_rows(wg_k, 128) * suh, 512)
    w_up = hadamard_rows(hadamard_rows(wu_k, 128) * suh, 512)

    # Inverse down N-axis & K-axis rotation
    wd_k = hadamard_cols(hadamard_cols(wd_rot, 128) * d_svh, 512)
    w_down = hadamard_rows(hadamard_rows(wd_k, 128) * d_suh, 128) * post_s

    if single:
        return w_gate[0], w_up[0], w_down[0]
    return w_gate, w_up, w_down


def _load_safetensors_full(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    dm = {
        "I16": (np.int16, torch.int16),
        "U8": (np.uint8, torch.uint8),
        "F16": (np.float16, torch.float16),
        "F32": (np.float32, torch.float32),
        "U32": (np.uint32, torch.uint32),
        "I32": (np.int32, torch.int32),
        "I64": (np.int64, torch.int64),
    }
    fd = os.open(str(path), os.O_RDONLY)
    try:
        hl = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        hdr = json.loads(os.pread(fd, hl, 8).decode("utf-8"))
        meta = hdr.pop("__metadata__", {})
        base = 8 + hl
        out: dict[str, torch.Tensor] = {}
        for k, info in hdr.items():
            s, e = info["data_offsets"]
            raw = os.pread(fd, e - s, base + s)
            np_dt, t_dt = dm[info["dtype"]]
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(info["shape"])
            out[k] = torch.from_numpy(arr).to(t_dt)
    finally:
        _fadvise_dontneed(fd, 0, 0)
        os.close(fd)
    return out, meta


def evaluate_sidecar_on_trace(
    *,
    model_dir: Path,
    sidecar_dir: Path,
    trace_path: Path,
    layer: int,
    device_str: str = "cuda",
    expert_batch: int = 16,
) -> dict[str, Any]:
    """Compare a TP=2 TrellisMX sidecar pair against native MXFP4 on real held-out activations."""
    if torch is None:
        raise RuntimeError("PyTorch is required for --mode eval-sidecars.")

    dev = torch.device(device_str)
    reader = DirectCheckpointReader(model_dir)
    is_mtp = layer >= DEFAULT_NUM_LAYERS
    prefix = "mtp" if is_mtp else "layers"
    src_idx = (layer - DEFAULT_NUM_LAYERS) if is_mtp else layer
    stem = f"mtp_{src_idx:02d}" if is_mtp else f"layer_{layer:02d}"

    tmeta, x_u16, ids_i16, weights_f32 = read_activation_trace(trace_path)
    n_tok = tmeta["num_tokens"]
    H = tmeta["hidden_size"]
    x_gpu = torch.from_numpy(x_u16).view(torch.bfloat16).to(dev, dtype=torch.float32)

    rank_data = []
    csf_exc = 0
    csf_tot = 0
    for r in (0, 1):
        fp = sidecar_dir / f"{stem}_rank{r}.safetensors"
        td, md = _load_safetensors_full(fp)
        E = int(md["num_experts"])
        I_loc = int(md["intermediate_size"])
        if "w13_scale_csf_base" in td:
            w13_s = decode_row_base_csf_plane(
                td["w13_scale_csf_base"],
                td["w13_scale_csf_bitplane"],
                td["w13_scale_csf_exceptions"],
                td["w13_scale_csf_exc_index"],
                shape=(E, 2 * I_loc, H // 32),
            )
            w2_s = decode_row_base_csf_plane(
                td["w2_scale_csf_base"],
                td["w2_scale_csf_bitplane"],
                td["w2_scale_csf_exceptions"],
                td["w2_scale_csf_exc_index"],
                shape=(E, H, I_loc // 32),
            )
            csf_exc += int(td["w13_scale_csf_exceptions"].numel() + td["w2_scale_csf_exceptions"].numel())
            csf_tot += int(w13_s.numel() + w2_s.numel())
        else:
            w13_s = td["w13_scale_ue8m0"]
            w2_s = td["w2_scale_ue8m0"]
        rank_data.append((td, md, w13_s, w2_s, E, I_loc))

    E = rank_data[0][4]
    I_loc = rank_data[0][5]
    sorted_t, sorted_w, offsets = _bucket_routed_tokens(ids_i16, weights_f32, E)

    y_ref = torch.zeros((n_tok, H), dtype=torch.float32, device=dev)
    y_q = torch.zeros((n_tok, H), dtype=torch.float32, device=dev)
    w_ref_e = 0.0
    w_err_e = 0.0

    for e0 in range(0, E, expert_batch):
        e1 = min(e0 + expert_batch, E)
        eids = list(range(e0, e1))
        w1_ref, w3_ref, w2_ref = reader.load_layer_experts_mxfp4(src_idx, eids, dev, prefix=prefix)

        # Reconstruct full TP=2 quantized expert weights for this batch
        B = len(eids)
        w1_q = torch.empty_like(w1_ref)
        w3_q = torch.empty_like(w3_ref)
        w2_q = torch.empty_like(w2_ref)
        for r in (0, 1):
            td, md, w13_s, w2_s, _, _ = rank_data[r]
            sign_draw = int(md.get("sign_draw", "0"))
            pre_s, post_s = rank_local_coupled_signs(intermediate=I_loc, rank=r, world_size=2, draw=sign_draw, device=dev)
            suh = td["gate_up_suh_fp16"].to(dev)
            d_svh = td["down_svh_fp16"].to(dev)
            inter = td["intermediate_scales_fp16"][e0:e1].to(dev)
            g_svh = inter[:, :I_loc]
            u_svh = inter[:, I_loc : 2 * I_loc]
            d_suh = inter[:, 2 * I_loc :]

            # Supports BOTH uniform K=3 (`w13_trellis`/`w2_trellis`) AND per-expert mixed-rate
            # `trellismx-p8-coupled-per-expert-rank.v2` (`w13_trellis_k3`/`k4`, `expert_rate_u8`, `expert_slot_u16`).
            is_mixed = "expert_rate_u8" in td
            rate_code_to_info = {0: ("k2", 2), 2: ("k3", 3), 3: ("k4", 4), 4: ("k5", 5)}
            exp_rates = td["expert_rate_u8"].tolist() if is_mixed else None
            exp_slots = td["expert_slot_u16"].to(torch.int32).tolist() if is_mixed else None
            uniform_bits = int(md.get("bits", "3"))

            def _decode_one_expert(eid: int, kind: str) -> torch.Tensor:
                if is_mixed:
                    assert exp_rates is not None and exp_slots is not None
                    rname, rbits = rate_code_to_info[int(exp_rates[eid])]
                    slot = int(exp_slots[eid])
                    if kind == "gate":
                        return decode_trellis_matrix_torch(
                            td[f"w13_trellis_{rname}"][0, slot].to(dev),
                            w13_s[eid].to(dev),
                            bits=rbits,
                            out_features=I_loc,
                            in_features=H,
                            scale_row_offset=I_loc,
                        )
                    if kind == "up":
                        return decode_trellis_matrix_torch(
                            td[f"w13_trellis_{rname}"][1, slot].to(dev),
                            w13_s[eid].to(dev),
                            bits=rbits,
                            out_features=I_loc,
                            in_features=H,
                            scale_row_offset=0,
                        )
                    return decode_trellis_matrix_torch(
                        td[f"w2_trellis_{rname}"][slot].to(dev),
                        w2_s[eid].to(dev),
                        bits=rbits,
                        out_features=H,
                        in_features=I_loc,
                        scale_row_offset=0,
                    )
                if kind == "gate":
                    return decode_trellis_matrix_torch(
                        td["w13_trellis"][0, eid].to(dev),
                        w13_s[eid].to(dev),
                        bits=uniform_bits,
                        out_features=I_loc,
                        in_features=H,
                        scale_row_offset=I_loc,
                    )
                if kind == "up":
                    return decode_trellis_matrix_torch(
                        td["w13_trellis"][1, eid].to(dev),
                        w13_s[eid].to(dev),
                        bits=uniform_bits,
                        out_features=I_loc,
                        in_features=H,
                        scale_row_offset=0,
                    )
                return decode_trellis_matrix_torch(
                    td["w2_trellis"][eid].to(dev),
                    w2_s[eid].to(dev),
                    bits=uniform_bits,
                    out_features=H,
                    in_features=I_loc,
                    scale_row_offset=0,
                )

            wg_rot_b = torch.stack([_decode_one_expert(eid, "gate") for eid in eids], dim=0)
            wu_rot_b = torch.stack([_decode_one_expert(eid, "up") for eid in eids], dim=0)
            wd_rot_b = torch.stack([_decode_one_expert(eid, "down") for eid in eids], dim=0)
            wg_e, wu_e, wd_e = unrotate_expert_weights_coupled(
                wg_rot_b,
                wu_rot_b,
                wd_rot_b,
                gate_up_suh=suh,
                down_svh=d_svh,
                gate_svh=g_svh,
                up_svh=u_svh,
                down_suh=d_suh,
                pre_signs=pre_s,
                post_signs=post_s,
            )
            c0, c1 = r * I_loc, (r + 1) * I_loc
            w1_q[:, c0:c1, :] = wg_e
            w3_q[:, c0:c1, :] = wu_e
            w2_q[:, :, c0:c1] = wd_e

        for wr, wq in ((w1_ref, w1_q), (w3_ref, w3_q), (w2_ref, w2_q)):
            w_ref_e += float((wr * wr).sum().item())
            d = wr - wq
            w_err_e += float((d * d).sum().item())

        for local_i, eid in enumerate(eids):
            lo, hi = int(offsets[eid]), int(offsets[eid + 1])
            if lo == hi:
                continue
            tok_idx = torch.from_numpy(sorted_t[lo:hi]).to(dev, dtype=torch.long)
            rw_e = torch.from_numpy(sorted_w[lo:hi]).to(dev, dtype=torch.float32).unsqueeze(-1)
            xe = x_gpu[tok_idx]

            g_r = (xe @ w1_ref[local_i].T).clamp(max=10.0)
            u_r = (xe @ w3_ref[local_i].T).clamp(-10.0, 10.0)
            out_r = ((g_r * torch.sigmoid(g_r) * u_r) @ w2_ref[local_i].T) * rw_e
            y_ref.index_add_(0, tok_idx, out_r)

            g_q = (xe @ w1_q[local_i].T).clamp(max=10.0)
            u_q = (xe @ w3_q[local_i].T).clamp(-10.0, 10.0)
            out_q = ((g_q * torch.sigmoid(g_q) * u_q) @ w2_q[local_i].T) * rw_e
            y_q.index_add_(0, tok_idx, out_q)

        del w1_ref, w3_ref, w2_ref, w1_q, w3_q, w2_q
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    out_diff = y_ref - y_q
    ref_out_e = float((y_ref * y_ref).sum().item())
    err_out_e = float((out_diff * out_diff).sum().item())
    out_sqnr = 10.0 * math.log10(ref_out_e / max(err_out_e, 1e-12))
    out_cos = float(F.cosine_similarity(y_ref.reshape(-1), y_q.reshape(-1), dim=0).item())
    w_sqnr = 10.0 * math.log10(w_ref_e / max(w_err_e, 1e-12))
    csf_pct = (100.0 * csf_exc / csf_tot) if csf_tot > 0 else 0.0
    return {
        "layer": layer,
        "sidecar_dir": str(sidecar_dir),
        "num_tokens": n_tok,
        "w_sqnr_db": round(w_sqnr, 3),
        "out_sqnr_db": round(out_sqnr, 3),
        "out_cos": round(out_cos, 6),
        "csf_exceptions": csf_exc,
        "csf_total_scales": csf_tot,
        "csf_exc_pct": round(csf_pct, 6),
    }


# ---------------------------------------------------------------------------
# Mode 4: Upgraded Standalone 1-layer-at-a-time fallback (`--mode stream-forward`)
# ---------------------------------------------------------------------------
def collect_hessians_stream_forward(
    *,
    model_dir: Path,
    output_dir: Path,
    layers: list[int],
    num_tokens: int = DEFAULT_CALIB_TOKENS,
    batch_tokens: int = 1024,
    dataset_jsonl: Path | None = None,
    text_field: str = "text",
    shrinkage: float = 0.0,
    w2_weight_power: float = 2.0,
    device_str: str = "cuda",
    resume: bool = True,
    expert_batch: int = 32,
) -> list[dict[str, Any]]:
    """Stream `num_tokens` activations through `layers` one layer at a time (`< 12 GiB` UMA)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for stream-forward Hessian collection.")
    if num_tokens < 2 * DEFAULT_HIDDEN_SIZE:
        print(
            f"[collect_hessians] WARNING: num_tokens={num_tokens} < 2*H ({2*DEFAULT_HIDDEN_SIZE}); "
            "H_w13 may be ill-conditioned. Recommend --num-tokens 16384.",
            flush=True,
        )

    dev = torch.device(device_str)
    reader = DirectCheckpointReader(model_dir)
    cfg_path = model_dir / "config.json"
    raw_cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    tcfg = raw_cfg.get("text_config", raw_cfg)
    hidden_size = int(tcfg.get("hidden_size", DEFAULT_HIDDEN_SIZE))
    global_inter = int(tcfg.get("moe_intermediate_size", DEFAULT_GLOBAL_INTERMEDIATE))
    num_experts = int(tcfg.get("n_routed_experts", DEFAULT_NUM_EXPERTS))
    top_k = int(tcfg.get("num_experts_per_tok", DEFAULT_TOP_K))
    vocab_size = int(tcfg.get("vocab_size", 129280))
    rms_eps = float(tcfg.get("rms_norm_eps", 1e-20))
    scoring_func = str(tcfg.get("scoring_func", "sqrtsoftplus"))
    routed_scaling = float(tcfg.get("routed_scaling_factor", 1.5))
    swiglu_limit = float(tcfg.get("swiglu_limit", 10.0))

    texts = build_calibration_texts(num_tokens=num_tokens, dataset_jsonl=dataset_jsonl, text_field=text_field)
    tok_ids = tokenize_calibration_ids(model_dir, texts, num_tokens=num_tokens, vocab_size=vocab_size)
    print(
        f"[collect_hessians] Prepared {len(tok_ids)} calibration tokens "
        f"(H={hidden_size}, I={global_inter}, E={num_experts}, topk={top_k}, score={scoring_func})",
        flush=True,
    )

    embed_key = next(
        (k for k in ("embed.weight", "embed_tokens.weight", "model.embed_tokens.weight") if k in reader.weight_map),
        None,
    )
    if embed_key is not None and (model_dir / reader.weight_map[embed_key]).is_file():
        emb_w = _read_tensor_direct(reader, embed_key, torch.device("cpu"))
        assert emb_w is not None
        hidden_cpu = emb_w[torch.from_numpy(tok_ids)].to(torch.bfloat16).contiguous()
        del emb_w
        print(
            f"[collect_hessians] Embedded {hidden_cpu.shape[0]} tokens from {embed_key} "
            f"({hidden_cpu.numel()*2/1024**2:.1f} MiB)",
            flush=True,
        )
    else:
        gen = torch.Generator(device="cpu").manual_seed(20261214)
        hidden_cpu = (torch.randn((len(tok_ids), hidden_size), generator=gen) * 0.04).to(torch.bfloat16)
        print("[collect_hessians] WARN: embed_tokens shard missing; initialized normalized proxy hidden states.", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    heatmap_entries: dict[int, dict[str, Any]] = {}

    for layer in layers:
        out_path = output_dir / f"layer_{layer:02d}.pt"
        if resume and out_path.is_file():
            print(f"[L{layer:02d}] Skipping (already exists): {out_path.name}", flush=True)
            summaries.append({"layer": layer, "skipped": True, "file": out_path.name})
            continue
        if not reader.has_layer_shard(layer):
            print(f"[L{layer:02d}] Source shard not present yet; skipping.", flush=True)
            continue

        t0 = time.time()
        acc = LayerHessianAccumulator(
            layer,
            hidden_size=hidden_size,
            global_intermediate=global_inter,
            device=dev,
            w2_weight_power=w2_weight_power,
        )

        norm_w = _read_tensor_direct(reader, f"layers.{layer}.ffn_norm.weight", dev)
        if norm_w is None:
            norm_w = _read_tensor_direct(reader, f"layers.{layer}.post_attention_layernorm.weight", dev)
        gate_w = _read_tensor_direct(reader, f"layers.{layer}.ffn.gate.weight", dev)
        gate_bias = _read_tensor_direct(reader, f"layers.{layer}.ffn.gate.bias", dev)
        if gate_bias is None:
            gate_bias = _read_tensor_direct(reader, f"layers.{layer}.ffn.gate.e_score_correction_bias", dev)

        normed_cpu = torch.empty_like(hidden_cpu)
        topk_ids_all = torch.empty((len(tok_ids), top_k), dtype=torch.int32)
        topk_w_all = torch.empty((len(tok_ids), top_k), dtype=torch.float32)

        for t_s in range(0, len(tok_ids), batch_tokens):
            t_e = min(t_s + batch_tokens, len(tok_ids))
            xb = hidden_cpu[t_s:t_e].to(dev)
            xn = _rmsnorm(xb, norm_w, eps=rms_eps)
            acc.add_w13_inputs(xn)
            normed_cpu[t_s:t_e] = xn.to(torch.bfloat16).cpu()

            if gate_w is not None:
                logits = xn @ gate_w.to(torch.float32).T
                if scoring_func == "sqrtsoftplus":
                    scores = torch.sqrt(F.softplus(logits).clamp(min=1e-12))
                else:
                    scores = torch.sigmoid(logits)
                sel_scores = scores + gate_bias.to(torch.float32) if gate_bias is not None else scores
                top_idx = torch.topk(sel_scores, k=top_k, dim=-1).indices
                raw_w = torch.gather(scores, 1, top_idx)
                raw_w = (raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)) * routed_scaling
            else:
                gen_r = torch.Generator(device=dev).manual_seed(layer * 10000 + t_s)
                top_idx = torch.randint(0, num_experts, (t_e - t_s, top_k), generator=gen_r, device=dev)
                raw_w = torch.full((t_e - t_s, top_k), routed_scaling / top_k, dtype=torch.float32, device=dev)
            topk_ids_all[t_s:t_e] = top_idx.to(torch.int32).cpu()
            topk_w_all[t_s:t_e] = raw_w.cpu()

        sorted_t, sorted_w, offsets = _bucket_routed_tokens(
            topk_ids_all.numpy(), topk_w_all.numpy(), num_experts
        )
        delta_cpu = torch.zeros((len(tok_ids), hidden_size), dtype=torch.float32)
        for e0 in range(0, num_experts, expert_batch):
            e1 = min(e0 + expert_batch, num_experts)
            eids = [eid for eid in range(e0, e1) if offsets[eid + 1] > offsets[eid]]
            if not eids:
                continue
            w1_b, w3_b, w2_b = reader.load_layer_experts_mxfp4(layer, eids, dev)
            for local_i, eid in enumerate(eids):
                lo, hi = int(offsets[eid]), int(offsets[eid + 1])
                tok_pos = torch.from_numpy(sorted_t[lo:hi])
                xn_e = normed_cpu[tok_pos].to(dev, dtype=torch.float32)
                rw_e = torch.from_numpy(sorted_w[lo:hi]).to(dev, dtype=torch.float32)
                g = (xn_e @ w1_b[local_i].T).clamp(max=swiglu_limit)
                u = (xn_e @ w3_b[local_i].T).clamp(-swiglu_limit, swiglu_limit)
                act = g * torch.sigmoid(g) * u
                acc.add_w2_inputs(act, route_weights=rw_e)
                out_e = (act @ w2_b[local_i].T) * rw_e.unsqueeze(-1)
                delta_cpu.index_add_(0, tok_pos, out_e.cpu())
            del w1_b, w3_b, w2_b
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        hidden_cpu = (hidden_cpu.to(torch.float32) + delta_cpu).to(torch.bfloat16).contiguous()
        del normed_cpu, delta_cpu, norm_w, gate_w, gate_bias

        payload = acc.finalize(shrinkage=shrinkage, source="stream-forward")
        file_sha = save_layer_hessian_atomic(out_path, payload)
        el = time.time() - t0
        stat = {
            "layer": layer,
            "skipped": False,
            "file": out_path.name,
            "file_sha256": file_sha,
            "num_tokens_w13": payload["num_tokens_w13"],
            "num_tokens_w2": round(payload["num_tokens_w2"], 1),
            "full_rank_w13": payload["full_rank_w13"],
            "full_rank_w2": payload["full_rank_w2"],
            "elapsed_s": round(el, 2),
        }
        summaries.append(stat)
        print(
            f"[L{layer:02d}] SAVED {out_path.name} in {el:.1f}s | "
            f"N_w13={stat['num_tokens_w13']} (full_rank={stat['full_rank_w13']}) | "
            f"N_w2={stat['num_tokens_w2']} (full_rank={stat['full_rank_w2']})",
            flush=True,
        )

    _update_hessian_manifest(
        output_dir=output_dir,
        summaries=summaries,
        worker_rank=0,
        num_workers=1,
        shrinkage=shrinkage,
        w2_weight_power=w2_weight_power,
    )
    return summaries


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Collect full-rank per-layer calibration Hessians (H_w13, H_w2) for 40L backbone + 3L MTP TrellisMX LDLQ."
    )
    p.add_argument(
        "--mode",
        choices=("stream-forward", "capture-serve", "drive-client", "reduce-traces", "eval-sidecars"),
        default="stream-forward",
        help="Execution mode (default stream-forward; use capture-serve + drive-client + reduce-traces for 100%% exact full-model 43L Hessians)",
    )
    p.add_argument("--model-dir", type=Path, default=None, help="Source DeepSeek-V4.1-Flash-1214 directory")
    p.add_argument("--output-dir", type=Path, default=None, help="Output Hessian directory (layer_00..42.pt)")
    p.add_argument("--capture-dir", "--trace-dir", dest="trace_dir", type=Path, default=None,
                   help="Directory for binary activation traces (`trace_layer_XX.bin`)")
    p.add_argument("--layers", type=str, default="0-39", help="Backbone layer range/list (default '0-39'; '' or 'none' for MTP-only)")
    p.add_argument("--include-mtp", action="store_true", help="Include DSpark/MTP draft layers mtp.0..2 (layers 40..42)")
    p.add_argument("--mtp-layers", type=str, default="0,1,2", help="MTP draft indices to include with --include-mtp (default '0,1,2')")
    p.add_argument("--num-tokens", type=int, default=DEFAULT_CALIB_TOKENS,
                   help="Calibration tokens per backbone layer (default 16384; >= 2*H=10240 required for full-rank H_w13)")
    p.add_argument("--mtp-tokens", type=int, default=DEFAULT_MTP_CALIB_TOKENS,
                   help="Calibration tokens per MTP layer in drive-client (default 16384)")
    p.add_argument("--heldout-tokens", type=int, default=DEFAULT_HELDOUT_TOKENS,
                   help="Disjoint held-out validation tokens in drive-client (default 2048)")
    p.add_argument("--heldout-layers", type=str, default="0,1,14,20,33,39,40,41,42",
                   help="Layers captured in Phase 3 held-out validation")
    p.add_argument("--batch-tokens", type=int, default=1024, help="GPU token batch size (default 1024)")
    p.add_argument("--expert-batch", type=int, default=32, help="Routed experts streamed per GPU chunk (default 32)")
    p.add_argument("--w2-weight-power", type=float, default=2.0,
                   help="Routing weight exponent for H_w2 accumulation (2.0 = exact MoE L2 output error w_k^2; 1.0 = linear)")
    p.add_argument("--dataset-jsonl", type=Path, default=None, help="Optional custom JSONL calibration dataset")
    p.add_argument("--text-field", type=str, default="text", help="JSON field name when using --dataset-jsonl")
    p.add_argument("--shrinkage", type=float, default=0.0, help="Optional Ledoit-Wolf diagonal shrinkage in [0, 1]")
    p.add_argument("--worker-rank", "--rank", dest="worker_rank", type=int, default=0, help="Parallel worker rank (0 or 1)")
    p.add_argument("--num-workers", "--world-size", dest="num_workers", type=int, default=1, help="Parallel worker count (1 or 2)")
    p.add_argument("--capture-rank", type=int, default=0, help="TP rank performing trace capture in capture-serve (default 0)")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8001", help="vLLM OpenAI URL for drive-client")
    p.add_argument("--model-name", type=str, default="DeepSeek-V4.1-Flash-1214", help="Served model name for drive-client")
    p.add_argument("--api-key", type=str, default="", help="Optional Bearer token for drive-client")
    p.add_argument("--concurrency", type=int, default=16, help="Concurrent generation streams for Phase 2 MTP drafting")
    p.add_argument("--sidecar-a", type=Path, default=None, help="Baseline (e.g. Isotropic) sidecar dir for eval-sidecars")
    p.add_argument("--sidecar-b", type=Path, default=None, help="Candidate (e.g. LDLQ) sidecar dir for eval-sidecars")
    p.add_argument("--eval-layer", type=int, default=33, help="Layer index (0..42) to evaluate in eval-sidecars")
    p.add_argument("--resume", dest="resume", action="store_true", default=True, help="Skip existing layer_XX.pt (default)")
    p.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing layer_XX.pt")
    default_dev = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    p.add_argument("--device", type=str, default=default_dev)
    p.add_argument("--dry-run", action="store_true", help="Validate plan, memory budget & token count then exit")
    p.add_argument("command", nargs=argparse.REMAINDER, help="Command after `--` for --mode capture-serve")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    target_layers = parse_layer_spec(args.layers, DEFAULT_NUM_LAYERS)
    target_mtp = parse_layer_spec(args.mtp_layers, DEFAULT_NUM_MTP_LAYERS) if args.include_mtp else []

    if args.mode == "capture-serve":
        if args.trace_dir is None:
            raise SystemExit("--capture-dir is required for --mode capture-serve")
        return launch_capture_serve(
            capture_dir=args.trace_dir,
            capture_rank=args.capture_rank,
            command=list(args.command),
            dry_run=args.dry_run,
        )

    if args.mode == "drive-client":
        if args.trace_dir is None:
            raise SystemExit("--capture-dir is required for --mode drive-client")
        ho_layers = parse_layer_spec(args.heldout_layers, DEFAULT_NUM_LAYERS + DEFAULT_NUM_MTP_LAYERS)
        print(
            f"[collect_hessians:drive-client] url={args.base_url} model={args.model_name} "
            f"backbone={args.num_tokens} mtp={args.mtp_tokens} heldout={args.heldout_tokens} "
            f"heldout_layers={ho_layers} capture_dir={args.trace_dir}",
            flush=True,
        )
        if args.dry_run:
            return 0
        drive_calibration_client(
            base_url=args.base_url,
            model=args.model_name,
            capture_dir=args.trace_dir,
            target_backbone_tokens=args.num_tokens,
            target_mtp_tokens=args.mtp_tokens,
            target_heldout_tokens=args.heldout_tokens,
            heldout_layers=ho_layers,
            concurrency=args.concurrency,
            api_key=args.api_key,
            dataset_jsonl=args.dataset_jsonl,
            text_field=args.text_field,
        )
        return 0

    if args.mode == "reduce-traces":
        if args.model_dir is None or args.trace_dir is None or args.output_dir is None:
            raise SystemExit("--model-dir, --trace-dir, and --output-dir are required for --mode reduce-traces")
        total_cnt = len(target_layers) + len(target_mtp)
        h_gib = total_cnt * ((DEFAULT_HIDDEN_SIZE ** 2 + DEFAULT_GLOBAL_INTERMEDIATE ** 2) * 4) / (1024 ** 3)
        print(
            f"[collect_hessians:reduce-traces] {len(target_layers)} backbone + {len(target_mtp)} MTP layer(s) | "
            f"worker {args.worker_rank}/{args.num_workers} | w2_pow={args.w2_weight_power} | "
            f"est disk={h_gib:.2f} GiB | traces={args.trace_dir} -> out={args.output_dir}",
            flush=True,
        )
        if args.dry_run:
            return 0
        reduce_traces_to_hessians(
            model_dir=args.model_dir,
            trace_dir=args.trace_dir,
            output_dir=args.output_dir,
            layers=target_layers,
            mtp_layers=target_mtp,
            batch_tokens=args.batch_tokens,
            expert_batch=args.expert_batch,
            w2_weight_power=args.w2_weight_power,
            shrinkage=args.shrinkage,
            device_str=args.device,
            resume=args.resume,
            worker_rank=args.worker_rank,
            num_workers=args.num_workers,
        )
        return 0

    if args.mode == "eval-sidecars":
        if args.model_dir is None or args.trace_dir is None or args.sidecar_a is None:
            raise SystemExit("--model-dir, --trace-dir, and --sidecar-a are required for --mode eval-sidecars")
        tpath = trace_file_path(args.trace_dir, args.eval_layer, heldout=True)
        if not tpath.is_file():
            tpath = trace_file_path(args.trace_dir, args.eval_layer, heldout=False)
        print(
            f"[collect_hessians:eval-sidecars] layer={args.eval_layer} trace={tpath} "
            f"sidecar_a={args.sidecar_a} sidecar_b={args.sidecar_b}",
            flush=True,
        )
        if args.dry_run:
            return 0
        res_a = evaluate_sidecar_on_trace(
            model_dir=args.model_dir,
            sidecar_dir=args.sidecar_a,
            trace_path=tpath,
            layer=args.eval_layer,
            device_str=args.device,
            expert_batch=args.expert_batch,
        )
        print("EVAL_A:", json.dumps(res_a, sort_keys=True), flush=True)
        if args.sidecar_b is not None:
            res_b = evaluate_sidecar_on_trace(
                model_dir=args.model_dir,
                sidecar_dir=args.sidecar_b,
                trace_path=tpath,
                layer=args.eval_layer,
                device_str=args.device,
                expert_batch=args.expert_batch,
            )
            delta = round(res_b["out_sqnr_db"] - res_a["out_sqnr_db"], 3)
            print("EVAL_B:", json.dumps(res_b, sort_keys=True), flush=True)
            print(
                f"DELTA (B - A): Out_SQNR {delta:+.3f} dB | Out_Cos {res_b['out_cos'] - res_a['out_cos']:+.6f} | "
                f"CSF_exc_B={res_b['csf_exceptions']}/{res_b['csf_total_scales']} ({res_b['csf_exc_pct']:.5f}%)",
                flush=True,
            )
        return 0

    # Default mode: stream-forward (backward-compatible standalone 1-layer-at-a-time collector)
    if args.model_dir is None or args.output_dir is None:
        raise SystemExit("--model-dir and --output-dir are required for --mode stream-forward")
    h_gib = len(target_layers) * ((DEFAULT_HIDDEN_SIZE ** 2 + DEFAULT_GLOBAL_INTERMEDIATE ** 2) * 4) / (1024 ** 3)
    print(
        f"[collect_hessians] Plan: {len(target_layers)} layer(s) {target_layers[:4]}{'...' if len(target_layers)>4 else ''} | "
        f"N={args.num_tokens} tokens (full_rank={args.num_tokens >= 2*DEFAULT_HIDDEN_SIZE}) | "
        f"est disk={h_gib:.2f} GiB | output={args.output_dir}",
        flush=True,
    )
    if args.dry_run:
        return 0
    collect_hessians_stream_forward(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        layers=target_layers,
        num_tokens=args.num_tokens,
        batch_tokens=args.batch_tokens,
        dataset_jsonl=args.dataset_jsonl,
        text_field=args.text_field,
        shrinkage=args.shrinkage,
        w2_weight_power=args.w2_weight_power,
        device_str=args.device,
        resume=args.resume,
        expert_batch=args.expert_batch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
