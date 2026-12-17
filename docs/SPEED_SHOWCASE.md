# Real-World Speed Showcase & Copy-Pasteable Examples (`v0.4.0`)

Visual, reproducible showcase of **DeepSeek-V4.1-Flash-1214 (763.2B, 512K context, Multimodal Vision + PyAV Video)** running live on **2× NVIDIA DGX Spark (`GB10 / sm_121a`, TP=2, Dual-Rail 200GbE ConnectX-7 RoCEv2 + Off-Node `--memory 8g` APIServer)**.

> Every number below matches raw JSON/Markdown artifacts in [`../results/`](../results/) verbatim (`0` fabricated numbers, `0` swap).

---

## 1. Visual Speed Snapshot (Real 2× GB10 Silicon)

```text
500K Context Reload (499,363 tokens — Cold Prefill vs Persistent NVMe /v1/kv/prewarm)
  Cold Prefill         ████████████████████████████████████████  138.56 s  (  3,604 tok/s)
  NVMe Prewarm         ▏                                           1.21 s  (115.0× faster, 7.16 GB/s)
  Post-Prewarm Query   ▏                                           1.02 s  (135.4× faster, 488K eff pf)

Zero-Host-Sync Cross-Session Recall + 4-Level qhash (v0.4.0 vs COPY=0, T=0.0 bit-exact)
  JSON Schema (COPY=0) ██████████████                            101.12 tok/s
  JSON Schema (qhash)  ████████████████████████████████████████  287.85 tok/s  (2.85×, 28.12/step, SHA-256 exact)
  Python Code (cold)   ████████████                               88.51 tok/s
  Python Code (qhash)  ██████████████████████                    160.91 tok/s  (1.82×, 10.71/step, max_pos=30)
  Cold Prose (COPY=0)  ███████                                    50.46 tok/s
  Cold Prose (COPY=1)  ████████                                   53.36 tok/s  (+5.75%, ZERO host-sync stall!)

Interactive Code-Edit Decode (CopyDrafter=31 + 3L Resident DSpark, c=1 .. c=10)
  v0.1 (c=1)           █████████                                  90.4 tok/s
  v0.3/v0.4 (c=1)      █████████████████████                     210.7 tok/s  (2.33×, 99.0% acc, 19.65/step)
  v0.3/v0.4 (c=4 agg)  ██████████████████████████████████        335.9 tok/s
  v0.3/v0.4 (c=10 agg) ████████████████████████████████████████  395.0 tok/s  (97.6% acc, 0 errors)

Opt-In Zero-Reboot Single-CTA Expert Budget (c=6 Agg E2E Inside FULL CUDA Graphs, 6/6 Eval PASS)
  p=1.00 (lossless)    █████████████████████████████████████     123.06 tok/s  (default SPARK_EXPERT_BUDGET=0)
  p=0.95 (opt-in)      ███████████████████████████████████████   128.87 tok/s  (+4.7%, 6/6 eval PASS)
  p=0.90 (opt-in)      ████████████████████████████████████████  133.29 tok/s  (+8.3%, 6/6 eval PASS, bit-exact disarm)
```

---

## 2. Six Reproducible Real-World Examples

### Example 1 — Zero-Host-Sync `qhash` + Cross-Session Recall (`287.85 tok/s` `2.85×` Bit-Exact & `T=0.7` Lossless Bursts)

Enable single-tenant zero-host-sync cross-session recall (16-slot pinned ring + GPU `device_merge` + 4-token anchor guard + 4-level prompt-hash first-token drafting + lossless non-greedy one-hot rejection sampling):

```bash
SPARK_CROSS_SESSION_COPY=1 SPARK_CROSS_SESSION_QHASH=1 SPARK_CROSS_SESSION_NONGREEDY=1 ./start.sh serve
```

- **Verified artifact:** [`results/ab-cross-session-v0.4.json`](../results/ab-cross-session-v0.4.json):
  - **Structured JSON repeat (`T=0.0`):** `101.12` → **`287.85 tok/s`** (**`2.85×`**, `28.12 tok/step`, `217/217` accepted, `max_pos=30`, **`bit_exact_vs_copy0=true`**).
  - **Standalone Python repeat (`TokenBucketRateLimiter`):** `88.51` → **`160.91 tok/s`** (**`1.82×`**, `10.71 tok/step`, `pos>=5=136`); APC-bust `tail32` **`96.10 tok/s`** (`1.09×`); APC-bust `tail128` `76.91` → **`90.38 tok/s`** (`1.18×`).
  - **Non-greedy `temperature=0.7` repeat:** **`5.47 tok/step`**, `pos>=5=29`, **`max_pos=26`** (27-token burst at `T=0.7` preserving exact target distribution `p`).
  - **Cold unique prose (`COPY=1` vs `COPY=0`):** `50.46` → **`53.36 tok/s` (`+5.75%`)** — zero `.cpu()`/`.item()` sync stall!

### Example 2 — `CopyDrafter=31` Code Refactoring (`210.7` `c=1` / `395.0 tok/s` `c=10`)

```bash
./start.sh realworld --scenarios coding
./start.sh bench --suite c10
```

- **Verified artifacts:** [`results/bench-1214-v0.3-c10.json`](../results/bench-1214-v0.3-c10.json) (`210.7 tok/s` `c=1` @ `99.0%` acc / `19.65 tok/step`, `335.9` `c=4`, `395.0 tok/s` `c=10` @ `97.6%`) & [`results/RESULTS-V0.3-REALWORLD.md`](../results/RESULTS-V0.3-REALWORLD.md) (`161.2 tok/s` live 3-turn patch + `5/5` Python unit tests).

### Example 3 — Instant 500K Cold-Restart NVMe KV Prewarm (`138.56 s` → `1.023 s`, `135.4×`)

```bash
# 1. Hydrate a 500K system prompt from the 64 GiB O_DIRECT io_uring NVMe ring (1.205s, 7.16 GB/s, 99.97% hit)
curl -fsS http://127.0.0.1:8001/v1/kv/prewarm \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"system","content":"<your-500k-codebase-context>"}]}'

# 2. Query immediately -> 1.023s TTFT (488,082 eff prefill tok/s = 135.43x vs 138.564s cold!)
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [
      {"role": "system", "content": "<your-500k-codebase-context>"},
      {"role": "user", "content": "Cross-check the timeout constants across all 3 modules and cite exact lines."}
    ],
    "temperature": 0, "max_tokens": 512
  }'
```

- **Verified artifact:** [`results/niah-502k-v0.3-nvme-cold-restart.json`](../results/niah-502k-v0.3-nvme-cold-restart.json) & [`results/RESULTS-V0.3-REALWORLD.md`](../results/RESULTS-V0.3-REALWORLD.md) (`498,585`-tok codebase return in `1.059 s` = `140.87×`, `3/3` facts + citations).

### Example 4 — Multimodal Vision + PyAV Video + `SLRU=64M` at Full `524,288` Context (`ENABLE_VISION=1`)

```bash
ENABLE_VISION=1 KV_CACHE_GIB=0.80 MAX_NUM_SEQS=10 MAX_NUM_BATCHED_TOKENS=4096 \
  SPARK_ENGRAM_SLRU=1 SPARK_ENGRAM_SLRU_BUDGET_MIB=64 MEMGUARD_MIN_AVAIL_MIB=768 \
  SPARK_CROSS_SESSION_COPY=1 APISERVER_MODE=offnode ./start.sh serve

# Verify multi-image, multimodal role="tool" content_blocks, PyAV libx264 MP4 & 14/14 quick eval
./start.sh realworld --scenarios vision --vision
./start.sh eval --niah-suite quick
```

- **Verified artifacts:** [`results/eval-realworld-v0.4-vision.json`](../results/eval-realworld-v0.4-vision.json) (**`3/3 PASS`**: 3-color multi-image **`0.5568 s`** @ `130.8 tok/s`, multimodal `role="tool"` content_blocks `0.3925 s`, 3-frame `libx264` PyAV MP4 **`0.4766 s`** @ `156.9 tok/s`, `79.4%` DSpark acc) & [`results/eval-1214-v0.4-quick.json`](../results/eval-1214-v0.4-quick.json) (**`14/14 PASS`** incl. `2/2` vision tool blocks; Head `1.53 GiB` / Worker `3.56 GiB` / Off-Node API `1.121 GiB` RSS / `8 GiB` cap).

### Example 5 — Opt-In Zero-Reboot Single-CTA Expert Budget (`+4.7%`..`+8.3%` at `c=6`, Bit-Exact Disarm)

Switch hot-expert mass budgeting live inside already-captured `FULL_DECODE_ONLY` CUDA Graphs without restarting containers (default remains `SPARK_EXPERT_BUDGET=0`, 100% lossless!):

```bash
# Start with ctrl file mounted into both containers (stays lossless armed=0 until switched):
SPARK_EXPERT_BUDGET=0 SPARK_EXPERT_BUDGET_CTRL=${HOME}/.cache/eb/ctrl.json ./start.sh serve

# Live zero-reboot switch to p=0.95 (+4.7% at c=6) or p=0.90 (+8.3% at c=6), then disarm cleanly:
echo '{"armed": true,  "p": 0.90, "kcap": 0, "at_calls": 0}' > "${HOME}/.cache/eb/ctrl.json"
echo '{"armed": false, "p": 1.00, "kcap": 0, "at_calls": 0}' > "${HOME}/.cache/eb/ctrl.json"
```

- **Verified artifacts:** [`results/ab-expert-budget-v0.4.json`](../results/ab-expert-budget-v0.4.json) (`c=6`: `123.06` → **`128.87`** [`+4.7%`] → **`133.29 tok/s`** [`+8.3%`], `6/6` eval PASS on all 3, `post_disarm_lossless_bit_exact=true`) & [`results/expert-budget-kernel-v0.4-gb10.json`](../results/expert-budget-kernel-v0.4-gb10.json) (`1.01 µs` pass-through, `19.3–22.7 µs` active cutting `16.7%–42.6%` experts at `M=1..60`).

### Example 6 — 3-Layer Multi-Pair Spark Cluster Cache Reuse & F4 Diagnostics

```bash
# Layer 1: Prefix-affinity + bounded-load SSE router across N Spark pairs
ROUTER_BACKENDS="http://pair-a:8001,http://pair-b:8001" ROUTER_PORT=8080 ./start.sh router
curl -fsS "http://127.0.0.1:8080/v1/kv/prewarm?fanout=all" -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"system","content":"<500k-shared-repo>"}]}'
curl -fsS http://127.0.0.1:8080/v1/router/stats

# F4 Engineering Diagnostics: pre-flight probe, live hook ledger, trace breakdown & workload auto-tuner
./start.sh probe
./start.sh attach
./start.sh breakdown /path/to/traces/ --out-dir results/breakdown-latest
./start.sh tune --mode auto --prompts builtin --concurrency 1,4 --lossless-only --out-dir results/tune-biz
```

- **Full multi-pair topology & transfer physics:** [`docs/MULTI_PAIR_CLUSTER.md`](MULTI_PAIR_CLUSTER.md).
- **Verified live status & tuner:** [`results/spark-status-v0.4.json`](../results/spark-status-v0.4.json) (`16/16` hooks tracked, `0` fallbacks, `6` mounted routes incl. `GET /v1/kv/blocks/{sha256}` / `POST /v1/kv/blocks/fetch`); live `spark_tune.py --mode auto` selected `cross_session_copy` (`score=1.470`, `agg=1.389×`).
