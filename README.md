<h1 align="center">DeepSeek-V4.1-Flash-1214 on 2× NVIDIA DGX Spark (GB10 / SM121a · TP=2)</h1>

<p align="center">
  <b>English</b> · <a href="README_CN.md">简体中文</a>
  <br><br>
  <img src="https://img.shields.io/badge/Release-v0.3.0%20%2B%2043L%20LDLQ-0A66C2?style=for-the-badge" alt="v0.3.0 + 43L LDLQ" />
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20NVIDIA%20DGX%20Spark%20(GB10%20%2F%20SM121a)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="2x NVIDIA DGX Spark GB10 SM121a" />
  <img src="https://img.shields.io/badge/Context-512K%20%2B%201.02s%20NVMe%20KV%20Prewarm-2F6F4E?style=for-the-badge" alt="512K + 1.02s NVMe KV Prewarm" />
  <img src="https://img.shields.io/badge/Fabric-Dual--Rail%20200GbE%20RoCEv2-181717?style=for-the-badge" alt="Dual-Rail 200GbE RoCEv2" />
</p>

Serve **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (763.2B total: 552B MoE CED + 196.6B Engram + 14.2B DSpark MTP) across **two NVIDIA DGX Sparks** (GB10 `sm_121a`, 2 × 121.69 GiB usable UMA, dual-rail 200GbE ConnectX-7 RoCEv2 or routed TCP-Ring, `TP=2`) through an OpenAI-compatible API, tuned for **`c <= 10` concurrency** and **512K context**.

- **Quality (`ZERO` Expert Pruning):** Full 40L backbone + 3L MTP **`3.0389 bpw` Uniform `TrellisMX K=3` + 43-Layer Real-Hessian Block-32/16 LDLQ** (`9/9` unseen held-out layer wins: **`-12.2%` backbone / `-27.5%` MTP MSE** vs isotropic; **`+1.14 dB` avg / `+5.67 dB` on `L18..22`** over `1017` EXL3), **100% native FP8/BF16 Attention, Indexer, Shared Experts, Dense, and online MXFP8 `lm_head`** (`EXPERT_TOPP=1.0`, full top-6 routing).
- **Engine & Custom Kernels:** `vLLM` + `spark-ds41f` (TileLang + TileKernels 2.0) + **`b12x` P8 Gen-2 48-SM patch** (`+8%–25.3%` decode/verify) + **online MXFP8 `lm_head`** (`-315 MiB/rank`, `-12.1%` step latency) + **`aux_stream` shared-expert overlap** + **fused SP MXFP8 dequant** + **Sparse `CopyDrafter=31`** + **SLRU+Bloom Engram L1 cache**.
- **512K Context & Instant NVMe KV Persistence:** `681,790` RAM KV tokens (`KV_CACHE_GIB=0.90` = `1.30×` 524K) backed by a zero-dep Linux `io_uring` `O_DIRECT` **64 GiB Persistent NVMe KV Ring** (`66.8 ms` raw 524K GPU reload) + `POST /v1/kv/prewarm` (**`1.023 s` post-prewarm 500K TTFT = `135.4×` faster than cold**).
- **Multimodal Vision + Video (`ENABLE_VISION=1`):** Opt-in native ViT + Aligner with **PyAV (`av`) MP4 decoding**, multi-image comprehension, and `#16` Gotcha #3 multimodal `role="tool"` `content_blocks` verified live at full `524,288` context.
- **One Command & Safe GB10 UMA:** `./start.sh` handles `doctor`, 200GbE `download`, `quantize`, `serve` (`--memory 112g` + host `memguard` watchdog), `smoke`, `eval`, `bench`, `realworld`, and drop-in `:8089` gateway compatibility (`6` model aliases).

---

## Performance (`v0.3.0 + 43L LDLQ` Real-Silicon Scorecard)

> **100% Real-Silicon Measurements (Zero Fabricated Numbers):** Measured on 2× NVIDIA DGX Spark (`GB10 / sm_121a`, dual-rail 200GbE RoCEv2, `MAX_NUM_SEQS=10`, `MAX_MODEL_LEN=524288`, `COPY_DRAFTS_MAX_DRAFTS=31`, `0` errors, `0` swap, Head `>= 2.41 GiB` / Worker `3.78 GiB` avail). Every figure matches raw JSON artifacts in [`results/`](results/).

### At-a-Glance Hero Highlights

| Capability | Measured **`v0.3.0 + 43L LDLQ`** Result | Speedup / Reference | Artifact |
|---|---:|---|---|
| **Cold 500K Prefill & NIAH (`499,363` tok)** | **`3,603.8 tok/s`** (`138.56s` TTFT, **EXACT PASS**) | **`-5.05s`** vs `v0.2` (`143.61s`); `~1.5×` faster than 256K EXL3 | [`niah-502k-v0.3-cold-and-hot.json`](results/niah-502k-v0.3-cold-and-hot.json) |
| **500K Cold-Restart NVMe KV (`POST /v1/kv/prewarm`)** | **`1.205s` prewarm → `1.023s` query (`488,082 tok/s`)** | **`115.0×` / `135.4×` faster than cold** (`1.026 GB` in `143 ms` = `7.16 GB/s`, `99.97%` hit) | [`niah-502k-v0.3-nvme-cold-restart.json`](results/niah-502k-v0.3-nvme-cold-restart.json) |
| **`CopyDrafter=31` Code-Edit Decode (`c=1 / c=4 / c=10`)** | **`210.7` / `335.9` / `395.0 tok/s`** (`dec-win`) | **`2.33×`** vs `v0.1` `c=1` (`90.4`); `99.0%` acc (`19.65 tok/step`) | [`bench-1214-v0.3-c10.json`](results/bench-1214-v0.3-c10.json) |
| **Single-User & `c=10` Thinking / Warm APC Decode** | **`62.4–87.2 tok/s` (`c=1`) · `205.9–234.5 tok/s` (`c=10`)** | **`+12.2%`–`+31.9%`** vs `v0.2` (`c=1` Thinking / `85.9K` APC); **`-12.1%`** step latency (`50.83 → 44.70 ms`) | [`bench-1214-v0.3-c10.json`](results/bench-1214-v0.3-c10.json) |
| **Real-World `c <= 10` Suite + `ENABLE_VISION=1` PyAV** | **`4/4` Core + `3/3` Vision/PyAV PASS** (`10/10` Mixed-10, `0` err) | `499K` LongDoc **`140.9×`** return; `13/13` quick eval + `2/2` vision gate, `19/19` `c<=10` bench | [`RESULTS-V0.3-REALWORLD.md`](results/RESULTS-V0.3-REALWORLD.md) · [`RESULTS-V0.3-VISION.md`](results/RESULTS-V0.3-VISION.md) |

### 4-Way Release Progression (`cached = 0`, `err = 0`, Apples-to-Apples vs `1017` EXL3)

| Case (`cached=0`) | `1017` EXL3 (`TTFT / Pf / Dec / Agg`) | `v0.1` (`TTFT / Pf / Dec / Agg`) | `v0.2` (`TTFT / Pf / Dec / Agg`) | **`v0.3 + 43L LDLQ` (`TTFT / Pf / Dec / Agg`)** | **`v0.3` vs `1017`** (`TTFT / Pf / Agg`) |
|---|---:|---:|---:|---:|---:|
| `c1_in512_out256` | `0.57s / 1,040 / 66.0 / 57.8` | `0.46s / 1,120 / 50.0 / 45.9` | `0.44s / 1,323 / 53.7 / 49.1` | **`0.44s / 1,245 / 58.8 / 53.4`** | **`1.29×` / `1.20×`** / `0.92×` |
| `c1_in2048_out256` | `1.24s / 1,724 / 64.4 / 49.3` | `0.89s / 2,301 / 47.1 / 40.4` | `0.98s / 2,156 / 54.5 / 45.1` | **`0.80s / 2,543 / 61.0 / 51.2`** | **`1.54×` / `1.47×` / `1.04×`** |
| `c1_in4096_out512` | `2.01s / 2,128 / 67.1 / 53.2` | `1.60s / 2,586 / 53.2 / 45.6` | `1.55s / 2,663 / 73.2 / 59.9` | **`1.48s / 2,790 / 60.8 / 51.7`** | **`1.36×` / `1.31×`** / `0.97×` |
| `c1_in16384_out256` | `8.63s / 1,964 / 56.1 / 19.4` | `5.17s / 3,179 / 53.2 / 25.6` | `5.11s / 3,225 / 68.0 / 28.9` | **`4.85s / 3,370 / 72.4 / 30.5`** | **`1.78×` / `1.72×` / `1.57×`** |
| `c4_in2048_out256` | `5.87s / 890 / 34.2 / 65.4` | `3.04s / 2,736 / 25.1 / 72.8` | `2.58s / 2,716 / 34.2 / 93.6` | **`2.66s / 3,124 / 30.3 / 88.9`** *(101.8 win)* | **`2.21×` / `3.51×` / `1.36×`** |
| `c8_in2048_out256` | `15.13s / 610 / 23.2 / 59.0` | `4.54s / 2,520 / 19.9 / 109.3` | `4.59s / 2,683 / 21.7 / 117.4` | **`4.81s / 2,521 / 21.6 / 112.8`** *(127.5 win)* | **`3.14×` / `4.13×` / `1.91×`** |
| `c8_in4096_out256` | `17.17s / 1,065 / 21.4 / 52.8` | `6.85s / 3,017 / 18.4 / 90.2` | `6.65s / 3,104 / 19.6 / 95.0` | **`6.94s / 3,115 / 20.1 / 96.0`** *(116.8 win)* | **`2.47×` / `2.93×` / `1.82×`** |

*(Full tables & JSONs: [`BASELINE-1017-2026-12-14.md`](results/BASELINE-1017-2026-12-14.md), [`RESULTS-2026-12-15.md`](results/RESULTS-2026-12-15.md), [`RESULTS-V0.2-BASELINE-C8.md`](results/RESULTS-V0.2-BASELINE-C8.md), [`RESULTS-V0.3-BASELINE-C8.md`](results/RESULTS-V0.3-BASELINE-C8.md). `TTFT` = median s, `Pf` = effective cluster prefill tok/s, `Dec` = median per-user decode tok/s, `Agg` = aggregate E2E output tok/s.)*

### `c <= 10` Concurrency, Long-Prefix APC (`21K` / `86K`) & `CopyDrafter=31` (`v0.3.0 + 43L LDLQ`)

| Workload (`bench-1214-v0.3-c10.json`, `err=0`) | Conc | TTFT Med (s) | Eff. Prefill (tok/s) | User Decode (tok/s) | Agg E2E / Dec-Win (tok/s) | MTP Acc (`tok/step`) |
|---|---:|---:|---:|---:|---:|---:|
| Cold `5.3K` (`in=5.3K, out=256`) | `1 / 4 / 10` | `1.66 / 5.12 / 9.67` | `3,225 / 4,187 / 3,830` | `68.3 / 35.5 / 16.9` | `43.2/68.7 · 70.5/106.5 · 88.0/105.1` | `67.4%–68.7%` |
| Thinking (`out=512`, `<think>`) | `1 / 4 / 10` | **`0.32 / 0.61 / 0.80`** | `288 / 594 / 1,143` | **`62.4 / 34.9 / 21.8`** | **`60.2/62.5 · 123.2/127.3 · 200.2/205.9`** | `62.3%–64.5%` |
| Warm APC `21.4K` (`98.9%` hit) | `1 / 4 / 10` | **`0.42 / 0.92 / 1.42`** | **`50.9K / 93.5K / 151.7K`** | **`74.8 / 41.3 / 24.9`** | **`66.8/75.1 · 139.8/157.9 · 209.2/234.5`** | `71.9%–76.9%` |
| Warm APC `85.9K` (`99.9%` hit) | `1 / 4 / 10` | **`0.49 / 1.52 / 4.04`** | **`174.4K / 146.1K / 112.5K`** | **`87.2 / 41.8 / 25.4`** | **`74.9/87.5 · 125.9/140.0 · 158.4/174.2`** | `69.8%–72.3%` (`5.04`) |
| **`CopyDrafter=31` Code-Edit** | `1 / 4 / 8 / 10` | **`0.53 / 1.25 / 2.03 / 2.42`** | `1.6K / 2.7K / 3.2K / 3.1K` | **`210.7 / 94.9 / 52.2 / 44.7`** | **`173/211 · 282/336 · 317/353 · 358/395`** | **`94.5%–99.0%`** (`19.65`) |

### Real-World `c <= 10` Production Suite & Opt-In Vision/PyAV (`5/5 PASS`)

| # | Scenario (`scripts/eval_realworld_scenarios.py`) | Status | Measured Speed & Latency | Accuracy & Quality Gate |
|---|---|---|---|---|
| 1 | **Agentic Coding + `<｜DSML｜>` Tools** | **PASS** | T1 `0.42s` / T3 `0.43s`; Patch **`161.2 tok/s`** (`6.21 ms` TPOT) | `3/3` turns, parallel tool calls, `5/5` live Python unit tests, `85.6%` acc |
| 2 | **499K Codebase Deep-Dive (`498,585` tok)** | **PASS** | Cold `149.23s` (`3,341 tok/s`) → Return **`1.059s` (`140.87×`)**; prewarm `1.007s` | `3/3` planted facts (15%/50%/85% depth) + file citations + cross-doc sum |
| 3 | **`<think>` Discrete Math + Bilingual ZH/EN** | **PASS** | Math **`68.1 tok/s`**, Free-text **`47.0 tok/s`** (`21.34 ms` TPOT) | `3/3` tasks (exact combinatorics `68`, bilingual KV/NVMe math, clean `<think>`) |
| 4 | **10-User Mixed Office (`c=10` simultaneous)** | **PASS** | TTFT p50 `1.16s` / p95 **`9.62s`**; TPOT p50 `46.4ms`; Agg **`98.4 tok/s`** | **`10/10` (`100%`)** across 3 coding + 3 RAG + 2 reasoning + 2 tool agents, `0` err |
| 5 | **Vision + PyAV Video (`ENABLE_VISION=1`, 524K)** | **PASS** | Multi-img `0.609s` / 3-frame `libx264` PyAV MP4 **`0.481s`** (`84.4%` acc) | `3/3` checks (3-img + `role="tool"` content_blocks + temporal MP4) + `2/2` tool gate |

*(43L Real-Hessian LDLQ disjoint held-out proof (`results/ldlq-43l-v0.3-heldout-eval.json`, `N=2,048` unseen tok/layer vs native MXFP4): **`9/9` strict wins, `0` regressions** — Backbone 6L mean **`+0.565 dB` (`-12.2%` MSE; `L39 +1.086 dB / -22.1%` MSE)**, MTP 3L mean **`+1.398 dB` (`-27.5%` MSE)**, `876 / 17.41B (0.000005%)` CSF exceptions, `86/86` SHA-256 & `b12x` contract verified.)*

---

## What Makes This Stack Different

| Optimization | Measured Impact | Implementation |
|---|---|---|
| **43L Real-Hessian Block-32/16 Uniform `K=3` LDLQ** | **`-12.2%` backbone / `-27.5%` MTP MSE** vs isotropic; **`0` expert pruning (`EXPERT_TOPP=1.0`)**, 100% native non-MoE | [`tools/collect_hessians.py`](tools/collect_hessians.py), [`tools/quantize_trellismx.py`](tools/quantize_trellismx.py), [`csrc/trellismx_viterbi.cu`](csrc/trellismx_viterbi.cu) |
| **`b12x` P8 Gen-2 48-SM Kernel Patch** | Unlocks 4-CTA/SM PDL kernels for uniform `K=3`: **`+8%–15.8%` unif / `+25.3%` Zipf** (`93%–100%` GB10 BW roofline) | [`csrc/b12x_gb10_opt.patch`](csrc/b12x_gb10_opt.patch) |
| **Online MXFP8 `lm_head` + `aux_stream` Overlap + Fused SP Dequant** | Frees **`315.32 MiB/rank`**, cuts step latency **`50.83 → 44.70 ms` (`-12.1%`)**, `2.31×` less SP prefill traffic (`-80 MiB/L` churn) | [`patches/spark_ds41_trellismx/lm_head_fp8_hook.py`](patches/spark_ds41_trellismx/lm_head_fp8_hook.py), [`hybrid_moe.py`](patches/spark_ds41_trellismx/hybrid_moe.py), [`csrc/fused_hadamard_mxfp8.cu`](csrc/fused_hadamard_mxfp8.cu) |
| **Persistent NVMe 500K KV Ring + `POST /v1/kv/prewarm`** | `66.8 ms` raw GPU reload (`450.5 MiB` / 524K); **`1.023 s` live cold-restart query (`135.4×` vs cold)** | [`csrc/kv_nvme_store.cpp`](csrc/kv_nvme_store.cpp), [`nvme_kv_connector.py`](patches/spark_ds41_trellismx/nvme_kv_connector.py), [`kv_prewarm_hook.py`](patches/spark_ds41_trellismx/kv_prewarm_hook.py) |
| **Sparse `CopyDrafter=31` CUDA Graphs + SLRU Engram L1** | Collapses `213 → 54` FULL graphs (`210.7` `c=1` / `395.0` `c=10` tok/s); `19.6 ns/row` scan-resistant SLRU+Bloom cache | [`sparse_cudagraph_hook.py`](patches/spark_ds41_trellismx/sparse_cudagraph_hook.py), [`csrc/engram_lru_cache.cpp`](csrc/engram_lru_cache.cpp) |
| **Off-Node `APIServer` + Host `memguard` UMA Safety** | Frees `+1.57 GiB` UMA on Head (`0 MiB` GPU); zero-fork `/proc/meminfo` watchdog prevents GB10 `nvmap` swap-wedges | [`start.sh`](start.sh), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |

*(Deep quantization tables, `0.1 GiB` UMA ledger, `b12x` microbenchmarks, dual-rail CX7 diagrams, honest Mixed-K/Chained-DSpark A/B verdicts, and GB10 Known Quirks live in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) & [`CHANGELOG.md`](CHANGELOG.md).)*

---

## Requirements & Quick Start

- **Hardware:** 2× NVIDIA DGX Spark (`GB10 / sm_121a`, `>= 110 GiB` usable UMA each), Docker + NVIDIA Container Toolkit, passwordless SSH head → worker, direct dual-rail ConnectX-7 200GbE QSFP (`MTU 9000`, RoCEv2 GID 3; or routed L3 via `TRANSPORT_MODE=tcp-ring`), `earlyoom` disabled, `io_uring` enabled.

```bash
git clone https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark.git && cd DeepSeek-V4.1-Flash-1214-2x-DGX-Spark
cp .env.example .env             # set HEAD_CX7_IP, WORKER_CX7_IP, WORKER_HOST, MODEL_DIR, TRELLISMX_DIR
./start.sh doctor                # strict GB10, UMA, SSH, dual-rail MTU 9000, io_uring, PMU clock-latch check
./start.sh download              # multi-node zero-disk 200GbE ring download + SHA256 verify + sync
./start.sh quantize              # 2-Spark TrellisMX K=3 quantization (add --hessian-dir for 43L LDLQ)
./start.sh serve                 # lock clocks -> worker-first TP=2 launch (--memory 112g + memguard)
./start.sh smoke                 # greedy + SM121 token-0 guard smoke check
./start.sh eval                  # determinism, NIAH, Gotcha #2/#3 literal tokenization, parallel DSML
./start.sh realworld             # 4 real-world c<=10 scenarios (pass --vision when ENABLE_VISION=1)
```

Opt-in **Vision + PyAV Video (`524K` context)** & **Offline CPU Validation**:

```bash
ENABLE_VISION=1 KV_CACHE_GIB=0.68 MAX_NUM_SEQS=6 MAX_NUM_BATCHED_TOKENS=2048 \
  SPARK_ENGRAM_SLRU=0 MEMGUARD_MIN_AVAIL_MIB=768 ./start.sh serve
./start.sh realworld --scenarios vision --vision    # 3-img + multimodal tool blocks + PyAV libx264 MP4
DRY_RUN=1 ./start.sh serve && bash scripts/ci-validate.sh   # CPU-only validation on macOS or Linux
```

*(Instant rollback to legacy `1017`: `./start.sh stop && systemctl --user start deepseek-1017.service deepseek-1017-gateway.service`; `:8089` gateway serves all 6 legacy + `1214` aliases on `PORT=8001`.)*

---

## Main Settings (`.env.example`)

| Setting | Default | Purpose |
|---|---|---|
| `PROFILE` | `ram-3.04bpw` | `ram-3.04bpw` (40L Uniform TrellisMX + 3L DSpark) \| `ram-3.14bpw` (36L + 4L Native) \| `native-4.25bpw` (Archival) |
| `MAX_NUM_SEQS` / `MAX_MODEL_LEN` / `KV_CACHE_GIB` | `10` / `524288` / `0.90` | `c <= 10` & 512K context (`681,790` RAM KV tok = `1.30×` 524K + 64 GiB persistent NVMe KV ring) |
| `KV_NVME_ENABLE` / `KV_NVME_CAPACITY_GIB` | `1` / `64` | Zero-dep `io_uring` `O_DIRECT` persistent NVMe 500K KV ring (`SparkNVMeOffloadingSpec` + `POST /v1/kv/prewarm`) |
| `COPY_DRAFTS_MAX_DRAFTS` / `DSPARK_MODE` | `31` / `adaptive` | Sparse 54-graph CopyDrafter=31 (`210.7` `c=1` / `395.0` `c=10` tok/s) + 3L 5-token DSpark |
| `B12X_P8_UNIFORM_GEN2` / `SPARK_LM_HEAD_FP8` | `1` / `auto` | Gen-2 48-SM P8 (`+8%–25.3%`; keep `FC1_PREFILL_CTAS_PER_SM=1`) + online MXFP8 `lm_head` (`-315 MiB/rank`, `-12.1%` step) |
| `SPARK_TRELLISMX_OVERLAP_SHARED` / `FUSED_SP_DEQUANT` | `1` / `1` | Decode `aux_stream` shared-expert overlap + single-pass `ds41_mxfp8_dequant_bf16` on SP prefill |
| `SPARK_ENGRAM_SLRU` / `SPARK_ENGRAM_SLRU_BUDGET_MIB` | `1` / `128` | Scan-resistant SLRU + Bloom Doorkeeper L1 RAM cache for Engram (`19.6 ns/row`; set `0` with `ENABLE_VISION=1`) |
| `ENABLE_VISION` | `0` | `0` = `--language-model-only`; `1` = ViT + PyAV video (use `KV=0.68`, `MAX_NUM_SEQS=6`, `M=2048`, `SLRU=0`, `MEMGUARD=768`) |
| `APISERVER_MODE` / `TRANSPORT_MODE` | `colocated` / `roce` | `offnode` runs CPU `APIServer` on a 3rd host (`+1.57 GiB` Head UMA); `tcp-ring` enables routed L3 200GbE fallback |
| `DOCKER_MEMORY_LIMIT` / `MEMGUARD_MIN_AVAIL_MIB` | `112g` / `1200` | Hard cgroup cap + zero-fork `/proc/meminfo` watchdog (`0.25s` poll) guarding GB10 CUDA `nvmap` cgroup bypass |

---

## Repository Layout

```text
start.sh, .env.example          Single-entrypoint TP=2 cluster CLI (3 profiles, memguard, DRY_RUN=1)
docs/ARCHITECTURE.md            Empirical quant study, UMA ledger, b12x/NVMe microbenchmarks, GB10 quirks
CHANGELOG.md                    Verified v0.1.0 -> v0.2.0 -> v0.3.0 silicon release history
csrc/                           sm_121a CUDA & C++17 io_uring kernels (kv_nvme_store, engram_lru_cache,
                                b12x_gb10_opt.patch, fused_hadamard_mxfp8, trellismx_viterbi, DS41EPK2)
patches/                        -1214 encoding patch + 15-hook vLLM/spark-ds41f/b12x runtime stack
tools/                          ring_download.py, collect_hessians.py, quantize_trellismx.py, pack_expert_store.py
scripts/                        benchmark_1214.py, eval_realworld_scenarios.py (5 scenarios), ci-validate.sh
evals/, tests/, results/        Quality/NIAH/DSML gate, offline/GPU test suites, raw JSON/MD proof artifacts
docker/Dockerfile.1214          Reproducible spark-ds41f + b12x + PyAV + C++/CUDA container build
```

## License & Credits

Operational scripts, `csrc/trellismx_viterbi.{h,cu,cpp}`, and documentation are under the **MIT License** ([`LICENSE`](LICENSE)). Custom `sm_121a` kernels under `csrc/` (`SPDX-License-Identifier: Apache-2.0`) and engine patches under `patches/` & `docker/` are under **Apache-2.0**. Full attribution to `local-inference-lab/flashinfer` (`b12x`), `christopherowen/spark-ds41f` & `sparknet`, MiaAI-Lab, Keys (`drowzeys`), vLLM, TileLang, ExLlamaV3, SGLang, and DeepSeek-AI in [`CREDITS.md`](CREDITS.md).
