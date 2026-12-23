<h1 align="center">DeepSeek-V4.1-Flash-1214 on 2× NVIDIA DGX Spark (GB10 / SM121a · TP=2)</h1>

<p align="center">
  <b>English</b> · <a href="README_CN.md">简体中文</a>
  <br><br>
  <img src="https://img.shields.io/badge/Release-v0.5.0%20%2B%2043L%20LDLQ-0A66C2?style=for-the-badge" alt="v0.5.0 + 43L LDLQ" />
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20NVIDIA%20DGX%20Spark%20(GB10%20%2F%20SM121a)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="2x NVIDIA DGX Spark GB10 SM121a" />
  <img src="https://img.shields.io/badge/Prefill-6%2C703%20tok%2Fs%20(%2B73.8%25)-D9534F?style=for-the-badge" alt="6,703 tok/s Prefill (+73.8%)" />
  <img src="https://img.shields.io/badge/Multimodal-512K%20%2B%20Vision%20%2B%20PyAV%20Video-2F6F4E?style=for-the-badge" alt="512K + Vision + PyAV Video" />
</p>

Serve **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (763.2B total: 552B MoE CED + 196.6B Engram + 14.2B DSpark MTP + native ViT/Aligner) across **two NVIDIA DGX Sparks** (GB10 `sm_121a`, 2 × 121.69 GiB usable UMA, dual-rail 200GbE ConnectX-7 RoCEv2 or routed TCP-Ring, `TP=2`) — or scale horizontally across **`N` Spark pairs** with **3-Layer Multi-Pair Cache Reuse** — through an OpenAI-compatible API at **full 512K context** and **multimodal text + image + PyAV video**.

- **`v0.5.0` Engine Rebase (`spark-ds41f-1221` + DirectMesh Zero-SM RoCE + `AB_FFN` + Layer-Boundary Preemption):** Rebased 43-layer RAM-resident `b12x` TrellisMX P8 onto TileLang `v0.1.16` + `sparknet v0.9.4` (`VLLM_DISABLE_PYNCCL=1`), `AB_FFN` overlapped Half-A/Half-B SP prefill, `display_carveout_weights` (`+1.35 GiB/rank` reclaimed UMA), `draft_quantization`, `ced.prefix_extend(128)`, and layer-boundary prefill preemption (`[2..38]`):
  - **Full-Clock `2450 MHz` Cold Prefill (`+73.8%` vs `v0.4.3`):** **`6,702.6 tok/s`** at `107K` (`27.96s → 15.98s`), **`6,676.8 tok/s`** at `214K` (`56.52s → 32.07s`), and **`396K` Cold NIAH in `61.21s` (`6,476.2 tok/s`)** / Hot APC **`1.061s` (`373.8K tok/s`)** ([`RESULTS-V0.5.0.md`](results/RESULTS-V0.5.0.md)).
  - **Concurrent Decode & Mixed-Load ITL:** `c=8` **`150.9 → 175.7 tok/s` (`+16.4%`, p99 `-43.4%`)**, `c=10` **`168.1 → 181.2 tok/s` (`+7.8%` default / `185.8` `+10.5%` low-latency `M=4224`)**; under `c=4` decode + `110K` cold prefill, lifts prefill **`+41.2%`** while slashing decode p99 ITL **`-35.4%`** (default `M=8320`) or **`-54.9%`** (low-latency `M=4224`, `406.3 → 183.3 ms`).
  - **Expanded RAM KV & UMA Headroom:** **`741,566` RAM KV tokens (`1.41×` 524K, `+28%`)** while *increasing* post-bench free UMA from `2.14 / 3.29 GiB` to **`3.63 / 4.87 GiB`** (`4.66 / 5.49 GiB` at `KV=0.80G`), with **`3/3` Multimodal Vision + PyAV MP4 PASS** ([`eval-vision-v0.5.0.json`](results/eval-vision-v0.5.0.json)).
- **Quality (`ZERO` Expert Pruning Default):** Full 40L backbone + 3L MTP **`3.0389 bpw` Uniform `TrellisMX K=3` + 43-Layer Real-Hessian Block-32/16 LDLQ** (`9/9` unseen held-out layer wins: **`-12.2%` backbone / `-27.5%` MTP MSE** vs isotropic; **`+1.14 dB` avg / `+5.67 dB` on `L18..22`** over `1017` EXL3), **100% native FP8/BF16 Attention, Indexer, Shared Experts, Dense, and online MXFP8 `lm_head`** (`SPARK_EXPERT_BUDGET=0` lossless default, optional live zero-reboot `p=0.95/0.90` CUDA-graph kernel).
- **Zero-Host-Sync Speculative Stack (`v0.4.0–v0.4.2`):** `b12x` P8 Gen-2 48-SM patch (`+8%–25.3%`) + online MXFP8 `lm_head` (`-315 MiB/rank`, `-12.1%` step latency) + `aux_stream` shared-expert overlap + **bit-exact `eager_shared` in-place prefill alias** (`-20.4 ms/40L`, `-40 MiB`) + **lossless device-side `DeadRows` (`ROW_COST=0.08, c1_scale=2.8, tau=0.20`, `60/60` GB10 safety pass, spec acceptance `52.4% → 65.2%`, up to `+24.6%` decode & `182.4 tok/s` at `c=10`, [`RESULTS-V0.4.2-OPT.md`](results/RESULTS-V0.4.2-OPT.md))** + Sparse `CopyDrafter=31` (**`210.7` `c=1` / `395.0 tok/s` `c=10`**) + **Zero-Sync Cross-Session Recall & 4-Level `qhash`** (**`287.85 tok/s` `2.85×` bit-exact JSON**, **`160.91 tok/s` `1.82×` Python**, **`T=0.7` lossless 27-tok bursts**, plus `./start.sh seed-recall` / `POST /v1/recall/seed` & prompt auto-indexing).
- **512K Context, Instant NVMe KV & Multi-Pair Fleet Scaling:** Zero-dep `io_uring` `O_DIRECT` **64 GiB Persistent NVMe KV Ring** + `POST /v1/kv/prewarm` (**`1.023 s` post-prewarm 500K TTFT = `135.4×` faster than cold**), plus **3-Layer Multi-Pair Cache Reuse** (`./start.sh router` prefix-affinity SSE router + L3 shared/peer `SKVB` KV block fetch + multi-replica `qhash` sync).
- **Multimodal Vision + PyAV Video (`ENABLE_VISION=1`):** Production-verified at full **`524,288`** context with `SLRU=64 MiB` and Off-Node `--memory 8g` APIServer (`0.557 s` 3-image, `0.477 s` PyAV `libx264` MP4, **`14/14` quick eval + `3/3` vision PASS**).
- **One-Command Ops, Soak Tests & F4 Engineering Tooling:** Production-soaked **`14h` (`2,580` reqs, `12.77M` in / `879K` out, `0` errors/OOM/`memguard`, `74.9%` RAM APC, `76.4%` NVMe KV hits, `69.6%` ticks `pos>=5`, `SLRU=64M` cutting NVMe IOPS `4,459 → 1,674`)** plus a **10-min `c=10/12` multimodal long-context soak (`129/129` OK, `1.89M` in / `14.7K` avg, `0` preemptions/OOM, Head min `1,278 MiB`, full 3-tier `autoshed` `1.0→0.95→0.90→1.0`, [`RESULTS-V0.4.1-SOAK-10M.md`](results/RESULTS-V0.4.1-SOAK-10M.md))**. `./start.sh` handles `doctor`, `download`, `quantize`, `serve` (`--memory 112g`, `100m×3` log rotation, host `memguard`), `probe`, `attach` (cross-node `GET /v1/spark/status` heartbeat), `autoshed` (hysteresis queue-relief daemon), `breakdown`, `tune`, `router`, `eval`, `bench`, and `realworld`.

---

## `v0.5.0` vs `v0.4.3` Full-Clock `2450 MHz` Showcase (`ENABLE_VISION=1`, `c <= 10`, `512K`)

```text
Cold 214K Prefill (2450 MHz) │ v0.4.3 3,841 tok/s (56.5s) ██████████████████████      vs  v0.5.0 6,677 tok/s (32.1s) ████████████████████████████████████████ (+73.8%)
Mixed c=4 + 110K p99 ITL     │ v0.4.3 406.3 ms █████████████████████████████████████  vs  v0.5.0 M=4224 183.3 ms █████████████████ (-54.9%) │ M=8320 262.5 ms (-35.4%)
Free-Text Decode c=8 / c=10  │ v0.4.3 150.9 / 168.1 tok/s ███████████████████████████ vs  v0.5.0 175.7 (+16.4%) / 185.8 tok/s (+10.5%) ████████████████████████████████
396K Cold -> Hot APC NIAH    │ Cold 61.21s (6,476 tok/s) ████████████████████████████ vs  Hot RAM APC 1.06s (373.8K tok/s) ▏ (57.7×, 99.96% hit, PASS)
500K Cold-Restart Reload     │ Cold 138.56s ████████████████████████████████████████  vs  NVMe Prewarm 1.02s ▏ (135.4×)
Zero-Sync qhash (T=0)        │ JSON COPY=0 101.1 tok/s ██████████████                 vs  qhash 287.85 tok/s ████████████████████████████████████████ (2.85× bit-exact)
CopyDrafter=31 Code-Edit     │ c=1 210.7 █████████████████████                        │   c=10 agg 395.0 tok/s ████████████████████████████████████████ (97.6% acc)
```

| Workload (`2450 MHz` Full-Clock, `ENABLE_VISION=1`) | `v0.4.3` (`M=4096, KV=0.80G`) | `v0.5.0` Low-Lat (`M=4224, KV=0.80G`) | **`v0.5.0` Default (`M=8320, KV=1.20G`)** | **Delta (`v0.5.0` vs `v0.4.3`)** |
|---|---:|---:|---:|---:|
| **Cold Prefill `107K` / `214K`** (`cached=0`) | `3,883` (`28.0s`) / `3,841` (`56.5s`) | `6,152` (`18.4s`) / `6,141` (`36.8s`) | **`6,703` (`16.0s`) / `6,677 tok/s` (`32.1s`)** | **`+72.6%` / `+73.8%`** (`1.76×` TTFT) |
| **Cold `396K` → Hot APC NIAH** | `~3,604` (`~110s`) | — | **`6,476 tok/s` (`61.2s`) → `1.06s` (`374K`)** | **`~1.80×` cold** · `PASS` ([`niah-400k-v0.5.0.json`](results/niah-400k-v0.5.0.json)) |
| **Free-Text Decode `c=8` / `c=10`** (`out=160`) | `150.9` / `168.1 tok/s` (`p99 243/249ms`) | `174.1` / **`185.8 tok/s`** (`p99 128/141ms`) | **`175.7`** / `181.2 tok/s` (`p99 137/141ms`) | **`+16.4%` / `+7.8%`–`+10.5%`** (`p99 -43%`) |
| **Mixed `c=4` Dec + Cold `110K` PF** (`PF \| p99`) | `3,094 tok/s` \| `406.3 ms` | `4,322 tok/s` \| **`183.3 ms`** | **`4,370 tok/s`** \| **`262.5 ms`** | **PF `+41.2%` \| p99 `-35.4%`..`-54.9%`** |
| **GPU RAM KV Tokens & Free UMA (Head/Worker)** | `579.2K` (`1.10×`) · `2.14 / 3.29 GiB` | `571.7K` (`1.09×`) · **`4.66 / 5.49 GiB`** | **`741.6K` (`1.41×`) · `3.63 / 4.87 GiB`** | **`+28%` KV & `+1.5`–`+2.5 GiB` UMA** |

*(Full apples-to-apples `v0.4.3` vs `v0.5.0` tables & raw JSONs in [`results/RESULTS-V0.5.0.md`](results/RESULTS-V0.5.0.md); copy-pasteable `curl` & CLI recipes for all 6 speed showcase examples live in [`docs/SPEED_SHOWCASE.md`](docs/SPEED_SHOWCASE.md).)*

## Speed Showcase & Real-World Examples (`v0.4.0–v0.5.0` Real Silicon)

| # | Real-World Showcase (`v0.4.0` Verified on 2× GB10) | Measured Result | Speedup / Proof Artifact |
|---|---|---|---|
| 1 | **Zero-Sync `qhash` + Cross-Session Recall** (`COPY=1`, `LAG=1`, 4-tok anchor) | JSON **`287.85 tok/s`** (`28.12/step`, SHA-256 exact); Python **`160.91 tok/s`**; `T=0.7` **27-tok lossless bursts**; Cold prose **`53.36 tok/s`** | **`2.85×`** JSON / **`1.82×`** Python / **`+5.75%`** cold prose ([`ab-cross-session-v0.4.json`](results/ab-cross-session-v0.4.json)) |
| 2 | **`CopyDrafter=31` Agentic Code Refactoring** (`c=1 / c=4 / c=10`) | **`210.7`** (`c=1`, `99.0%` acc) / **`335.9`** (`c=4`) / **`395.0 tok/s`** (`c=10`, `97.6%` acc); live 3-turn patch **`161.2 tok/s`** | **`2.33×`** vs `v0.1`; `5/5` live unit tests ([`bench-1214-v0.3-c10.json`](results/bench-1214-v0.3-c10.json) · [`RESULTS-V0.3-REALWORLD.md`](results/RESULTS-V0.3-REALWORLD.md)) |
| 3 | **500K Cold-Restart NVMe KV (`POST /v1/kv/prewarm`)** (`499,363` tok) | Cold `138.56s` (`3,604 tok/s`) → Prewarm **`1.205s`** (`7.16 GB/s`, `99.97%` hit) → Query **`1.023s`** (`488K` eff pf) | **`115.0×` / `135.4×`** faster than cold ([`niah-502k-v0.3-nvme-cold-restart.json`](results/niah-502k-v0.3-nvme-cold-restart.json)) |
| 4 | **Multimodal `ENABLE_VISION=1` + `PyAV` Video + `SLRU=64M`** (`524K` ctx) | 3-Image **`0.557s`** (`130.8 tok/s`), `role="tool"` blocks `0.393s`, `libx264` PyAV MP4 **`0.477s`** (`156.9 tok/s`, `79.4%` acc) | **`14/14` quick eval + `3/3` vision PASS** ([`eval-1214-v0.4-quick.json`](results/eval-1214-v0.4-quick.json) · [`eval-realworld-v0.4-vision.json`](results/eval-realworld-v0.4-vision.json)) |
| 5 | **Opt-In Zero-Reboot `expert_budget` Pareto** (Single-CTA `sm_121a`, `c=6`) | `p=1.00` `123.06` → `p=0.95` **`128.87`** → `p=0.90` **`133.29 tok/s`** inside FULL CUDA Graphs (`1.01 µs` pass-through) | **`+4.7%` / `+8.3%`** at `c=6`, **`6/6` eval PASS**, bit-exact disarm ([`ab-expert-budget-v0.4.json`](results/ab-expert-budget-v0.4.json) · [`expert-budget-kernel-v0.4-gb10.json`](results/expert-budget-kernel-v0.4-gb10.json)) |
| 6 | **3-Layer Multi-Pair Spark Cluster Cache Reuse** (`N` × `2× Spark`) | Layer 1 `./start.sh router` (Rendezvous + bounded-load SSE + `fanout=all`) + Layer 2 L3/Peer `SKVB` KV + Layer 3 replica `qhash` | Eliminates `135×` RR miss cliff (`~25–45 ms` 200GbE / `~0.4 s` 10GbE for 524K; [`docs/MULTI_PAIR_CLUSTER.md`](docs/MULTI_PAIR_CLUSTER.md)) |

*(Copy-pasteable `curl` & CLI recipes for all 6 examples live in [`docs/SPEED_SHOWCASE.md`](docs/SPEED_SHOWCASE.md).)*

---

## Baseline & Concurrency Benchmarks (`43L LDLQ`, `0` Errors, `0` Swap)

### 4-Way Release Progression (`cached = 0`, Apples-to-Apples vs `1017` EXL3)

| Case (`cached=0`) | `1017` EXL3 (`TTFT / Pf / Dec / Agg`) | `v0.1` (`TTFT / Pf / Dec / Agg`) | `v0.2` (`TTFT / Pf / Dec / Agg`) | **`v0.3+ / 43L LDLQ` (`TTFT / Pf / Dec / Agg`)** | **vs `1017`** (`TTFT / Pf / Agg`) |
|---|---:|---:|---:|---:|---:|
| `c1_in512_out256` | `0.57s / 1,040 / 66.0 / 57.8` | `0.46s / 1,120 / 50.0 / 45.9` | `0.44s / 1,323 / 53.7 / 49.1` | **`0.44s / 1,245 / 58.8 / 53.4`** | **`1.29×` / `1.20×`** / `0.92×` |
| `c1_in2048_out256` | `1.24s / 1,724 / 64.4 / 49.3` | `0.89s / 2,301 / 47.1 / 40.4` | `0.98s / 2,156 / 54.5 / 45.1` | **`0.80s / 2,543 / 61.0 / 51.2`** | **`1.54×` / `1.47×` / `1.04×`** |
| `c1_in4096_out512` | `2.01s / 2,128 / 67.1 / 53.2` | `1.60s / 2,586 / 53.2 / 45.6` | `1.55s / 2,663 / 73.2 / 59.9` | **`1.48s / 2,790 / 60.8 / 51.7`** | **`1.36×` / `1.31×`** / `0.97×` |
| `c1_in16384_out256` | `8.63s / 1,964 / 56.1 / 19.4` | `5.17s / 3,179 / 53.2 / 25.6` | `5.11s / 3,225 / 68.0 / 28.9` | **`4.85s / 3,370 / 72.4 / 30.5`** | **`1.78×` / `1.72×` / `1.57×`** |
| `c4_in2048_out256` | `5.87s / 890 / 34.2 / 65.4` | `3.04s / 2,736 / 25.1 / 72.8` | `2.58s / 2,716 / 34.2 / 93.6` | **`2.66s / 3,124 / 30.3 / 88.9`** *(101.8 win)* | **`2.21×` / `3.51×` / `1.36×`** |
| `c8_in2048_out256` | `15.13s / 610 / 23.2 / 59.0` | `4.54s / 2,520 / 19.9 / 109.3` | `4.59s / 2,683 / 21.7 / 117.4` | **`4.81s / 2,521 / 21.6 / 112.8`** *(127.5 win)* | **`3.14×` / `4.13×` / `1.91×`** |
| `c8_in4096_out256` | `17.17s / 1,065 / 21.4 / 52.8` | `6.85s / 3,017 / 18.4 / 90.2` | `6.65s / 3,104 / 19.6 / 95.0` | **`6.94s / 3,115 / 20.1 / 96.0`** *(116.8 win)* | **`2.47×` / `2.93×` / `1.82×`** |

### `c <= 10` Concurrency, Long-Prefix APC (`21K` / `86K`) & `CopyDrafter=31` (`bench-1214-v0.3-c10.json`)

| Workload (`err=0`) | Conc | TTFT Med (s) | Eff. Prefill (tok/s) | User Decode (tok/s) | Agg E2E / Dec-Win (tok/s) | MTP Acc (`tok/step`) |
|---|---:|---:|---:|---:|---:|---:|
| Cold `5.3K` (`in=5.3K, out=256`) | `1 / 4 / 10` | `1.66 / 5.12 / 9.67` | `3,225 / 4,187 / 3,830` | `68.3 / 35.5 / 16.9` | `43.2/68.7 · 70.5/106.5 · 88.0/105.1` | `67.4%–68.7%` |
| Thinking (`out=512`, `<think>`) | `1 / 4 / 10` | **`0.32 / 0.61 / 0.80`** | `288 / 594 / 1,143` | **`62.4 / 34.9 / 21.8`** | **`60.2/62.5 · 123.2/127.3 · 200.2/205.9`** | `62.3%–64.5%` |
| Warm APC `21.4K` (`98.9%` hit) | `1 / 4 / 10` | **`0.42 / 0.92 / 1.42`** | **`50.9K / 93.5K / 151.7K`** | **`74.8 / 41.3 / 24.9`** | **`66.8/75.1 · 139.8/157.9 · 209.2/234.5`** | `71.9%–76.9%` |
| Warm APC `85.9K` (`99.9%` hit) | `1 / 4 / 10` | **`0.49 / 1.52 / 4.04`** | **`174.4K / 146.1K / 112.5K`** | **`87.2 / 41.8 / 25.4`** | **`74.9/87.5 · 125.9/140.0 · 158.4/174.2`** | `69.8%–72.3%` (`5.04`) |
| **`CopyDrafter=31` Code-Edit** | `1 / 4 / 8 / 10` | **`0.53 / 1.25 / 2.03 / 2.42`** | `1.6K / 2.7K / 3.2K / 3.1K` | **`210.7 / 94.9 / 52.2 / 44.7`** | **`173/211 · 282/336 · 317/353 · 358/395`** | **`94.5%–99.0%`** (`19.65`) |

*(Full 43L LDLQ held-out proof [`results/ldlq-43l-v0.3-heldout-eval.json`](results/ldlq-43l-v0.3-heldout-eval.json): `9/9` layer wins, `0` regressions — Backbone `-12.2%` MSE [`L39 +1.086 dB / -22.1%` MSE], MTP `-27.5%` MSE. Full `v0.1`–`v0.4` UMA ledger, `b12x` / `expert_budget` microbenchmarks, and GB10 quirks live in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) & [`CHANGELOG.md`](CHANGELOG.md).)*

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

**Multimodal Production (`ENABLE_VISION=1` + `SLRU=64M`), F4 Engineering Diagnostics & F5 Multi-Pair Router:**

```bash
# Multimodal 524K serving (v0.5.0 defaults: M=8320, LPTT=8192, KV=1.20G = 741.6K RAM KV, DirectMesh + AB_FFN + Carveout!)
ENABLE_VISION=1 ./start.sh serve

# Low-latency mixed-load preset (cuts mixed c=4 + 110K prefill decode p99 ITL to 183.3 ms, 4.66/5.49 GiB free UMA)
ENABLE_VISION=1 KV_CACHE_GIB=0.80 MAX_NUM_BATCHED_TOKENS=4224 LONG_PREFILL_TOKEN_THRESHOLD=4096 \
  SPARK_TRELLISMX_AB_FFN=0 ./start.sh serve

./start.sh probe                 # zero-GPU static pre-flight check (14 hook modules / 17 runtime hooks, 6 libs, AST)
./start.sh attach                # live runtime hook ledger via GET /v1/spark/status or SPARK_ATTACH_DIR
./start.sh seed-recall --paths . # seed hot repo files, tool schemas, or prompt/output pairs into qhash/n-gram (2s reload)
./start.sh breakdown <traces>    # multi-rank Chrome trace decode-step & critical-path RoCE skew analyzer
./start.sh tune --mode plan      # business-workload ablation tuner (plan|run|report|auto -> best.env)
./start.sh router                # Layer 1 multi-pair prefix-affinity + bounded-load SSE router
./start.sh autoshed              # hysteresis queue-relief expert_budget daemon (lossless when idle)
DRY_RUN=1 ./start.sh serve && bash scripts/ci-validate.sh   # CPU-only CI validation on macOS or Linux
```

---

## Main Settings (`.env.example`)

| Setting | Default | Purpose |
|---|---|---|
| `PROFILE` | `ram-3.04bpw` | `ram-3.04bpw` (40L Uniform TrellisMX + 3L DSpark, `M=8320, LPTT=8192, KV=1.20G`) \| `ram-3.14bpw` \| `native-4.25bpw` |
| `ENABLE_DIRECT_MESH` / `SPARK_TRELLISMX_AB_FFN` | `1` / `1` | `v0.5.0`: `sparknet v0.9.4` Zero-SM DirectMesh RoCE (`VLLM_DISABLE_PYNCCL=1`) + `AB_FFN` overlapped SP prefill (`6,703 tok/s`) |
| `SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS` / `ENABLE_PREFILL_LAYER_SEGMENTS` | `1` / `1` | Reclaims `+1.35 GiB/rank` UMA + 2-layer prefill preemption (`[2..38]`, cuts mixed p99 ITL `-35%`..`-55%`) |
| `ENABLE_VISION` / `SPARK_ENGRAM_SLRU_BUDGET_MIB` | `0` / `128` (`64` vis) | `1` = ViT + PyAV video (`3/3 PASS` at full `524K` & `KV=1.20G` with `v0.5.0` carveout); `0` = text-only (`SLRU=128 MiB`) |
| `KV_NVME_ENABLE` / `KV_NVME_SPEC_NAME` | `1` / `TrellisMXNVMeOffloadingSpec` | Zero-dep `io_uring` `O_DIRECT` persistent NVMe 500K KV ring (auto SWA geometry namespace + `POST /v1/kv/prewarm`) |
| `SPARK_CROSS_SESSION_COPY` / `QHASH` / `NONGREEDY` | `0` / `1` / `1` | Zero-host-sync pinned-ring recall + 4-level `qhash` + lossless `T>0` (`0` = multi-tenant default; `1` = single-tenant `2.85×` boost) |
| `SPARK_EXPERT_BUDGET` / `P` / `CTRL` | `0` / `0.95` / `""` | Opt-in single-CTA `sm_121a` batch hot-expert budget (`0` = 100% lossless default; `CTRL` enables zero-reboot live switching) |
| `COPY_DRAFTS_MAX_DRAFTS` / `B12X_P8_UNIFORM_GEN2` | `31` / `1` | Sparse 54-graph CopyDrafter=31 (`210.7`/`395.0 tok/s`) + Gen-2 48-SM P8 (`+8%–25.3%`; keep `FC1_PREFILL_CTAS_PER_SM=1`) |
| `SPARK_LM_HEAD_FP8` / `OVERLAP_SHARED` / `FUSED_SP_DEQUANT` | `auto` / `1` / `1` | Online MXFP8 `lm_head` (`-315 MiB/rank`, `-12.1%` step) + decode `aux_stream` overlap + single-pass SP dequant |
| `SPARK_KV_SHARED_DIR` / `SPARK_KV_PEER_URLS` / `ROUTER_BACKENDS` | `""` / `""` / `""` | F5 3-layer multi-pair cache reuse: L3 shared KV bind-mount, peer `SKVB` HTTP fetch, and `./start.sh router` (`:8080`) |
| `APISERVER_MODE` / `APISERVER_MEMORY_LIMIT` | `colocated` / `8g` | `offnode` runs CPU `APIServer` (`--memory 8g`) on a 3rd host (`+1.57 GiB` Head UMA); `TRANSPORT_MODE=tcp-ring` for L3 200GbE |
| `DOCKER_MEMORY_LIMIT` / `MEMGUARD_MIN_AVAIL_MIB` | `112g` / `1200` | Hard cgroup cap + zero-fork `/proc/meminfo` watchdog (`0.25s` poll) guarding GB10 CUDA `nvmap` cgroup bypass |

---

## Repository Layout

```text
start.sh, .env.example          Single-entrypoint TP=2 & multi-pair CLI (3 profiles, memguard, F4/F5, DRY_RUN=1)
docs/ARCHITECTURE.md            Empirical quant study, UMA ledger, b12x/NVMe/expert_budget benchmarks, GB10 quirks
docs/SPEED_SHOWCASE.md          Visual real-silicon speed showcase & copy-pasteable v0.4.0 examples
docs/MULTI_PAIR_CLUSTER.md      3-layer multi-pair Spark cache reuse, transfer physics & router topologies
CHANGELOG.md                    Verified v0.1.0 -> v0.4.1 silicon release history & 14h soak summary
csrc/                           sm_121a CUDA & C++17 io_uring kernels (expert_budget_kernel, kv_nvme_store,
                                engram_lru_cache, b12x_gb10_opt.patch, fused_hadamard_mxfp8, trellismx_viterbi, DS41EPK2)
patches/                        -1214 encoding patch + 16-hook vLLM/spark-ds41f/b12x runtime stack & F5 L2/L3 sync
tools/                          ring_download.py, collect_hessians.py, quantize_trellismx.py, pack_expert_store.py
scripts/                        benchmark_1214.py, eval_realworld_scenarios.py, spark_probe.py, step_breakdown.py,
                                spark_tune.py, prefix_router.py, expert_budget_autoshed.py, ci-validate.sh
evals/, tests/, results/        Quality/NIAH/DSML gate, offline/GPU test suites, raw JSON/MD proof artifacts
docker/Dockerfile.v05           Reproducible v0.5.0 spark-ds41f-1221 + DirectMesh + b12x + PyAV + 4 .so container build
```

## License & Credits

Operational scripts, `csrc/trellismx_viterbi.{h,cu,cpp}`, and documentation are under the **MIT License** ([`LICENSE`](LICENSE)). Custom `sm_121a` kernels under `csrc/` (`SPDX-License-Identifier: Apache-2.0`) and engine patches under `patches/` & `docker/` are under **Apache-2.0**. Full attribution to `local-inference-lab/flashinfer` (`b12x`), `christopherowen/spark-ds41f` & `sparknet`, MiaAI-Lab, Keys (`drowzeys`), vLLM, TileLang, ExLlamaV3, SGLang, and DeepSeek-AI in [`CREDITS.md`](CREDITS.md).
