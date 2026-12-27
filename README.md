<h1 align="center">DeepSeek-V4.1-Flash-1214 on 2× NVIDIA DGX Spark (GB10 / SM121a · TP=2)</h1>

<p align="center">
  <b>English</b> · <a href="README_CN.md">简体中文</a>
  <br><br>
  <img src="https://img.shields.io/badge/Release-v0.8.0%20%2B%2043L%20LDLQ-0A66C2?style=for-the-badge" alt="v0.8.0 + 43L LDLQ" />
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20NVIDIA%20DGX%20Spark%20(GB10%20%2F%20SM121a)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="2x NVIDIA DGX Spark GB10 SM121a" />
  <img src="https://img.shields.io/badge/Prefill-7%2C368%E2%80%937%2C426%20tok%2Fs%20(%2B92%25)-D9534F?style=for-the-badge" alt="7,368-7,426 tok/s Prefill (+92%)" />
  <img src="https://img.shields.io/badge/Decode%208K%20c%3D10-420.4%20tok%2Fs%20(%2B22.2%25%20Lossless)-8A2BE2?style=for-the-badge" alt="420.4 tok/s 8K c=10 Decode" />
  <img src="https://img.shields.io/badge/Multimodal-512K%20%2B%20Vision%20%2B%20PyAV%20Video-2F6F4E?style=for-the-badge" alt="512K + Vision + PyAV Video" />
</p>

Serve **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (763.2B total: 552B MoE CED + 196.6B Engram + 14.2B DSpark MTP + native ViT/Aligner) across **two NVIDIA DGX Sparks** (GB10 `sm_121a`, 2 × 121.69 GiB usable UMA, dual-rail 200GbE ConnectX-7 RoCEv2 or routed TCP-Ring, `TP=2`) — or scale horizontally across **`N` Spark pairs** with **3-Layer Multi-Pair Cache Reuse** — through an OpenAI-compatible API at **full 512K context** and **multimodal text + image + PyAV video**.

- **`v0.8.0` (`+ v0.7.1`) 32H Unified `SMLA32` + `.cs` Streaming `FC2_CS` + 48-CTA L2-Ring `INDEX_STRIP_V2` + Persistent `MHC_PERSIST` (`420.4 tok/s` `8K c=10` `+22.2%` / `+951 MiB` Safer UMA / `780.6 MiB/s` `2.0×` `kvpeer_v080` / P0 `#528` `SLRU=1` `10/10` `0.000000`):** Silicon-qualified 4-layer `:v0.8.0` overlay (`docker/Dockerfile.v080`, `sha256:89944176`, `13/13` silicon gates GREEN, `30` runtime hooks `on=22, idle=9, off=0, fallbacks=0`, 100% prompt-agnostic & 0-ULP lossless, [`RESULTS-V0.8.0.md`](results/RESULTS-V0.8.0.md)):
  - **P0 `#528` Packed-Engram `264-v1` Scale Fix (`SPARK_ENGRAM_SLRU=1` `10/10` `0.000000`) & `+951 / +466 MiB` Reclaimed Dual-Node UMA:** Restores exact `96 B` UE8M0 scales per `ds41_engram_cache_create_v2` SLRU slot (`PLE_SLRU_PACKED_SCALES_V080` + `SPARK_V071_SLRU_EXACT_BUDGET=1`), achieving **`10/10` `0.000000` bit-exact `aba10`** vs `SLRU=0` and **`100/100` `0.000000` greedy + SHA-256 parity**. `SPARK_V080_INDEX_STRIP_V2=1` (48-CTA cooperative L2-ring strip scorer + 128T radix + L20 saved-score zero-rescore, `L20 6/6 exact 0.0`) reclaims **`+950.7 / +465.5 MiB` idle UMA (`4,001 / 5,107 MiB` pre-qual, `3,704 / 4,792 MiB` post-qual = `2.4×–3.1×` `1,536 MiB` floor)** while maintaining **`7,255–7,368 tok/s`** cold prefill (`K3 FC2_CS=1` isolated peak **`7,422 / 7,426 tok/s`** at `109K / 180K`) and **`324.8K` NIAH `45.00 s` (`7,218 tok/s`) → `0.874 s` (`371,606 tok/s`, `99.95%` hit)**!
  - **`420.4 tok/s` (`+22.2%`) `8K c=10` & `338.3 tok/s` (`+10.3%`) `100K c=10` Lossless Decode + `135.0 ms` Max Mixed ITL:** Combining `SPARK_V080_SMLA32=1` (32-head unified TP=2 sparse MLA eliminating 2×-KV-dequantizing 16H `extend_compact`), `SPARK_V080_FC2_CS=1` (`.cs` streaming MoE FC2 stores avoiding 24 MiB L2 thrash), and `SPARK_V080_MHC_PERSIST=1` lifts locked-clock `2418 MHz` `8K` decode across the entire curve (`c=1` **`86.3 tok/s` `+6.2%`** `49.7 ms`, `c=4` **`234.3 tok/s` `+6.4%`**, `c=8` **`350.9 tok/s` `+10.9%`** `85.9 ms` `-10.2%` step, **`c=10` `420.4 tok/s` `+22.2%`** `95.8 ms` `-10.0%` step), lifts `100K` `c=4` **`+12.0%` (`214.3 tok/s`)** & `c=10` **`+10.3%` (`338.3 tok/s`)**, and bounds mixed `c=4 + 110K` decode to **`ITL p50/p95/p99/max = 109.5/125.3/129.6/135.0 ms`**.
  - **Structural `COPY_V3` + `RECALL_SLRU` (`+18.3%`), Zero-Starvation `PRIORITY_FAIRNESS`, `780.6 MiB/s` (`2.0×`) `kvpeer_v080` & 3-Tier `NVME_QOS`:** `SPARK_V080_COPY_V3=1` + `SPARK_V080_RECALL_SLRU=1` (with fail-closed authenticated tenant isolation `SPARK_RECALL_SINGLE_TENANT=0` default) lift `copy_v3` **`202.8 → 240.0 tok/s` (`+18.3%`, `241.0` iso, `Y=21.39`)** & `Long-Copy` **`274.5 tok/s`**; `SPARK_V071_PRIORITY_FAIRNESS=1` turns `priority_flood` from Arm 0 FAIL into **`5/5` preemption PASS** (`fg <= 1.00 s` even under a `0 ms`-gap `-10` flood, `<5%` ctrl max `0.311 s`); `scripts/kvpeer_v080.py` (`SPARK_V080_KVPEER_V2=1`, `SPARK_V080_NVME_QOS=1`) streams 4-stripe ARM64 `crc32c` `SKVB` blocks at **`780.6 MiB/s` (`2.00×` `v0.7.0`)** inside `--memory 64m` at **`RssAnon = 24.45 MiB`** with `QD 16 → 2 → 16` Tier-2 write pacing & dead-PID lease reclaim (`SPARK_V071_PREFIX_ROUTER=1` + `SPARK_V071_UMA_TIER_GUARD=1` PASS).

- **`v0.7.0` DirectMesh `WQA_MESH` (`-6.6%..-10.0%` Step / `343.9 tok/s` `8K c=10`) + `P0-Bubble` (`7,364 tok/s` `100/100` `0.000000`) + Cacheable `MTP_FRM` (`+540 MiB/rank`) + `524K` `CopyDrafter` + `391.3 MiB/s` Streaming `kvpeer_v070`:** Silicon-qualified 3-layer `:v0.7.0` overlay (`docker/Dockerfile.v070`, `sha256:4e013212`, `27` runtime hooks, `on=21, idle=7, off=0, fallbacks=0`, [`RESULTS-V0.7.0.md`](results/RESULTS-V0.7.0.md)):
  - **DirectMesh `fused_wqa_wkv` Decode (`SPARK_V070_WQA_MESH=1`) & `P0-Bubble` Elimination (`L2_ONCE=1`, `PREFILL_POOL=1`, `COPY_ELISION=1`, `RP2_HIST=1`, `OUTPUT_SLICE=1`):** Pre-freeze dual-stage `fused_wqa_wkv` cuts decode step time **`-3.7 to -8.6 ms/step` (`-6.6%..-10.0%`)** across all 43 layers (`8K` `c=1` **`51.42 ms`**, `c=2` **`135.2 tok/s`** `-10.0%` step, `c=4` **`220.2 tok/s` `+10.0%`**, `c=8` **`316.5 tok/s`**, `c=10` **`343.9 tok/s` `+6.7%`** `-7.5%` step; `bench_v05` `c=8` **`+9.1%`** `155.2 → 169.25 tok/s`, `p99 131.3 → 118.5 ms`; `100K` `c=1` **`51.88 ms`** / `c=10` **`306.6 tok/s`**). Span-aware non-overlapping `DirectMesh` general/AG ring leases + once-per-context persisting L2 lift cold prefill to **`6,371` (`13K`, `+19.4%` vs `:v0.6.1`) → `7,247` (`52K`) → `7,364` (`104K`, `+14.1%`) → `7,337` (`208K`) → `7,238` (`368K`) → `7,144 tok/s` (`473K`)**, lift mixed `c=4` + `107K` cold PF to **`4,883 tok/s` (`+15.7%` vs `:v0.6.1`) + `23.12 tok/s/req` (`+48.7%`)** (`p95 126.5 ms`, `-38.7%`), and achieve **`100/100` greedy bit-exact parity (`max_lp0_diff = 0.000000`)** + **`6/6` exact Layer-20 interleaved pause/resume**!
  - **Cacheable `DISPLAY_FRM` MTP Carveout (`+540 MiB/rank`), Engram TP=2 Right-Sizing (`+59.4 MiB/rank`) & Opt-In `-573 MiB/rank` UMA-Savers:** Relocates `mtp.0..2` `w2_trellis` into unused `DISPLAY_FRM` (`SPARK_V070_MTP_FRM=1` + mandatory **`SPARK_V070_MTP_FRM_CACHEABLE=1`**, `1,889.3 MiB/rank` across 7 buffers, `0` orphans, beating baseline by `+2.3%..+13.1%` vs `CACHEABLE=0`'s `-13.6%` uncached penalty) + `ENGRAM_RIGHTSIZE=1` (`PAR_QD=64`), plus qualified opt-in UMA-Saver strips `SPARK_V070_INDEX_STRIP=1` (`-184 MiB/rank`, `+930 MiB` `501K` worker UMA) and `SPARK_V070_FC2_STRIP=1` (`-389 MiB/rank`).
  - **Full `524K` `CopyDrafter`, `391.3 MiB/s` Streaming `kvpeer_v070.py`, Priority Multimodal Eviction Fix & `1,931+`-Req Real-Production Replay:** `SPARK_V070_COPY_524K=1` boosts `80.5K` mid-window copy **`+3.1%` (`272.65 tok/s`, `A_ver 99.43%`)** and sustains **`273.23 tok/s` (`Y=27.78`)** `100K` tokens back inside `147.8K`; `kvpeer_v070.py` streams 256-key `SKVB` `/fetch-batch` at **`391.3 MiB/s`** (**`20.45 MiB` `RssAnon`** inside `--memory 64m`, `0` OOM); fixes upstream `vLLM` `PRIORITY` + multimodal encoder-eviction `UnboundLocalError` + 3 sibling preemption bugs (`scheduler.py` / `mixin.py`), passing a **6-phase real-production replay (`118/118` multi-turn sessions up to `238.9K` ctx, `44` images, `600 s` `c=10` priority soak, `28/28` TCP `RST` mid-stream aborts w/ `0.0%` leaked KV, `1,606.4 / 3,253.6 MiB` worst-case free UMA, `0` NaN/errors across `1,931+` reqs)** ([`bench-v0.7.0-final.json`](results/bench-v0.7.0-final.json), [`quality-gates-v0.7.0.json`](results/quality-gates-v0.7.0.json)).

- **`v0.6.2` `ExchangeLease` Race-Free `BandedSP`+`PrepackSP` (`7,240–7,320 tok/s` `100/100` Bit-Exact) + Native Priority Preemption (`-65%` Warm-87K TTFT) + `+40.1%` Mixed Decode + `<19 MiB` `mmap` `kvpeer` + `0 ms` Binary Recall (`+908 MiB` Safer UMA):** Silicon-qualified 2-layer `:v0.6.2` overlay (`docker/Dockerfile.v062`, `23` runtime hooks, `off=0, fallbacks=0`, [`RESULTS-V0.6.2.md`](results/RESULTS-V0.6.2.md)):
  - **100/100 Bit-Exact `7,240–7,320 tok/s` Cold Prefill (`13K` → `464K`):** CUDA-event-fenced `ExchangeLease` + disjoint `DirectMesh` sub-arena `BandedSP` + decoupled `PrepackSP` + Layer-20 `_PausedCandidateSnapshot` (`patches/v061_upstream/`) deliver **`6,217–6,363 tok/s`** at `13K` (`+16.6%..+19.3%` vs `:v0.6.1`), **`7,240–7,320 tok/s`** at `103K–109K` (`+12.2%..+13.4%`), **`7,244 / 7,181 tok/s`** at `180K / 361K`, and **`463.8K` Cold NIAH in `66.76 s` (`6,948 tok/s`) → Hot RAM APC `1.082 s` (`428.6K tok/s`, `99.95%` hit, `PASS`)** with **`0` greedy mismatches (`max_lp0_diff = 0.00000`)** and **`6/6` exact Layer-20 interleaved pause/resume**!
  - **Native Integer Priority Preemption & `+40.1%` Mixed-Load Decode:** Fixes vLLM RAM prefix blindness (`self.connector is None`) and adds `-10/0/+5/+10` segment & boundary-straddling preemption (`scheduler_priority_hook.py`) + split-lane `api_gateway_v062.py`, cutting `-10` router TTFT **`1.542 → 0.770 s` (`-50.0%`, `3/3 <1.0s`)**, warm `87K` chat TTFT behind active `30K` compaction **`7.176 → 2.529 s` (`-64.8%`, `3/3 <3.0s`)**, and `8,192`-straddling tails **`7.98 → 1.75–2.02 s` (`-75%..-78%`)**; 2-tier dynamic chunking (`8192/4096/2048`) lifts concurrent `c=4` decode during `110K` cold prefill **`+40.1%` (`15.55 → 21.79 tok/s/req`)** and cuts `p95` ITL **`-35.0%` (`206.2 → 134.1 ms`)**!
  - **`<19 MiB` Zero-Dict `kvpeer_v062.py`, `DS41QHB2` `0 ms`-Stall Binary Recall & `+908 MiB` Rank-0 UMA Floor:** `mmap` `DS41KVI1` peer sidecar indexes `260K` blocks in **`18.16 MiB` `RssAnon`** (passes `--memory 48m` cgroup 300-conn burst at `15.26 MiB`, `0` OOMs); `DS41QHB2` binary recall serves `2,000/2,000` cross-process hits in **`0.149 ms` p50 (`0.00 ms` main-thread stall, `0.461 MiB` snapshot)**; 16-bucket `[1..60]` CUDA graphs + PEP-562 lazy autoload (`-17.3 MiB`/proc) + `OMP_NUM_THREADS=1` + `SPARK_LM_HEAD_FP8=0` (0-ULP BF16) raise Rank-0 worst-case free UMA from `1,084.7 MiB` (`:v0.6.1`) to **`1,777.3–3,859.6 MiB`** (`0` `memguard` trips, `0` reboots, [`bench-v0.6.2-armG-final.json`](results/bench-v0.6.2-armG-final.json), [`quality-gates-v0.6.2.json`](results/quality-gates-v0.6.2.json)).

- **`v0.6.0` Zero-Copy P8 DirectMesh RoCE + Banded SP + Register Prepack + Dynamic Mixed-Prefill (`+83.3%` Prefill / `206.9 tok/s` `c=10` / `7,003 tok/s` @ `396K`, 100% Lossless):** Custom `sm_121a` CUDA kernels fusing `b12x` P8 directly into SparkNet DirectMesh RoCE (`p8_direct_roce.py`, Blackwell PDL, 0-ULP), 10-band overlapped SP reduction (`SPARK_TRELLISMX_BANDED_SP=1`), zero-copy SP-MXFP8 → P8 register prepack (`p8_prepack_input.py`, `-3.20 GB` DRAM / `8192`-tok chunk, `0.415 ms`, **0-ULP bit-exact**), `ADAPTIVE_VERIFICATION_C1_SCALE=1.09375`, dynamic mixed-batch chunking (`SPARK_DYNAMIC_MIXED_PREFILL=1`, `PREFILL_LAYER_SEGMENTS_MIN_TOKENS=2048`), short-context Lightning Indexer bypass, and `CopyFirst` DSpark skip ([`RESULTS-V0.6.0.md`](results/RESULTS-V0.6.0.md)):
  - **Broke `7,000+ tok/s` Cold Prefill Across `106K`–`396K`:** **`6,242 tok/s`** at `14K` (`+20.3%` vs `v0.5.0`), **`7,044–7,069 tok/s`** at `106K` (**`14.94 s`**!), **`7,040 tok/s`** at `211K` (**`29.998 s`**, `+83.3%` vs `v0.4.3`), and **`395.7K` Cold NIAH in `56.50 s` (`7,003.1 tok/s`) → Hot RAM APC `0.985 s` (`401.8K tok/s`, `99.96%` hit, `PASS`)**!
  - **Broke `200+ tok/s` Lossless `c=10` & `+49%` Mixed-Load Decode:** `c=1` **`64.5 tok/s`** (`+12.4%` vs `v0.5.0`, Long-Copy **`260.5–298.9 tok/s`**), `c=4` **`121.4 tok/s`** (`+7.4%`), **`c=10` `196.9–206.9 tok/s`** (`+8.6%..+14.2%` vs `v0.5.0`, `+23.1%` vs `v0.4.3`); under `c=4` decode + `110K` cold prefill, lifts prefill to **`4,750 tok/s`** (`+8.7%`) while boosting concurrent decode **`+49%` (`11.85 → 17.66 tok/s/req`)** and cutting median ITL **`-29.8%` (`198.8 → 139.4 ms`)**!
  - **Flattened 1-Layer Production Image & 5/5 Live Quality Gates:** Ships as a **1-layer `26.88 GB` NGC 26.07 CUDA 13.3** image (`+1.22 GiB` safer UMA and `+2.6%–8.0%` faster than upstream `cu135-nightly`), holding **`741,566` RAM KV tokens (`1.41×` 524K)** with **`3.57 / 4.58 GiB` live free UMA** post-396K NIAH and **5/5 live gates PASS** (`Long-Copy`, Parallel `Tool/DSML`, `0.327 s` 3-Image Vision, `0.677 s` PyAV `libx264` MP4, `396K` Cold+Hot NIAH, `/v1/spark/status` `on=17, off=0, fallbacks=0`, [`quality-gates-v0.6.0.json`](results/quality-gates-v0.6.0.json)).
- **`v0.5.0` Engine Rebase (`spark-ds41f-1221` + DirectMesh Zero-SM RoCE + `AB_FFN` + Layer-Boundary Preemption):** Rebased 43-layer RAM-resident `b12x` TrellisMX P8 onto TileLang `v0.1.16` + `sparknet v0.9.4` (`VLLM_DISABLE_PYNCCL=1`), `AB_FFN` overlapped Half-A/Half-B SP prefill, `display_carveout_weights` (`+1.35 GiB/rank` reclaimed UMA), `draft_quantization`, `ced.prefix_extend(128)`, and layer-boundary prefill preemption (`[2..38]`, [`RESULTS-V0.5.0.md`](results/RESULTS-V0.5.0.md)).
- **Quality (`ZERO` Expert Pruning Default):** Full 40L backbone + 3L MTP **`3.0389 bpw` Uniform `TrellisMX K=3` + 43-Layer Real-Hessian Block-32/16 LDLQ** (`9/9` unseen held-out layer wins: **`-12.2%` backbone / `-27.5%` MTP MSE** vs isotropic; **`+1.14 dB` avg / `+5.67 dB` on `L18..22`** over `1017` EXL3), **100% native FP8/BF16 Attention, Indexer, Shared Experts, Dense, and online MXFP8 `lm_head`** (`SPARK_EXPERT_BUDGET=0` lossless default, optional live zero-reboot `p=0.95/0.90` CUDA-graph kernel).
- **Zero-Host-Sync Speculative Stack (`v0.4.0–v0.4.2`):** `b12x` P8 Gen-2 48-SM patch (`+8%–25.3%`) + online MXFP8 `lm_head` (`-315 MiB/rank`, `-12.1%` step latency) + `aux_stream` shared-expert overlap + **bit-exact `eager_shared` in-place prefill alias** (`-20.4 ms/40L`, `-40 MiB`) + **lossless device-side `DeadRows` (`ROW_COST=0.08, c1_scale=2.8, tau=0.20`, `60/60` GB10 safety pass, spec acceptance `52.4% → 65.2%`, up to `+24.6%` decode & `182.4 tok/s` at `c=10`, [`RESULTS-V0.4.2-OPT.md`](results/RESULTS-V0.4.2-OPT.md))** + Sparse `CopyDrafter=31` (**`210.7` `c=1` / `395.0 tok/s` `c=10`**) + **Zero-Sync Cross-Session Recall & 4-Level `qhash`** (**`287.85 tok/s` `2.85×` bit-exact JSON**, **`160.91 tok/s` `1.82×` Python**, **`T=0.7` lossless 27-tok bursts**, plus `./start.sh seed-recall` / `POST /v1/recall/seed` & prompt auto-indexing).
- **512K Context, Instant NVMe KV & Multi-Pair Fleet Scaling:** Zero-dep `io_uring` `O_DIRECT` **64 GiB Persistent NVMe KV Ring** + `POST /v1/kv/prewarm` (**`1.023 s` post-prewarm 500K TTFT = `135.4×` faster than cold**), plus **3-Layer Multi-Pair Cache Reuse** (`./start.sh router` prefix-affinity SSE router + L3 shared/peer `SKVB` KV block fetch + multi-replica `qhash` sync).
- **Multimodal Vision + PyAV Video (`ENABLE_VISION=1`):** Production-verified at full **`524,288`** context with `SLRU=64 MiB` and Off-Node `--memory 8g` APIServer (`0.557 s` 3-image, `0.477 s` PyAV `libx264` MP4, **`14/14` quick eval + `3/3` vision PASS**).
- **One-Command Ops, Soak Tests & F4 Engineering Tooling:** Production-soaked **`14h` (`2,580` reqs, `12.77M` in / `879K` out, `0` errors/OOM/`memguard`, `74.9%` RAM APC, `76.4%` NVMe KV hits, `69.6%` ticks `pos>=5`, `SLRU=64M` cutting NVMe IOPS `4,459 → 1,674`)** plus a **10-min `c=10/12` multimodal long-context soak (`129/129` OK, `1.89M` in / `14.7K` avg, `0` preemptions/OOM, Head min `1,278 MiB`, full 3-tier `autoshed` `1.0→0.95→0.90→1.0`, [`RESULTS-V0.4.1-SOAK-10M.md`](results/RESULTS-V0.4.1-SOAK-10M.md))**. `./start.sh` handles `doctor`, `download`, `quantize`, `serve` (`--memory 112g`, `100m×3` log rotation, host `memguard`), `probe`, `attach` (cross-node `GET /v1/spark/status` heartbeat), `autoshed` (hysteresis queue-relief daemon), `breakdown`, `tune`, `router`, `eval`, `bench`, and `realworld`.

---

## `v0.6.0` vs `v0.5.0` vs `v0.4.3` Locked-Clock Showcase (`ENABLE_VISION=1`, `c <= 10`, `512K`)

```text
Cold 211K Prefill (Full Clk) │ v0.4.3 3,841 (56.5s) ████████████████████       vs  v0.5.0 6,677 (32.1s) ███████████████████████████████████    vs  v0.6.0 7,040 tok/s (29.99s!) ████████████████████████████████████████ (+83.3%)
396K Cold -> Hot APC NIAH    │ Cold 56.50s (7,003 tok/s!) ████████████████████ vs  Hot RAM APC 0.985s (401.8K tok/s!) ▏ (57.4×, 99.96% hit, PASS)
Free-Text Decode c=10 (agg)  │ v0.4.3 168.1 █████████████████████████████      vs  v0.5.0 181.2 ████████████████████████████████               vs  v0.6.0 206.9 tok/s (196.9–206.9) ████████████████████████████████████████ (+23.1%)
Mixed c=4 Dec + 110K Prefill │ v0.5.0 Dec 11.9/req (p50 198.8ms) █████████████ vs  v0.6.0 Dec 17.7/req (+49%!, p50 139.4ms -30%) + PF 4,750 tok/s ████████████████████████████████████████
Long-Copy (CopyFirst+CD=31)  │ c=1 260.5–298.9 tok/s █████████████████████████ │   c=10 Code-Edit agg 395.0 tok/s ████████████████████████████████████████ (97.6% acc)
500K Cold-Restart NVMe KV    │ Cold 138.56s ██████████████████████████████████ vs  NVMe Prewarm 1.02s ▏ (135.4×)
Zero-Sync qhash (T=0)        │ JSON COPY=0 101.1 tok/s ██████████████          vs  qhash 287.85 tok/s ████████████████████████████████████████ (2.85× bit-exact)
```

| Workload (Locked Full Clock, `ENABLE_VISION=1`) | `v0.4.3` (`M=4096, KV=0.80G`) | `v0.5.0` (`M=8320, KV=1.20G`) | **`v0.6.0` Default (`M=8320, KV=1.20G`)** | **Delta (`v0.6.0` vs `v0.5.0` / `v0.4.3`)** |
|---|---:|---:|---:|---:|
| **Cold Prefill `14K` / `54K`** (`cached=0`) | `3,619` / `3,873 tok/s` | `5,187` / `6,550 tok/s` | **`6,242` / `6,931–6,939 tok/s`** | **`+20.3%` / `+5.8%`** (`+72.5%` / `+79%`) |
| **Cold Prefill `106K` / `211K`** (`cached=0`) | `3,883` (`28.0s`) / `3,841` (`56.5s`) | `6,703` (`16.0s`) / `6,677` (`32.1s`) | **`7,044–7,069` (`14.9s`) / `7,040 tok/s` (`30.0s`)** | **`+5.5%` / `+5.4%`** (**`+82%` / `+83.3%`**) |
| **Cold `396K` → Hot APC NIAH** | `~3,604` (`~110s`) | `6,476` (`61.2s`) → `1.06s` | **`7,003 tok/s` (`56.5s`) → `0.985s` (`401.8K`)** | **`+8.1%` cold · sub-1s hot** · `PASS` ([`quality-gates-v0.6.0.json`](results/quality-gates-v0.6.0.json)) |
| **Free-Text Decode `c=1` / `c=4`** (`out=160`) | `59.2` / `111.6 agg` | `57.4` / `113.0 agg` | **`59.6–64.5` / `118.6–121.4 agg`** (`p99 87.8ms`) | **`+12.4%` / `+7.4%`** |
| **Free-Text Decode `c=8` / `c=10`** (`out=160`) | `150.9` / `168.1 agg` (`p99 249ms`) | `175.7` / `181.2 agg` (`p99 141ms`) | **`173.7–178.9` / `196.9–206.9 tok/s`** (`22.2–23.1/req`) | **`+14.2%` `c=10`** (**`+23.1%` vs `v0.4.3`!**) |
| **Mixed `c=4` Dec + Cold `110K` PF** (`PF \| Dec/req \| p50`) | `3,094` \| — \| `p99 406ms` | `4,370` \| `11.85` \| `198.8 ms` | **`4,628–4,750`** \| **`16.8–17.7/req`** \| **`139.4–140.8 ms`** | **PF `+8.7%` \| Dec `+49%` \| p50 `-30%`** |
| **RAM KV & Post-396K Free UMA (Head/Worker)** | `579.2K` · `2.14 / 3.29 GiB` | `741.6K` · `3.63 / 4.87 GiB` | **`741.6K` (`1.41×`) · `3.57 / 4.58 GiB`** | **1-Layer Image · `5/5` Gates PASS** |

*(Full `v0.7.0` 14-slice promotion table, `WQA_MESH=1` `8K`/`100K` decode, `COPY_524K=1` `148K` mid-window & `391.3 MiB/s` `kvpeer_v070` proofs live in [`results/RESULTS-V0.7.0.md`](results/RESULTS-V0.7.0.md); `v0.6.2` `ExchangeLease` bit-exact ladder, priority preemption, `<19 MiB` `kvpeer_v062` & `DS41QHB2` proofs live in [`results/RESULTS-V0.6.2.md`](results/RESULTS-V0.6.2.md); `v0.6.0` Phase 0–2C A/B tables live in [`results/RESULTS-V0.6.0.md`](results/RESULTS-V0.6.0.md); copy-pasteable `curl` & CLI recipes live in [`docs/SPEED_SHOWCASE.md`](docs/SPEED_SHOWCASE.md).)*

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
# Multimodal 524K serving (conservative 0-ULP repo defaults: priority scheduler, 16-bucket CG [1..60], OMP=1, memguard/admission=1536 MiB)
ENABLE_VISION=1 ./start.sh serve

# Silicon-qualified v0.8.0 Winning production preset (420.4 tok/s 8K c=10 +22.2% + 7,368 tok/s PF + +951/+466 MiB UMA + 780.6 MiB/s kvpeer_v080; see results/RESULTS-V0.8.0.md)
IMAGE=deepseek-v41-1214-spark:v0.8.0 ENABLE_VISION=1 SPARK_ENGRAM_SLRU=1 \
  SPARK_TRELLISMX_BANDED_SP=1 SPARK_TRELLISMX_PREPACK_SP=1 \
  SPARK_COPY_FIRST_PARTIAL=1 SPARK_COPY_DRAFTER_DUAL_WINDOW=1 SPARK_SCHEDULER_POLICY=priority \
  MEMGUARD_MIN_AVAIL_MIB=1536 SPARK_UMA_ADMISSION_FLOOR_MIB=1536 \
  SPARK_V070_L2_ONCE=1 SPARK_V070_L2_PERSIST_MB=12 SPARK_V070_PREFILL_POOL=1 SPARK_V070_COPY_ELISION=1 \
  SPARK_V070_MTP_FRM=1 SPARK_V070_MTP_FRM_CACHEABLE=1 \
  SPARK_V070_ENGRAM_RIGHTSIZE=1 SPARK_V070_ENGRAM_PAR_QD=64 \
  SPARK_V070_OUTPUT_SLICE=1 SPARK_V070_RP2_HIST=1 \
  SPARK_V070_WQA_MESH=1 SPARK_V070_COPY_524K=1 SPARK_V070_KVPEER_STREAM=1 \
  SPARK_V071_EAGER_DIAG=1 SPARK_V071_PREFIX_ROUTER=1 SPARK_V071_SLRU_EXACT_BUDGET=1 \
  SPARK_V071_UMA_TIER_GUARD=1 SPARK_V071_PRIORITY_FAIRNESS=1 \
  SPARK_V080_MHC_PERSIST=1 SPARK_V080_INDEX_STRIP_V2=1 SPARK_V080_FC2_CS=1 SPARK_V080_SMLA32=1 \
  SPARK_V080_COPY_V3=1 SPARK_V080_RECALL_SLRU=1 SPARK_V080_KVPEER_V2=1 SPARK_V080_NVME_QOS=1 \
  SPARK_RECALL_SINGLE_TENANT=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,garbage_collection_threshold:0.5 ./start.sh serve

# High-margin UMA-Saver variant (+389..+573 MiB/rank extra free UMA via FC2_STRIP + INDEX_STRIP; pair with SPARK_UMA_ADMISSION_FLOOR_MIB=2048)
#   Append: SPARK_V070_INDEX_STRIP=1 SPARK_V070_FC2_STRIP=1 SPARK_UMA_ADMISSION_FLOOR_MIB=2048

# Low-latency mixed-load preset (cuts mixed c=4 + 110K prefill decode p99 ITL to 183.3 ms, 4.66/5.49 GiB free UMA)
ENABLE_VISION=1 KV_CACHE_GIB=0.80 MAX_NUM_BATCHED_TOKENS=4224 LONG_PREFILL_TOKEN_THRESHOLD=4096 \
  SPARK_TRELLISMX_AB_FFN=0 ./start.sh serve

./start.sh probe                 # zero-GPU static pre-flight check (27 runtime hooks, native libs, upstream AST)
./start.sh attach                # live runtime hook ledger via GET /v1/spark/status or SPARK_ATTACH_DIR
./start.sh seed-recall --paths . # seed hot repo files, tool schemas, or prompt/output pairs into DS41QHB2 binary recall
./start.sh breakdown <traces>    # multi-rank Chrome trace decode-step & critical-path RoCE skew analyzer
./start.sh tune --mode plan      # business-workload ablation tuner (plan|run|report|auto -> best.env)
./start.sh router                # Layer 1 multi-pair prefix-affinity + bounded-load SSE router (pair with scripts/kvpeer_v070.py & api_gateway_v062.py)
./start.sh autoshed              # hysteresis queue-relief expert_budget daemon (lossless when idle)
DRY_RUN=1 ./start.sh serve && bash scripts/ci-validate.sh   # CPU-only CI validation on macOS or Linux
```

---

## Main Settings (`.env.example`)

| Setting | Default | Purpose |
|---|---|---|
| `PROFILE` | `ram-3.04bpw` | `ram-3.04bpw` (40L Uniform TrellisMX + 3L DSpark, `M=8320, LPTT=8192, KV=1.20G`) \| `ram-3.14bpw` \| `native-4.25bpw` |
| `ENABLE_DIRECT_MESH` / `SPARK_TRELLISMX_AB_FFN` | `1` / `1` | `sparknet v0.9.4` Zero-SM DirectMesh RoCE (`VLLM_DISABLE_PYNCCL=1`) + `AB_FFN` overlapped SP prefill |
| `SPARK_TRELLISMX_DIRECT_ROCE` / `BANDED_SP` / `PREPACK_SP` | `1` / `0` / `0` | **`v0.6.2`:** Zero-copy P8 → DirectMesh PDL (`0`-ULP); opt-in `ExchangeLease` 10-band SP + decoupled register prepack (`1`/`1` in qualified Arm G → `7,240–7,320 tok/s`, `100/100` bit-exact) |
| `SPARK_DYNAMIC_MIXED_PREFILL` / `SHORT_INDEXER_SKIP` / `COPY_FIRST` | `1` / `1` / `1` | **`v0.6.2`:** 2-tier `8192/4096/2048` mixed chunking (`+40.1%` mixed dec, `-35%` p95 ITL), short indexer skip, CopyFirst + opt-in `PARTIAL` & `COPY_DRAFTER_DUAL_WINDOW` (`[0..16,384)` head index) |
| `SPARK_SCHEDULER_POLICY` / `PRIORITY_AGING_S` / `UMA_ADMISSION_FLOOR_MIB` | `priority` / `30` / `1536` | **`v0.7.0`:** Native `-10/0/+5/+10` priority preemption + RAM prefix-blindness fix + allocation-aware UMA admission guard (`1536` max-speed default; `2048` with `FC2_STRIP`/`INDEX_STRIP`) + `OMP_NUM_THREADS=1` |
| `SPARK_V070_WQA_MESH` / `L2_ONCE` / `PREFILL_POOL` / `COPY_ELISION` | `0` (`1` in `v0.7.0` preset) | **`v0.7.0`:** DirectMesh `fused_wqa_wkv` decode (`-6.6%..-10.0%` step, `343.9 tok/s` `8K c=10`) + once-per-context L2 + leased prefill pool + span-aware `DirectMesh` copy elision (`7,364 tok/s`, `100/100 0.000000`) |
| `SPARK_V070_MTP_FRM` / `MTP_FRM_CACHEABLE` / `ENGRAM_RIGHTSIZE` | `0` / `0` / `0` (`1`/`1`/`1` preset) | **`v0.7.0`:** `+540 MiB/rank` cacheable `DISPLAY_FRM` MTP carveout (**always pair `MTP_FRM=1` with `MTP_FRM_CACHEABLE=1`**) + `+59.4 MiB/rank` Engram right-sizing (`ENGRAM_PAR_QD=64`); opt-in `INDEX_STRIP` (`-184 MiB`) & `FC2_STRIP` (`-389 MiB`) |
| `SPARK_V070_COPY_524K` / `KVPEER_STREAM` / `RP2_HIST` / `OUTPUT_SLICE` | `0` (`1` in `v0.7.0+` preset) | **`v0.7.0`:** Full `524K` 18-bit stride-2 `CopyDrafter` (`273.2 tok/s` `100K` back), `391.3 MiB/s` C++ streaming `kvpeer_v070.py` (`20.45 MiB` `RssAnon`), O(1) RP2 histogram & live-row `AsyncOutput` slicing |
| `SPARK_V071_PRIORITY_FAIRNESS` / `PREFIX_ROUTER` / `UMA_TIER_GUARD` / `SLRU_EXACT_BUDGET` / `EAGER_DIAG` | `0` (`1` in `v0.8.0` preset) | **`v0.7.1` Wave 1 (`5/5` promoted):** Zero-starvation `-10/0/+10` priority fairness (`fg <= 1.00 s` under `0 ms` flood), LPM TTFT-min + dual-node UMA router, transactional UMA tier guard, exact SLRU budget accounting |
| `SPARK_V080_SMLA32` / `FC2_CS` / `INDEX_STRIP_V2` / `MHC_PERSIST` | `0` (`1` in `v0.8.0` preset) | **`v0.8.0` Wave 2 Kernels:** 32H unified sparse MLA + `.cs` streaming MoE FC2 + 48-CTA L2-ring indexer v2 + persistent `mhc` (**`420.4 tok/s` `8K c=10` `+22.2%`, `338.3 tok/s` `100K c=10` `+10.3%`, `+951/+466 MiB` UMA**, [`RESULTS-V0.8.0.md`](results/RESULTS-V0.8.0.md)) |
| `SPARK_V080_COPY_V3` / `RECALL_SLRU` / `KVPEER_V2` / `NVME_QOS` / `SPARK_RECALL_SINGLE_TENANT` | `0` (`1`/`1`/`1`/`1`/`0` preset) | **`v0.8.0` Wave 2 Spec & KV:** Structural `CopyDrafter` v3 + 2-segment SLRU recall (`+18.3%`, fail-closed multi-tenant default `SINGLE_TENANT=0`), **`780.6 MiB/s` (`2.0×`)** 4-stripe ARM64 `crc32c` `kvpeer_v080.py` (`24.45 MiB` `RssAnon`), `QD 16→2→16` 3-tier NVMe QoS |
| `ADAPTIVE_VERIFICATION_ROW_COST` / `C1_SCALE` | `0.08` / `1.09375` | **`v0.6.0`:** GB10 Phase-0 Pareto optimum (`206.9 tok/s` `c=10`, `+12.4%` `c=1`, `0` loss) + 16-bucket `[1..60]` CUDA graphs |
| `SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS` / `ENABLE_PREFILL_LAYER_SEGMENTS` | `1` / `1` | Reclaims `+1.35 GiB/rank` UMA + 2-layer prefill preemption (`[2..38]`, Layer-20 `_PausedCandidateSnapshot` exact) |
| `ENABLE_VISION` / `SPARK_ENGRAM_SLRU_BUDGET_MIB` | `0` / `128` (`64` vis) | `1` = ViT + PyAV video (`3/3 PASS` at full `524K` & `KV=1.20G` with `v0.5.0` carveout); `0` = text-only (`SLRU=128 MiB`) |
| `KV_NVME_ENABLE` / `KV_NVME_SPEC_NAME` | `1` / `TrellisMXNVMeOffloadingSpec` | Zero-dep `io_uring` `O_DIRECT` persistent NVMe 500K KV ring (scheduler-fenced `(job_id, generation, op_id)` + `POST /v1/kv/prewarm`) |
| `SPARK_CROSS_SESSION_COPY` / `QHASH` / `NONGREEDY` | `0` / `1` / `1` | Zero-host-sync pinned-ring recall + `DS41QHB2` `0 ms`-stall binary snapshots + lossless `T>0` (`0` = multi-tenant default; `1` = single-tenant `2.85×` boost) |
| `SPARK_EXPERT_BUDGET` / `P` / `CTRL` | `0` / `0.95` / `""` | Opt-in single-CTA `sm_121a` batch hot-expert budget (`0` = 100% lossless default; `CTRL` enables zero-reboot live switching) |
| `COPY_DRAFTS_MAX_DRAFTS` / `B12X_P8_UNIFORM_GEN2` | `31` / `1` | Sparse `CopyDrafter=31` (`210.7`/`395.0 tok/s`) + Gen-2 48-SM P8 (`+8%–25.3%`; keep `FC1_PREFILL_CTAS_PER_SM=1`) |
| `SPARK_LM_HEAD_FP8` / `OVERLAP_SHARED` / `FUSED_SP_DEQUANT` | `0` / `1` / `1` | **`0` = strict 0-ULP BF16 `lm_head` default** (`auto`/`carveout_mxfp8` opt-in `-315 MiB/rank`) + decode `aux_stream` overlap + single-pass SP dequant |
| `SPARK_KV_SHARED_DIR` / `SPARK_KV_PEER_URLS` / `ROUTER_BACKENDS` | `""` / `""` / `""` | F5 3-layer multi-pair cache reuse: L3 shared KV, `391.3 MiB/s` C++ streaming `scripts/kvpeer_v070.py` (`20.45 MiB` `RssAnon`, `150 ms` deadline), and `./start.sh router` / `api_gateway_v062.py` |
| `APISERVER_MODE` / `APISERVER_MEMORY_LIMIT` | `colocated` / `8g` | `offnode` runs CPU `APIServer` (`--memory 8g`) on a 3rd host (`+1.57 GiB` Head UMA); `TRANSPORT_MODE=tcp-ring` for L3 200GbE |
| `DOCKER_MEMORY_LIMIT` / `MEMGUARD_MIN_AVAIL_MIB` | `112g` / `1536` | Hard cgroup cap + zero-fork `/proc/meminfo` watchdog (`0.25s` poll, `1536 MiB` floor) guarding GB10 CUDA `nvmap` cgroup bypass |

---

## Repository Layout

```text
start.sh, .env.example          Single-entrypoint TP=2 & multi-pair CLI (3 profiles, memguard, F4/F5, DRY_RUN=1)
docs/ARCHITECTURE.md            Empirical quant study, UMA ledger, b12x/NVMe/expert_budget benchmarks, GB10 quirks
docs/SPEED_SHOWCASE.md          Visual real-silicon speed showcase & copy-pasteable v0.4.0 examples
docs/MULTI_PAIR_CLUSTER.md      3-layer multi-pair Spark cache reuse, transfer physics & router topologies
CHANGELOG.md                    Verified v0.1.0 -> v0.7.0 silicon release history & 14h soak summary
csrc/                           sm_121a CUDA & C++17 io_uring/mmap kernels (expert_budget_kernel, kv_nvme_store,
                                engram_lru_cache, b12x_gb10_opt.patch, fused_hadamard_mxfp8, trellismx_viterbi, DS41EPK2)
patches/                        -1214 encoding patch + v061/v070_upstream overlays + 27-hook vLLM/spark-ds41f/b12x runtime stack
tools/                          ring_download.py, collect_hessians.py, quantize_trellismx.py, pack_expert_store.py
scripts/                        benchmark_1214.py, eval_realworld_scenarios.py, spark_probe.py, step_breakdown.py,
                                spark_tune.py, prefix_router.py, api_gateway_v062.py, kvpeer_v062.py, kvpeer_v070.py, expert_budget_autoshed.py, ci-validate.sh
evals/, tests/, results/        Quality/NIAH/DSML gate, offline/GPU test suites, raw JSON/MD proof artifacts
docker/Dockerfile.v062, .v070   BuildKit overlays (:v0.6.2 2-layer on :v0.6.0; :v0.7.0 3-layer WQA_MESH/P0-Bubble/MTP_FRM/COPY_524K/kvpeer_v070)
```

## License & Credits

Operational scripts, `csrc/trellismx_viterbi.{h,cu,cpp}`, and documentation are under the **MIT License** ([`LICENSE`](LICENSE)). Custom `sm_121a` kernels under `csrc/` (`SPDX-License-Identifier: Apache-2.0`) and engine patches under `patches/` & `docker/` are under **Apache-2.0**. Full attribution to `local-inference-lab/flashinfer` (`b12x`), `christopherowen/spark-ds41f` & `sparknet`, MiaAI-Lab, Keys (`drowzeys`), vLLM, TileLang, ExLlamaV3, SGLang, and DeepSeek-AI in [`CREDITS.md`](CREDITS.md).
