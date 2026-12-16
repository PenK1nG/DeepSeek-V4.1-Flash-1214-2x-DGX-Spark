# Changelog

All notable releases and silicon-verified milestones for **DeepSeek-V4.1-Flash-1214 on 2× NVIDIA DGX Spark (GB10 / SM121a, TP=2)**. Every performance figure below is backed by raw JSON/Markdown artifacts in [`results/`](results/).

---

## [v0.3.0] — 2026-12-16 (43L Real-Hessian LDLQ, Runtime Kernel Overlaps, `/v1/kv/prewarm`, Real-World Suite & Vision/PyAV)

### 43-Layer Real-Hessian Block-32/16 Uniform `K=3` LDLQ (`results/ldlq-43l-v0.3-heldout-eval.json`)
- **Full-Model Engine-Exact Calibration (`tools/collect_hessians.py` + `tools/quantize_trellismx.py`):** Captured **`32,768` unique real backbone tokens/layer** (485 deduplicated docs across 7 domains) + **`16,384` live DSpark draft tokens/layer** (`mtp.0..2`) through eager `DeepSeek-V4.1-Flash-1214` (full Engram `L01/L14`, Mega-mHC, CSA2/MLA + sparse indexer), producing `43/43` full-rank Hessians + per-expert activation frequency heatmaps.
- **Key Scientific Fixes (`--ldlq-w2-mode auto`, `hessian_reg=0.10`):** Eliminated 384-expert pooled `H_w2` pollution (running Block-32/16 LDLQ on shared-input `W1/W3` for 384E backbone and `W1/W3+W2` for 128E MTP) and fixed exact per-expert `down_suh[e]` rotation and intra-block error feedback.
- **`9/9` Disjoint Held-Out Layer Wins (`N=2,048` unseen tokens/layer vs native MXFP4, `0` regressions):**
  - Backbone 6L mean: **`+0.565 dB` (`-12.2%` MSE)** — `L00 +0.453 dB`, `L01 +0.617 dB`, `L14 +0.405 dB`, `L20 +0.547 dB`, `L33 +0.282 dB`, **`L39 +1.086 dB (-22.1% MSE)`**.
  - MTP 3L (`mtp.0..2`) mean: **`+1.398 dB` (`-27.5%` MSE)** — `MTP0 +1.467 dB`, `MTP1 +1.269 dB`, `MTP2 +1.457 dB`.
  - All `86/86` sidecars (`197.114 GiB` / `98.557 GiB/rank`, `3.0389 bpw`) passed SHA-256 & official `b12x` contract validators (`876 / 17.41B = 0.000005%` CSF exceptions).
- **Honest Mixed-K (`95% K=3 + 5% K=4`) Silicon Gate Verdict:** Real Layer 33 Cold-L2 FULL CUDA Graph sweep showed Zipfian hot-expert routing pushes `50%–67%` of decode reads onto `K=4` (`+13.93%` at `M=6`, `+4.35%` geomean > `+3%` gate + `1.58 GiB/node` extra UMA) — kept **100% Uniform `K=3` LDLQ** (`3.0389 bpw`).

### `v0.3.0` Runtime, Kernel & Multimodal Upgrades
- **Online MXFP8 `lm_head` (`patches/spark_ds41_trellismx/lm_head_fp8_hook.py`, `SPARK_LM_HEAD_FP8=auto`):** Post-load in-place conversion freeing **`315.32 MiB/rank`** before KV profiling & graph capture (`1.84×–1.93×` faster `lm_head`, `-1.31 to -1.52 ms/step`, `99.2%–100%` real-weight Top-1 parity).
- **Decode `aux_stream` `shared_experts` Overlap + Fused SP MXFP8 Dequant (`hybrid_moe.py`, `csrc/fused_hadamard_mxfp8.cu`):** Overlapping `shared_experts` with routed `P8NativeTPMoE` (gated to decode `not oversize`) + MXFP8 `lm_head` cut live `c=1` step latency **`50.83 → 44.70 ms` (`-12.1%`)**; single-pass `sm_121a` `ds41_mxfp8_dequant_bf16` cuts SP-prefill LPDDR5X traffic **`2.31×`** (`-80 MiB/layer` allocator churn).
- **`POST /v1/kv/prewarm` + `GET /v1/kv/stats` + Prometheus NVMe KV Metrics (`kv_prewarm_hook.py`, `nvme_kv_connector.py`):** Token-exact system-prefix prewarming (`add_generation_prompt=False`) working both colocated and on Off-Node `APIServer`.
- **Engram 196B L1 SLRU + Bloom Doorkeeper (`csrc/engram_lru_cache.{h,cpp,py}`, `engram_slru_patch.py`):** Compiled into `engram_rows` (`128 MiB` default, `19.6 ns/row` on Grace ARM64, `100%` Protected hot-row survival under cold 500K prefill scans).
- **Opt-In Vision + PyAV (`av 19.1.0` + `Pillow 12.3.0`) Video Decoding (`docker/Dockerfile.1214`, `scripts/eval_realworld_scenarios.py --vision`):** Verified live at full **`524,288`** context (`ENABLE_VISION=1`, `KV=0.68G`, `M=2048`, `SLRU=0`, `MEMGUARD_MIN_AVAIL_MIB=768`, Head `1,834 MiB` / Worker `3,721 MiB` avail): **`3/3 PASS`** (`results/eval-realworld-v0.3-vision.json`: 3-color multi-image `0.609s`, multimodal `role="tool"` content_blocks, 3-frame `libx264` PyAV MP4 `0.481s`, `84.4%` DSpark acc) + **`2/2 PASS`** on `eval_1214.py --gates multimodal_tool_blocks` (`results/eval-1214-v0.3-vision-gate.json`).
- **Honest Chained DSpark & Cross-Session CopyDrafter A/B (`results/ab-chained-xcopy-v0.3.json`):** `3/3` SHA-256 bit-exact at `temp=0`, `0` errors, `-7.3%..-14.7%` vs `k=5` because Python `.cpu()` sync stalls `--async-scheduling` — kept opt-in (`SPARK_DSPARK_CHAINED=0`, `SPARK_CROSS_SESSION_COPY=0`).

### Live `v0.3.0 + 43L LDLQ` Silicon Benchmarks (`c <= 10`, `512K`, `0` Errors, `0` Swap)
- **Baseline `c <= 8` (`results/RESULTS-V0.3-BASELINE-C8.md`, `results/bench-1214-v0.3-baseline-c8.json`):** `c1_in512` **`58.8 tok/s`** (`+9.5%` vs `v0.2`), `c1_in2048` **`0.80s / 61.0 tok/s`** (`1.54×` TTFT vs `1017`, `+11.9%` vs `v0.2`), `c1_in16384` **`4.85s / 3,370 pf / 72.4 tok/s`** (`1.78×` TTFT, `1.72×` pf, `1.57×` agg vs `1017`), `c4_in2048` **`3,124 tok/s` pf** (`3.51×` vs `1017`), `c8_in4096` **`116.8 tok/s` dec-win** (`+5.2%` vs `v0.2`).
- **Extended `c <= 10` (`results/bench-1214-v0.3-c10.json`, 19/19 cases):** **`CopyDrafter=31` code-edit `210.7` (`c=1`, `99.0%` acc, `19.65/step`) / `335.9` (`c=4`) / `395.0 tok/s` (`c=10`, `97.6%`)**; Thinking (`out=512`) **`62.4` (`c=1`, `+12.2%`) / `127.3` (`c=4`) / `205.9 tok/s` (`c=10`, `+3.9%`)**; Warm APC `21.4K c=10` **`234.5 tok/s` (`151.7K` eff pf)**, `85.9K c=1` **`87.2 tok/s` (`+31.9%` vs `v0.2` `66.1`, `174.4K` eff pf, `5.04/step`)**.
- **500K NIAH Cold + Hot + Cold-Restart NVMe `POST /v1/kv/prewarm` (`results/niah-502k-v0.3-{cold-and-hot,nvme-cold-restart}.json`):** Cold `499,363` tok **`138.564s` (`3,603.8 tok/s`, `-5.05s` vs `v0.2`) PASS**; Hot RAM APC **`1.064s` (`469,474 tok/s`) PASS**; Cold-Restart `POST /v1/kv/prewarm` **`1.205s` (`114.99×`, `1.026 GB` in `143.4 ms` = `7.16 GB/s`, `3,862` blocks, `99.97%` hit)** → query **`1.023s` (`135.43×` vs cold, `488,082` eff pf) PASS**.
- **Real-World 4-Scenario Suite (`results/RESULTS-V0.3-REALWORLD.md`, `results/eval-realworld-v0.3-4scenarios.json`):** **`4/4 PASS`** — Coding `3/3` turns (`5/5` unit tests @ `161.2 tok/s`), 499K LongDoc Cold `149.23s` → Return **`1.059s` (`140.87×`)** (`3/3` facts/citations/xref), Reasoning `3/3` (Math `68.1` / Free `47.0 tok/s`), Mixed-10 `c=10` **`10/10` (`100%`, `0` err, TTFT p50 `1.16s`/p95 `9.62s`, Agg `98.4 tok/s`)**; plus `13/13 PASS` quick eval (`results/eval-1214-v0.3-quick.json`).

---

## [v0.2.0] — 2026-12-15 (Hardware-Free Kernel, NVMe KV & `c <= 10` Turbo Stack)

### Kernel & Storage Accelerations
- **Persistent NVMe 500K DSA KV Block Store (`csrc/kv_nvme_store.{h,cpp,py}`, `patches/spark_ds41_trellismx/nvme_kv_connector.py`):**
  - Zero-dependency Linux `io_uring` + `O_DIRECT` + ARMv8 hardware `__crc32cd` content-addressed ring store with automatic `cudaPointerGetAttributes` detection (zero-copy 4K UMA path + double-buffered pinned UMA `cudaMemcpyAsync` for `cudaMalloc` GPU KV tensors) and read-only scheduler index loading (`load_index_keys`).
  - Verified exact 524,288-token DSA KV payload (`450.54 MiB` across 2,048 blocks + 43L SWA tail): **`66.79 ms`** GPU bit-exact reload with CRC (`6.59 GiB/s`), **`53.48 ms`** without CRC (`8.23 GiB/s`), **`36.45 ms`** zero-copy UMA ceiling (`12.15 GiB/s`).
  - **Live 502,425-token cold-restart NIAH (`results/niah-502k-v0.2-nvme-cold-restart.json`):** Cold ingest `143.607s` (`3,498.6 tok/s`) → full cold-restart NVMe KV reload **`1.264s`** (**`397,606.8 tok/s`**, **`113.65×` faster than cold**), `99.97%` cache hit (`502,272 / 502,425`), exact passkey `PASS`, Head `2,711.8 MiB` avail.
- **`sm_121a` 48-SM `b12x TrellisMX P8` Gen-2 Kernel Patch (`csrc/b12x_gb10_opt.patch`):**
  - Unlocked `b12x` Gen-2 4-CTA/SM PDL kernels (`p8_grouped_rp2`, `P8GroupedM16CoupledFC1/FC2`, `P8MixedPartitionKernel` + `cold_m16_kernel`) for uniform `K=3` (`B12X_P8_UNIFORM_GEN2=1`, `fc1_warps=8`) and scaled 188-SM grids (`376`) to GB10's 48 SMs (`96`).
  - Real Layer 33 Cold-L2 CUDA Graph gains: **`+9.8%` cold / `+13.1%` warm** at `M=1` (`239.4 / 193.0 µs`), **`+8.3%`–`+15.8%` uniform / `+25.3%` Zipfian** across `M=6..384` (`max_abs_diff=0.000000` on grouped kernels), and **`67.4 TFLOPS`** at `M=8192` (`+30%` MoE prefill throughput over `M=4096`).
- **Sparse `CopyDrafter=31` CUDA Graph Hook (`patches/spark_ds41_trellismx/sparse_cudagraph_hook.py`):**
  - Collapsed `COPY_DRAFTS_MAX_DRAFTS=31` dense graph capture (`64` shapes) to a 22-shape sparse ladder (`54` total FULL CUDA graphs — 10 fewer than `v0.1`'s `max_drafts=7`!), saving `~2.3 GiB/node` and unlocking **31-token single-step CopyDrafter bursts** inside `--memory 112g`.
- **Off-Node `APIServer` Architecture + Early L01 Engram Prefetch (`patches/spark_ds41_trellismx/engram_prefetch_hook.py`):**
  - Running vLLM `APIServer` off-node (`--data-parallel-size-local 0`, `1.11 GiB` RSS, `0 MiB` GPU) frees `+1.57 GiB` on Head Spark (`2.20–2.71 GiB` steady `MemAvailable` with `0` swap).
  - Early L01 Engram chunk-(k+1) prefetch overlaps NVMe reads across 39 layers instead of 25.

### Live `v0.2` Benchmarks vs `v0.1` & `1017` EXL3 (`c <= 10`, `0` Errors)
- **`results/bench-1214-v0.2-baseline-c8.json` & `results/RESULTS-V0.2-BASELINE-C8.md`:**
  - `c1_in512_nothink`: `0.44s / 53.7 tok/s` (`+7.4%` vs `v0.1`); `c1_in512_think_t1`: `0.42s / 59.5 tok/s` (`+31.6%` vs `v0.1`).
  - `c1_in4096_out512`: **`1.55s / 73.2 tok/s`** (`59.9` agg E2E; `+37.6%` vs `v0.1`; beats `1017` `2.01s / 67.1 / 53.2` on both TTFT and decode).
  - `c1_in16384_out256`: **`5.11s (3,225.3 tok/s) / 68.0 tok/s`** (`28.9` agg; `1.69×` TTFT, `1.64×` prefill & `1.49×` agg vs `1017`).
  - `c4_in2048_out256`: **`2.58s / 34.2 user / 93.6 agg E2E (115.5 dec-win)`** (`2.27×` med TTFT, `3.05×` prefill & `1.43×` agg vs `1017`).
  - `c8_in2048_out256`: **`4.59s / 21.7 user / 117.4 agg E2E (134.3 dec-win)`** (`3.29×` med TTFT, `4.40×` prefill & `1.99×` agg vs `1017`).
  - `c8_in4096_out256`: **`6.65s / 19.6 user / 95.0 agg E2E (111.0 dec-win)`** (`2.58×` med TTFT, `2.91×` prefill & `1.80×` agg vs `1017`).
- **`results/bench-1214-v0.2-c10.json`:**
  - **`CopyDrafter=31` code-edit:** **`c=1 204.7 tok/s`** (`19.11 tok/step`, `98.8%` acc, **`2.26×`** vs `v0.1` `90.4`), `c=4 92.7 user / 321.1 dec-win`, `c=8 52.2 / 351.1`, **`c=10 43.5 user / 386.4 dec-win`** (`350.5` agg E2E).
  - **Warm APC:** `21.4K c=1 0.418s / 75.3 tok/s`, `c=10 1.381s / 236.3 dec-win`; `85.9K c=1 0.499s (172K tok/s) / 66.1 tok/s`, `c=10 170.7 dec-win`.
- **Quality & Bottleneck Profiling:** `13/13 PASS` (`results/eval-1214-v0.2-quick.json`); step bottleneck breakdown recorded in `results/profile-v0.2-bottlenecks.json` (`c=1`: `50.83 ms/step`, `c=10`: `135.52 ms/step`, `M=4096` chunk: `1042.3 ms` = `3,929.7 tok/s`).

---

## [v0.1.0] — 2026-12-15 (Initial Public Release — 763B `1214` 512K on 2× DGX Spark)

- **100% RAM-Resident `ram-3.04bpw` Production Stack:**
  - Full 40L backbone (`96.153 GiB/rank`, `0.0000003%` CSF exceptions, `17.52 dB` SQNR = `+1.14 dB` avg / `+5.67 dB` on `L18..22` vs `1017` EXL3) + 3L 5-token resident `DSpark` (`mtp.0..2` TrellisMX K=3, `+0.94 GiB/n` saved) + 100% native Dense/Attn/Indexer/Shared/Head.
  - Integrated `spark-ds41f` + `b12x TrellisMX P8` + `sparknet v0.6.0` dual-rail 200GbE ConnectX-7 RoCEv2 (`49.8% / 50.2%` striped) + `TCP-Ring` routed fallback + archival zero-quant `native-4.25bpw` (`DS41EPK2` Mode-2 2-bit E8M0 LUT + `uring_expert_io`).
- **Complete `1214` Correctness, 502K Context & Drop-In Gateway Verification:**
  - **`19/19 PASS`** on `evals/eval_1214.py --niah-suite full` (`results/eval-1214-2026-12-15.json`): temp-0 determinism `3/3`, NIAH `1K–64K` `13/13`, `#16` Gotcha #2 literal tokenization `3/3`, parallel V4.1 DSML tool calls, and Gotcha #3 multimodal `role="tool"` guard (`patches/deepseek_v41_1214_encoding.py`).
  - **502,130-token exact NIAH PASS** (`results/niah-500k-exact-2026-12-15.json`, `143.54s` / `3,498.2 tok/s`, `0` swap) and **467,336-token NIAH PASS** (`results/niah-500k-2026-12-15.json`, `132.57s` / `3,525.2 tok/s`).
  - Full 11-case apples-to-apples `c=1..32` (`results/RESULTS-2026-12-15.md`), APC `c=16/32` (`results/RESULTS-APC-2026-12-15.md`), and `c<=10` (`results/RESULTS-C10-2026-12-15.md`) live measurements, plus `10/10` drop-in `:8089` gateway alias parity.
- **Operational CLI & GB10 Safety:**
  - Single-entrypoint `./start.sh` (`doctor`, `download`, `quantize`, `pack`, `serve`, `stop`, `status`, `logs`, `smoke`, `bench`, `eval`, `DRY_RUN=1`), `--memory 112g --memory-swap 112g` + zero-fork host `memguard` (`1200 MiB`, `0.25s`), GB10 PMU clock-latch detection, 200GbE zero-disk ring downloader (`tools/ring_download.py`), and green CPU-only GitHub Actions CI (`scripts/ci-validate.sh`).
