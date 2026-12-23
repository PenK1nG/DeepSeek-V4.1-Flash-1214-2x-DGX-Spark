# v0.6.0 Real-Silicon Benchmark Report (`2× NVIDIA DGX Spark · GB10 / SM121a · Locked Full Clock`)

All numbers below were measured apples-to-apples on the same **2× NVIDIA DGX Spark (`GB10 / sm_121a`, TP=2, dual-rail 200GbE ConnectX-7 RoCEv2, locked full clock `2411–2424 MHz`, NVMe APST disabled)** running `ENABLE_VISION=1`, `MAX_NUM_SEQS=10`, `MAX_MODEL_LEN=524288`, `KV_CACHE_GIB=1.20` (`741,566` RAM KV tokens = `1.41×` 524K), `43L Real-Hessian Block-32/16 LDLQ` (`ram-3.04bpw`, 100% lossless default, zero expert pruning/offload), and off-node `--memory 8g` `APIServer`.

**Raw Proof Artifacts:**
- [`bench-v0.4.3-fullclk.json`](bench-v0.4.3-fullclk.json) — `v0.4.3` baseline (`spark-ds41f-1209`, `M=4096`, `KV=0.80G`)
- [`bench-v0.5.0-final.json`](bench-v0.5.0-final.json) — `v0.5.0` baseline (`spark-ds41f-1221`, `M=8320`, `KV=1.20G`, `DirectMesh`, `AB_FFN=1`, `ROW_COST=0.08`, `c1_scale=2.5`)
- [`bench-v0.6.0-cu133.json`](bench-v0.6.0-cu133.json) — `v0.6.0` clean peak run (`15` even CUDA graph buckets, `ROW_COST=0.08`, `c1_scale=1.09375`, `DirectRoCE + BandedSP + PrepackSP + DynamicMixedPrefill + ShortIndexerSkip + CopyFirst`)
- [`bench-v0.6.0-final.json`](bench-v0.6.0-final.json) & [`bench-v0.6.0-cg15.json`](bench-v0.6.0-cg15.json) — Final 1-layer NGC 26.07 CUDA 13.3 `:v0.6.0` production image (`20`-bucket vs `15`-bucket A/B with upgraded 0-ULP `st.global.v4.u32` PrepackSP & `PREFILL_LAYER_SEGMENTS_MIN_TOKENS=2048`)
- [`ab-v0.6.0-phase0-to-final.json`](ab-v0.6.0-phase0-to-final.json) — Complete 9-arm locked-clock A/B ledger (`v0.5.0` → Phase 0 `c1_scale=1.09375` → `row_cost ∈ {0.06, 0.08, 0.10}` sweep → `v0.6.0` kernels → `p8_direct_roce` hoisting A/B → `dead_rows_tau ∈ {0.10, 0.20}` A/B)
- [`quality-gates-v0.6.0.json`](quality-gates-v0.6.0.json) — Final live production 5/5 Quality Gates (`Long-Copy`, Parallel `Tool/DSML`, 3-Image Vision, `PyAV` `libx264` MP4 Video, `395.7K` Cold + Hot APC NIAH, and `/v1/spark/status`)

---

## 1. What Changed in `v0.6.0` (Zero-Copy `b12x` P8 ↔ DirectMesh / SP Pipeline + Scheduler/Spec Stack)

1. **Phase 0 — Adaptive Verification Calibration (`ADAPTIVE_VERIFICATION_ROW_COST=0.08`, `ADAPTIVE_VERIFICATION_C1_SCALE=1.09375`):**
   - Full 3-arm sweep (`0.06` / `0.08` / `0.10` at fixed `c1_eff=0.0875`) proved **`0.08` + `1.09375`** is the exact GB10 Pareto optimum (`0.06` hurt `c=10`; `0.10` hurt `c1_en/zh` & `c=4`).
   - Also A/B-tested `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.10` vs `0.20`: `0.10` un-masked low-survival draft rows and regressed `c1_tech` (`73.2 → 68.3`) and `c=10` (`192.3 → 186.3`), confirming **`0.20`** as default.
2. **Phase 1A — Fused P8 DirectMesh Zero-Copy RoCE Epilogue (`patches/spark_ds41_trellismx/p8_direct_roce.py`, `SPARK_TRELLISMX_DIRECT_ROCE=1`, `SPARK_P8_ROCE_PDL=1`):**
   - Eliminates the intermediate `[M, 5120]` BF16 MoE output write/read round-trip on every decode layer: `p8_roce_*` reduces `b12x` P8 FC2 routes, fuses `shared_experts`, writes directly into SparkNet DirectMesh `send[seq & 1]`, and rings the RDMA doorbell from the last CTA with Blackwell PDL (`griddepcontrol.wait` / `launch_dependents`), verified **0-ULP bit-exact** (`sh0_diff=0.0, sh2_diff=0.0`, `38–40` regs, `0 B` spills).
3. **Phase 1B — Column-Banded P8 Sequence-Parallel Prefill (`SPARK_TRELLISMX_BANDED_SP=1`, `SPARK_TRELLISMX_BANDED_SP_BANDS=10`):**
   - Overlaps 10 column-band `p8_banded_*` reductions (`512`-elem H512 blocks) directly with SparkNet DirectMesh banded SP exchange across `AB_FFN` halves (`ab_wait_sh_b()` + exact `sh_mode_b=2` BF16 parity).
4. **Phase 2C — Zero-Copy SP-MXFP8 → P8 Register Prepack (`patches/spark_ds41_trellismx/p8_prepack_input.py`, `SPARK_TRELLISMX_PREPACK_SP=1`):**
   - Reads gathered SP MXFP8 (`41.25 MiB`) directly with streaming `.cs` loads, warp-coalesced UE8M0 scale loads, exact register H512/suh/H128 (`div.rn.f32`), and 16-byte vectorized `st.global.v4.u32` scale stores directly into `b12x` `packed_a` / `scale_flat` — eliminating the entire `[M, 5120]` BF16 staging tensor (`-3.20 GB` DRAM traffic per `8192`-tok chunk, `-80 MiB` peak UMA).
   - **GB10 GPU Verification (`M=8192`, Layer 2 real weights):** **`0.415 ms`** kernel time (`-0.79 ms/layer`, `-3.35%` per MoE layer) with **100% 0-ULP bit-exact parity (`pa_diff=0, sf_diff=0, route_diff=0.000000`)**.
5. **Phase 2A/2B + Carbon A4 — Scheduler, Indexer & Speculation Optimizations (`0` Accuracy Loss):**
   - **`dynamic_mixed_prefill_hook.py` (`SPARK_DYNAMIC_MIXED_PREFILL=1`, `SPARK_MIXED_PREFILL_CHUNK=4096`) + `PREFILL_LAYER_SEGMENTS_MIN_TOKENS=2048`:** Preserves full `8192`-tok prefill chunks when idle while dynamically capping chunks to `4096` and segmenting `>=2048`-tok remainders whenever `>=1` decode is active.
   - **`short_indexer_skip_hook.py` (`SPARK_SHORT_INDEXER_SKIP=1`):** Skips redundant Lightning Indexer GEMM + Top-K when `cdiv(max_seq, ratio) <= 512` (exact visible prefix iota, preserving `ret_aux = issue_pending_aux()` async stream ordering).
   - **`copy_first_hook.py` (`SPARK_COPY_FIRST=1`):** Skips redundant 3L DSpark draft forward on active `CopyDrafter` streaks (with CUDA-graph capture guard) while keeping DSpark context KV fresh.
6. **Empirical CUDA 13.5 (`cu135-nightly`) vs NGC 26.07 CUDA 13.3 Verdict:**
   - Head-to-head on identical GB10 silicon: upstream `cu135-nightly` (Python 3.14 + PyTorch 2.16.0.dev + native `cp.async.L2::cache_hint`) consumed **`+1.22 GiB` more `non_torch_cuda` UMA** (`head_avail=2.77 GiB` vs `3.99 GiB`, tripping `1200 MiB` `memguard` at 52K prefill) AND was **`2.6%–8.0%` slower** on decode (`c=10`: `190.8` vs `200.4–206.9 tok/s`, `c1_copy`: `81.9` vs `90.1 tok/s`).
   - Production `:v0.6.0` / `:latest` therefore ships as a **flattened 1-layer NGC 26.07 CUDA 13.3 image (`26.88 GB`, 15 even CUDA graph buckets)** — delivering maximum speed AND `3.57 / 4.58 GiB` post-396K free UMA (`docker/Dockerfile.v06` preserves both `runtime-1214-v06` and `runtime-1214-v06-overlay` build targets).

---

## 2. Cold Prefill (`cached = 0`, Unique Nonce per Prompt)

| Context Length | `v0.4.3` | `v0.5.0` | **`v0.6.0` (`bench-v0.6.0-final` / `-cg15` / `-cu133`)** | **vs `v0.5.0`** | **vs `v0.4.3`** |
|---|---:|---:|---:|---:|---:|
| **`~13.6K–14.2K`** (`target=4096`) | `3,619.0` (`3.76 s`) | `5,187.4` (`2.59 s`) | **`6,242.3 tok/s`** (`2.27 s` · `6,136.1` `-cu133`) | **`+20.3%`** | **`+72.5%`** |
| **`~53K–56K`** (`target=16384`) | `3,873.3` (`14.02 s`) | `6,549.5` (`8.18 s`) | **`6,931.2 tok/s`** (`7.62 s` · `6,938.9` `ab_phase0`) | **`+5.8%`** | **`+78.9%`** |
| **`~106K–113K`** (`target=32768`) | `3,882.9` (`27.96 s`) | `6,702.6` (`15.98 s`) | **`7,044.0 tok/s`** (**`14.99 s`** · `7,068.9` `ab_phase0`) | **`+5.1%`–`+5.5%`** | **`+81.4%`–`+82.1%`** |
| **`~211K–226K`** (`target=65536`) | `3,840.9` (`56.52 s`) | `6,676.8` (`32.07 s`) | **`7,040.3 tok/s`** (**`29.998 s`** · `6,959.9` `-cg15`) | **`+5.4%`** | **`+83.3%`** |
| **`395.7K` Cold NIAH** | `~3,604` (`~110 s`) | `6,476.2` (`61.21 s`) | **`7,003.1 tok/s`** (**`56.503 s`**, `PASS`) | **`+8.1%`** (`-4.71 s`) | **`~1.94×`** |
| **`395.7K` Hot RAM APC NIAH** | — | `373.8K` (`1.061 s`) | **`401,845 tok/s`** (**`0.985 s`**, `99.96%` hit, `PASS`) | **`+7.5%`** (`sub-1s!`) | **`57.4×` vs cold** |

---

## 3. Free-Text & Long-Copy Decode (`max_tokens=160, temp=0`, `c = 1, 4, 8, 10`)

| Workload / Concurrency | `v0.4.3` | `v0.5.0` | **`v0.6.0` (`bench-v0.6.0-cu133` / `-final` / `-cg15`)** | **Delta vs `v0.5.0` (`vs v0.4.3`)** |
|---|---:|---:|---:|---:|
| **`c=1` Free-Text** (`req / p50 / p99`) | `59.2 / 43.5 / 64.6 ms` | `57.4 / 41.1 / 55.4 ms` | **`64.5` (`59.6` `-cg15`) / `42.7–44.3` / `56.5–57.7 ms`** | **`+3.9%`–`+12.4%`** |
| **`c=4` Free-Text** (`agg / req / p99`) | `111.6 / 32.1 / 172.6 ms` | `113.0 / 31.5 / 91.1 ms` | **`121.4 / 33.9` (`118.6` `-cg15`) / `87.8–87.9 ms`** | **`+4.9%`–`+7.4%`** (`+8.8%` vs `v0.4.3`) |
| **`c=8` Free-Text** (`agg / req / p99`) | `150.9 / 29.4 / 242.6 ms` | `175.7 / 24.9 / 137.4 ms` | **`173.7–178.9` (`ab_phase0`) / `25.6–25.7` / `120.8–127.9 ms`** | **`+1.8%` peak / `-7%` p99** (`+18.6%` vs `v0.4.3`) |
| **`c=10` Free-Text** (`agg / req / p99`) | `168.1 / 25.1 / 249.2 ms` | `181.2 / 21.0 / 141.1 ms` | **`196.9–206.9 tok/s` (`22.2–23.1/req`) / `138.4–141.7 ms`** | **`+8.6%`–`+14.2%`** (**`+23.1%` vs `v0.4.3`!**) |
| **`c=1` Multi-Domain (`ab_phase0`)** | — | `en 64.5 · zh 68.4 · tech 70.9 · copy 78.8` | **`en 66.4 · zh 68.9 · tech 73.7–74.3 · copy 90.4 tok/s`** | **`copy +14.7%` · `tech +4.8%`** |
| **`c=1` Long-Copy (`900` tok, `CopyFirst`)** | — | — | **`260.5–298.9 tok/s`** (`3.01–3.46 s`, `PASS`) | **Zero 3L DSpark overhead on streaks** |

---

## 4. Mixed-Load Interference (`c=4` Active Decode + Cold Long Prefill)

`SPARK_DYNAMIC_MIXED_PREFILL=1` (`4096` dynamic cap only when decodes are active) + `PREFILL_LAYER_SEGMENTS_MIN_TOKENS=2048` + zero-copy `PrepackSP`/`BandedSP` simultaneously accelerates the arriving 110K prefill **AND** delivers **`+38%`–`+49%` higher concurrent decode throughput** while cutting median ITL by **`-30%`**:

| Arriving Cold Prefill | `v0.4.3` (`PF \| Dec/req \| p50 / p99`) | `v0.5.0` (`PF \| Dec/req \| p50 / p99`) | **`v0.6.0` (`PF \| Dec/req \| p50 / p99`)** | **Delta vs `v0.5.0`** |
|---|---|---|---|---|
| **`~55K` + `c=4` dec** | `2,580` \| — \| `— / 364.8 ms` | `3,477` \| `13.19` \| `194.5 / 267.2 ms` | **`3,479`** \| **`16.42–16.74 tok/s/req`** \| **`144.2–146.6 / 241.7–250.5 ms`** | **Dec `+26.9%` · p50 `-25.9%` · p99 `-9.5%`** |
| **`~110K` + `c=4` dec** | `3,094` \| — \| `— / 406.3 ms` | `4,370` \| `11.85` \| `198.8 / 262.5 ms` | **`4,628–4,750`** \| **`16.76–17.66 tok/s/req`** \| **`139.4–140.8 / 239.9 ms`** | **PF `+8.7%` · Dec `+49.0%` · p50 `-29.8%`** |

---

## 5. Production Quality Gates & Live UMA Headroom (`quality-gates-v0.6.0.json`)

| Gate / Health Metric | Live `v0.6.0` Production Result (1-Layer Image, `0` Bind-Mounts) | Status |
|---|---|---|
| **1. Long-Copy (`CopyDrafter=31 + CopyFirst`)** | `900` tokens in `3.455 s` = **`260.48 tok/s`** verbatim Python | **PASS** |
| **2. Parallel `Tool/DSML` Round-Trip** | `2` parallel tool calls (`1.363 s`) + `role="tool"` synthesis (`1.185 s`) | **PASS** |
| **3a. Multimodal 3-Image Vision (`ENABLE_VISION=1`)** | **`0.327 s`** — exact `red / green / blue` identification | **PASS** |
| **3b. Multimodal `PyAV` `libx264` MP4 Video** | **`0.677 s`** — 3 decoded frames exact `red / green / blue` | **PASS** |
| **4. `395,696`-Token Cold + Hot RAM APC NIAH** | Cold **`56.503 s` (`7,003.1 tok/s`)** → Hot APC **`0.985 s` (`401.8K tok/s`, `99.96%` hit)** (`FALCON-849271`) | **PASS** |
| **5. Runtime Hook Ledger (`GET /v1/spark/status`)** | `v0.6.0` · `on=17, idle=4, off=0, total_fallbacks=0` (all 3 roles verified) | **PASS** |
| **Live Post-396K UMA & Clocks (`memguard=1200 MiB`)** | Head **`3.57 GiB`** (`2411/2418 MHz`) · Worker **`4.58 GiB`** (`2424/2418 MHz`) · **`741,566` RAM KV (`1.41×` 524K)** | **HEALTHY** |
