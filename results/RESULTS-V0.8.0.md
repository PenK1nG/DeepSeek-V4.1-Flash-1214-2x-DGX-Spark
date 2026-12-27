# v0.8.0 Real-Silicon Qualification & Benchmark Report (`2× NVIDIA DGX Spark · GB10 / SM121a · Locked 2418 MHz`)

All measurements below were collected apples-to-apples on the same **2× NVIDIA DGX Spark (`GB10 / sm_121a`, TP=2, dual-rail 200GbE ConnectX-7 DirectMesh RoCEv2, locked graphics clock `2405–2418 MHz` / `2418 MHz` nominal, `0` manual Spark reboots)** running the 4-layer container image `deepseek-v41-1214-spark:v0.8.0` (`sha256:89944176867af4e708d5d839c36d46b80418cb340c7104971093086473380173`, built cleanly via `./scripts/build_v080.sh` on verified `:v0.7.0` `sha256:4e013212ea15191dfc09c7dcebf8935500572fd71c9338c0e07ddc85b28eb4a2`), `ENABLE_VISION=1`, `MAX_MODEL_LEN=524288`, `MAX_NUM_SEQS=10`, `MAX_NUM_BATCHED_TOKENS=8320`, `LONG_PREFILL_TOKEN_THRESHOLD=8192`, `43L Real-Hessian Block-32/16 LDLQ` (`ram-3.04bpw`, **100% prompt-agnostic & 0-ULP lossless default**, `SPARK_EXPERT_BUDGET=0`, `SPARK_LM_HEAD_FP8=0` 0-ULP BF16), `16`-bucket `CUDAGRAPH_CAPTURE_SIZES=1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,60`, `OMP_NUM_THREADS=1`, and an off-node `--memory 8g` CPU `APIServer` (`30` registered runtime hooks: `on=22, idle=9, off=0, total_fallbacks=0` merged across roles).

---

## 1. Executive Summary — What Changed in `v0.8.0` (`+` Wave-1 `v0.7.1`)

1. **Unconditional P0 `#528` Packed-Engram `264-v1` Scale Restoration (`SPARK_ENGRAM_SLRU=1` Bit-Exact):**
   - Root-caused and eliminated stale UE8M0 scale reuse on SLRU hits for packed `264-v1` Engram shards (`patches/spark_ds41_trellismx/engram_slru_patch.py`, `csrc/engram_lru_cache.{h,cpp}`, `PLE_SLRU_PACKED_SCALES_V080`). Every `ds41_engram_cache_create_v2` SLRU slot now stores and restores exact `96`-byte per-row UE8M0 scales alongside the `2,560`-byte FP8 payload while accounting for the exact total memory footprint (`SPARK_V071_SLRU_EXACT_BUDGET=1`).
   - Verified on dual GB10 silicon with `SPARK_ENGRAM_SLRU=1`: **`aba10` = `10 / 10` `0.000000` BIT-EXACT** against the `SPARK_ENGRAM_SLRU=0` reference (`pt=36` `lp0 = -0.074682`, `d12 = 0.0`, `d_vs_slru0_ref = 0.0`; `thinkOFF` `pt=9, 11, 16, 24` all `0.000000`), and **`parity_100` = `100 / 100` exact greedy + SHA-256 parity (`max_lp0_diff = 0.000000`, `0` mismatches)**.
2. **32-Head Unified Sparse MLA (`SMLA32=1`), Cache-Streaming MoE `FC2_CS=1`, Persistent Cooperative `MHC_PERSIST=1` & 48-CTA L2-Ring `INDEX_STRIP_V2=1` (`+22.2%` `8K c=10` · `+12.0%` `100K c=4` · `+951 MiB` Free UMA):**
   - **`SPARK_V080_SMLA32=1` (`patches/v080_upstream/sparse_mla.py`):** Replaces the 2×-KV-dequantizing 16-head `extend_compact` path at `M=7..19` with a unified 32-head 4-warp MMA decode kernel (`M<=6` 16H split, `M=7..19` 32H `smla4_qk_softmax`, `M>=20` 32H extend, 0-ULP exact).
   - **`SPARK_V080_FC2_CS=1` (`patches/v070_upstream/grouped_fc2_grid376.py`):** Emits `.cs` cache-streaming global stores on MoE `grouped_fc2` outputs so streaming activations stop evicting reusable weights and KV tiles from GB10's 24 MiB L2 cache (lifting isolated long prefill to **`7,422 / 7,426 / 7,332 tok/s`** at `109K / 180K / 361K` and `100K c=8..10` decode to `318.9 / 329.6 tok/s`).
   - **`SPARK_V080_INDEX_STRIP_V2=1` (`patches/v070_upstream/indexer.py`):** Occupancy-proven 48-CTA cooperative persistent L2-ring strip scorer + 128-thread radix selector with saved Layer-20 candidate-block scores (zero rescore, 0-ULP exact). Turns `v0.7.0`'s opt-in UMA-saver into a zero-tradeoff default win, reclaiming **`+950.7 MiB` on `head_rank0` (`3,050 → 4,000.7 MiB`)** and **`+465.5 MiB` on `worker_rank1` (`4,641 → 5,106.5 MiB`)** while preserving full `7,247–7,368 tok/s` cold prefill!
   - **`SPARK_V080_MHC_PERSIST=1` (`patches/v070_upstream/mhc.py`):** Persistent cooperative L2-ring `mhc` stream projection/finalization (`180K` PF `7,398 tok/s`, best isolated Mixed PF `3,376.4 tok/s`, `+326 / +374 MiB` UMA).
   - **Combined Winning `v0.8.0` Decode & Mixed-Load Leap (Locked `2418 MHz` vs `v0.7.0` `4e013212`):** Lifts **`8K c=10` decode `+22.2%` (`343.91 → 420.35 tok/s`, step `106.37 → 95.78 ms` `-10.0%`)**, **`8K c=8` `+10.9%` (`316.51 → 350.89 tok/s`, `95.73 → 85.93 ms` `-10.2%`)**, **`8K c=4` `+6.4%` (`220.15 → 234.33 tok/s`)**, **`8K c=1` `+6.2%` (`81.3 → 86.27 tok/s`, `49.72 ms`)**, **`100K c=4` `+12.0%` (`191.31 → 214.34 tok/s`, `77.33 → 71.82 ms`)**, **`100K c=10` `+10.3%` (`306.57 → 338.31 tok/s`, `121.62 → 112.98 ms`)**, and smooths mixed `c=4 + 110K` decode tail latency to **`ITL p50 / p95 / p99 / max = 109.5 / 125.3 / 129.6 / 135.0 ms`** (vs `247–576 ms` `p99` spikes).
3. **Structural `CopyDrafter` v3 + Segmented-LRU Recall (`COPY_V3=1`, `RECALL_SLRU=1`, `+18.3%`) & Zero-Starvation Priority Fairness (`PRIORITY_FAIRNESS=1`):**
   - **`SPARK_V080_COPY_V3=1` + `SPARK_V080_RECALL_SLRU=1` (`patches/v070_upstream/tilelang_copy.py`, `patches/spark_ds41_trellismx/cross_session_copy_hook.py`):** Structural token-class boundary weighting + probationary/protected 2-segment SLRU cross-session bank with fail-closed authenticated tenant isolation (`SPARK_RECALL_SINGLE_TENANT=0` default), boosting `copy_v3` code-edit **`202.81 → 239.98 tok/s` (`+18.3%` combined / `241.0 tok/s` `+18.8%` isolated, `Y = 21.39 tok/step`)** and sustaining **`274.54 tok/s`** `Long-Copy` (`0` doom loops).
   - **`SPARK_V071_PRIORITY_FAIRNESS=1` (`patches/spark_ds41_trellismx/scheduler_priority_hook.py`, `scripts/api_gateway_v071.py`):** Bounded `max_priority_yield_streak` + foreground/control tie-break fairness converts `priority_flood` from an Arm 0 FAIL (`T1=3.18 s, T2=3.86 s, Case D2=5.69 s`) into **`5/5` preemption PASS** (`router 0.659–0.668 s`, `chat_87k 2.290–2.328 s`, `Case D 1.816 s`, `Case D2 2.100 s`), bounds foreground TTFT to **`<= 1.000 s`** even under a continuous **`0 ms`-gap `-10` control flood** (`51` ctrl completed, `0` errors), and holds realistic `<5%` control max TTFT at **`0.311 s < 0.70 s`**.
4. **`780.6 MiB/s` (`2.0×`) Multi-Stripe `io_uring` + ARM64 `__crc32cd` `kvpeer_v080.py`, 3-Tier `NVME_QOS` & Dual-Node UMA Router/Guard:**
   - **`SPARK_V080_KVPEER_V2=1` + `SPARK_V080_NVME_QOS=1` (`scripts/kvpeer_v080.py`, `csrc/kv_nvme_store.cpp`, `nvme_kv_connector.py`):** 6 MiB (`24 × 256 KiB`) pooled-slab `io_uring` QD8 wave read-ahead + negotiated hardware ARM64 `__crc32cd` Castagnoli CRC32C + C socket-to-buffer `SKVB` receiver doubles 4-stripe peer KV throughput from `v0.7.0`'s `391.3 MiB/s` to **`780.6 MiB/s`** (`112.0 MiB` in `0.143 s`) at **`RssAnon = 24.45 MiB < 25 MiB`** inside a strict `--memory 64m` cgroup (`OOMKilled=false`), while shared `DS41QOS5` `<ring_path>.qos` 3-tier NVMe I/O QoS throttles background Tier-2 KV writes **`QD 16 → 2 → 16`** under critical Tier-0 reads with automatic dead-PID lease reclaim.
   - **`SPARK_V071_PREFIX_ROUTER=1` + `SPARK_V071_UMA_TIER_GUARD=1` (`scripts/prefix_router.py`, `patches/spark_ds41_trellismx/uma_tier_guard.py`, `start.sh`):** LPM TTFT-minimizing multi-pair prefix router (`Turn-1 10/10` balanced, `multi-turn LPM 20/20`, `prompt-refactor 10/10` balanced, `dual-node UMA exclusion 0/6` on low-UMA pair) paired with transactional pre-boot/post-boot dual-node GB10 UMA tier protection.

---

## 2. Table 1 — Locked-Clock (`2418 MHz`) `v0.7.0` (`4e013212`) vs `v0.8.0` Qualified Winning Profile (`89944176`)

| Workload (`ENABLE_VISION=1`, `2418 MHz`, `temp=0`, `reps=2` medians) | `v0.7.0` Final (`sha256:4e013212`) | **`v0.8.0` Qualified Winning (`sha256:89944176`)** | **Apples-to-Apples Delta** |
|---|---:|---:|---:|
| **Pre-Qual Idle Free UMA (`head_rank0` / `worker_rank1`)** | `3,050.0 / 4,641.0 MiB` | **`4,000.7 / 5,106.5 MiB`** | **`+950.7 / +465.5 MiB` reclaimed** |
| **Post-Qual Settled Free UMA (`head_rank0` / `worker_rank1`)** | `3,921.9 / 4,969.6 MiB` *(post-replay)* | **`3,704.1 / 4,792.1 MiB`** | **`2.41× / 3.12×` `1,536 MiB` floor** |
| **Cold Prefill `~13K` / `~52K`** (`cached=0`) | `6,299.7` / `7,246.8 tok/s` | **`6,285.3` (`1.864 s`) / `7,254.9 tok/s` (`6.412 s`)** | **`-0.2%` / `+0.1%`** *(+951 MiB UMA!)* |
| **Cold Prefill `~109K` / `~180K` / `~361K`** (`cached=0`) | `7,359.5` / `7,309.9` / `7,237.9 tok/s` | **`7,368.3` / `7,365.6` / `7,247.3 tok/s`** *(K3 peak `7,426`)* | **`+0.1%` / `+0.8%` / `+0.1%`** |
| **Long Cold → Hot RAM APC NIAH (`324.8K`, `FALCON-635463`)** | `7,161.7 tok/s` → `0.963 s` (`374.0K`) | **`7,217.8 tok/s` (`45.00 s`) → `0.874 s` (`371,606.4 tok/s`, `99.95%`)** | **Sub-0.9 s hot `325K` NIAH · `PASS`** |
| **`8K` Warm-Context Decode `c=1` / `c=4`** | `81.3` (`51.42 ms`) / `220.2` (`70.00 ms`) | **`86.27 tok/s` (`49.72 ms`, `Y=4.29`) / `234.33 tok/s` (`68.28 ms`, `Y=3.96`)** | **`+6.2%` / `+6.4%` (`-3.3% / -2.5%` step)** |
| **`8K` Warm-Context Decode `c=8`** | `316.51 tok/s` (`95.73 ms`, `Y=3.71`) | **`350.89 tok/s` (`85.93 ms`, `Y=3.69`)** | **`+10.9%` tps · `-10.2%` step (`-9.80 ms`)** |
| **`8K` Warm-Context Decode `c=10`** | `343.91 tok/s` (`106.37 ms`, `Y=3.60`) | **`420.35 tok/s` (`95.78 ms`, `Y=3.95`)** | **`+22.2%` tps · `-10.0%` step (`-10.59 ms`)** |
| **`100K` Warm-Context Decode `c=1` / `c=4`** | `75.66` (`51.88 ms`) / `191.31` (`77.33 ms`) | **`76.20 tok/s` (`50.58 ms`, `Y=3.87`) / `214.34 tok/s` (`71.82 ms`, `Y=3.81`)** | **`+0.7%` / `+12.0%` (`-7.1%` `c=4` step)** |
| **`100K` Warm-Context Decode `c=10`** | `306.57 tok/s` (`121.62 ms`, `Y=3.65`) | **`338.31 tok/s` (`112.98 ms`, `Y=3.77`)** | **`+10.3%` tps · `-7.1%` step (`-8.64 ms`)** |
| **Mixed `c=4` Decode + `~110K` (`87.1K`) Cold PF** | `ITL p95 126.5 ms` (`p99` spikes `247–576 ms`) | **`PF 3,199.2 tok/s` · `Dec 21.07/req` · `ITL p50/p95/p99/max = 109.5/125.3/129.6/135.0 ms`** | **Smooth `135.0 ms` hard max ITL** |
| **Structural `copy_v3` Code-Edit & `Long-Copy`** | `202.81 tok/s` *(Arm 0 `copy_v3`)* / `274.07` | **`239.98 tok/s` `copy_v3` (`241.0` iso, `Y=21.39`) · `274.54 tok/s` `Long-Copy`** | **`+18.3%` (`+18.8%` iso) · `0` doom loops** |
| **C++ Peer KV Streaming (`--memory 64m` cgroup)** | `391.3 MiB/s` (`20.45 MiB` `RssAnon`) | **`780.6 MiB/s` 4-stripe ARM64 `crc32c` (`24.45 MiB` `RssAnon`, `QD 16→2→16` QoS)** | **`2.00×` peer BW · `<25 MiB` RSS · `0` OOM** |

---

## 3. Table 2 — Data-Driven Per-Slice Silicon Promotion Matrix (`5` Wave-1 + `8` Wave-2 Promoted, `6` Held at `0`)

Every `SPARK_V071_*` and `SPARK_V080_*` flag defaults to **`0`** in `.env.example`, `start.sh`, and `docker/Dockerfile.v080` for drop-in backward compatibility, and was tested **1-by-1 in isolation** against Arm 0 (`SPARK_ENGRAM_SLRU=1`, all `V071/V080=0`) at locked `2418 MHz` before qualifying the combined winning arm:

| Wave / Slice | Env Flag | Qualified Preset | Isolated & Combined `2× GB10` Silicon Evidence (`2418 MHz`) |
|---|---|---:|---|
| **P0 `#528` (Unconditional)** | `SPARK_ENGRAM_SLRU=1` *(packed scales)* | **`1` (Always On)** | **MANDATORY FIX:** Restores `96 B` UE8M0 scales per SLRU slot (`PLE_SLRU_PACKED_SCALES_V080`); `aba10` **`10/10` `0.000000` bit-exact** vs `SLRU=0`, `parity_100` **`100/100` `0.000000`**. |
| **Wave 1 (`v0.7.1`) Diag** | `SPARK_V071_EAGER_DIAG` | **`1` (PROMOTE)** | **PROMOTED:** Zero-overhead eager/hook diagnostic telemetry; `on=22, idle=9, off=0, fallbacks=0`. |
| **Wave 1 (`v0.7.1`) Router** | `SPARK_V071_PREFIX_ROUTER` | **`1` (PROMOTE)** | **PROMOTED:** Multi-pair LPM TTFT-min + dual-node UMA health router (`Turn-1 10/10`, `LPM 20/20`, `refactor 10/10`, `UMA exclusion 0/6` PASS). |
| **Wave 1 (`v0.7.1`) SLRU Budget** | `SPARK_V071_SLRU_EXACT_BUDGET` | **`1` (PROMOTE)** | **PROMOTED:** Exact total-footprint Engram SLRU byte accounting (payload + `96 B` scales + hash/slot metadata); Wave 1 UMA `+671 / +376 MiB` vs Arm 0. |
| **Wave 1 (`v0.7.1`) UMA Guard** | `SPARK_V071_UMA_TIER_GUARD` | **`1` (PROMOTE)** | **PROMOTED:** Transactional pre-boot/post-boot dual-node loaded-baseline `MemAvailable` guard preventing unsafe KV/SLRU storage expansion. |
| **Wave 1 (`v0.7.1`) Fairness** | `SPARK_V071_PRIORITY_FAIRNESS` | **`1` (PROMOTE)** | **PROMOTED:** Turns `priority_flood` from Arm 0 FAIL (`T1=3.18 s, T2=3.86 s, D2=5.69 s`) into **`5/5` PASS** (`D2=1.99–2.10 s`, `0 ms` `-10` flood `fg<=1.00 s`, `<5%` ctrl `0.311 s < 0.70 s`). |
| **Wave 2 `K1a` Persistent `mhc`** | `SPARK_V080_MHC_PERSIST` | **`1` (PROMOTE)** | **PROMOTED:** `100/100 0.000000`; `180K` PF `7,398 tok/s`, `361K` PF `7,302`, best isolated Mixed PF **`3,376.4 tok/s`**, `8K c=10` `386.2 tok/s`, UMA `3,375 / 4,928 MiB`. |
| **Wave 2 `K2` Indexer Strip v2** | `SPARK_V080_INDEX_STRIP_V2` | **`1` (PROMOTE)** | **PROMOTED:** 48-CTA persistent L2-ring scorer + 128T radix + L20 saved-score zero-rescore (`L20 6/6 exact 0.0`, `100/100 0.000000`, `13K` PF `6,303`, **`head_rank0` UMA `4,076 MiB` `+1,027 MiB`**). |
| **Wave 2 `K3` Streaming `FC2`** | `SPARK_V080_FC2_CS` | **`1` (PROMOTE)** | **PROMOTED:** `.cs` streaming stores avoid 24 MiB L2 thrash (`100/100 0.000000`, fastest PF **`109K=7,422 / 180K=7,426 / 361K=7,332 tok/s`**, `8K c=1/2/4/8 = 49.4/54.6/63.1/94.2 ms`, `100K c=8/10 = 318.9/329.6`). |
| **Wave 2 `K4a` 32H Sparse MLA** | `SPARK_V080_SMLA32` | **`1` (PROMOTE)** | **PROMOTED:** Eliminates 2×-KV-dequantizing 16H `extend_compact` at `M=7..19` (`100/100 0.000000`, `8K c=1` `91.6`, isolated **`8K c=10` `401.7 tok/s` (`98.4 ms`)**, combined **`420.4 tok/s` (`95.8 ms`)**, `100K c=4` `238.4`). |
| **Wave 2 `S2a` `CopyDrafter` v3** | `SPARK_V080_COPY_V3` | **`1` (PROMOTE)** | **PROMOTED:** Structural token-class copy drafting (`100/100 0.000000`, `copy_v3` **`202.8 → 241.0 tok/s` `+18.8%`** isolated / **`240.0 tok/s` `+18.3%`** combined, `Y = 21.39 tok/step`). |
| **Wave 2 `S2b` SLRU Recall** | `SPARK_V080_RECALL_SLRU` | **`1` (PROMOTE)** | **PROMOTED:** 2-segment probationary/protected SLRU recall + strict authenticated tenant isolation (`SPARK_RECALL_SINGLE_TENANT=0` default; `Long-Copy` `279.9 tok/s` iso / `274.5` comb, `0` doom loops). |
| **Wave 2 `KV2` `kvpeer_v080` v2** | `SPARK_V080_KVPEER_V2` | **`1` (PROMOTE)** | **PROMOTED:** 6 MiB pooled-slab `io_uring` QD8 + ARM64 `crc32c` + C `SKVB` receiver (`--memory 64m`: **`780.6 MiB/s`** 4-stripe = **`2.0×`** `v0.7.0`, `RssAnon = 24.45 MiB`, `OOM=False`, `100/100 0.000000`). |
| **Wave 2 `KV3` 3-Tier NVMe QoS** | `SPARK_V080_NVME_QOS` | **`1` (PROMOTE)** | **PROMOTED:** Shared `DS41QOS5` `.qos` page throttles Tier-2 writes **`QD 16 → 2 → 16`** under Tier-0 reads + dead-PID lease reclaim (`PASS`, live UMA `3,828 / 4,956 MiB`). |
| **Wave 2 `K1b` Decode `mhc`** | `SPARK_V080_MHC_DECODE` | **`0` (HOLD)** | **HELD `0`:** `100/100 0.000000` parity, but cooperative grid sync overhead on small decode batches regressed `8K c=4` (`66.1 → 77.3 ms`) and `8K c=10` (`116.3 → 157.3 ms`). |
| **Wave 2 `K4b` `SMLA_TAIL` Split** | `SPARK_V080_SMLA_TAIL` | **`0` (HOLD)** | **HELD `0`:** `100/100 0.000000` (`8K c=8 = 90.35 ms`, `100K c=1 = 49.02 ms`), but `SMLA32=1` alone was faster at `8K c=10` (`98.4 vs 108.1 ms`) and `100K c=8` (`118.4 vs 133.7 ms`). |
| **Wave 2 `S1a` Online Spec EWMA** | `SPARK_V080_SPEC_EWMA` | **`0` (HOLD)** | **HELD `0`:** `100/100 0.000000` & strong `c=1` wins (`prose +17.6%`, `code +7.7%`, `json +7.4%`), but depth-7 preallocation regressed diverse `json c=4/8/10 (-14.9%/-9.3%/-5.3%)` & `prose c=8/10 (-5.1%/-4.4%)`. |
| **Wave 2 `KV2-ZC` `MSG_ZEROCOPY`** | `SPARK_V080_KV_ZEROCOPY` | **`0` (HOLD / Bug)** | **HELD `0` (Follow-Up Bug):** Under 4-stripe `229,376 B` chunked `/v1/kv/blocks/fetch-batch` streaming, `KV_ZEROCOPY=1` caused mid-stream `IncompleteRead(884741 read, 950595 expected)` on both `64m` & `128m` (`OOM=False`); `KV_ZEROCOPY=0` passes 100% at `780.6 MiB/s`. |
| **Research Vision MXFP8** | `SPARK_V080_VISION_MXFP8` | **`0` (HOLD / Bug)** | **HELD `0` (Research Opt-In Bug):** Hits `KernelNotPreparedError: _mxfp8_gemm(1024, 512)` during `prepare.bind_declared` because ViT `(N, K)` shapes require pre-freeze `prepare.declare(...)` registration. |
| **Hardware-Gated KV Expansion** | `SPARK_V080_EXPANDED_KV` | **`0` (Opt-In)** | **HARDWARE-GATED OPT-IN:** Expands KV to `1.25 / 1.50 GiB` + `128 MiB` SLRU only when `SPARK_V071_UMA_TIER_GUARD=1` verifies dual-node baseline idle `MemAvailable >= 4,800 MiB`. |

---

## 4. Table 3 — All `13 / 13` Silicon Qualification Gates (`deepseek-v41-1214-spark:v0.8.0`, `sha256:89944176`)

| # | Qualification Gate | Live `2× GB10` Silicon Result (`2418 MHz`, `ENABLE_VISION=1`, `524K` ctx) | Status |
|---:|---|---|---|
| 1 | **`GET /v1/spark/status` Hook Ledger** | `version="v0.8.0"` · **`30` registered hooks** (`on=22, idle=9, off=0, total_fallbacks=0` merged; `0` API/Head/Worker log errors) | **PASS** |
| 2 | **P0 `#528` `aba10` (`SPARK_ENGRAM_SLRU=1`)** | **`10 / 10` `0.000000` bit-exact** vs `SLRU=0` proof (`pt=36 lp0 = -0.074682`, `d12 = 0.0`, `thinkOFF pt=9,11,16,24` all `0.000000`) | **PASS (`0.000000`)** |
| 3 | **`parity_100` Greedy + Concurrent Stress** | **`100 / 100`** exact text + SHA-256 + passkey hits vs `SLRU=0` golden ref (`mismatch_count = 0`, **`max_lp0_diff = 0.000000`**, `113/113` bg decodes OK, `sink_delta = 0`) | **PASS (`100/100`)** |
| 4 | **`l20` Layer-20 Interleaved Pause/Resume** | `6 / 6` long prefill probes interleaved with **`238` concurrent short prefills**: **`exact_eq_vs_solo = 6/6`, `tok0_lp_max_diff = 0.0`, `sink_delta = 0`** | **PASS (`6/6` exact)** |
| 5 | **`priority_flood` (`5/5` + `0 ms` Flood + `<5%` Ctrl)** | **`5 / 5` preemption** (`router 0.659–0.668 s`, `chat_87k 2.290–2.328 s`, `Case D 1.816 s`, `Case D2 2.100 s`) · `0 ms` `-10` flood (`51` ctrl, `0` err, **`fg_max = 1.000 s`**) · `<5%` ctrl max **`0.311 s < 0.70 s`** | **PASS (`5/5` + flood)** |
| 6 | **`long_copy` (`CopyDrafter` v3 + `COPY_524K`)** | `946` tokens in `3.887 s` (`ttft = 0.445 s`) = **`274.54 tok/s` decode / `243.35 tok/s` E2E** (`has_doom_loop = false`); `copy_v3` **`239.98 tok/s` (`+18.3%`, `Y=21.39`)** | **PASS** |
| 7 | **`dsml_tools` Parallel Tool Round-Trip** | `2` parallel DSML tool calls (`turn1 = 0.982 s`) + `role="tool"` synthesis (`turn2 = 0.494 s`, `0` errors) | **PASS** |
| 8 | **`vision_3img` Multimodal ViT** | 3-image ordering (`Red / Green / Blue`) in **`0.532 s`** (`0` errors) | **PASS** |
| 9 | **`video_mp4` `PyAV` `libx264` Video** | `1,851 B` `libx264` MP4 (`3` decoded frames, `red, green, blue`) in **`0.495 s`** (`0` errors) | **PASS** |
| 10 | **`niah_403k` Long Cold → Hot RAM APC** | `324,784` prompt tokens (`FALCON-635463`): Cold **`44.998 s` (`7,217.8 tok/s`) PASS** → Hot RAM APC **`0.874 s` (`371,606.4 tok/s`, `99.95%` hit) PASS** | **PASS** |
| 11 | **`rst_chaos` TCP `SO_LINGER(1,0)` Aborts** | `20 / 20` mid-stream TCP RST aborts → immediate clean drain (`post_running = 0, post_waiting = 0`) + instant post-chaos recovery (**`0.236 s` TTFT**) | **PASS (`0` leaks)** |
| 12 | **`prefix_router` (`v0.7.1` Multi-Pair)** | Self-tests + token canonicalization + `Turn-1` `10/10` balance + `multi-turn LPM` `20/20` hits + `prompt-refactor` `10/10` balance + `dual-node UMA exclusion` `0/6` | **PASS** |
| 13 | **`kvpeer_qos` (`--memory 64m` + `NVME_QOS`)** | **`780.6 MiB/s`** 4-stripe (`112.0 MiB` in `0.143 s`, ARM64 `crc32c` + legacy `ieee` + `>256` `400` reject), **`RssAnon = 24.45 MiB`**, `OOM=False`, `NVME_QOS` **`QD 16 → 2 → 16`** + dead-PID reclaim | **PASS (`780.6 MiB/s`)** |

**Pre-Release Real-Production Workload Replay (`496` Live Requests · `44` Min · `PASS`):** Prior to tagging `v0.8.0`, the qualified `:v0.8.0` image (`sha256:89944176`) passed an end-to-end 6-phase (`1, 2, 2b, 3, 4, 5, 6`) production-workload replay across **`496` live requests over `44` minutes** (balanced `50/50` across two production deployment profiles): **`84 / 84` (`100%`)** full multi-turn sessions (`34` sessions up to **`240.6K` prompt tokens**, `49` tool turns with **`25 / 25` `100%` valid DSML tool JSON**, `53 / 53` thinking turns, `14 / 14` multimodal vision turns across **`31` real PNG/JPEG images**, `4.31M` RAM prefix hits, `922K` NVMe L2 KV hits, `105,240` spec-accepted tokens, overall decode `ITL p50 / p95 = 50.1 / 59.1 ms`); **`16 / 16`** Layer-20 medium turns (`3.4K–12.1K`) interleaved with **`268 / 268`** `c=6` background decodes (`0` errors); **`48× 768×768` PNG** `PRIORITY` multimodal encoder-cache eviction (`12 / 12` saturation + `8 / 8` chunked evictions + `20 / 20` mixed-priority aux, `0` errors); `180 s` `c=8..10` 3-tier priority soak (`46 / 46` HTTP 200, `0` errors, control TTFT `p50 = 0.84 s`, foreground `ITL p50 = 112.7 ms`); **`20 / 20`** mid-prefill/mid-decode TCP `SO_LINGER` `RST` chaos aborts + `29 / 29` `c=4` canaries draining cleanly to **`running = 0, waiting = 0, kv_cache_usage = 0.0%`** (`0` leaked KV leases); **`6 / 6` `0.000000` bit-exact real-prompt `A-B-A` determinism** across `45` to `222,037` prompt tokens (`45, 2.4K, 8.5K, 27.0K, 148.9K, 222.0K`); and `2,569` continuous 1-second dual-node telemetry samples (`head_rank0` `p01 / p50 / post = 1,803.6 / 3,032.7 / 3,152.5 MiB`, `worker_rank1` `min / p01 / p50 / post = 3,137.0 / 3,468.0 / 4,780.0 / 4,794.0 MiB`, `0` memguard trips, `0` log errors across all 7 targets, `0` crashes, `0` NaN, `0` fallbacks, `0` reboots).

---

## 5. Silicon-Qualified `v0.8.0` Winning Launch Recipe (`100%` Prompt-Agnostic · `0-ULP` Lossless)

Build `:v0.8.0` on top of verified `deepseek-v41-1214-spark:v0.7.0` (`sha256:4e013212...`) via `./scripts/build_v080.sh` (or `./start.sh build-v080`), then launch with the exact 13-flag (`5` Wave-1 + `8` Wave-2) silicon-qualified winning preset:

```bash
IMAGE=deepseek-v41-1214-spark:v0.8.0 \
  ENABLE_VISION=1 \
  SPARK_ENGRAM_SLRU=1 \
  SPARK_TRELLISMX_BANDED_SP=1 \
  SPARK_TRELLISMX_PREPACK_SP=1 \
  SPARK_COPY_FIRST_PARTIAL=1 \
  SPARK_COPY_DRAFTER_DUAL_WINDOW=1 \
  SPARK_SCHEDULER_POLICY=priority \
  MEMGUARD_MIN_AVAIL_MIB=1536 \
  SPARK_UMA_ADMISSION_FLOOR_MIB=1536 \
  SPARK_V070_L2_ONCE=1 \
  SPARK_V070_L2_PERSIST_MB=12 \
  SPARK_V070_PREFILL_POOL=1 \
  SPARK_V070_COPY_ELISION=1 \
  SPARK_V070_MTP_FRM=1 \
  SPARK_V070_MTP_FRM_CACHEABLE=1 \
  SPARK_V070_ENGRAM_RIGHTSIZE=1 \
  SPARK_V070_ENGRAM_PAR_QD=64 \
  SPARK_V070_OUTPUT_SLICE=1 \
  SPARK_V070_RP2_HIST=1 \
  SPARK_V070_WQA_MESH=1 \
  SPARK_V070_COPY_524K=1 \
  SPARK_V070_KVPEER_STREAM=1 \
  SPARK_V071_EAGER_DIAG=1 \
  SPARK_V071_PREFIX_ROUTER=1 \
  SPARK_V071_SLRU_EXACT_BUDGET=1 \
  SPARK_V071_UMA_TIER_GUARD=1 \
  SPARK_V071_PRIORITY_FAIRNESS=1 \
  SPARK_V080_MHC_PERSIST=1 \
  SPARK_V080_INDEX_STRIP_V2=1 \
  SPARK_V080_FC2_CS=1 \
  SPARK_V080_SMLA32=1 \
  SPARK_V080_COPY_V3=1 \
  SPARK_V080_RECALL_SLRU=1 \
  SPARK_V080_KVPEER_V2=1 \
  SPARK_V080_NVME_QOS=1 \
  SPARK_RECALL_SINGLE_TENANT=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,garbage_collection_threshold:0.5 \
  ./start.sh serve
```

> **Operational Notes:**
> 1. **Multi-Tenant vs Single-Tenant Cross-Session Recall:** `SPARK_RECALL_SINGLE_TENANT=0` (default) enforces fail-closed authenticated tenant isolation across `CrossSessionCopyBank` and `DS41QHB2` snapshots (never trusting unverified `sampling_params.extra_args`). Dedicated single-tenant deployments may opt into `SPARK_CROSS_SESSION_COPY=1 SPARK_RECALL_SINGLE_TENANT=1`.
> 2. **Peer KV Sidecar (`scripts/kvpeer_v080.py`):** Launch with `SPARK_V080_KVPEER_V2=1 SPARK_V080_NVME_QOS=1 SPARK_V080_KV_ZEROCOPY=0` inside `--memory 64m` for **`780.6 MiB/s`** 4-stripe ARM64 `crc32c` streaming at **`24.45 MiB` `RssAnon`**. Keep `SPARK_V080_KV_ZEROCOPY=0`, `SPARK_V080_VISION_MXFP8=0`, `SPARK_V080_MHC_DECODE=0`, `SPARK_V080_SMLA_TAIL=0`, and `SPARK_V080_SPEC_EWMA=0` per Table 2.
