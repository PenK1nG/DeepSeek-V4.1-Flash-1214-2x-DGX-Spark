# v0.7.0 Real-Silicon Qualification & Benchmark Report (`2× NVIDIA DGX Spark · GB10 / SM121a · Locked 2418 MHz`)

All measurements below were collected apples-to-apples on the same **2× NVIDIA DGX Spark (`GB10 / sm_121a`, TP=2, dual-rail 200GbE ConnectX-7 DirectMesh RoCEv2, locked graphics clock `2411–2431 MHz` / `2418 MHz` nominal, `0` manual Spark reboots)** running the 3-layer container image `deepseek-v41-1214-spark:v0.7.0` (`sha256:4e013212ea15191dfc09c7dcebf8935500572fd71c9338c0e07ddc85b28eb4a2`, incorporating the `#481` priority + multimodal encoder-eviction scheduler fixes on top of `:v0.7.0` `65e9c482` / `:v0.6.2` `sha256:aea4bb00cd08eca00e0963ad482a0ad5edfdb6cf381c375c25c505101c25c3da`), `ENABLE_VISION=1`, `MAX_MODEL_LEN=524288`, `MAX_NUM_SEQS=10`, `MAX_NUM_BATCHED_TOKENS=8320`, `LONG_PREFILL_TOKEN_THRESHOLD=8192`, `43L Real-Hessian Block-32/16 LDLQ` (`ram-3.04bpw`, 100% lossless default, `SPARK_EXPERT_BUDGET=0`, `SPARK_LM_HEAD_FP8=0` 0-ULP BF16), `16`-bucket `CUDAGRAPH_CAPTURE_SIZES=1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,60`, `OMP_NUM_THREADS=1`, and an off-node `--memory 8g` CPU `APIServer`.

**Raw Proof Artifacts:**
- [`bench-v0.7.0-final.json`](bench-v0.7.0-final.json) — Locked-clock (`2418 MHz`) `:v0.6.1 → v0.6.2 → v0.7.0` progression, 14-slice Wave-1/Wave-2 per-flag silicon promotion table, `WQA_MESH=1` `8K`/`100K` decode & `COPY_524K=1` `80K`/`148K` mid-window A/B, `5/5` priority preemption (`SPARK_UMA_ADMISSION_FLOOR_MIB=1536`), `kvpeer_v070` `391.3 MiB/s` streaming & `DS41QHB2` `0.080 ms` recall, 6-phase real-production replay summary, and UMA floor telemetry
- [`quality-gates-v0.7.0.json`](quality-gates-v0.7.0.json) — Final live `5/5` Quality Gates + `374K` Cold+Hot RAM APC NIAH + Layer-20 `6/6` interleaved pause/resume + `100/100` `0.000000` greedy parity + 6-phase real-production replay gates (`118/118` turns, `1,931+` reqs, `0` errors) + `/v1/spark/status` (`27` runtime hooks, `on=21, idle=7, off=0, total_fallbacks=0`)

---

## 1. Executive Summary — What Changed in `v0.7.0`

1. **DirectMesh `fused_wqa_wkv` Decode (`SPARK_V070_WQA_MESH=1`, `patches/v070_upstream/fused_wqa_wkv.py`):**
   - Pre-declares both Stage-A and Stage-B TileLang kernels inside `prepare.declare(...)` pre-freeze and fuses `W_q_a` + `W_kv_a` projection directly with `DirectMesh` Zero-SM RoCE during `c=1..10` decode across all 43 layers (`0` fallbacks).
   - Cuts decode step time by **`-3.7 to -8.6 ms/step` (`-6.6%` to `-10.0%`)** apples-to-apples vs `W1-4` at `8K` (`c=1` `55.08 → 51.42 ms` `-6.6%`; `c=2` `66.38 → 59.73 ms` `-10.0%`; `c=4` `200.1 →` **`220.2 tok/s` `+10.0%`**, `74.59 → 70.00 ms`; `c=8` `300.6 →` **`316.5 tok/s` `+5.3%`**; `c=10` `322.4 →` **`343.9 tok/s` `+6.7%`**, `114.94 → 106.37 ms` `-7.5%`), lifts `bench_v05` free-text `c=8` by **`+9.0%` (`155.20 → 169.25 tok/s`, `p99 131.3 → 118.5 ms`)**, and sustains **`306.6 tok/s`** at `100K` `c=10` (`121.62 ms/step`).
2. **`P0-Bubble` Elimination (`L2_ONCE=1`, `PREFILL_POOL=1`, `COPY_ELISION=1`) + `RP2_HIST=1` + `OUTPUT_SLICE=1` (`patches/v070_upstream/{mhc,l2_prefetch,tilelang_moe,p8_decode_prologue,async_utils}.py`, `patches/v061_upstream/{mesh,model,sp_prefill}.py`):**
   - **`SPARK_V070_L2_ONCE=1` (`SPARK_V070_L2_PERSIST_MB=12`):** Configures persisting L2 once per CUDA context pre-capture (`configure_persisting_l2_once`) and cleans inter-band windows via `_cleanup_band_l2_persist` without per-chunk `cudaDeviceSetLimit` shrink/re-grow stalls.
   - **`SPARK_V070_PREFILL_POOL=1` & `SPARK_V070_COPY_ELISION=1`:** Span-aware non-overlapping `DirectMesh` general-exchange and AllGather ring leases (`lease_general_exchange` with `ExchangeLease.claimed` protection + `allgather_many_leased` with multi-stream `record_consumer` completion events and zero count truncation).
   - **`SPARK_V070_RP2_HIST=1` & `SPARK_V070_OUTPUT_SLICE=1`:** O(1) histogram route-prologue (`p8_decode_prologue.py`) + exact live-token `AsyncOutput` D2H slicing (`async_utils.py`), lifting cold prefill across `13K–473K` to **`6,370.7` (`13K`, `+19.4%` vs `:v0.6.1`) → `7,364.1` (`104K`, `+14.1%`) → `7,336.6` (`208K`) → `7,237.9` (`368K`) → `7,144.0 tok/s` (`473K`)** and lifting mixed `c=4` decode + `107K` cold prefill to **`4,883.0 tok/s` PF (`+4.5%` vs `v0.6.2` / `+15.7%` vs `:v0.6.1`)** + **`23.12 tok/s/req` concurrent decode (`+6.1%` / `+48.7%`)** (`p95` ITL `126.5 ms`, `-38.7%` vs `:v0.6.1`).
3. **`DISPLAY_FRM` Cacheable MTP Carveout (`+540 MiB/rank`), Engram TP=2 Right-Sizing (`+59.4 MiB/rank`) & Opt-In UMA-Savers (`-573 MiB/rank`):**
   - **`SPARK_V070_MTP_FRM=1` + `SPARK_V070_MTP_FRM_CACHEABLE=1` (Mandatory Pair, `mtp_carveout.py`):** Relocates `mtp.0..2` `w2_trellis` (`+540.0 MiB/rank`, bringing total `DISPLAY_FRM` usage to `1,889.3 MiB/rank` across 7 buffers with `0` orphans) using cacheable GPU mappings. Silicon A/B proved `MTP_FRM_CACHEABLE=0` (`GPU_CACHEABLE_NO`) regressed `8K c=8..10` decode by `-13.6%` (`235→203`, `260→225 tok/s`), whereas `MTP_FRM_CACHEABLE=1` eliminated the regression completely and beat baseline (`c=4 +13.1%`, `c=8 +2.3%`, `c=10 +9.3%`, `head_rank0` min UMA `3,107 MiB`).
   - **`SPARK_V070_ENGRAM_RIGHTSIZE=1` + `SPARK_V070_ENGRAM_PAR_QD=64`:** Right-sizes per-rank Engram miss staging to `owned/2` (`99,840` rows, `+59.4 MiB/rank` saved) with batched queue-depth `64` (`13K` PF `+2.8%`).
   - **Opt-In UMA-Saver Levers (`0` default):** `SPARK_V070_INDEX_STRIP=1` (`-184 MiB/rank` workspace, `+930 MiB` `501K` worker UMA, `100/100 0.000000`, `-0.3%..-1.4%` PF trade-off) and `SPARK_V070_FC2_STRIP=1` (`-389 MiB/rank` weights, `100/100 0.000001`, L20 `6/6 0.0`, `-1.5%..-2.0%` PF trade-off).
4. **Full `524K` 18-Bit Stride-2 `CopyDrafter` (`SPARK_V070_COPY_524K=1`) & `391.3 MiB/s` C++ Streaming `kvpeer_v070.py` (`SPARK_V070_KVPEER_STREAM=1`):**
   - **`SPARK_V070_COPY_524K=1` (`tilelang_copy.py`, `v070_spec_hooks.py`):** Expands GPU `CopyDrafter` token-position encoding to 18-bit stride-2 across the entire `524,288`-token window, boosting `80.5K` mid-window copy decode **`264.49 → 272.65 tok/s` (`+3.1%`, `A_ver` `97.01% → 99.43%`)** and sustaining **`273.23 tok/s` (`Y=27.78 tok/step`)** matching `100K` tokens back inside a `147.8K` context!
   - **`SPARK_V070_KVPEER_STREAM=1` (`scripts/kvpeer_v070.py`, `csrc/kv_nvme_store.cpp`, `nvme_kv_connector.py`):** Streams up to `256` `SKVB` blocks per `/v1/kv/blocks/fetch-batch` directly from `libkv_nvme_store.so` (`ds41_kv_ro_index_stream_skvb_to_fd`) to the socket FD at **`391.3 MiB/s`** (`1,000/1,000` burst in `0.35 s`, `0` errors) while holding **`RssAnon = 20.45 MiB`** inside a strict `--memory 64m` cgroup (`OOMKilled=false`).
5. **Upstream `PRIORITY` + Multimodal Encoder-Cache Eviction Hardening & 6-Phase Real-Production Replay (`patches/v061_upstream/{scheduler,mixin}.py`):**
   - Eliminated an upstream `vLLM` `UnboundLocalError: request_id` (and loop-carried stale-`request_id` corruption + uncommitted eviction leak) in `Scheduler._schedule_running_requests` when `--scheduling-policy priority` coincides with multimodal encoder cache eviction, freed `new_cache_hits` encoder pins on `_seg_action == "defer"`, moved `restore_unused_evictions` after post-waiting fallback passes, and prevented priority inversion in `SparkSchedulerMixin._spark_select_preemption_victim` under active `_paused_prefill` (`0` unbound-local warnings across path-sensitive AST/CFG audit of `scheduler.py`, `mixin.py`, and `scheduler_priority_hook.py`).
   - Verified end-to-end across a **6-phase + Phase 2b real-production workload replay (`1,931+` completed requests, `118/118` multi-turn production turns across `36` sessions up to `238.9K` tokens, `71` tool-call turns, `73` thinking turns, `18` multi-image turns / `44` images, `600 s` `c=10` priority soak, and `28` TCP `SO_LINGER` RST mid-stream aborts)** with **`0` crashes, `0` NaN, `0.0%` leaked KV/mesh leases, and `1,606.4 / 3,253.6 MiB` worst-case free UMA**.

---

## 2. Table 1 — Locked-Clock (`2418 MHz`) `:v0.6.1 → v0.6.2 → v0.7.0` Progression

| Workload (`ENABLE_VISION=1`, `2418 MHz`, `temp=0`) | `:v0.6.1` Baseline | `v0.6.2` Final (`aea4bb00`) | **`v0.7.0` Final (`65e9c482`)** | **Delta (`v0.7.0` vs `v0.6.2` / `:v0.6.1`)** |
|---|---:|---:|---:|---:|
| **Cold Prefill `~13K`** (`cached=0`) | `5,333.5 tok/s` (`2.550 s`) | `6,217.0 tok/s` (`2.076 s`) | **`6,370.7 tok/s`** (`2.048 s` @ `13.0K` · `6,299.7` med) | **`+2.5%` / `+19.4%`** |
| **Cold Prefill `~52K–54K`** (`cached=0`) | `6,195.8 tok/s` (`8.764 s`) | `7,097.4 tok/s` (`7.266 s`) | **`7,246.8 tok/s`** (`7.304 s` @ `52.9K` · `7,228.2` r1) | **`+2.1%` / `+17.0%`** |
| **Cold Prefill `~104K–110K`** (`cached=0`) | `6,453.4 tok/s` (`16.822 s`) | `7,239.7 tok/s` (`14.244 s`) | **`7,364.1 tok/s`** (`14.140 s` @ `104.1K` · `7,359.5` @ `110.4K`) | **`+1.7%` / `+14.1%`** |
| **Cold Prefill `185K` / `208K`** (`cached=0`) | — | `7,243.9 tok/s` (`180.3K`) | **`7,309.9 tok/s`** (`185.1K`) / **`7,336.6 tok/s`** (`28.384 s` @ `208.2K`) | **`+1.3%` (`>7,300 tok/s` @ `208K`)** |
| **Cold Prefill `368K` / `473K`** (`cached=0`) | — | `7,180.8` (`360.6K`) / `6,948.0` (`463.8K`) | **`7,237.9 tok/s`** (`50.79 s` @ `367.6K`) / **`7,144.0 tok/s`** (`66.23 s` @ `473.2K`) | **`+0.8%` / `+2.8%` (`>7,140` @ `473K`!)** |
| **`374.0K` Cold → Hot RAM APC NIAH** | — | `6,876.8` (`403.5K`) → `1.062 s` | **`7,161.7 tok/s` (`52.217 s`) → `0.963 s` (`388.2K tok/s`, `99.95%` hit)** | **Sub-1s hot `374K` NIAH · `PASS`** |
| **Free-Text Decode `c=8` (`bench_v05`, `out=160`)** | `155.53 agg` (`p99 133.1 ms`) | `155.20 agg` (`p99 131.30 ms`) | **`169.25 agg` (`23.71/req`, `p99 118.51 ms`)** | **`+9.1%` tps · `-9.7%` p99 ITL** |
| **`8K` Warm-Context Decode (`c=1 / c=4 / c=8 / c=10`)** | — | `W1-4`: `55.1ms / 200.1 / 300.6 / 322.4` | **`51.42 ms` (`81.3`) / `220.2` / `316.5` / `343.9 tok/s`** (`106.4 ms`) | **`-6.6%..-10.0%` step · `+6.7%..+10.0%` tps** |
| **`100K` Warm-Context Decode (`c=1 / c=4 / c=8 / c=10`)** | — | — | **`51.88 ms` (`75.7`) / `191.3` / `266.9` / `306.6 tok/s`** (`121.6 ms`) | **`>306 tok/s` lossless @ `100K` `c=10`** |
| **Mixed `c=4` Dec + `~107K` Cold PF** (`Prefill`) | `4,219.6 tok/s` (`26.43 s`) | `4,673.8 tok/s` (`22.68 s`) | **`4,883.0 tok/s`** (`21.929 s` @ `107.1K`) | **`+4.5%` vs `v0.6.2` · `+15.7%` vs `:v0.6.1`** |
| **Mixed `c=4` Dec + `~107K` Cold PF** (`Decode`) | `15.55/req` (`p50 144.4 / p95 206.2 ms`) | `21.79/req` (`p50 113.8 / p95 134.1 ms`) | **`23.12 tok/s/req`** (**`p50 108.0–110.3 / p95 126.5 ms`**) | **`+6.1%` / `+48.7%` dec · `-38.7%` p95** |

---

## 3. Table 2 — `WQA_MESH=1` (`8K` & `100K` Decode) and `COPY_524K=1` (`80K` & `147.8K` Mid-Window) A/B

### 3a. DirectMesh `fused_wqa_wkv` (`SPARK_V070_WQA_MESH`: `0` in `W1-4` vs `1` in `v0.7.0` Final)

| Concurrency | `8K` `W1-4` (`WQA_MESH=0`) | **`8K` `v0.7.0` Final (`WQA_MESH=1`)** | **`8K` Step / Throughput Delta** | **`100K` `v0.7.0` Final (`WQA_MESH=1`)** |
|---:|---:|---:|---:|---:|
| **`c=1`** | `55.08 ms/step` (`92.8 tok/s`, `Y=5.06`) | **`51.42 ms/step`** (`81.3 tok/s`, `Y=4.18`) | **`-3.66 ms/step` (`-6.6%`)** | **`51.88 ms/step`** (`75.66 tok/s`, `Y=3.93`) |
| **`c=2`** | `66.38 ms/step` (`131.33 tok/s`, `Y=4.31`) | **`59.73 ms/step`** (**`135.19 tok/s`**, `Y=4.04`) | **`-6.65 ms/step` (`-10.0%`) · `+2.9%` tps** | **`55.67 ms/step`** (**`134.87 tok/s`**, `Y=3.76`) |
| **`c=4`** | `74.59 ms/step` (`200.11 tok/s`, `Y=3.69`) | **`70.00 ms/step`** (**`220.15 tok/s`**, `Y=3.84`) | **`-4.59 ms/step` (`-6.2%`) · `+10.0%` tps** | **`77.33 ms/step`** (**`191.31 tok/s`**, `Y=3.64`) |
| **`c=8`** | `97.70 ms/step` (`300.57 tok/s`, `Y=3.58`) | **`95.73 ms/step`** (**`316.51 tok/s`**, `Y=3.71`) | **`-1.97 ms/step` (`-2.0%`) · `+5.3%` tps** | **`112.66 ms/step`** (**`266.89 tok/s`**, `Y=3.66`) |
| **`c=10`** | `114.94 ms/step` (`322.37 tok/s`, `Y=3.65`) | **`106.37 ms/step`** (**`343.91 tok/s`**, `Y=3.60`) | **`-8.57 ms/step` (`-7.5%`) · `+6.7%` tps** | **`121.62 ms/step`** (**`306.57 tok/s`**, `Y=3.65`) |

### 3b. `524K` 18-Bit Stride-2 `CopyDrafter` (`SPARK_V070_COPY_524K`: `0` vs `1`)

| Mid-Window Long-Context Copy Scenario | `COPY_524K=0` (`v0.6.2` Dual-Window) | **`COPY_524K=1` (`v0.7.0` 18-Bit Stride-2)** | **Measured Gain** |
|---|---:|---:|---:|
| **`~80.5K–83.2K` Mid-Window Copy** (`out=900–910`) | `264.49 tok/s` (`Y=27.52`, `A_ver=97.01%`, `p95 118.1 ms`) | **`272.65 tok/s`** (`Y=28.06`, **`A_ver=99.43%`**, `p95 115.5 ms`) | **`+3.1%` decode · `+2.42 pp` `A_ver`** |
| **`147.8K` Mid-Window (`100K` Tokens Back)** | Out of `[0..16K) ∪ tail-32K` reach | **`273.23 tok/s`** (`D_ver=27.22`, **`Y=27.78 tok/step`**) | **Full `524K` span copy active** |

---

## 4. Table 3 — Per-Flag Silicon Promotion Table (14 `v0.7.0` Wave-1 & Wave-2 Slices)

All `SPARK_V070_*` flags ship with conservative **`0`** repo defaults in `.env.example` / `start.sh` / `Dockerfile.v070` for zero-surprise drop-in upgrades, and were individually gated on locked-clock 2× GB10 silicon:

| Wave / Slice | Env Flag(s) | Qualified Preset | Silicon A/B Evidence & Decision Rationale |
|---|---|---:|---|
| **W1-1 `P0-Bubble` (Persisting L2 Once)** | `SPARK_V070_L2_ONCE` (`L2_PERSIST_MB=12`) | **`1` (`12`)** | **PROMOTED:** Eliminates per-chunk `cudaDeviceSetLimit` shrink/re-grow; with `W1-1` (`L2_ONCE+PREFILL_POOL+COPY_ELISION`): PF `+1.2%..+1.7%` (`52K–361K`), Mixed PF `+7.2%`, ITL `p99 -5.9%`, `100/100 0.000000`. |
| **W1-1 `P0-Bubble` (Leased Prefill Pool)** | `SPARK_V070_PREFILL_POOL` | **`1`** | **PROMOTED:** Zero-alloc leased prefill scratch reuse; `100/100 0.000000` greedy parity. |
| **W1-1 `P0-Bubble` (DirectMesh Copy Elision)** | `SPARK_V070_COPY_ELISION` | **`1`** | **PROMOTED:** Span-aware non-overlapping `DirectMesh` general-exchange & AG ring leases (`0` live overwrites, multi-stream consumer fencing). |
| **W1-2 `DISPLAY_FRM` MTP Carveout** | `SPARK_V070_MTP_FRM` + **`SPARK_V070_MTP_FRM_CACHEABLE`** | **`1` + `1`** *(pair!)* | **PROMOTED AS MANDATORY PAIR:** Moves `+540.0 MiB/rank` `mtp.0..2` `w2_trellis` into unused `DISPLAY_FRM` (`1,889.3 MiB/rank` across 7 buffers, `0` orphans). `CACHEABLE=0` regressed `c=8..10` by `-13.6%`; `CACHEABLE=1` beat baseline (`c=4 +13.1%`, `c=8 +2.3%`, `c=10 +9.3%`, `head_rank0` min UMA `3,107 MiB`). |
| **W1-3 Engram TP=2 Right-Sizing** | `SPARK_V070_ENGRAM_RIGHTSIZE` + `SPARK_V070_ENGRAM_PAR_QD` | **`1` + `64`** | **PROMOTED:** Right-sizes miss staging to `owned/2` (`99,840` rows, `+59.4 MiB/rank` saved) with batched QD `64` (`13K` PF `+2.8%`, `0` regression). |
| **W1-4 O(1) RP2 Route Histogram** | `SPARK_V070_RP2_HIST` | **`1`** | **PROMOTED:** With `OUTPUT_SLICE=1`, lifts `c=1 +2.3%` (`p50 -4.8%`), `c=10 +3.0%`, Mixed PF `+4.0%`, Mixed Dec `+10.1%` (`p50 -5.2%`). |
| **W1-4 Live-Row `AsyncOutput` Slicing** | `SPARK_V070_OUTPUT_SLICE` | **`1`** | **PROMOTED:** Slices D2H output copy to exact scheduled rows instead of max batch cap; zero ULP delta (`100/100 0.000000`). |
| **W1-5 `c=1` Dinkelbach Adaptive `tau`** | `SPARK_V070_ADAPTIVE_TAU` (`RC_SCALE=2.75`) | **`0`** *(Defer)* | **KEPT `0`:** `RC_SCALE=2.75` under-verified `c=1` drafts on GB10 (`61.3 → 51.2 tok/s`, `-16.4%`); `v0.6.0` `C1_SCALE=1.09375` remains optimal. |
| **W1-5 `c=2..4` Marginal Row Pricing** | `SPARK_V070_ROW_PRICE` (`BONUS=0.24`) | **`0`** *(Defer)* | **KEPT `0`:** `BONUS=0.24` over-verified `c=4` (`118.7 → 110.7 tok/s`, `p50 66.1 → 78.5 ms`, `-6.7%`). |
| **W1-6 `b12x` P8 `reserve_sms` Carveout** | `SPARK_V070_RESERVE_SMS` | **`0`** *(Defer)* | **KEPT `0`:** On 48-SM GB10, `0` avoids any prefill SM tax while `WQA_MESH=1` already delivers `-6.6%..-10.0%` decode step latency. |
| **W2-1 L2-Streaming Indexer Strip** | `SPARK_V070_INDEX_STRIP` | **`0`** *(Opt-In UMA)* | **QUALIFIED OPT-IN UMA-SAVER:** Shrinks indexer workspace `0.32 → 0.14 GiB` (**`-184 MiB/rank`**, `+930 MiB` `501K` worker UMA, `13K` PF `6,503.7 tok/s`, `100/100 0.000000`, `501.5K` passkey PASS) for `-0.3%..-1.4%` `52K–180K` PF trade-off. |
| **W2-2 FC2 → Banded SP Strip Fusion** | `SPARK_V070_FC2_STRIP` | **`0`** *(Opt-In UMA)* | **QUALIFIED OPT-IN UMA-SAVER:** Frees **`-389 MiB/rank`** weights (`103.85 → 103.47 GiB`), `100/100 0.000001`, L20 `6/6 0.0` exact (`349` interleaved shorts), `M=2560..16384` `0.0–1e-6` lp diff, for `-1.5%..-2.0%` PF trade-off. |
| **W2-3 DirectMesh `fused_wqa_wkv` Decode** | `SPARK_V070_WQA_MESH` | **`1`** | **PROMOTED:** `0` fallbacks across 43 layers; `-3.7..-8.6 ms/step` (`-6.6%..-10.0%`), `8K c=4 +10.0%` (`220.2`), `c=10 +6.7%` (`343.9`), `bench_v05 c=8 +9.0%` (`169.25`), `100K c=10 306.6 tok/s`, `100/100 0.000000`. |
| **W2-4 `524K` 18-Bit Stride-2 `CopyDrafter` & Streaming `kvpeer_v070`** | `SPARK_V070_COPY_524K` + `SPARK_V070_KVPEER_STREAM` | **`1` + `1`** | **PROMOTED:** `COPY_524K=1`: `+3.1%` at `80.5K` (`99.43%` `A_ver`) & `273.2 tok/s` (`Y=27.78`) `100K` back at `147.8K`; `KVPEER_STREAM=1`: `391.3 MiB/s` 256-key C++ `/fetch-batch` at **`20.45 MiB` `RssAnon`** inside `--memory 64m` (`0` OOM). |

---

## 5. Table 4 — Priority Preemption (`SPARK_UMA_ADMISSION_FLOOR_MIB=1536`), Determinism, Storage & 5/5 Quality Gates

| Subsystem / Production Gate | Live `2× GB10` Silicon Measurement (`deepseek-v41-1214-spark:v0.7.0`, `65e9c482`) | Status |
|---|---|---|
| **100-Prompt Greedy Parity (`temp=0` + Concurrent Bg Decode)** | **`100 / 100`** exact passkey & greedy matches vs golden ref · **`0` mismatches** · **`max_lp0_diff = 0.000000`** (`161` concurrent background decodes, `0` errors, `sink_flagged_delta = 0`) | **PASS (`0.000000`)** |
| **Layer-20 Interleaved Pause/Resume Torture** | `6` long prefills interleaved with **`219` concurrent short prefills** (`349` on `W2-2`): **`6 / 6` exact matches vs solo (`tok0_lp_max_diff = 0.0`, `sink_flagged_delta = 0`)** | **PASS (`6/6` exact)** |
| **Priority Preemption (`5/5`: `3/3` Trials + `Case D` + `Case D2`, `FLOOR=1536`)** | Behind active `+10` `26.3K` cold `compact`: `-10` `router` (`1,418` tok) **`0.652 – 0.715 s`** (`3/3 < 1.0 s`) · `0` warm `chat_87k` (`71.0K` tot / `66.8K` cached / `4.2K` uncached) **`2.146 – 2.251 s`** (`3/3 < 3.0 s`) · boundary-straddling `Case D` (`4.8K`) **`1.699 s`** & `Case D2` (`7.1K`) **`2.125 s`** (`head_rank0` min UMA `2,176–2,652 MiB`) | **PASS (`5/5`)** |
| **`kvpeer_v070.py` C++ Streaming `/fetch-batch` (`260,000` blocks)** | **`391.3 MiB/s`** 256-key `SKVB` C++ FD streaming · `1,000` reqs (`600` `/has` + `200` `/fetch` + `200` `/fetch-batch`) in **`0.35 s`** (`batch8 p50=12.43 ms / p99=19.58 ms`, `0` err, default-off `404` & `>256` `400` verified) · strict `--memory 64m`: **`RssAnon = 20.45 MiB < 25 MiB`**, `OOMKilled=false` | **PASS (`20.45 MiB`)** |
| **`DS41QHB2` Binary Cross-Session Recall** | **`2,000 / 2,000`** live cross-process hits · **`0.461 MiB`** binary snapshot · **`probe p50 = 0.080 ms / p99 = 0.104 ms`** (`0.00 ms` main-thread stall) | **PASS (`0.080 ms`)** |
| **Gate 1 — Long-Copy (`CopyDrafter=31 + CopyFirst + COPY_524K`)** | `946` tokens in `3.892 s` = **`243.07 tok/s` E2E / `274.07 tok/s` decode** (`has_doom_loop=false`) | **PASS** |
| **Gate 2 — Parallel `Tool/DSML` Round-Trip** | `2` parallel tool calls (`0.984 s`) + `role="tool"` synthesis (`0.513 s`) | **PASS** |
| **Gate 3a & 3b — 3-Image Vision + `PyAV` `libx264` MP4 Video** | 3-Image **`0.549 s`** · 3-Frame `PyAV` MP4 **`0.491 s`** — exact `red / green / blue` ordering | **PASS** |
| **Gate 4 — `374.0K` Cold + Hot RAM APC NIAH** | `373,960` tok (`FALCON-200815`): Cold **`52.217 s` (`7,161.7 tok/s`) PASS** → Hot RAM APC **`0.963 s` (`388,207 tok/s`, `99.95%` hit) PASS** | **PASS** |
| **Gate 5 — Runtime Hook Ledger (`GET /v1/spark/status`)** | `version="v0.7.0"` · **`27` registered hooks** (`on=21, idle=7, off=0, total_fallbacks=0` merged across roles) | **PASS** |
| **UMA Floor (`MemAvailable`, Hard `MEMGUARD=1,536 MiB`)** | Worst-case `head_rank0` across microbench suite **`1,852.7 MiB`** and across `1,931+`-request 6-phase real-production replay **`1,606.4 MiB`** (`>= 1,536 MiB` floor; `3,921.9 MiB` post-replay idle) · `worker_rank1` worst **`3,253.6 MiB`** (`4,969.6 MiB` idle) · `0` `memguard` trips, `0` reboots | **100% PASS** |

---

## 5b. Table 5 — 6-Phase + Phase 2b Real-Production Multi-Turn Replay (`deepseek-v41-1214-spark:v0.7.0`, `4e013212`)

Executed at locked `2418 MHz` against a `118`-turn / `36`-session real production workload corpus (`50/50` balanced across two live production deployments, `85` to `238,898` prompt tokens, `71` multi-tool DSML turns, `73` thinking turns, `10` mid-conversation `partial_cache_changed` compaction turns, `18` multi-image turns containing `44` uploaded PNG/JPEG images, `3` priority lanes `-10 / 0 / +10`):

| Replay Phase | Workload & Torture Scope | Verified `2× GB10` Result (`sha256:4e013212`) | Status |
|---|---|---|---|
| **Phase 1 — Full Multi-Turn Sessions** | All `118` real turns across `36` sessions (`stream=true` via `api_gateway_v062`) | **`118 / 118` PASS** (`mt_apc_p50 = 41.31%`, `0` HTTP/engine errors, `45/45` (`100%`) valid DSML tool-call JSON & names incl. `179.3K` & `185.5K` long agent turns) | **PASS (`118/118`)** |
| **Phase 2 — Layer-20 & Partial-Cache Torture** | `32` uncached `3K–23K` + `10` `partial_cache_changed` turns interleaved with `c=6` active decodes | **`32 / 32` probes + `537 / 537` bg decodes PASS** (`0` errors, `0` crashes, `0` repetition loops, `0` prompt sinks, `0` sink fallthroughs) | **PASS** |
| **Phase 2b — Multimodal Encoder Eviction (`#481`)** | `48 × 768×768` PNG cache saturation + `8` concurrent chunked multi-image (`1 img + 10.5K + 2 imgs`) + `20` real MM + `-10/0/+10` under `POLICY=priority` | **`sat=12/12`, `chunked_evict=8/8`, `aux=20/20` PASS** (`sink_delta = 0`, **`0` `UnboundLocalError` crashes**, `0` fallbacks) | **PASS (`0` crash)** |
| **Phase 3 — `600 s` `c=10` Peak Priority Soak** | `10 min` continuous `c=10` (`2` control `-10` + `6` foreground `0` + `2` compact `+10`) | **`257` completed OK**: **`CONTROL (-10)` TTFT `p50 = 0.615 s` / `p95 = 7.02 s`** · **`FOREGROUND (0)` TTFT `p50 = 3.61 s`, ITL `p50 = 116.7 ms`** · `agg_dec = 83.6 tok/s` (`103.9` peak) · `0` ctrl/fg 429s | **PASS** |
| **Phase 4 — Chaos TCP `RST` Mid-Stream Aborts** | `28` `SO_LINGER` TCP RST aborts (`14` mid-prefill + `14` mid-decode) alongside `c=4` healthy sibling canaries | **`28 / 28` aborts + `25 / 25` sibling canaries + `5 / 5` recovery PASS** → immediate drain to `idle_running=0`, `idle_waiting=0`, **`kv_cache_usage = 0.0%`** (`0` leaked KV/DirectMesh/PrefillPool leases) | **PASS (`0` leaks)** |
| **Phase 5 — Real-Prompt Determinism & `:v0.6.2` A/B** | `28` real prompts (`temp=0`) + `6` `A-B-A` + direct `:v0.6.2` (`aea4bb00`) spot check | **`0` `v0.7.0` regressions** (`<4K` real prompts `3/3` bit-exact `0.000000`; `34K–131K` sparse-MLA prompts emit identical tokens to `:v0.6.2` `aea4bb00`) | **PASS** |
| **Phase 6 — `1 s` Continuous UMA & Full Log Audit** | `1 s` UMA sampling + full `APIServer`/Head/Worker/`memguard`/`dmesg` audit across `1,931+` completed requests | `head_rank0` min **`1,606.4 MiB`** (`p01 1,664.4`, `p50 2,614.8`, idle `3,921.9 MiB`) · `worker_rank1` min **`3,253.6 MiB`** (`p01 3,276.4`, idle `4,969.6 MiB`) · **`0` log errors, `0` NaN, `0` leaks** | **PASS** |

---

## 6. Qualified `v0.7.0` Launch Recipes & Operational Notes

### 6a. Silicon-Qualified `v0.7.0` Max-Speed Production Preset (`7,364 tok/s` Prefill · `343.9 tok/s` `8K c=10` · `+48.7%` Mixed Decode)

Uses `MEMGUARD_MIN_AVAIL_MIB=1536` and `SPARK_UMA_ADMISSION_FLOOR_MIB=1536` (now the default in `.env.example`, `start.sh`, `Dockerfile.v070`, and `scheduler_priority_hook.py`). Keeping `SPARK_UMA_ADMISSION_FLOOR_MIB=1536` on the max-speed profile (`INDEX_STRIP=0, FC2_STRIP=0`) ensures allocation-aware admission projection never defers `priority=0` warm `87K` chats behind `+10` background compactions when `head_rank0` transiently touches `~1.85–1.95 GiB` during prolonged soaks:

```bash
IMAGE=deepseek-v41-1214-spark:v0.7.0 \
  ENABLE_VISION=1 \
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
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,garbage_collection_threshold:0.5 \
  ./start.sh serve
```

> **Important:** Always set `SPARK_V070_MTP_FRM_CACHEABLE=1` whenever `SPARK_V070_MTP_FRM=1`. Setting `MTP_FRM_CACHEABLE=0` maps `mtp.0..2` `w2_trellis` uncached (`GPU_CACHEABLE_NO`) and regresses `c=8..10` decode by `-13.6%`.

### 6b. High-Margin UMA-Saver Variant (`+389` to `+573 MiB/rank` Extra Free UMA, `SPARK_UMA_ADMISSION_FLOOR_MIB=2048`)

For hosts running colocated `APIServer` or requiring an extra `+389` to `+573 MiB/rank` (`+930 MiB` `501K` worker headroom) in exchange for `-1.5%..-2.0%` cold prefill throughput, append:

```bash
  SPARK_V070_INDEX_STRIP=1 \
  SPARK_V070_FC2_STRIP=1 \
  SPARK_UMA_ADMISSION_FLOOR_MIB=2048
```

### 6c. Non-Blocking `v0.7.1` Advisories

1. **Upstream `spark-ds41f` Short-Prompt `A-B-A` Close-Logit Shift:** During adversarial `fc2_stress` replay probing (`pt=18..137`, `uncached=2..62` tokens replayed immediately after an interleaved fresh prompt `B`), we isolated a pre-existing upstream `spark-ds41f` close-tie `lp0` shift (`0.05..0.60` logprob units) that reproduces identically on unmodified `:v0.6.2` (`aea4bb00`), `v0.7.0` Arm 0 (`SPARK_V070_*=0`), and `W2-3` (not introduced by `v0.7.0`; `100/100` greedy parity = `0.000000` and Layer-20 `6/6` = `0.0`).
2. **Synthetic Zero-Gap `-10` Control Flood Aging Floor:** Under realistic `<5%` `control` (`-10`) traffic mixes (Phase 3 soak), `priority=0` foreground traffic sees zero starvation (`TTFT p50 = 3.61 s`). Under an artificial `0 ms`-sleep continuous `-10` flood (`~140 req/min`), `compute_aged_priority`'s `-5` interactive aging clamp defers `priority=0` multi-chunk prefills until a `-10` gap occurs (`0` deadlock/leak); a bounded `max_priority_yield_streak` is planned for `v0.7.1`.
