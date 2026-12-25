# v0.6.2 Real-Silicon Qualification & Benchmark Report (`2× NVIDIA DGX Spark · GB10 / SM121a · Locked 2418 MHz`)

All measurements below were collected apples-to-apples on the same **2× NVIDIA DGX Spark (`GB10 / sm_121a`, TP=2, dual-rail 200GbE ConnectX-7 DirectMesh RoCEv2, locked graphics clock `2418 MHz`, `0` reboots)** running the 2-layer container image `deepseek-v41-1214-spark:v0.6.2` (`sha256:aea4bb00cd08eca00e0963ad482a0ad5edfdb6cf381c375c25c505101c25c3da`), `ENABLE_VISION=1`, `MAX_MODEL_LEN=524288`, `MAX_NUM_SEQS=10`, `MAX_NUM_BATCHED_TOKENS=8320`, `LONG_PREFILL_TOKEN_THRESHOLD=8192`, `43L Real-Hessian Block-32/16 LDLQ` (`ram-3.04bpw`, 100% lossless default, `SPARK_EXPERT_BUDGET=0`, `SPARK_LM_HEAD_FP8=0` 0-ULP BF16), `16`-bucket `CUDAGRAPH_CAPTURE_SIZES=1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,60`, `OMP_NUM_THREADS=1`, and an off-node `--memory 8g` CPU `APIServer`.

**Raw Proof Artifacts:**
- [`bench-v0.6.2-armG-final.json`](bench-v0.6.2-armG-final.json) — Locked-clock (`2418 MHz`) `:v0.6.1` vs `v0.6.2` Arm G comparison, 5-arm `BandedSP`/`PrepackSP` bit-exact qualification ladder (`100/100` `0.00000` `max_lp0_diff`), priority preemption trials, `kvpeer_v062` & `DS41QHB2` benchmarks, and UMA floor telemetry
- [`quality-gates-v0.6.2.json`](quality-gates-v0.6.2.json) — Final live 5/5 Quality Gates + `403.5K` / `463.8K` Cold+Hot RAM APC NIAH + Layer-20 interleaved pause/resume proof + `/v1/spark/status` (`23` runtime hooks, `off=0, total_fallbacks=0`)

---

## 1. Executive Summary — What Changed in `v0.6.2`

1. **Race-Free `ExchangeLease` `BandedSP` + Decoupled `PrepackSP` + Layer-20 `_PausedCandidateSnapshot` (`patches/v061_upstream/`, `patches/spark_ds41_trellismx/{p8_direct_roce,p8_prepack_input,hybrid_moe}.py`):**
   - Integrated the `v0.6.1` Layer-20 `_PausedCandidateSnapshot` pause/resume snapshot invariant across all 19 even layer boundaries `[2..38]` (`patches/v061_upstream/`), eliminating long-context segmented-prefill numerical corruption (`sink_flagged_delta = 0`, `6/6` exact under `276` interleaved short prefills).
   - Replaced unsynchronized `DirectMesh` SP arena reuse with a CUDA-event-fenced **`ExchangeLease`** + disjoint `DirectMesh` sub-arena partitioning across `AB_FFN` halves, explicit `ab_wait_sh_b()` stream ordering, double-buffered pinned H2D expert staging, TP collective capability negotiation (`Gloo` all-AND before enabling custom collectives), and decoupled `PrepackSP` (`SPARK_TRELLISMX_PREPACK_SP=1` works both standalone and fused with `SPARK_TRELLISMX_BANDED_SP=1`).
   - Verified **`100/100` bit-exact (`0` mismatches, `max_lp0_diff = 0.00000`)** at `temp=0` across `13K`–`464K` contexts!
2. **Native Integer Priority Preemption, RAM Prefix-Blindness Fix & 2-Tier Dynamic Mixed Chunking (`scheduler_priority_hook.py`, `dynamic_mixed_prefill_hook.py`):**
   - Fixed upstream vLLM scheduler RAM prefix blindness when `self.connector is None` or async KV offload blocks are in flight, so warm `87K` multi-turn chats (`81.9K` RAM cached + `5.1K` uncached) are scheduled by their **true uncached delta** rather than stalling behind `30K–51K` background compaction prefills (`7.176s → 2.529s`, **`-64.8%`**).
   - Added native integer priority scheduling (`priority`: `-10` router/realtime, `0` interactive chat, `+5` batch/subagent, `+10` compaction) with anti-starvation aging (`SPARK_PRIORITY_AGING_S=30`), solo `+10` Chunk-0 segmentation, `_spark_seg_force_start` priority handoff, step-scoped per-priority `max_parallel_prefills` elevation for `align_prefill_chunks=True` boundary-straddling tails (`Case D/D2`: `7.86–7.98s → 1.75–2.02s`, **`-75%..-78%`**), and CED replay subtraction `max(0, prefix_replay_tokens - coordinator_replay_tokens)`.
   - Upgraded `dynamic_mixed_prefill_hook.py` to a 2-tier concurrency-aware chunk curve (`8192` idle → `4096` at `c_dec=1..2` → `2048` at `c_dec>=3`), boosting concurrent `c=4` decode during `~110K` cold prefill by **`+40.1%` (`15.55 → 21.79 tok/s/req`)** while slashing `p95` ITL **`-35.0%` (`206.24 → 134.06 ms`)**.
3. **Generation-Safe Dual-Window `CopyDrafter` (`[0..16,384)` Head + Tail) & Partial-Batch `CopyFirst` (`copy_drafter_dual_window_hook.py`, `copy_first_hook.py`):**
   - Adds a pinned 2-stride `[0..16,384)` head-prefix hash window (`+5 MiB` total across 10 slots, strict `(req_id, generation)` fencing on eviction/preemption) alongside the recency tail window so `>32K` agentic tool/code sessions continue matching system schemas and early repository files, paired with partial-batch `CopyFirst` row masking (`SPARK_COPY_FIRST_PARTIAL=1`).
4. **`<19 MiB` Zero-Dict `mmap` `kvpeer_v062.py`, Scheduler-Fenced `nvme_kv_connector.py`, `DS41QHB2` 0-ms Binary Recall & Split-Lane SSE Gateway (`scripts/{kvpeer_v062,api_gateway_v062}.py`, `csrc/kv_nvme_store.cpp`, `cross_session_copy_hook.py`):**
   - **`kvpeer_v062.py`:** Zero-Python-dict `mmap` binary-search sidecar over `DS41KVI1` (`260,000` blocks in **`18.16 MiB` `RssAnon`** / `0.144 MiB` Python heap; passes 300-conn burst inside strict `--memory 48m --memory-swap 48m` cgroup at `15.26 MiB` with `0` OOMs), paired with scheduler-owned `(job_id, generation, op_id)` fencing in `nvme_kv_connector.py` (`150 ms` peer probe deadline).
   - **`DS41QHB2` / `DS41NGB2` Binary Recall:** Replaces `22.5 MB` synchronous JSON `qhash` reloads (`500–1,000 ms` main-loop stall + `+200 MiB` heap spike) with CRC32-verified compact binary snapshots (`0.461 MiB`, background `spark-recall-sync` CoW atomic swap, **`0.149 ms` p50 probe, `0.00 ms` main-thread stall**, `2,000/2,000` live cross-process hits).
   - **`api_gateway_v062.py`:** Pure-asyncio split-lane (`interactive` / `standard` / `background`) SSE gateway mapping named/header priorities to native vLLM integers without global `BoundedSemaphore(4)` head-of-line blocking.
5. **UMA Headroom, CPU Spin Elimination & 2-Layer BuildKit Overlay (`Dockerfile.v062`, `patches/spark_ds41_trellismx/__init__.py`, `start.sh`):**
   - `16`-bucket `[1..60]` CUDA graphs (`-0.25 GiB` vs 26-graph `max=86`), PEP-562 lazy package `.pth` autoload (`4` modules vs `20`, `-17.3 MiB` RSS per Python process), `OMP_NUM_THREADS=1` + `OMP_WAIT_POLICY=PASSIVE` + `GOMP_SPINCOUNT=0` (eliminating 8-thread PyTorch/OpenMP cgroup busy-spin), `SPARK_LM_HEAD_FP8=0` 0-ULP BF16 + `CERT=2` Cauchy-Schwarz screening default, and `SPARK_UMA_ADMISSION_FLOOR_MIB=1536` (`MEMGUARD_MIN_AVAIL_MIB=1280`) lift Rank-0 minimum free UMA under worst-case stress by **`+908.1 MiB`** (`1,084.7 MiB` FAIL in `:v0.6.1` → **`1,777.3–1,992.8 MiB` PASS** in `v0.6.2`).

---

## 2. Table 1 — Locked-Clock (`2418 MHz`) `:v0.6.1` Baseline vs `v0.6.2` Final Arm G (`aea4bb00`)

| Workload (`ENABLE_VISION=1`, `2418 MHz`, `temp=0`) | `:v0.6.1` Baseline | **`v0.6.2` Final Arm G (`[2..38]` / `[2,14,20]`)** | **Apples-to-Apples Delta** |
|---|---:|---:|---:|
| **Cold Prefill `~13K`** (`cached=0`) | `5,333.5 tok/s` (`2.550 s` @ `13.6K`) | **`6,217.0 tok/s`** (`2.076 s` @ `12.9K`) · **`6,363.2`** (`[2,14,20]`) | **`+16.6%` (`+19.3%` `[2,14,20]`)** |
| **Cold Prefill `~52K–54K`** (`cached=0`) | `6,195.8 tok/s` (`8.764 s` @ `54.3K`) | **`7,097.4 tok/s`** (`7.266 s` @ `51.6K`) · **`7,204.5`** (`[2,14,20]`) | **`+14.6%` (`+16.3%` `[2,14,20]`)** |
| **Cold Prefill `~103K–109K`** (`cached=0`) | `6,453.4 tok/s` (`16.822 s` @ `108.6K`) | **`7,239.7 tok/s`** (`14.244 s` @ `103.1K`) · **`7,320.3`** (`[2,14,20]`) | **`+12.2%` (`+13.4%` `[2,14,20]`)** |
| **Cold Prefill `180.3K` / `360.6K`** (`cached=0`) | — | **`7,243.9 tok/s`** (`24.894 s`) / **`7,180.8 tok/s`** (`50.222 s`) | **Sustained `>7,180 tok/s` to `361K`** |
| **`403.5K` Cold → Hot RAM APC NIAH** | — | **`6,876.8 tok/s` (`58.672 s`) → `1.062 s` (`379.8K tok/s`, `100%` hit)** | **`55.2×` hot speedup · `PASS`** |
| **`463.8K` Cold → Hot RAM APC NIAH** | — | **`6,948.0 tok/s` (`66.759 s`) → `1.082 s` (`428.6K tok/s`, `99.95%` hit)** | **`61.7×` hot speedup · `PASS`** |
| **Free-Text Decode `c=1`** (`out=160`) | `53.46 agg / 60.83 req` (`p50 43.59 ms`) | **`53.86 agg / 61.28 req`** (`c1_en` **`66.85 tok/s`**, `Y=3.156`) | **`+0.8%` (`66.85 tok/s` `c1_en`)** |
| **Free-Text Decode `c=4`** (`out=160`) | `113.94 agg / 31.76 req` (`p50 73.46 ms`) | **`118.67 agg / 32.83 req`** (**`p50 66.09 ms`**) | **`+4.2%` tps · `-10.0%` p50 ITL** |
| **Free-Text Decode `c=8`** (`out=160`) | `155.53 agg` (`p50 102.9 / p95 115.8 / p99 133.1 ms`) | **`155.20 agg`** (**`p50 95.31 / p95 109.37 / p99 131.30 ms`**) | **`-7.3%` p50 · `-5.6%` p95 ITL** |
| **Free-Text Decode `c=10`** (`out=160`) | `184.51 agg` (`p50 113.23 / p95 132.05 ms`) | **`179.86 agg`** (`187.90` Arm A · **`p50 104.58 / p95 123.58 ms`**) | **`-7.6%` p50 · `-6.4%` p95 ITL** |
| **Mixed `c=4` Dec + `~110K` Cold PF** (`Prefill`) | `4,219.6 tok/s` (`26.426 s` @ `111.5K`) | **`4,673.8 tok/s`** (`22.680 s` @ `106.0K`) | **`+10.8%` (`-3.75 s` TTFT)** |
| **Mixed `c=4` Dec + `~110K` Cold PF** (`Decode`) | `15.55 tok/s/req` (`p50 144.4 / p95 206.2 / p99 251.4 ms`) | **`21.79 tok/s/req`** (**`p50 113.8 / p95 134.1 / p99 238.3 ms`**) | **`+40.1%` dec · `-21.2%` p50 · `-35.0%` p95** |

---

## 3. Table 2 — `BandedSP` + `PrepackSP` Bit-Exact Qualification Ladder (`temp=0` vs Arm A Golden Reference)

Every arm below was verified against the 100-prompt greedy (`temp=0`) Arm A golden reference plus interleaved Layer-20 pause/resume torture (`276` concurrent short prefills interleaved across `6` long-context prefills):

| Qualification Arm | `BANDED_SP` / `PREPACK_SP` | Segment Boundaries | Cold PF `13K` / `54K` / `107K` (`tok/s`) | Greedy Parity (`Mismatches` / `max_lp0_diff`) | Layer-20 Pause/Resume | Rank-0 Min Free UMA |
|---|---:|---:|---:|---:|---:|---:|
| **Arm A (Baseline)** | `0` / `0` | `[2..38]` (`19` seg) | `5,720.6` / `6,412.3` / `6,502.2` | `100/100` Golden Ref | `PASS` (`sink_delta=0`) | `2,182.0 MiB` |
| **Arm D (Banded Only)** | `1` / `0` | `[2..38]` (`19` seg) | `5,986.0` / `7,067.9` / `7,176.5` | **`50/50` (`0` / `0.00000`)** | `PASS` (`sink_delta=0`) | `2,922.0 MiB` |
| **Arm E (Decoupled Prepack)** | `0` / `1` | `[2..38]` (`19` seg) | `2,984.1` / `5,484.2` / `5,998.9` | **`100/100` (`0` / `0.00000`)** | `PASS` (`sink_delta=0`) | `1,617.0 MiB` |
| **Arm G (`[2,14,20]` Seg)** | `1` / `1` | `[2, 14, 20]` (`3` seg) | **`6,363.2` / `7,204.5` / `7,320.3`** | **`100/100` (`0` / `0.00000`)** | **`6/6` exact (`0.0` diff)** | **`2,553.8 MiB`** (post-`464K`) |
| **Arm G Final (Full `[2..38]`)** | `1` / `1` | `[2..38]` (`19` seg) | **`6,217.0` / `7,097.4` / `7,239.7`** | **`100/100` (`0` / `0.00000`)** | **`6/6` exact (`sink_delta=0`)** | **`1,992.8 MiB`** |

---

## 4. Table 3 — Native Integer Priority Preemption & RAM Prefix-Blindness Proof

Tested with an active `priority=+10` cold `30K–50.9K` compaction prefill already running on the GPU when higher-priority interactive traffic arrives (`3/3` consecutive trials):

| Arriving Request Behind Active `+10` `compact` | Priority | Prompt Profile | `:v0.6.1` / Pre-Fix TTFT | **`v0.6.2` Final TTFT (`3/3` Trials)** | **TTFT Reduction & Gate** |
|---|---:|---|---:|---:|---:|
| **`router` (`1,718` tok cold)** | `-10` | `1,718` uncached (`0` cached) | `1.542 s` (`FAIL >1.0s`) | **`0.751 – 0.805 s` (mean `0.770 s`)** | **`-50.0%` · `3/3 < 1.0 s PASS`** |
| **`chat_87k` (warm multi-turn)** | `0` | `86,999` total (`81,920` RAM APC + `5,079` uncached) | `7.176 s` *(RAM prefix blindness)* | **`2.467 – 2.631 s` (mean `2.529 s`)** | **`-64.8%` · `3/3 < 3.0 s PASS`** |
| **Boundary-Straddling `Case D`** | `0` | `4.7K` uncached crossing `8,192` aligned boundary | `7.860 s` *(behind `50.9K` `+10`)* | **`1.745 s`** | **`-77.8%` · `< 3.0 s PASS`** |
| **Boundary-Straddling `Case D2`** | `0` | `6.9K` uncached crossing `8,192` aligned boundary | `7.980 s` *(behind `50.9K` `+10`)* | **`2.021 s`** | **`-74.7%` · `< 3.0 s PASS`** |
| **Background `compact` (`30K` cold)** | `+10` | `30,000` uncached background compaction | `5.83 s` | **`6.36 – 6.80 s`** (`0` starvation/errors) | **Clean resume after preemption** |

---

## 5. Table 4 — `<19 MiB` `kvpeer_v062`, `DS41QHB2` Binary Recall, 5/5 Quality Gates & UMA Headroom

| Subsystem / Production Gate | Live `2× GB10` Silicon Measurement (`deepseek-v41-1214-spark:v0.6.2`, `aea4bb00`) | Status |
|---|---|---|
| **`kvpeer_v062.py` (`260,000` blocks = `15.87 MiB` `mmap` `.idx`)** | `1,000` reqs (`750` `/has` `24K` keys + `250` `/fetch` `57.34 MB`, `32` threads) in **`0.32 s`** (`has p50=5.82 ms`, `fetch p50=4.50 ms`, `0` CRC/err) at **`RssAnon = 18.16 MiB`** (`0.144 MiB` Python heap) | **PASS (`<19 MiB`)** |
| **`kvpeer_v062.py` Strict `--memory 48m` Cgroup Torture** | `300`-connection concurrent burst inside `--memory 48m --memory-swap 48m`: **`0.13 s`**, **`15.26 / 48.0 MiB`**, `OOMKilled=false`, `0` errors *(replaces `>200 MiB` Python-dict peer daemon)* | **PASS (`0` OOM)** |
| **`DS41QHB2` / `DS41NGB2` Binary Cross-Session Recall** | **`2,000 / 2,000`** live cross-process hits · **`0.461 MiB`** binary snapshot (`>48×` smaller than `22.5 MB` JSON) · **`probe p50 = 0.149 ms / p99 = 0.259 ms`** · **`0.00 ms` main-thread stall** | **PASS (`0 ms` stall)** |
| **Gate 1 — Long-Copy (`CopyDrafter=31 + CopyFirst + DualWindow`)** | `946` tokens in `3.954 s` = **`239.25 tok/s` E2E / `268.81 tok/s` decode** | **PASS** |
| **Gate 2 — Parallel `Tool/DSML` Round-Trip** | `2` parallel tool calls (`1.002 s`) + `role="tool"` synthesis (`0.494 s`) | **PASS** |
| **Gate 3a & 3b — 3-Image Vision + `PyAV` `libx264` MP4 Video** | 3-Image **`0.550 s`** · 3-Frame `PyAV` MP4 **`0.495 s`** — exact `red / green / blue` ordering | **PASS** |
| **Gate 4 — `403.5K` & `463.8K` Cold + Hot RAM APC NIAH** | `403.5K`: **`58.672 s` (`6,876.8`) → `1.062 s` (`379.8K`, `100%` hit)** · `463.8K`: **`66.759 s` (`6,948.0`) → `1.082 s` (`428.6K`, `99.95%` hit)** | **PASS** |
| **Gate 5 — Runtime Hook Ledger (`GET /v1/spark/status`)** | `version="v0.6.2"` · `23` registered hooks (`on=19, idle=5, off=0, total_fallbacks=0` across all 3 roles) | **PASS** |
| **UMA Floor (`MemAvailable`, Hard Floor `>1,280 MiB`)** | `:v0.6.1` min **`1,084.7 MiB` (FAIL)** → `v0.6.2` Priority **`1,777.3 / 2,752.4 MiB`**, Layer-20 **`1,992.8 / 2,963.8 MiB` (`+908.1 MiB`)**, 403K+Vision **`2,551.5 / 3,551.3 MiB`**, Idle **`3,859.6 / 4,848.2 MiB`** (`0` `memguard` trips) | **100% PASS** |

---

## 6. Operational Rules & Qualified Production Preset (`v0.6.2`)

- **Conservative Repo Defaults vs Qualified Arm G Preset:** By design, `.env.example` and `start.sh` ship conservative 0-ULP defaults (`SPARK_LM_HEAD_FP8=0`, `SPARK_TRELLISMX_BANDED_SP=0`, `SPARK_TRELLISMX_PREPACK_SP=0`, `SPARK_COPY_FIRST_PARTIAL=0`, `SPARK_COPY_DRAFTER_DUAL_WINDOW=0`) while enabling `SPARK_SCHEDULER_POLICY=priority`, `OMP_NUM_THREADS=1`, `MEMGUARD_MIN_AVAIL_MIB=1280`, `SPARK_UMA_ADMISSION_FLOOR_MIB=1536`, and the 16-bucket `[1..60]` CUDA graph schedule out of the box. To run the silicon-qualified **Arm G (`7,240–7,320 tok/s`)** configuration:
  ```bash
  ENABLE_VISION=1 \
    SPARK_TRELLISMX_BANDED_SP=1 \
    SPARK_TRELLISMX_PREPACK_SP=1 \
    SPARK_COPY_FIRST_PARTIAL=1 \
    SPARK_COPY_DRAFTER_DUAL_WINDOW=1 \
    SPARK_SCHEDULER_POLICY=priority \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,garbage_collection_threshold:0.5 \
    ./start.sh serve
  ```
- **GB10 UMA Allocator & Page-Cache Hygiene:**
  1. Keep `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6` (or `expandable_segments:False,garbage_collection_threshold:0.5`). **Never** set `expandable_segments:True` (incompatible with GB10 `nvmap` / CUDA graphs) and **never** add `max_split_size_mb:128` at `M=8320` (causes non-splittable large-block retention on GB10 UMA).
  2. After `docker load` of multi-GB container tarballs on GB10 UMA hosts, allow or trigger clean page-cache reclaim (`>= 115 GiB` `MemAvailable`) before booting compute containers so `nvmap` graph capture starts from a clean UMA floor.
