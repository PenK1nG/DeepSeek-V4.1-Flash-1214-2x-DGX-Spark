# Changelog

All notable releases and silicon-verified milestones for **DeepSeek-V4.1-Flash-1214 on 2× NVIDIA DGX Spark (GB10 / SM121a, TP=2)**. Every performance figure below is backed by raw JSON/Markdown artifacts in [`results/`](results/).

---

## [v0.4.2] — 2026-12-17 (Inline Headless `EngineCore`, `M=4096` Multimodal, Lossless `DeadRows`, Recall Seeding & 10-Min `c=10/12` Soak)

- **Inline Headless Rank-0 `EngineCoreProc` (`patches/spark_ds41_trellismx/headless_inline_core_hook.py`, `SPARK_HEADLESS_INLINE_CORE=1`):** Runs single-engine headless rank-0 `EngineCoreProc.run_engine_core(...)` directly inside PID 1 (automatically enforcing `VLLM_WORKER_MULTIPROC_METHOD=spawn` when CUDA is initialized during config probing, with deferred heartbeat thread, PID 1 zombie reaping, and `gc.collect()` + `malloc_trim(0)`). Eliminates the idle `vllm serve --headless` supervisor (`945.9 MiB` PSS / `883.4 MiB` Private_Dirty), raising Head `MemAvailable` from **`1.52 → 2.31 GiB`** (`+0.79 GiB` net even *after* doubling `M=2048 → 4096` and raising `KV_CACHE_GIB` `0.68 → 0.80 GiB` = `579,246` RAM KV tok = `1.10×` 524K; `READY in 195–201s`; `17` registered runtime hooks).
- **100% Lossless Device-Side `DeadRows` & GB10 `row_cost` Calibration (`results/RESULTS-V0.4.2-OPT.md`, `results/ab-v0.4.2-real-silicon.json`):** Single-layer Layer 33 GB10 safety sweep passed **`60/60`** across all 4 `b12x` P8 arms (`grouped_rp2`, `m16_1plane`, `m32`, `m64`, `M=2..512`, interior all-`-1` rows, and combined with `libexpert_budget.so` `p=0.95/0.90`), proving strictly linear padded-graph skipping (`R²=0.9988–0.9996`: `M=6` `live=1` `10.96 ms` → `live=6` `39.80 ms/40L`, `+5.83 ms/row`; `M=60` `live=30` `136.51 ms` `-33.2%` vs `live=60` `204.25 ms`). Updated default calibration from `0.035` (`DeadRows` off) to the winning **Arm B** preset (`ADAPTIVE_VERIFICATION_ROW_COST=0.08`, `SPARK_DS41F_C1_ROW_COST_SCALE=2.8`, `SPARK_DS41F_UTILITY_DEAD_ROWS=1`, `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.2`): lifted live speculative acceptance **`52.4% → 65.2%` (`+12.8 pp`)** at constant `2.85 tok/step`, accelerating `cold_16k` decode **`+24.6%`** (`54.9 → 68.4 tok/s`), `det_reason` **`+23.2%`** (`69.8 → 86.0`), `det_prose` **`+12.6%`** (`46.0 → 51.8`), `cold_32k` decode **`+9.2%`** (`66.1 → 72.2`), and `conc_10` **`182.4 tok/s`** (`0.49s` TTFT) while keeping `copy_edit` SHA-256 bit-exact (`199.9 tok/s`, `2136afc34eec1fc7`). Also empirically rejected expert-aware tree verification on `E=384` (`+5.8 ms/step` per added token, negligible sibling overlap).
- **Bit-Exact `eager_shared` In-Place Prefill Alias (`patches/spark_ds41_trellismx/hybrid_moe.py`, `SPARK_TRELLISMX_ALIAS_SHARED_OUT=1`):** Aliases `p8_out = eager_shared` during oversize `defer_combine=True` SP prefill with strict dtype/contiguity/16B-align/disjoint-storage guards (`-11.92 ms/40L` & `-20 MiB` at `M=2048`; `-20.44 ms/40L` & `-40 MiB` at `M=4096`). Documented 13-config `b12x` P8 prefill sweep (`GEN2=1` already optimal) and CED `21L` encoder-only prefill behavior.
- **Hot Repo / Tool-Schema Recall Seeding & Prompt Auto-Indexing (`scripts/seed_recall.py`, `./start.sh seed-recall`, `POST /v1/recall/seed`, `GET /v1/recall/stats`, `DELETE /v1/recall/seed/{namespace}`):** Bounded deduplicated prompt auto-indexing (`SPARK_CROSS_SESSION_INDEX_PROMPTS=1`), `SPARK_CROSS_SESSION_MAX_ENTRIES` up to `262,144`, `replicas/seed-<ns>/` 2s zero-restart hot reload with per-namespace eviction, non-seed-only persistence filter, and `--persist-dir` / `--url` / `--ssh-target` (tar-over-SSH atomic swap) publishing. Verified live e2e: cold JSON `1.95s` (`94.3 tok/s`) → seeded `demo` via `--ssh-target` (`1,011` n-grams, `2` qhash) → **`0.83s` (`220.4 tok/s`, `2.34×`, `exact_match=True`)** → clean `--delete`.
- **Multimodal `MAX_NUM_SEQS=10` & 10-Minute Sustained `c=10/12` Long-Context Soak (`results/RESULTS-V0.4.1-SOAK-10M.md`, `results/soak-10m-c10-longctx-v0.4.1.json`):** Promoted multimodal recipe to `MAX_NUM_SEQS=10` (`KV_CACHE_GIB=0.80`, `M=4096`, `SLRU=64 MiB`, `MEMGUARD_MIN_AVAIL_MIB=768`); `c=10` (`out=384`) max TTFT dropped `15.13s → 0.99s` (`15.3×`), `156.4 → 187.4 tok/s` (`+19.8%`, `waiting=0`). 10-min `c=10/12` soak (`641.0s`, avg `14,687.9 tok/req`): **`129/129` (`100%`) OK**, vision `4/4`, `0` errors/preemptions/`memguard`, `1,894,733` in / `47,232` out, flat `17.9–18.6 tok/s` per-user decode, warm `4K/16K` TTFT `1.74s / 1.73s` (`24.6× / 23.2×` vs cold), Head min `1,278 MiB`, full dual-node 3-tier `autoshed` cycle (`1.0 → 0.95 → 0.90 → 1.0`).
- **Live Verification Gate (`v0.4.2` Arm B, clean `121`-layer `:v0.4.2` / `:latest` on all 3 nodes):** `READY in 201s`, `GET /v1/spark/status` `on=15 / idle=2 / off=0 / fallbacks=0`, **`53,664`** NVMe KV blocks preserved on boot (`53,690` post-eval), Vision + PyAV **`3/3 PASS`** (`93.3%` DSpark accept), quick eval **`14/14 PASS`** (incl. `temp0_x3` exact match), authenticated `:8089` gateway `200 OK`, and GB10 GPU unit tests **`56/56 PASS` (`0` fail, `0` skip)** (`2/2` shared alias + `39/39` integration + `15/15` recall & inline).

---

## [v0.4.1] — 2026-12-17 (Production Hardening, Queue-Relief Autoshed, Cross-Node Status Heartbeat & 14h Soak)

### 14-Hour Live Multimodal Production Soak Summary (`v0.4.0` on 2× GB10)
- **Workload:** **`2,580` real requests** (`12.77M` input tokens / `879K` output tokens) under `ENABLE_VISION=1`, `SLRU=64 MiB`, `COPY=1`, `SPARK_EXPERT_BUDGET=0`.
- **Reliability:** **`0` errors, `0` aborts, `0` repetition loops, `0` OOMs, `0` `memguard` kills, `0` `5xx`** (`40,830` persisted NVMe KV blocks / `10.45M` tokens preserved with `blocks_per_chunk=1`).
- **Cache & Spec-Decode Efficiency:** **`74.9%` RAM APC hit rate**, **`76.4%` NVMe KV hit rate**, **`69.6%` of decode ticks accepting `pos>=5`** (CopyDrafter + zero-sync recall), and **`SLRU=64 MiB` cutting Engram NVMe IOPS `4,459 → 1,674` (`-62.5%`)**.

### Surgical Production Hardening Upgrades
- **B1 — Hysteresis-Gated Queue-Relief Autoshed Daemon (`scripts/expert_budget_autoshed.py`, `./start.sh autoshed`):** Pure-stdlib daemon polling `/metrics` (`num_requests_running`, `num_requests_waiting`) with strict hysteresis (stays `armed=0` 100% lossless when idle; arms Tier 1 `p=0.95` at `running>=6, waiting>=1` held `3s`; escalates Tier 2 `p=0.90` at `running>=8, waiting>=3` held `3s`; disarms to `armed=0` at `running<=4, waiting==0` held `10s`). Broadcasts synchronized JSON control files atomically (`tmp + fsync + replace` local / `tmp + mv` SSH) to all `--ctrl-paths` in parallel, with `--dry-run`, `--once`, `--state-file`, optional `--at-calls-offset`, and `--disarm-on-exit`.
- **B2 — Cross-Node Off-Node `GET /v1/spark/status` Heartbeat (`attach_ledger.py`, `kv_prewarm_hook.py`):** Added `POST /v1/spark/status/heartbeat` (`<= 64 KiB` cap, `60s` TTL, optional `SPARK_STATUS_API_KEY`) and fail-silent `15s` daemon reporting from non-`apiserver` nodes via `SPARK_ATTACH_REPORT_URL`, so off-node `GET /v1/spark/status` truthfully aggregates all reachable nodes (`on > idle > off`) while preserving zero-torch autoload.
- **B3 — Container Log Rotation, CLI Hygiene & Live Cutover (`start.sh`, `.env.example`):** Added `--log-opt max-size=100m --log-opt max-file=3` (`DOCKER_LOG_MAX_SIZE`, `DOCKER_LOG_MAX_FILE`) to all `docker run` commands & `APISERVER_MODE=offnode` hints, plus `SPARK_ATTACH_REPORT_URL`, `SPARK_STATUS_API_KEY`, `SPARK_EXPERT_BUDGET_AUTOSHED`, and `AUTOSHED_*` configuration knobs. Live multimodal cutover verified at `MAX_NUM_SEQS=8` (`46,257` NVMe KV blocks / `11.84M` tokens preserved, `GET /v1/spark/status` `on=14 / idle=2 / off=0` with `0` fallbacks, Vision + PyAV `3/3 PASS`, `autoshed` live `armed=0`).

---

## [v0.4.0] — 2026-12-16 (Zero-Sync Cross-Session Recall + 4-Level `qhash`, Single-CTA Expert Budget, F4 Tooling Suite, F5 Multi-Pair Cache Reuse & Multimodal `SLRU=64M`)

### F1 + F2 — Zero-Host-Sync Cross-Session Recall, 4-Level `qhash` & Non-Greedy Lossless (`patches/spark_ds41_trellismx/cross_session_copy_hook.py`, `results/ab-cross-session-v0.4.json`)
- **Zero-Sync GPU Architecture:** Rewrote cross-session recall with a 16-slot pinned D2H snapshot ring (`lag_steps=1`, CUDA `event.query()` drain), pinned H2D plan staging ring + TP=2 lockstep broadcast, pure-tensor GPU `device_merge()` with a **4-token anchor guard** (`anchor_check_len=4`) and **`515`-token wide continuation window** (`max_offset=480`) — completely eliminating `v0.3`'s `-13%` Python host-sync stall!
- **Real-Silicon A/B (`ENABLE_VISION=1`, `SLRU=64M`, `43L LDLQ`):**
  - **Cold unique prose (`COPY=1` vs `COPY=0`):** `50.46` → **`53.36 tok/s`** (**`+5.75%`**, `0` host-sync stalls).
  - **4-level `qhash` structured JSON repeat (`T=0.0`):** `101.12` → **`287.85 tok/s`** (**`2.85×`**, **`28.12 tok/step`**, `217/217` draft tokens accepted, `pos>=5=177`, `max_pos=30`, **`bit_exact_vs_copy0=true`** SHA-256 identical).
  - **4-level `qhash` standalone Python repeat (`TokenBucketRateLimiter`):** `88.51` → **`160.91 tok/s`** (**`1.82×`**, `10.71 tok/step`, `pos>=5=136`, `max_pos=30`); APC-bust `tail32` **`96.10 tok/s`** (`1.09×`, `5.98 tok/step`); APC-bust `tail128` `76.91` → **`90.38 tok/s`** (`1.18×`).
  - **Lossless non-greedy `temperature=0.7` (`SPARK_CROSS_SESSION_NONGREEDY=1`):** **`5.47 tok/step`**, `pos>=5=29`, **`max_pos=26`** (27-token burst at `T=0.7` with one-hot `log q = 0` exact target distribution preservation).
  - **Cross-session coding (Session B fresh wording):** `76.07` → **`78.23 tok/s`** (`1.03×`).

### F3 — Clean-Room Single-CTA Batch Hot-Expert Budget CUDA Kernel (`csrc/expert_budget_kernel.{h,cu,py}`, `expert_budget_hook.py`, `results/expert-budget-kernel-v0.4-gb10.json`, `results/ab-expert-budget-v0.4.json`)
- **Zero-Alloc FULL-CUDA-Graph `sm_121a` Kernel (`libexpert_budget.so`, `0` warnings, `4,896 B` SMEM, `0 B` spills):** Supports `int32`/`int64` `topk_ids` + `fp32` `topk_weights` (`E=384, K=6`, skipping `E=128` MTP layers & `M > max_m`), `uint64` `QSCALE=4096` histogram, deterministic ascending-ID tie-break, exact row-sum conservation, argmax rescue, and L2-coherent `__ldcg`/`__stcg` `at_calls` lockstep TP switching.
- **GB10 Microbenchmark (`13/13` GPU parity + CUDA Graph tests PASS, bit-exact vs CPU ref):** Pass-through `1.01–1.20 µs/call` (`~0.04 ms`/40L); active `p=0.95` `19.36–34.31 µs` (`16.7%–46.1%` experts cut across `M=1..512`); active `p=0.90` `19.32–33.71 µs` (`23.8%–60.0%` experts cut).
- **Live Zero-Reboot Full-CUDA-Graph Pareto (`SPARK_EXPERT_BUDGET=0` lossless default):**
  - `p=1.00` (default lossless): `c=1` `49.12` | `c=4` `103.37` | `c=6` **`123.06 tok/s`** | Eval `6/6 PASS`.
  - `p=0.95` (opt-in live switch): `c=1` `48.23` (`-1.8%`) | `c=4` `100.11` | `c=6` **`128.87 tok/s` (`+4.7%`)** | Eval `6/6 PASS`.
  - `p=0.90` (opt-in live switch): `c=1` `45.18` (`-8.0%`) | `c=4` `98.83` | `c=6` **`133.29 tok/s` (`+8.3%`)** | Eval `6/6 PASS`.
  - Zero-reboot disarm (`armed=0`): **`post_disarm_lossless_bit_exact=true`**.

### F4 — Runtime Attach Ledger & Engineering Tooling Suite (`attach_ledger.py`, `scripts/{spark_probe,step_breakdown,spark_tune}.py`)
- **`GET /v1/spark/status` & `./start.sh attach` (`results/spark-status-v0.4.json`):** Per-PID atomic ledger (`SPARK_ATTACH_DIR`) tracking all `16/16` hooks (`on / idle / off`, fallback counters, reasons & fixes; verified `0` fallbacks, `6` mounted management routes).
- **`./start.sh probe` (`scripts/spark_probe.py`):** Zero-GPU static AST pre-flight across all 13 hook modules, 6 native libraries (non-`dlopen` ELF arch check), upstream `vllm`/`spark_ds41`/`b12x` AST signatures, and GB10 env invariants.
- **`./start.sh breakdown` (`scripts/step_breakdown.py`):** Multi-rank PyTorch Chrome trace (`.json`/`.json.gz`) decode-step analyzer computing exact interval-union GPU compute, critical-path exposed RoCE/NCCL comm (`comm \ compute`), `aux_stream` overlap, host bubbles, and cross-rank skew.
- **`./start.sh tune` (`scripts/spark_tune.py`):** Business-workload ablation tuner (`plan|run|report|auto`, `--lossless-only`) emitting `report.md`, `best.env`, and `best-profile.json` (live smoke verified on `:8001`: `winner=cross_session_copy`, `score=1.470`, `agg=1.389×`).

### F5 — 3-Layer Multi-Pair Spark Cache Reuse (`scripts/prefix_router.py`, `docs/MULTI_PAIR_CLUSTER.md`, `nvme_kv_connector.py`, `kv_prewarm_hook.py`, `cross_session_copy_hook.py`)
- **Layer 1 (`./start.sh router`):** Pure-Python `asyncio` OpenAI HTTP/SSE router using Rendezvous (HRW) consistent hashing on 256-token-aligned prefixes + background `/metrics` bounded-load overflow + `POST /v1/kv/prewarm?fanout=all|affinity` + aggregated `GET /v1/spark/status` + `GET /v1/router/stats`.
- **Layer 2 (`SPARK_KV_SHARED_DIR` + `SPARK_KV_PEER_URLS`):** Content-addressed `SKV3` L3 shared directory (bind-mounted `/var/cache/deepseek-kv-shared`) and binary `SKVB` peer HTTP block fetch (`GET /v1/kv/blocks/{sha256}`, `POST /v1/kv/blocks/has`, `POST /v1/kv/blocks/fetch` verified live on `:8001`) with circuit breaker and local L2 NVMe auto-promotion.
- **Layer 3 (`SPARK_REPLICA_ID`):** Per-replica `<SPARK_CROSS_SESSION_COPY_DIR>/replicas/<SPARK_REPLICA_ID>/` atomic `qhash` + n-gram sync with 2s peer scan (zero file locks).

### Live Multimodal Production Cutover (`ENABLE_VISION=1` + `SLRU=64M` + Off-Node `--memory 8g` APIServer)
- **Clean 121-Layer `:v0.4` Image & GPU Integration Suite:** `RUN_GB10_GPU_TESTS=1` **`38/38 OK` (`0` fail, `0` skip)**; zero-torch autoload preserved (`torch not in sys.modules`).
- **Live 524K Multimodal Verification:** `results/eval-realworld-v0.4-vision.json` **`3/3 PASS`** (3-image **`0.5568 s`** @ `130.8 tok/s`, `role="tool"` blocks `0.3925 s`, `libx264` PyAV MP4 **`0.4766 s`** @ `156.9 tok/s`, `79.4%` DSpark acc) + `results/eval-1214-v0.4-quick.json` **`14/14 PASS`** (`7/7` NIAH `1K–16K`, `3/3` literal tokenization, parallel DSML, `2/2` vision tool blocks); steady UMA Head `1.53 GiB` / Worker `3.56 GiB` / Off-Node API `1.121 GiB` RSS (`8 GiB` cap).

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
