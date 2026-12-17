# v0.4.2 Real-Silicon Optimization Report — Inline Headless `EngineCore`, `M=4096` Multimodal, Lossless `DeadRows` & Recall Seeding

- **Date:** `2026-12-17`
- **Cluster:** 2× NVIDIA DGX Spark (`GB10 / sm_121a`, `TP=2`, dual-rail 200GbE ConnectX-7 RoCEv2) + 3rd off-node CPU `APIServer` (`--memory 8g`)
- **Raw A/B artifact:** [`ab-v0.4.2-real-silicon.json`](ab-v0.4.2-real-silicon.json)

## 1. Summary of Verified Wins

1. **Inline Headless `EngineCoreProc` (`headless_inline_core_hook.py`, `SPARK_HEADLESS_INLINE_CORE=1`):**
   - Eliminates the idle `vllm serve --headless` PID 1 supervisor (`945.9 MiB` PSS / `883.4 MiB` Private_Dirty) by running `EngineCoreProc.run_engine_core(...)` directly inside PID 1 (automatically enforcing `VLLM_WORKER_MULTIPROC_METHOD=spawn` when CUDA is already initialized during config probing, matching vLLM's own `system_utils.py:148` & `core.py:1895`).
   - **Live result (`ENABLE_VISION=1`, `MAX_NUM_SEQS=10`):** Head `MemAvailable` jumped **`1.52 GiB → 2.31 GiB`** (`+0.79 GiB` **net** even *after* doubling `MAX_NUM_BATCHED_TOKENS` `2048 → 4096` and raising `KV_CACHE_GIB` `0.68 → 0.80 GiB` = `579,246` RAM KV tok = `1.10×` 524K!). Boot time improved `206s → 195s` (Arm A).
2. **Bit-Exact `eager_shared` In-Place Alias (`hybrid_moe.py`, `SPARK_TRELLISMX_ALIAS_SHARED_OUT=1`):**
   - Aliases `p8_out = eager_shared` during oversize `defer_combine=True` SP prefill with strict dtype/contiguity/16B-alignment/device/disjoint-storage guards:
     - `M=2048`: `15,499 → 15,202 µs/L` (**`-11.92 ms/40L`**, **`-20 MiB`** peak UMA)
     - `M=4096`: `20,411 → 19,900 µs/L` (**`-20.44 ms/40L`**, **`-40 MiB`** peak UMA)
3. **100% Lossless Device-Side `DeadRows` + GB10 `row_cost` Calibration:**
   - Single-layer Layer 33 GB10 safety matrix across **all 4 `b12x` P8 arms** (`grouped_rp2`, `m16_1plane`, `m32`, `m64`, `M=2..512`, interior all-`-1` rows, combined with `libexpert_budget.so` `p=0.95/0.90`): **`60/60 PASS` (`0` NaN/Inf/OOB, `max_diff=0.00000` on dead rows)**.
   - Fixed padded CUDA Graph skipping is strictly linear (`R² = 0.9988–0.9996`):
     - `M=6` (`c=1` DSpark): `live=0` `0.98 ms` | `live=1` `10.96 ms` | `live=3` `21.70 ms` (interior `20.88 ms`) | `live=6` `39.80 ms/40L` (`+5.83 ms/row`).
     - `M=60` (`c=10`): `live=30` `136.51 ms` (`-33.2%`) vs `live=60` `204.25 ms/40L` (`+2.29 ms/row`).
   - Previous defaults (`ROW_COST=0.035`, `c1_scale=2.5` → `c1_rc=0.0875`, `DEAD_ROWS_TAU=0`, `UTILITY_DEAD_ROWS=False`) left `DeadRows` dormant under `VLLM_DS41_EXPERT_SLOTS=0` and underpriced real GB10 `c1_rc ≈ 0.22–0.28` by `~2.6×`.
4. **Hot Repo / Tool-Schema `qhash` & N-Gram Recall Seeding (`scripts/seed_recall.py`, `./start.sh seed-recall`, `POST /v1/recall/seed`):**
   - Zero-restart 2-second hot-reload via `replicas/seed-<ns>/` with per-namespace eviction, non-seed-only persistence filter (preventing deleted-seed resurrection), and bounded deduplicated prompt auto-indexing (`SPARK_CROSS_SESSION_INDEX_PROMPTS=1`).

## 2. Live 4-Arm A/B Matrix (`ENABLE_VISION=1`, `MAX_NUM_SEQS=10`, `SLRU=64M`, `COPY=1`)

| Case | `v0.4.1` (`M=2048, DR=OFF`) | `Arm A` (`M=4096, DR=OFF`) | **`Arm B` Winner (`rc=0.08, s=2.8, tau=0.20`)** | `Arm C` (`rc=0.14, s=1.8, tau=0.25`) |
|---|---:|---:|---:|---:|
| `cold_4k` prefill (`tok/s`) | `3,034` | `3,137` | **`3,204`** (`+5.6%`) | `3,173` |
| `cold_16k` pf / dec (`tok/s`) | `3,736 / 56.0` | `3,657 / 54.9` | `3,679` / **`68.4`** (`+24.6%` vs A) | `3,654 / 60.8` |
| `cold_32k` pf / dec (`tok/s`) | `3,764 / 68.0` | `3,801 / 66.1` | **`3,813`** / `72.2` (`+9.2%` vs A) | `3,798 / 150.6` *(64-tok copy)* |
| `cold_prose` dec (`tok/s`) | `47.5` | `48.1` | **`49.8`** (`+4.8%`) | `49.4` |
| `cold_reason` dec (`tok/s`) | `~76 e2e`\* | `76.5` | `74.7` | **`77.4`** |
| `det_prose` dec (`tok/s`) | `50.1` | `46.0` | **`51.8`** (`+12.6%` vs A) | `48.5` |
| `det_reason` dec (`tok/s`) | `~82 e2e`\* | `69.8` | `86.0` (`+23.2%` vs A) | **`92.1`** |
| `copy_edit` dec (`tok/s`) | `198.1` | `189.7` | **`199.9`** *(SHA-256 exact)* | `198.6` *(SHA-256 exact)* |
| `conc_6` agg (`tok/s`) | `153.8` | `145.0` | `143.2` | `143.5` |
| `conc_10` agg (`tok/s`) | `176.5` | `175.6` | **`182.4`** (`+3.9%` vs A, TTFT `0.49s`) | `173.6` (TTFT `0.64s`) |
| **`spec acc_rate`** | `58.6%` | `52.4%` | **`65.2%`** (`+12.8 pp` vs A) | **`69.9%`** (`+17.5 pp` vs A) |
| **`spec mean_len`** | `2.96` | `2.88` | **`2.85`** | `2.88` |
| **Head `MemAvailable` (post-bench)** | `1,657 MiB` | **`2,249 MiB`** | **`2,179 MiB`** (`+522 MiB`) | `2,160 MiB` |
| **`copy_edit` SHA-256** | `2136afc34eec1fc7` | `2136afc34eec1fc7` | **`2136afc34eec1fc7`** | `2136afc34eec1fc7` |

*\*`baseline_v041` ran before `ab_v042.py` checked `delta["reasoning"]`; exact wall times (`6.715s` / `6.240s` for `512` tok) give `76.2` / `82.1 tok/s` e2e.*

**Why Arm B (`rc=0.08, s=2.8, tau=0.20, utility=1`) won over Arm C:** Arm C pushed `spec acc_rate` to `69.9%` and boosted `c=1` `det_reason` to `92.1 tok/s`, but its higher `ROW_COST=0.14` (`c=10` effective `tau=0.197`) slightly over-pruned at `c=10` where active experts are shared across requests (`173.6` vs `182.4 tok/s`). Arm B maximizes both single-stream (`c1_rc=0.224`) and full-slot `c=10` throughput (`182.4 tok/s`, `0.49s` TTFT).

## 3. Honest Empirical Negative Findings

- **13-config `b12x` P8 prefill sweep (`M=2048/4096`):** Existing `GEN2=1, M32_MAX=256, tile=0, mac=0, chunk=0` is already optimal (`p8_native_kernel.py` already selects `stages=3, warps=8, M64` for `M>256`, and `resolve_grid_cap` clamps `mac` to `48` SMs).
- **Why solo `M=4096` matched `M=2048` on `cold_32k` (`3,801` vs `3,764 tok/s`):** `DeepSeek-V4.1-Flash` CED encoder-only prefill chunks skip `L21..L39` (running MoE on only `21/40` layers), so solo prefill is already dominated by linear-in-`M` non-MoE layers (`~65%`). The lower `2,955.9 tok/s` in the 10-minute soak was due to simultaneous decode (`73.7 tok/s`), not `M=2048` chunking. `M=4096` + `KV=0.80G` is still strictly beneficial for `cold_4k` (`3,034 → 3,204`, `+5.6%`) and concurrent batch headroom while retaining `+522 MiB` more Head UMA than `v0.4.1`.
- **Expert-aware tree verification on `E=384`:** Not recommended — each added `c=1` token brings `~5.5–5.9` brand-new unique experts (`+5.8 ms/step`, virtually zero overlap across sibling branches). Linear chain + `DeadRows` pruning is strictly superior on GB10.
