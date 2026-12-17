# v0.4.1 Multimodal `MAX_NUM_SEQS=10` Slot Scaling & 10-Minute Long-Context Soak

- **Date:** `2026-12-17`
- **Cluster:** 2× NVIDIA DGX Spark (`GB10 / sm_121a`, `TP=2`, dual-rail 200GbE ConnectX-7 RoCEv2) + 3rd off-node CPU `APIServer` (`--memory 8g`)
- **Config:** `ram-3.04bpw` (43L real-Hessian LDLQ, `3.0389 bpw`), `ENABLE_VISION=1`, `KV_CACHE_GIB=0.68`, `MAX_NUM_SEQS=10`, `MAX_NUM_BATCHED_TOKENS=2048`, `MAX_PARALLEL_PREFILLS=1` (`--prefill-yield short`), `MAX_CUDAGRAPH_CAPTURE_SIZE=64`, `SPARK_ENGRAM_SLRU_BUDGET_MIB=64`, `SPARK_CROSS_SESSION_COPY=1`, `SPARK_EXPERT_BUDGET=0` (with hysteresis `autoshed` daemon armed), `MEMGUARD_MIN_AVAIL_MIB=768`.
- **Raw telemetry artifact:** [`soak-10m-c10-longctx-v0.4.1.json`](soak-10m-c10-longctx-v0.4.1.json) (81 samples, `0` errors).

## 1. Slot-Scaling Comparison (`MAX_NUM_SEQS = 8 → 10`)

Upgrading multimodal `MAX_NUM_SEQS` from `6` (which accounted for `1.97s` / `63%` of average `3.13s` TTFT during the 14h soak while KV peaked at `36.1%`) to `10` boots cleanly in `206s` (steady `MemAvailable`: Head `1.52 GiB`, Worker `3.55 GiB`) and eliminates queueing at `c=10`:

| Config / Stress | OK | Wall | Agg E2E | TTFT Med / Max | Peak Waiting | Min Head `MemAvailable` | `autoshed` |
|---|---:|---:|---:|---:|---:|---:|---|
| 8 slots · `c=8` (`out=256`) | `8/8` | `12.28s` | `166.8 tok/s` | `0.86s / 0.86s` | `0` | `1,352 MiB` | `armed=0` (`p=1.0`) |
| 8 slots · `c=10` (`out=384`) | `10/10` | `24.55s` | `156.4 tok/s` | `0.89s / 15.13s` | `2` | `1,374 MiB` | armed `p=0.95` → `1.0` |
| **10 slots · `c=10` (`out=384`)** | **`10/10`** | **`20.49s`** | **`187.4 tok/s` (`+19.8%`)** | **`0.99s / 0.99s` (`15.3×` lower max)** | **`0`** | **`1,276 MiB`** | **`armed=0` (100% lossless)** |
| 10 slots · `c=12` (`out=384`, overload) | `12/12` | `26.47s` | `174.1 tok/s` | `1.00s / 17.79s` | `2` | `1,224 MiB` | armed `p=0.95` → `1.0` |

## 2. 10-Minute Sustained Long-Context Soak (`600s` closed-loop + `41s` drain)

**Workload:** Steady `c=10` with three `c=12` overload burst windows (`120–180s`, `300–360s`, `480–540s`), `40%` cold unique / `60%` shared warm archive prefixes (`30% 4K / 35% 8K / 25% 16K / 10% 32K`), `T=0` & `0.7` mix, `reasoning_effort=low`, plus a `96×96` PNG image every 15th request.

- **Reliability:** **`129 / 129` (`100.0%`)**, vision **`4 / 4` (`100%`)**, **`0` errors**, **`0` preemptions**, **`0` `memguard` triggers**.
- **Volume & Throughput:** **`1,894,733`** input tokens (`avg 14,687.9 tok/req`; `1,195,085` cold unique + `699,648` cached = `36.93%`), **`47,232`** output tokens (`avg 366.1 tok/req`); effective input **`2,955.9 tok/s`**, aggregate output **`73.7 tok/s`** simultaneous with prefill.
- **Memory & Thermals:** Head `MemAvailable` min **`1,278 MiB`** (`+510 MiB` above `768 MiB` floor; post-drain **`1,642 MiB`**), Worker min **`2,990 MiB`** (post **`3,404 MiB`**), Head swap max **`309 MiB`** (`+1 MiB` vs pre-test `308 MiB`), off-node API RSS `1.242 → 1.466 GiB` (post `1.465 GiB / 8 GiB` cap). Peak temps **`85°C` Head / `84°C` Worker**, min Head clock **`2,424 MHz`** (`0` thermal throttling), peak KV **`36.2%`**.
- **NVMe KV & Spec Decode:** Resident blocks `46,257 → 52,270` (**`13.38M` tok**, `+4,007` hits, `+6,013` stores); DSpark acceptance **`66.7%`**, mean **`3.48 tok/step`**.
- **3-Tier `autoshed` Cycle (dual-node atomic `ok: true`, `pending_retry: []`):**
  - `02:57:12Z` (`~159s`, `r=6, w=6`): `seq=5` → Tier 1 `p=0.95`
  - `02:59:41Z` (`~308s`, `r=8, w=4`): `seq=6` → Tier 2 `p=0.90`
  - `03:05:05Z` (`~632s`, `r=2, w=0`): `seq=7` → Tier 0 `armed=0, p=1.0` (100% lossless restored)

### By Prompt Length Bucket

Overall TTFT: `p50=35.39s`, `p90=67.83s`, `p95=70.98s`, `p99=80.12s`, `max=84.52s`.

| Bucket | Cold `n` | Cold TTFT `p50` | Warm `n` | Warm TTFT `p50` | Cache Speedup | Decode `p50` (per user) |
|---|---:|---:|---:|---:|---:|---:|
| `4K` | `19` | `42.74s` | `17` | **`1.74s`** | **`24.6×`** | **`18.6 tok/s`** |
| `8K` | `19` | `56.93s` | `23` | **`15.79s`** | **`3.6×`** | **`17.9 tok/s`** |
| `16K` | `17` | `40.18s` | `22` | **`1.73s`** | **`23.2×`** | **`17.9 tok/s`** |
| `32K` | `8` | `67.69s` | `4` | `65.13s` *(only 4 samples, queued behind cold prefill)* | `1.04×` | **`18.2 tok/s`** |

### Bottleneck Note

Even with 10 slots and peak KV at only `36.2%`, `peak_waiting` reached `9` because `MAX_PARALLEL_PREFILLS=1` (`M=2048` chunks) processes one cold long-context prefill at a time to protect active decode latency (`17.9–18.6 tok/s` flat from `4K` to `32K`) and save `~1.0 GiB` scratch memory. Warm `4K`/`16K` cache-hit requests bypass via `--prefill-yield short` in `1.73–1.74s`, while cold `14.7K`-avg requests queue behind the active prefill.
