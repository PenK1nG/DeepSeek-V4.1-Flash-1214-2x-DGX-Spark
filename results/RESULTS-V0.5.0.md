# v0.5.0 Real-Silicon Benchmark Report (`2× NVIDIA DGX Spark · GB10 / SM121a · 2450 MHz Full Clock`)

All numbers below were measured apples-to-apples on the same **2× NVIDIA DGX Spark (`GB10 / sm_121a`, TP=2, dual-rail 200GbE ConnectX-7 RoCEv2, locked full clock `2450 MHz`)** running `ENABLE_VISION=1`, `MAX_NUM_SEQS=10`, `MAX_MODEL_LEN=524288`, `43L Real-Hessian Block-32/16 LDLQ` (`ram-3.04bpw`, zero expert NVMe offload), and off-node `--memory 8g` `APIServer`.

**Artifacts:**
- [`bench-v0.4.3-fullclk.json`](bench-v0.4.3-fullclk.json) — `v0.4.3` baseline (`spark-ds41f-1209`, `M=4096`, `KV=0.80G` = `579,246` RAM KV tok, `sparknet v0.6.0` + PyNCCL)
- [`bench-v0.5.0-alpha2-lowlat.json`](bench-v0.5.0-alpha2-lowlat.json) — `v0.5.0` low-latency preset (`spark-ds41f-1221`, `M=4224`, `LPTT=4096`, `KV=0.80G` = `571,743` tok, `AB_FFN=0`, `DirectMesh`, `display_carveout_weights`, `prefill_layer_segments`)
- [`bench-v0.5.0-final.json`](bench-v0.5.0-final.json) — **`v0.5.0` default production preset** (`spark-ds41f-1221`, `M=8320`, `LPTT=8192`, `KV=1.20G` = **`741,566` RAM KV tok = `1.41×` 524K**, `DRAFTS=5`, `COPY=31`, `AB_FFN=1`, `DirectMesh`, `display_carveout_weights`, `prefill_layer_segments`, `draft_quantization`, `ced.prefix_extend(128)`, `sink` v2)
- [`eval-vision-v0.5.0.json`](eval-vision-v0.5.0.json) — `v0.5.0` multimodal vision + `role="tool"` + PyAV `libx264` MP4 gate (`3/3 PASS`)
- [`niah-400k-v0.5.0.json`](niah-400k-v0.5.0.json) — `v0.5.0` `396,433`-token cold + hot RAM APC NIAH (`PASS`)

---

## 1. Cold Prefill (`cached = 0`, Unique Nonce per Prompt)

| Context Length | `v0.4.3` (`2450 MHz`) | `v0.5.0` Low-Latency (`M=4224, AB_FFN=0`) | **`v0.5.0` Default (`M=8320, AB_FFN=1`)** | **v0.5.0 Default vs v0.4.3** |
|---|---:|---:|---:|---:|
| **`~13.5K`** (`target=4096`) | `3,619.0 tok/s` (`3.76 s`) | `5,182.7 tok/s` (`2.73 s`, `+43.2%`) | **`5,187.4 tok/s`** (**`2.59 s`**) | **`+43.3%`** (`1.45×` faster TTFT) |
| **`~54K`** (`target=16384`) | `3,873.3 tok/s` (`14.02 s`) | `6,075.8 tok/s` (`9.30 s`, `+56.9%`) | **`6,549.5 tok/s`** (**`8.18 s`**) | **`+69.1%`** (`1.71×` faster TTFT) |
| **`~108K`** (`target=32768`) | `3,882.9 tok/s` (`27.96 s`) | `6,151.8 tok/s` (`18.37 s`, `+58.4%`) | **`6,702.6 tok/s`** (**`15.98 s`**) | **`+72.6%`** (`1.75×` faster TTFT) |
| **`~215K`** (`target=65536`) | `3,840.9 tok/s` (`56.52 s`) | `6,140.6 tok/s` (`36.80 s`, `+59.9%`) | **`6,676.8 tok/s`** (**`32.07 s`**) | **`+73.8%`** (`1.76×` faster TTFT) |
| **`396.4K` Cold NIAH** | `~3,604 tok/s` (`~110 s` est.) | — | **`6,476.2 tok/s`** (**`61.21 s`**, `PASS`) | **`~1.80×`** (`Hot APC: 1.061 s / 373.8K tok/s`) |

---

## 2. Free-Text Decode (`max_tokens=160, temp=0`, `c = 1, 4, 8, 10`)

| Concurrency | `v0.4.3` (`agg / req / ITL p50 / p99`) | `v0.5.0` Low-Latency (`M=4224`) | **`v0.5.0` Default (`M=8320`)** | **v0.5.0 Default Agg / p50 ITL** |
|---|---:|---:|---:|---:|
| **`c=1`** | `53.4 / 59.2 / 43.5 / 64.6 ms` | **`54.2 / 61.2 / 40.7 / 55.4 ms`** | `51.0 / 57.4 / 41.1 / 55.4 ms` | `-4.5%` agg / **`-5.5%` p50 ITL** |
| **`c=4`** | `111.6 / 32.1 / 76.0 / 172.6 ms` | **`118.2 / 33.4 / 67.7 / 96.5 ms`** | `113.0 / 31.5 / 66.8 / 91.1 ms` | **`+1.3%`** agg / **`-12.1%` p50, `-47.2%` p99** |
| **`c=8`** | `150.9 / 29.4 / 112.8 / 242.6 ms` | `174.1 / 25.3 / 96.0 / 128.4 ms` | **`175.7 / 24.9 / 93.9 / 137.4 ms`** | **`+16.4%`** agg / **`-16.8%` p50, `-43.4%` p99** |
| **`c=10`** | `168.1 / 25.1 / 139.3 / 249.2 ms` | **`185.8 / 21.0 / 109.2 / 141.0 ms`** | `181.2 / 21.0 / 107.3 / 141.1 ms` | **`+7.8%`** (`+10.5%` a2) / **`-23.0%` p50, `-43.4%` p99** |

---

## 3. Mixed-Load Interference (`c=4` Active Decode + Cold Long Prefill)

Layer-boundary prefill preemption (`scheduler.prefill_layer_segments`, every 2 layers across 40 layers) interleaves active decode steps inside multi-second prefills, slashing tail decode freeze while accelerating the arriving prefill simultaneously:

| Arriving Cold Prefill | `v0.4.3` (`PF tok/s \| Dec ITL p95 / p99 / max`) | `v0.5.0` Low-Latency (`M=4224, LPTT=4096`) | **`v0.5.0` Default (`M=8320, LPTT=8192`)** |
|---|---|---|---|
| **`~55K` + `c=4` dec** | `2,579.6 tok/s` (`21.62 s`) \| `329.9 / 364.8 / 443.6 ms` | `3,295.1` (`+27.7%`) \| **`167.4 / 172.7 / 308.0 ms`** (**`-52.7%` p99**) | **`3,477.4`** (`+34.8%`) \| **`251.0 / 267.2 / 408.2 ms`** (`-26.8%` p99) |
| **`~110K` + `c=4` dec** | `3,094.3 tok/s` (`36.04 s`) \| `329.8 / 406.3 / 406.5 ms` | `4,321.9` (`+39.7%`) \| **`171.9 / 183.3 / 298.1 ms`** (**`-54.9%` p99**) | **`4,369.5`** (`+41.2%`) \| **`250.8 / 262.5 / 262.5 ms`** (`-35.4%` p99) |

---

## 4. UMA Memory Headroom, KV Capacity & Quality Gates

| Metric | `v0.4.3` (`KV=0.80G, M=4096`) | `v0.5.0` Low-Latency (`KV=0.80G, M=4224`) | **`v0.5.0` Default (`KV=1.20G, M=8320`)** |
|---|---:|---:|---:|
| **GPU RAM KV Tokens (`× 524K`)** | `579,246` (`1.10×`) | `571,743` (`1.09×`) | **`741,566` (`1.41×`, `+28.0%` KV)** |
| **Head Free UMA (steady / post-bench)** | `2.14 GiB` | **`4.66 GiB`** (`+2.52 GiB`) | **`3.63 GiB`** (`+1.49 GiB` *after* 400K NIAH + `+0.40G` KV) |
| **Worker Free UMA (steady / post-bench)** | `3.29 GiB` | **`5.49 GiB`** (`+2.20 GiB`) | **`4.87 GiB`** (`+1.58 GiB`) |
| **Display Carve-Out Weight Reclaim** | `0 MiB` | **`1,349.3 MiB / rank`** | **`1,349.3 MiB / rank`** |
| **Boot Ready Time (warm JIT)** | `201 s` | `266 s` | **`226 s`** |
| **Vision + `role="tool"` + PyAV MP4** | `3/3 PASS` | — | **`3/3 PASS`** (`0.593 s` 3-img, `0.499 s` MP4, `79.4%` acc) |
| **396K Cold + Hot NIAH** | `PASS` | — | **`PASS`** (`61.21 s` cold / `1.061 s` hot `99.96%` APC) |
| **`/v1/spark/status` Hook Integrity** | `off=0, fallbacks=0` | `off=0, fallbacks=0` | **`v0.5.0`, `off=0`, `total_fallbacks=0`** |
