# Architecture, Kernel Engineering & GB10 Forensics

Technical deep-dive for serving **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (763.2B total: 552B MoE CED + 196.6B Engram + 14.2B DSpark MTP) on **2× NVIDIA DGX Spark (`GB10 / sm_121a`, 2 × 121.69 GiB usable UMA, `TP=2`)**.

For quick-start deployment and top-level benchmark scorecards, see [`../README.md`](../README.md) ([简体中文](../README_CN.md)).

---

## 1. Dual-Profile Weight Layouts & Empirical Quantization Study

Raw `DeepSeek-V4.1-Flash-1214` weights total **`475.265 GiB`** (`286.41 GiB` backbone + ViT + MTP excluding `188.83 GiB` Engram → **`144.90 GiB/node`** under `TP=2`, overflowing GB10's `121.69 GiB/node` unified memory). Native FP4 nibbles carry `3.896 / 4.0 bits` entropy (`lz4 = 100%`), so 100% RAM-resident 2× Spark serving requires `~3.04–3.14 bpw` on routed MoE experts while keeping **100% of Dense, Attention, MLA Indexer, Shared Experts, Embeddings, and `lm_head` native** (`ZERO` lossy `EXPERT_TOPP` expert pruning — full top-6 routing preserved).

### Empirical `1214` Quantization Study (Real `L0_e0` + `L18_e0` Expert Matrices on GB10)

| Format (Routed Experts; `+10.43 GiB/n` 100% Native Dense/Attn/Indexer/ViT/MTP) | Avg BPW | Total UMA/node | **SQNR (dB)** | **W_RelL2** | **W_Cos** | **vs `1017` EXL3 (`16.38 dB`)** |
|---|---:|---:|---:|---:|---:|---|
| Direct `INT3` + `UE8M0/32` | `3.0625` | `107.33 GiB` | `11.84` | `0.2558` | `0.9669` | `-4.54 dB` (**FAIL**) |
| `Hadamard-1S E2M1-3b` (FP4 TC) | `3.0625` | `107.33 GiB` | `13.82` | `0.2036` | `0.9791` | `-2.56 dB` (**FAIL**) |
| `Hadamard-2S LM3-E4M3` (`g128` / `g32`) | `3.066` / `3.25` | `107.4` / `113.3 GiB` | `14.48` / `15.09` | `0.1887` / `0.1760` | `0.9822` / `0.9845` | `-1.90` / `-1.29 dB` (**FAIL**) |
| `Hadamard-2S 2D-6b` / `4D-12b` E4M3 VQ | `3.003` / `3.066` | `105.5` / `107.4 GiB` | `15.14` / `15.73` | `0.1749` / `0.1636` | `0.9846` / `0.9866` | `-1.24` / `-0.65 dB` (**FAIL**) |
| *`1017` EXL3 2-bit (`L18..22`)* / **`1017` Avg (`35×3b+5×2b`)** | `2.00` / **`2.878`** | **`103.84 GiB`** | `11.85` / **`16.38`** | `0.2555` / **`0.1517`** | `0.9668` / — | **Baseline** *(also quantized Attn/Shared/Head/MTP)* |
| **`TrellisMX 3-bit` (`NPK E4M3` + `UE8M0/CSF`)** (`ram-3.04bpw`) | **`3.039`** | **`106.59 GiB`** | **`17.52`** | **`0.1331`** | **`0.99114`** | **`+1.14 dB`** (`+5.67 dB` on `L18..22`) |
| `EXL3 3-bit` (`mul1`, all 40L) | `3.003` | `105.45 GiB` | `17.70` | `0.1303` | `0.99149` | `+1.32 dB` *(hits `80–96 TF` FP16 dequant wall)* |
| **`Hybrid 36L TrellisMX-3b + 4L Native MXFP4` (`L0,1,20,39`)** (`ram-3.14bpw`) | **`3.141`** | **`109.83 GiB`** | **`17.98`** | **`0.1262`** | **`0.9920+`** | **`+1.60 dB`** *(0 err `L0/1/20/39` & all Dense/MTP)* |

**Why `TrellisMX P8` wins on GB10 (`sm_121a`):**
- Scalar 3-bit and 2D/4D VQ cannot clear `16.38 dB`; only 16-bit Trellis coding (`TrellisMX` / `EXL3`) clears `17.5+ dB`.
- `1017` EXL3 crushed **`L18..L22`** (spanning the critical CED `L20` KV/indexer root) to 2-bit (`11.85 dB`) and quantized Attn/Shared/Head/MTP. Our profiles preserve 100% native non-MoE layers (`+5.67 dB` recovery on `L18..22` alone).
- `local-inference-lab/flashinfer` (**`b12x`**, Apache-2.0) CuTe DSL `TrellisMX P8` kernels decode 3-bit `procedural-npk` weights **in-register directly to `E4M3` FP8**, unlocking **`185–196 TF/GB10` Blackwell FP8 Tensor Cores** (`2.14×–2.44×` prefill, `4.20×–5.07×` decode vs BF16/FP16).
- Full 40L (`80/80` sidecars = `192.307 GiB` / `96.153 GiB/rank`) isotropic quantization via `csrc/trellismx_viterbi.cu` + `tools/quantize_trellismx.py` achieved **`53 / 16,986,931,200` (`0.0000003%`) CSF exceptions** globally (`W_SQNR` `min=17.13 / mean=17.17 / max=17.17 dB`, `0` SHA-256 mismatches) in `~4.24h` + `~6m` `--include-mtp` on 2× Spark.

### 43-Layer Real-Hessian Block-32/16 Uniform `K=3` LDLQ (`v0.3.0`, `results/ldlq-43l-v0.3-heldout-eval.json`)

Upgrading from isotropic (`v0.1`/`v0.2`) to full-model engine-exact Hessians (`32,768` unique real backbone tokens/layer across 485 docs + `16,384` live DSpark draft tokens/layer, `hessian_reg=0.10`, `--ldlq-w2-mode auto` preventing 384-expert pooled `H_w2` pollution while applying `W1/W3+W2` LDLQ to 128-expert MTP) yielded **`9/9` strict wins (`0` regressions)** on strictly disjoint held-out tokens (`N=2,048`/layer vs native MXFP4) with **zero byte-size or runtime latency overhead** (`98.557 GiB/rank`, `876 / 17.41B = 0.000005%` CSF exceptions, `86/86` SHA-256 & `b12x` contract verified):

| Layer | Role | Isotropic `Out_SQNR` | **LDLQ `Out_SQNR`** | **`Δ Out_SQNR`** | **MoE MSE Reduction** | Isotropic `Out_Cos` | **LDLQ `Out_Cos`** | `CSF_exc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`L00`** | First decoder | `17.337 dB` | **`17.790 dB`** | **`+0.453 dB`** | **`-9.9%`** | `0.991568` | **`0.991763`** | `0` |
| **`L01`** | Engram L1 | `18.010 dB` | **`18.627 dB`** | **`+0.617 dB`** | **`-13.2%`** | `0.993379` | **`0.993394`** | `0` |
| **`L14`** | Engram L14 | `17.077 dB` | **`17.482 dB`** | **`+0.405 dB`** | **`-8.9%`** | `0.991076` | **`0.991174`** | `0` |
| **`L20`** | CED boundary | `14.676 dB` | **`15.223 dB`** | **`+0.547 dB`** | **`-11.8%`** | `0.983212` | **`0.985065`** | `0` |
| **`L33`** | Late routed | `13.775 dB` | **`14.057 dB`** | **`+0.282 dB`** | **`-6.3%`** | `0.979009` | **`0.980265`** | `0` |
| **`L39`** | Final logit-facing | `22.711 dB` | **`23.797 dB`** | **`+1.086 dB`** | **`-22.1%`** | `0.998193` | **`0.998358`** | `53` |
| **`MTP0`** | DSpark draft 0 | `15.561 dB` | **`17.028 dB`** | **`+1.467 dB`** | **`-28.7%`** | `0.986567` | **`0.990169`** | `0` |
| **`MTP1`** | DSpark draft 1 | `14.804 dB` | **`16.073 dB`** | **`+1.269 dB`** | **`-25.3%`** | `0.983672` | **`0.987695`** | `0` |
| **`MTP2`** | DSpark draft 2 | `14.928 dB` | **`16.385 dB`** | **`+1.457 dB`** | **`-28.5%`** | `0.984241` | **`0.988511`** | `823` |
| **Backbone 6L Mean** | | | | **`+0.565 dB`** | **`-12.2%` MSE** | | **`+0.000597`** | `53 / 16.99B` |
| **MTP 3L Mean** | | | | **`+1.398 dB`** | **`-27.5%` MSE** | | **`+0.003965`** | `823 / 424.7M` |
| **All 9L Mean** | | | | **`+0.843 dB`** | **`-17.6%` MSE** | | **`+0.001720`** | **`876 / 17.41B`** |

**Why we rejected Hot-Expert Mixed-K (`95% K=3 + 5% K=4`, `3.09 bpw`):** Real GB10 Layer 33 Cold-L2 FULL CUDA Graph gating (`tests/kernels/bench_mixed_k_gate_gb10.py`) proved that under realistic Zipfian routing where the top-5% hottest experts are `K=4`, `50%–67%` of decode traffic flows through `K=4` (`+33%` bytes/expert), regressing `M=6` (`c=1` DSpark) by **`+13.93%`** (`0.684 -> 0.779 ms`) and `M=1..60` geomean by **`+4.35%`** while costing `+1.58 GiB/node` UMA. Uniform `K=3` LDLQ (`3.0389 bpw`) is strictly superior on bandwidth-bound GB10.

### Three Deployment Profiles (`PROFILE=`)

| Profile | Weight Layout (Per Node, TP=2) | SQNR vs `1017` | NVMe MoE Reads | Best For |
|---|---|---:|---:|---|
| **`ram-3.04bpw` (Default)** | 40L Uniform `TrellisMX K=3` (`96.153 GiB/rank`) + 100% Native Non-MoE + FULL 3L 5-token `DSpark` (`mtp.0..2` `TrellisMX K=3`, `+0.94 GiB/n` saved, lossless verify) | `+1.14 dB` *(+real-Hessian LDLQ in v0.3)* | `0.00 GB/step` | Production primary (`c <= 10`, 512K context) |
| **`ram-3.14bpw`** | 36L `TrellisMX K=3` + 4L Native `MXFP4` (`L0,1,20,39`) + 100% Native Non-MoE | `+1.60 dB` | `0.00 GB/step` | Maximum single-pass weight fidelity |
| **`native-4.25bpw`** | 100% Raw OCP `MXFP4` + `DS41EPK2` Mode-2 2-bit E8M0 LUT (`-6.01 GiB/n`) + `uring_expert_io` | `∞` (0 dB loss) | Cold `L21..39` streamed @ `~22 GiB/s` agg | Bit-exact zero-quant archival reference |

---

## 2. Cluster Topology & Dataflow

### Dual-Rail 200GbE ConnectX-7 RoCEv2 Topology (with Optional Off-Node `APIServer`)

```text
           OpenAI API Clients (LAN / drop-in :8089 Bearer gateway)
                                    │
                                    ▼
      [Optional Off-Node vLLM APIServer (--data-parallel-size-local 0)]
        • 0 MiB GPU / ~1.11 GiB host RSS — frees +1.57 GiB UMA on Head!
                                    │  ZMQ / HTTP
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │  Head Spark — Rank 0 (TP=0, EngineCore + Worker_TP0)   │
        │  NVIDIA GB10 (SM121a) · 121.69 GiB UMA · 20-core Grace │
        │  PCIe Gen5 x4 NVMe (11.24 GiB/s O_DIRECT / 242K IOPS)  │
        │  Rail 0: enp1s0f1np1 / rocep1s0f1    (10.10.23.2/24)   │
        │  Rail 1: enP2p1s0f1np1 / roceP2p1s0f1 (10.10.24.2/24)  │
        └──────────────┬───────────────────────────┬─────────────┘
                       │ 200GbE RoCEv2             │ 200GbE RoCEv2
                       │ MTU 9000 / IB 4096        │ MTU 9000 / IB 4096
                       │ GID 3 · sparknet v0.6.0   │ GID 3 · sparknet v0.6.0
        ┌──────────────┴───────────────────────────┴─────────────┐
        │  Worker Spark — Rank 1 (TP=1, Launched First via SSH)  │
        │  NVIDIA GB10 (SM121a) · 121.69 GiB UMA · 20-core Grace │
        │  PCIe Gen5 x4 NVMe (11.24 GiB/s O_DIRECT / 242K IOPS)  │
        │  Rail 0: enp1s0f0np0 / rocep1s0f0    (10.10.23.3/24)   │
        │  Rail 1: enP2p1s0f0np0 / roceP2p1s0f0 (10.10.24.3/24)  │
        └────────────────────────────────────────────────────────┘
```

*(For routed L3 200GbE fabrics without RoCEv2, set `TRANSPORT_MODE=tcp-ring` to switch cleanly to PyNCCL Socket Ring with `NCCL_IB_DISABLE=1`, `NCCL_RUNTIME_CONNECT=0`, `1×2` socket threads, `2 MiB` buffer, and `--disable-custom-all-reduce`.)*

### RAM-Resident `ram-3.04bpw` Execution & Persistent NVMe 500K KV Pipeline

```text
┌────────────────────────────────────────────────────────────────────────────┐
│      GB10 Unified DRAM (121.69 GiB / Node · --memory 112g + memguard)      │
├────────────────────────────────────────┬──────────────────┬────────────────┤
│ 100% RAM-Resident Weights (~104.1 GiB) │ CSA2 Global KV   │ OS / Runtime   │
│  • 40L Uniform TrellisMX K=3 (96.15 G) │  0.90 GiB/node   │ + Sparse       │
│    → b12x TrellisMX P8 Gen-2 (FP8 TC)  │  890 B/tok       │ FULL_DECODE_   │
│  • 100% Native Non-MoE + MXFP8 lm_head │  (681.8K RAM tok │ ONLY Graphs    │
│    (5.20 GiB; Vision toggleable +0.45) │   + 64G NVMe)    │ (54 graphs w/  │
│  • FULL 3L 5-Tok DSpark MTP (2.75 GiB  │ + SWA-128 Local  │  CopyDraft=31) │
│    w/ mtp.0..2 LDLQ; -27.5% MTP MSE!)  │ + APC Prefix     │ + 128M SLRU L1 │
└───────────────────┬────────────────────┴─────────┬────────┴────────────────┘
                    ▼                              │  <67 ms O_DIRECT io_uring
   [vLLM v1 Continuous Batching (c <= 10) + CED 21L Skip]
     ──► TileKernels 2.0 Mega-mHC + CSA2 Sparse MLA + L2Prefetcher
     ──► 40L Routed MoE: b12x TrellisMX P8 Gen-2 (UNIFORM_GEN2=1, fc1_warps=8) + aux_stream overlap
     ──► sparknet v0.6.0 Dual-Rail One-Shot RoCE AllReduce (13–19 µs; 49.8% / 50.2% striped)
     ──► Resident 5-Tok DSpark + Sparse CopyDrafter (max_drafts=31 -> 210.7 c=1 / 395.0 c=10!)
                                                   ▲
   ┌───────────────────────────────────────────────┴─────────────────────────┐
   │ PCIe Gen5 x4 NVMe SSD (Zero Page-Cache Bloat, O_DIRECT + io_uring):     │
   │  • Persistent 500K DSA KV Ring (`csrc/kv_nvme_store`): 450.5 MiB/524K   │
   │    workspace -> 66.8 ms GPU reload (1.205s prewarm -> 1.023s query!)    │
   │  • Engram L1/L14 Tables (188.83 GiB): 242K IOPS / 0.10–0.37 ms +        │
   │    SLRU + Bloom Doorkeeper L1 RAM Hot Cache (`csrc/engram_lru_cache`)   │
   └─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Measured GB10 `0.1 GiB`-Accurate UMA Ledger (`121.69 GiB` Host, Per Node)

Live forensic accounting from real 763B 2× Spark `TP=2` bring-up (`VLLM_CUDA_PREALLOC_POOL_MIB=0`, `SPARK_DS41F_ENGRAM_PACKED_DIR=""` + `EngramDiskRows(pin_scales=False)` reclaiming `+5.72 GiB/node`, zero-mmap `P8NativeTPMoE` sequential pinned load eliminating `+86.5 GiB` private-mmap leak, lazy zero-torch autoload reclaiming `+0.57 GiB` `resource_tracker` RSS):

| Memory Component (Per Node, `121.69 GiB` Host) | `v0.1` Colocated (`KV=1.1G`) | `v0.2` Off-Node (`KV=1.05G`) | **`v0.3` Text Prod (`KV=0.90G`, `SLRU=128M`)** | **`v0.4.1` Multimodal Prod (`ENABLE_VISION=1`, `KV=0.68G`, `SEQS=10`, `SLRU=64M`)** |
|---|---:|---:|---:|---:|
| `40L` `b12x P8` CSF TrellisMX (`96.153 GiB/rank`) | `96.15 GiB` | `96.15 GiB` | **`96.15 GiB`** *(43L LDLQ)* | **`96.15 GiB`** *(43L LDLQ)* |
| Native Non-MoE + `lm_head` (+ ViT when Vision ON) | `5.51 GiB` | `5.51 GiB` | **`5.20 GiB`** *(`-315.3 MiB/rank` online MXFP8 `lm_head`)* | **`5.65 GiB`** *(`+0.45 GiB` ViT/Aligner; MXFP8 `lm_head`)* |
| Resident 3L 5-Token `DSpark` (`mtp.0..2` LDLQ) | `2.75 GiB` | `2.75 GiB` | **`2.75 GiB`** *(`-27.5%` MTP MSE vs iso)* | **`2.75 GiB`** |
| Packed CSA2 RAM KV Cache (`890 B/tok`) | `1.10 GiB` | `1.05 GiB` | **`0.90 GiB`** (`681,790` RAM tok + `64 GiB` NVMe ring) | **`0.68 GiB`** (`576,495` RAM tok = `1.10×` 524K + `64 GiB` NVMe) |
| Sparse `FULL_DECODE_ONLY` Graphs + Runtime + SLRU | `~3.6 GiB` | `~3.2 GiB` | **`~3.1 GiB`** *(54 sparse graphs + `128 MiB` SLRU)* | **`~3.0 GiB`** *(`M=2048`, `SLRU=64 MiB`, `SEQS=10`, 16-slot pinned ring)* |
| **Live Steady `MemAvailable` (Worker · Rank 1)** | `3.94–4.00 GiB` | `4.08–4.22 GiB` | **`3.78 GiB`** (`0` swap) | **`3.55 GiB`** *(10-min `c=10/12` soak min `2,990 MiB`, post `3,404 MiB`)* |
| **Live Steady `MemAvailable` (Head · Rank 0)** | `2.05–2.44 GiB` | `2.20–2.71 GiB` | **`2.41–2.53 GiB`** (`0` swap) | **`1.52 GiB`** *(10-min soak min `1,278 MiB`, post `1,642 MiB`; `MEMGUARD=768`)* |

---

## 4. Custom `sm_121a` Kernels & `io_uring` Engine Microbenchmarks

### 4.1 `b12x TrellisMX P8` Gen-2 Kernel Optimization (`csrc/b12x_gb10_opt.patch`)

Upstream `b12x` gated ALL Gen-2 4-CTA/SM PDL kernels (`p8_grouped_rp2`, `P8GroupedM16CoupledFC1/FC2`, `P8MixedPartitionKernel` + `cold_m16_kernel`) behind `len(rate_set) > 1`, locking out uniform `K=3` checkpoints even though `P8NativeTPMoE` builds identical per-expert metadata. `csrc/b12x_gb10_opt.patch` unlocks Gen-2 for uniform `K=3` (`B12X_P8_UNIFORM_GEN2=1`) and scales hardcoded 188-SM launch grids (`376`) to GB10's 48 SMs (`max_active_clusters * 2 = 96`).

Measured on real `DeepSeek-V4.1-Flash-1214` Layer 33 (`E=384, H=5120, I_local=1152 [TP=2], topk=6`) with 64 MiB Cold-L2 flush + `FULL` CUDA Graph (`tests/kernels/bench_b12x_gb10_opt.py`):

| Workload / `M` | `ActExp` | Stock `b12x P8` Cold Graph (`µs`) | **`UNIFORM_GEN2=1`** Cold Graph (`µs`) | **`GEN2 + fc1_warps=8`** Cold Graph (`µs`) | **Measured Speedup** | Parity vs Stock |
|---|---:|---:|---:|---:|---:|---|
| **`M=1` (`c=1` decode)** | 6 | 262.9 *(warm `218.3`)* | **248.4** *(warm `195.0`)* | **239.4** *(warm `193.0`)* | **`+9.8%` cold / `+13.1%` warm** | `cos=1.000002`, `0.0019` |
| **`M=6` (`c=1` DSpark k=5)** | 36 | 1,208.2 *(warm `1,156.4`)* | **1,118.0** *(warm `1,037.5`)* | **1,115.9** *(warm `1,035.8`)* | **`+8.3%` cold / `+11.6%` warm** | `cos=1.000002`, `0.0039` |
| **`M=10` (Chained k=10)** | 56 | 1,876.7 *(warm `1,823.9`)* | **1,698.5** *(warm `1,590.8`)* | **1,679.2** *(warm `1,591.4`)* | **`+11.8%` cold / `+14.6%` warm** | `PASS` |
| **`M=16` (Unif / Zipfian)** | 86 *(78)* | 2,939.6 *(2,934.5)* | **2,578.0** *(**2,353.3**)* | **2,539.2** *(**2,341.6**)* | **`+15.8%` unif / `+25.3%` Zipf (`1.25×`)** | `cos=0.999994`, `0.0039` |
| **`M=32` (`CopyDrafter=31`)** | 149 *(121)* | 4,681.3 *(3,819.2)* | **4,361.9** *(**3,562.2**)* | *(M16-1plane)* | **`+7.3%` (`1.07×`)** | **`max_abs_diff=0.000000`** |
| **`M=48` (`c=8` DSpark)** | 213 | 6,647.5 | **6,158.4** | *(M16-1plane)* | **`+7.9%` (`1.08×`)** | **`max_abs_diff=0.000000`** |
| **`M=96` (`c=16` DSpark)** | 294 *(234)* | 9,155.2 *(7,340.7)* | **8,447.9** *(**6,812.3**)* | *(M16-1plane)* | **`+8.4%` (`1.08×`)** | `PASS` |
| **`M=192` (`c=32` DSpark)** | 361 *(320)* | 11,271.9 *(10,047.1)* | **10,401.4** *(**9,343.7**)* | *(M16-1plane)* | **`+8.4%` (`1.08×`)** | `PASS` |
| **`M=384`** | 384 *(369)* | 12,076.7 *(11,701.1)* | **11,223.8** *(**11,045.5**)* | *(M64 + cold-M16)* | **`+7.6%` (`1.08×`)** | **`max_abs_diff=0.000000`** |
| **`M=4096` (eager prefill)** | 384 | 16,710.4 *(17,831.6)* | **16,850.9** *(**17,502.2**)* | **`51.6–52.0 TF`** | `1.00×` / **`+1.9%` Zipf** | **`max_abs_diff=0.000000`** |
| **`M=8192` (eager prefill)** | 384 | 25,808.6 | **25,889.8** | **`67.2–67.4 TFLOPS`** | **`+30%` prefill tok/s vs `M=4096`** | `PASS` |

- **Verified safe pins (DO NOT deviate):** `B12X_P8_UNIFORM_GEN2=1`, `B12X_P8_FC1_PREFILL_CTAS_PER_SM=1` (`2` register-spills `16.85 -> 98.75 ms` at `M=4096`), `B12X_P8_SELECT_TILE_M32_MAX=256`, `SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS=16` (`32` regresses `M=32` to `5.50 ms` vs `4.36 ms`), `SPARK_TRELLISMX_PREFILL_CHUNK=0` (`5.55×` faster than `512`).
- **vs Native `TileLang MXFP4` (`tests/kernels/bench_b12x_vs_tilelang_moe.py`):** Stock `b12x P8` already outperformed `TileLang MXFP4` by `1.08×–1.16×` across `M=6..4096` (`2,461.5 MiB/L`, `-13.33 GiB/node` vs stock `b12x` non-CSF); Gen-2 adds a further **`+8%–25.3%`** on top!

### 4.2 Persistent NVMe 500K DSA KV Store (`csrc/kv_nvme_store.{h,cpp,py}`)

Exact `DeepSeek-V4.1-Flash-1214` packed DSA KV cache block geometry (`block_size=256`, `dtype=uint8`, `max_tp_shards=1` TP-replicated):

| KV Cache Group | Owner Layers | States / 256-tok Block | Content Bytes / State | Total Bytes / Block | `O_DIRECT` 4 KiB Alignment |
|---|---|---:|---:|---:|---|
| **A. MLA Compressed KV** | `L02, L08, L14` (`3`) | `128` | `288` | **`110,592 B`** (`36,864 B/L`) | Exact 4K (`1` block) |
| **B. MLA Full KV** | `L20` (`1`) | `256` | `288` | **`73,728 B`** | Exact 4K (`1` block) |
| **C. Indexer K (ratio=2)** | `L02, L08, L14` (`3`) | `128` | `68` | **`26,112 B`** (`8,704 B/L`) | Coalesced in 8-seg `vbatch` |
| **D. Indexer K (ratio=1)** | `L20` (`1`) | `256` | `68` | **`17,408 B`** | Coalesced in 8-seg `vbatch` |
| **E. SWA Tail (`window=128`)** | `L00..L39` + `mtp.0..2` (`43`) | `256` | `528` | **`5,812,224 B`** *(trailing 1 block only)* | Exact 4K (`1` block) |

- **Total 524,288-token (`2,048`-block) workspace = `445.0 MiB` full-attn + `5.54 MiB` SWA tail = `450.54 MiB`!**
- **Real GB10 PCIe Gen5 NVMe Benchmark (`tests/kernels/test_kv_nvme_store.py --bench-500k --cuda`, `QD=32`, `O_DIRECT`, cold restart `.idx` reopen, zero external deps, HW ARMv8 `__crc32cd`):**
  - Direct into PyTorch `cudaMalloc` GPU tensor (`verify_crc=True`): READ **`66.79 ms`** (`wall=68.42 ms`, **`6.59 GiB/s`**), WRITE **`75.98 ms`** (`5.79 GiB/s`), `.idx` reopen `10.05 ms`, `crc_err=0`, **100% GPU bit-exact**.
  - Direct into `cudaMalloc` GPU tensor (`verify_crc=False`): READ **`53.48 ms`** (`8.23 GiB/s`), **100% GPU bit-exact**.
  - 4K-aligned Zero-Copy UMA ceiling (`453.54 MiB`): READ **`36.45 ms`** (`12.15 GiB/s`, `verify_crc=False`) / **`51.24 ms`** (`8.64 GiB/s`, `verify_crc=True`).
- **Live End-to-End 500K Cold-Restart Results:**
  - `v0.2` (`results/niah-502k-v0.2-nvme-cold-restart.json`): Cold `502,425` tok `143.607s` (`3,498.6 tok/s`) → cold-restart NVMe reload **`1.264s` (`397,606.8 tok/s`, `113.65×`)**, `99.97%` hit, `PASS`.
  - `v0.3` (`results/niah-502k-v0.3-nvme-cold-restart.json`): Cold `499,363` tok **`138.564s` (`3,603.8 tok/s`)** → live `POST /v1/kv/prewarm` **`1.205s` (`114.99×`, `1.026 GB` loaded in `143.4 ms` = `7.16 GB/s`, `3,862` blocks, `99.97%` hit)** → follow-up NIAH query **`1.023s` (`488,082 tok/s`, `135.43×` vs cold)**, `PASS`.

### 4.3 `v0.3.0` Runtime Kernel Overlaps, Online MXFP8 `lm_head` & Empirical A/B Verdicts

| Component | Real GB10 Measurement | Verification / Default |
|---|---|---|
| **Online MXFP8 `lm_head` (`lm_head_fp8_hook.py`)** | `M=1..60`: `2.87–3.16 ms` BF16 → **`1.56–1.63 ms` (`1.84×–1.93×`, `-1.31 to -1.52 ms/step`)** + frees **`315.32 MiB/rank`** (`99.2%–100%` Top-1 parity, `cos=0.9997`, `KL<=0.0012`) | **ON by default** (`SPARK_LM_HEAD_FP8=auto`) |
| **Decode `aux_stream` `shared_experts` Overlap (`hybrid_moe.py`)** | Combined with MXFP8 `lm_head`, cuts live `c=1` step latency **`50.83 → 44.70 ms` (`-12.1%`)**; gated to `not oversize` to prevent prefill activation stacking | **ON by default** (`SPARK_TRELLISMX_OVERLAP_SHARED=1`) |
| **Fused SP MXFP8 Dequant (`ds41_mxfp8_dequant_bf16` in `csrc/fused_hadamard_mxfp8.{cu,py}`)** | Single-pass 128-bit `uint4` kernel: **`2.31×` less LPDDR5X traffic** (`140 → 60.6 MiB/layer`), 1 launch vs 4, eliminates `80 MiB/layer` transient allocator churn on 500K SP prefill | **ON by default** (`SPARK_TRELLISMX_FUSED_SP_DEQUANT=1`) |
| **Chained 2-Block DSpark & Cross-Session CopyDrafter (`results/ab-chained-xcopy-v0.3.json`)** | `3/3` SHA-256 bit-exact at `temp=0`, `0` errors; **`-7.3%..-14.7%` vs `k=5`** because Python `.cpu()`/`.item()` synchronization stalls `--async-scheduling` | **OFF by default** (`SPARK_DSPARK_CHAINED=0`, `SPARK_CROSS_SESSION_COPY=0`) |
| **`csrc/engram_lru_cache.{h,cpp,py}`** (Scan-resistant SLRU + 2-hash Bloom Doorkeeper) | **`19.6 ns/row` (`4.71 µs` per `c=10` step)** on Grace ARM64 (`shards=1`); **`100.0%` Protected survival** under `25×` cold prefill scan; `1.24×` fewer post-scan Zipfian NVMe misses | **ON by default** (`SPARK_ENGRAM_SLRU=1`, `128 MiB`; `64 MiB` for `ENABLE_VISION=1`) |
| **`csrc/fused_hadamard_mxfp8.{cu,py}`** (Fused `SwiGLU(±10)*rw → H128/H512 → MXFP8`) | `w13 H512` @ `M=4096`: **`311.2 µs`** vs `683.7 µs` unfused (**`2.20×`**, **`204.3 GB/s` = `96.3%`** GB10 DRAM BW); `M=6`: **`5.9 µs`** (`4.3 µs` graphed); `w2 SwiGLU+H128`: **`2.08×–2.40×`** (`191.8 GB/s`) | **9/9 GPU tests PASS** (`sf_mm=0, fp8_mm=0`, CUDA Graph bit-exact) |
| **`csrc/e8m0_lut_unpack.cu`** (`DS41EPK2` Mode-2 2-bit LUT, archival `native-4.25bpw`) | `c=1 (E=6)`: **`30.7 µs`** (`9.1 µs` warm L2) · `c=8`: **`175.8 µs`** · `c=32`: **`614.1 µs`** · `c=64 (E=384)`: **`1,200.9 µs` (`221.0 GB/s`)** | **100.000% bit-exact** (384/384 real `1214` MTP experts) |
| **`csrc/uring_expert_io.cpp`** (Raw `io_uring` `O_DIRECT` → UVA) | Cold-NAND `8.57 MiB` random: **`11.24 GiB/s` (`QD=2`)** / **`11.03 GiB/s` (`QD=4`)**; `LayerStreamRing`: **`13.08 GiB/s`**; cold-NAND `EngramBatchReader`: **`242,493 IOPS` (`3,973 MB/s`, `QD=32`)**, warm `RWF_NOWAIT`: **`0.100 ms`** | **128/128 GPU zero-copy CRC32 PASS** |
| **`patches/deepseek_v41_1214_encoding.py`** (`1017 → 1214` encoding parity) | Fixes all 4 gaps in canonical vLLM `de7cf7f8` + `spark-ds41f` patch `0009` (`_Prompt` + `_literal_tokenizer()`, assistant-only grounding `129271..129278`, multimodal `role="tool"` `content_blocks`, strict raw `<｜deepseek_image｜>` rejection) | **`11/11 PASS`** on real `1214` golden fixtures |

### 4.4 `v0.4.0` Zero-Host-Sync Recall, Single-CTA Expert Budget Kernel, F4 Tooling & F5 Multi-Pair Cache Reuse

- **F1 + F2 Zero-Host-Sync Cross-Session Recall + 4-Level `qhash` + Non-Greedy Lossless (`patches/spark_ds41_trellismx/cross_session_copy_hook.py`, `results/ab-cross-session-v0.4.json`):**
  - Replaces `v0.3`'s blocking `.cpu()`/`.item()` calls with a 16-slot pinned D2H snapshot ring (`lag_steps=1`, CUDA `event.query()` drain), pinned H2D staging ring + lockstep TP=2 broadcast, and pure-tensor GPU `device_merge()` (`anchor_check_len=4` eliminating post-divergence single-token false positives, `515`-token wide continuation window).
  - **Measured on 2× GB10 (`ENABLE_VISION=1`, `SLRU=64M`):** Cold unique prose **`50.46 → 53.36 tok/s` (`+5.75%`, 0 sync stall)**; 4-level `qhash` JSON repeat **`101.12 → 287.85 tok/s` (`2.85×`, `28.12 tok/step`, SHA-256 bit-exact)**; standalone Python repeat **`88.51 → 160.91 tok/s` (`1.82×`, `10.71 tok/step`)**; APC-bust `tail32` **`96.10 tok/s` (`1.09×`)** & `tail128` **`76.91 → 90.38 tok/s` (`1.18×`)**; lossless non-greedy `T=0.7` **`5.47 tok/step` (`max_pos=26` = 27-token burst)**.
- **F3 Clean-Room Single-CTA Batch Hot-Expert Budget (`csrc/expert_budget_kernel.{h,cu,py}`, `expert_budget_hook.py`):**
  - Single-CTA `sm_121a` kernel (`grid=(1,1,1), block=(256,1,1)`, `4,896 B` SMEM, `0` spills, `0` allocs, L2-coherent `__ldcg`/`__stcg` `at_calls` lockstep TP switch) operating in-place inside already-captured `FULL_DECODE_ONLY` CUDA Graphs (`E=384, K=6`, skipping `E=128` MTP & `M > max_m`).
  - **Real GB10 Microbenchmark (`results/expert-budget-kernel-v0.4-gb10.json`, `13/13` GPU bit-exact parity + CUDA Graph tests PASS):**

| Batch `M` | Pass-Through (`armed=0`) | Active `p=0.95` (`µs`, experts cut) | Active `p=0.90` (`µs`, experts cut) |
|---:|---:|---:|---:|
| `1` | `1.01 µs` | `19.36 µs` (`6→5`, `-16.7%`) | `19.32 µs` (`6→4`, `-33.3%`) |
| `6` | `1.03 µs` | `19.92 µs` (`25→19`, `-24.0%`) | `19.94 µs` (`21→16`, `-23.8%`) |
| `32` | `1.05 µs` | `21.43 µs` (`78→56`, `-28.2%`) | `21.44 µs` (`74→44`, `-40.5%`) |
| `60` | `1.07 µs` | `22.73 µs` (`111→75`, `-32.4%`) | `22.46 µs` (`108→62`, `-42.6%`) |
| `512` | `1.20 µs` | `34.31 µs` (`304→164`, `-46.1%`) | `33.71 µs` (`310→124`, `-60.0%`) |

  - **Live Zero-Reboot Pareto (`results/ab-expert-budget-v0.4.json`):** At low batch (`c=1`), the `~0.80 ms/step` 40-layer kernel budget slightly outweighs pruning 1–6 experts (`49.12 → 48.23 [-1.8%] → 45.18 [-8.0%]`); at higher concurrency (`c=6`), cutting `28%–41%` of active experts yields net **`+4.7%` (`123.06 → 128.87 tok/s` @ `p=0.95`)** and **`+8.3%` (`133.29 tok/s` @ `p=0.90`)** with **`6/6` eval PASS** and **`post_disarm_lossless_bit_exact=true`** — hence `SPARK_EXPERT_BUDGET=0` remains the 100% lossless default while exposing zero-reboot opt-in for high-concurrency bursts.
- **F4 Engineering Tooling & F5 3-Layer Multi-Pair Cache Reuse:** `attach_ledger.py` + `GET /v1/spark/status` (`results/spark-status-v0.4.json`, `0` fallbacks, `6` management routes), zero-GPU `scripts/spark_probe.py`, multi-rank Chrome trace `scripts/step_breakdown.py`, workload auto-tuner `scripts/spark_tune.py` (`winner=cross_session_copy`, `1.389×` live), and 3-layer multi-pair reuse (`scripts/prefix_router.py` + L3 `SKV3`/`SKVB` KV block endpoints + per-replica `qhash` sync; details in [`docs/MULTI_PAIR_CLUSTER.md`](MULTI_PAIR_CLUSTER.md)).

---

## 5. GB10 Memory Cliff & Known Hardware/Engine Quirks

1. **GB10 CUDA `nvmap` / Graph Cgroup Bypass — Keep Host `memguard` Armed (`MEMGUARD_ENABLE=1`, `1200 MiB`, `0.25s`) + `--memory 112g --memory-swap 112g --security-opt seccomp=unconfined --ulimit memlock=-1 --cap-add IPC_LOCK`:** On GB10 UMA, CUDA driver `nvmap` and CUDA Graph allocations bypass Docker's `--memory` cgroup cap and can swap-wedge `sshd`. `./start.sh serve` arms a zero-fork `/proc/meminfo` watchdog on both head and worker that immediately `docker kill -s SIGKILL`s the container if `MemAvailable < 1200 MiB` (safely clearing transient graph-capture `1,722 MiB` and 502K prefill `1,825 MiB` dips; cleanly torn down by `./start.sh stop`). Default Docker seccomp blocks `io_uring_setup` (`EPERM`).
2. **GB10 Hard Power-Cycle PMU Clock Latch (`./start.sh doctor` checks automatically):** After an abrupt hard power-cycle, GB10's GPU PMU can boot latched at `~637 MHz / 16.8 W` (`4×` throttled). `./start.sh doctor` warns if `clocks.max.graphics < 1000 MHz`; a clean soft `sudo reboot` restores full `2470–2515 MHz / 96 W` boost.
3. **Never Enable `B12X_P8_FC1_PREFILL_CTAS_PER_SM=2` or `SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS=32`:** On GB10's 48 SMs, `FC1_PREFILL_CTAS_PER_SM=2` register-spills at `M=4096` (`16.85 -> 98.75 ms`), and `rp2_direct_max_tokens=32` regresses `M=32` (`4.36 -> 5.50 ms`). Keep `SPARK_TRELLISMX_PREFILL_CHUNK=0` (`5.55×` faster than `512`).
4. **SP-Prefill (`T >= 205`) MXFP8 Dequant & Odd-`T` Pad-Row Fix (`patches/spark_ds41_trellismx/hybrid_moe.py`):** Under sequence-parallel prefill (`T >= 205`), `spark_ds41` passes an uninitialized `MXFP8Rows.rows` shell alongside quantized `(values, scales)`. `_maybe_resolve_sp_prefill_mxfp8` dequantizes directly into BF16 and zero-fills odd-`T` pad rows (verified through `502,425`-token NIAH).
5. **Honest GB10 Memory-Bandwidth Roofline (`212.2 GB/s` LPDDR5X per Spark):** Each DGX Spark sustains `~212 GB/s` DRAM bandwidth (vs `3.35–8 TB/s` HBM3e). Single-stream prose decode is DRAM-bandwidth-bound (amplified by 3L DSpark, Gen-2 P8, MXFP8 `lm_head`, and `CopyDrafter=31` to `58.8–72.4 tok/s` cold prose / `87.2 tok/s` warm APC / `210.7 tok/s` code-edit), while prefill & concurrent batches break into Blackwell's `196 TF` FP8 Tensor Cores (`3,370–4,187 tok/s` cold prefill, `51K–488K tok/s` APC/NVMe prefill, `102–395 tok/s` aggregate decode at `c=4..10`).
6. **Forbidden GB10 Flags (Hard-Blocked by `./start.sh` & `scripts/ci-validate.sh`):** Never pass `--load-format dummy` (FP16 upcast UMA freeze), buffered `mmap` (475 GiB page-cache OOM), `expandable_segments:True` (GB10 allocator instability), `VLLM_DS41_PACKED_BF16_LM_HEAD=1` with DSpark (`CUDA_ERROR_ILLEGAL_ADDRESS`), TRT-LLM sparse decode on SM121 (silent token-0 `!!!!!!` loop), or host `earlyoom`.
7. **Always launch with `vllm serve /models/raw` (worker with `--headless`) + `VLLM_CUDA_PREALLOC_POOL_MIB=0` + `SPARK_DS41F_ENGRAM_PACKED_DIR=""`:** `python3 -m vllm.entrypoints.openai.api_server` does not accept `--headless`; `PREALLOC_POOL_MIB=0` bypasses the 14.2 GiB buddy sponge; empty `ENGRAM_PACKED_DIR` activates `EngramDiskRows(pin_scales=False)` (`+5.72 GiB/node` reclaimed).
8. **`DeepSeek-V4.1-Flash-1214` Model Compatibility Gotchas (`1017 → 1214`):**
   - **Gotcha #1 (Vision Shards Moved):** All 256 `vision.blocks.i.*` tensors moved from `model-00001` into `model-{i+3:05d}` (`03..34`).
   - **Gotcha #2 (Boundary-Safe Literal Tokenization):** `<think>`, `</think>`, `<｜User｜>`, `<｜Assistant｜>`, `<｜System｜>`, `｜DSML｜`, and `<｜deepseek_image｜>` have `special=False` in `tokenizer.json` — fixed by `patches/deepseek_v41_1214_encoding.py` (`11/11` golden parity).
   - **Gotcha #3 (Multimodal `role="tool"` + V4.1 DSML Leading Space):** Preserves structured `content_blocks` in `role="tool"`, rejects raw `<｜deepseek_image｜>` in tool text, and enforces leading-space DSML tags (`<｜DSML｜ calls>`).
