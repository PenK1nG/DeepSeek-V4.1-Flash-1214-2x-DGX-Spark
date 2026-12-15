<h1 align="center">DeepSeek-V4.1-Flash-1214 · 2× DGX Spark (GB10 / SM121a) · TP2</h1>

<p align="center">
  <b>English</b> · <a href="README_CN.md">简体中文</a>
  <br><br>
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20NVIDIA%20DGX%20Spark%20(GB10%20%2F%20SM121a)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="2x NVIDIA DGX Spark GB10 SM121a" />
  <img src="https://img.shields.io/badge/Primary%20Profile-Uniform%203.04%20bpw%20TrellisMX%20P8%20%2B%205--Tok%20DSpark-0A66C2?style=for-the-badge" alt="Uniform 3.04 bpw TrellisMX P8 + DSpark" />
  <img src="https://img.shields.io/badge/Archival%20Profile-Native%204.25%20bpw%20DS41EPK2%20(Zero%20Re--Quant)-2F6F4E?style=for-the-badge" alt="Native 4.25 bpw" />
  <img src="https://img.shields.io/badge/Fabric-Dual--Rail%20200GbE%20RoCEv2%20MTU%209000-181717?style=for-the-badge" alt="Dual-Rail 200GbE RoCEv2" />
</p>

<p align="center">
  <b>High-concurrency serving of <code>deepseek-ai/DeepSeek-V4.1-Flash-1214</code> (763.2B total / 552B MoE CED + 196.6B Engram + 14.2B DSpark MTP) across two 128 GB DGX Sparks</b> — powered by <b>vLLM + <code>spark-ds41f-1209</code> (TileLang + TileKernels 2.0) + <code>b12x TrellisMX P8</code> (SM121 FP8 Tensor Cores, 196 TF/GB10) + <code>sparknet v0.6.0</code></b>, strictly higher quality than 1017 EXL3 2.9 bpw (<b>+1.14 to +1.60 dB SQNR</b>), 100% RAM-resident with <b>FULL 3L 5-token resident DSpark</b>, <code>FULL_DECODE_ONLY</code> sparse CUDA graphs, hard <code>--memory 112g</code> GB10 swap-wedge protection, and a zero-quantization <code>DS41EPK2</code> archival profile via a MiaAI-Lab-style single-entrypoint <code>./start.sh</code>.
</p>

---

## What is this?

A production, dual-profile open-source stack and custom SM121 kernel suite for serving **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** across **two NVIDIA DGX Sparks (GB10 / `sm_121a`, 2 × 121.69 GiB usable UMA)** over direct dual-rail ConnectX-7 200GbE RoCEv2 (or routed L3 200GbE TCP-Ring, `TP=2`):

| Profile (`PROFILE=`) | Weight Layout (Per Node, TP=2) | SQNR vs `1017` (`16.38 dB`) | NVMe MoE Reads | Speculation, CUDA Graphs & KV Pool | Best For |
|---|---|---:|---:|---|---|
| **`ram-3.04bpw` (Default Primary)** | **40L Uniform `TrellisMX K=3`** (`96.153 GiB/rank`, `0.0000003%` CSF exc) + **100% Native Dense/Attn/Indexer/Shared/Head** + **FULL 3L 5-token resident `DSpark`** (`mtp.0..2` `TrellisMX K=3`, `+0.94 GiB/n` saved, lossless verification) | **`17.52 dB` (`+1.14 dB`; `+5.67 dB` on `L18..22`!)** | **`0.00 GB/step`** | **`DSPARK_MODE=adaptive`** (5-tok, `max_drafts=7`), `FULL_DECODE_ONLY` sparse graphs (`1..60`), `1.1 GiB` KV (`1,057,209` live tok = `2.02×` 512K), **`2.05–2.44 GiB` Head / `3.94–4.00 GiB` Worker live avail** (`--memory 112g` + `memguard=1200 MiB`) | **Production primary:** maximum decode + prefill throughput with resident 5-token DSpark & 512K context safely inside 121.69 GiB GB10 UMA |
| **`ram-3.14bpw` (Max-SQNR Hybrid)** | **36L `TrellisMX K=3` + 4L Native `MXFP4` (`L0,1,20,39`) + 100% Native Dense/Attn/Indexer/Shared/Head** (`+3.25 GiB/node` vs `3.04`) | **`17.98 dB` (`+1.60 dB`)** | **`0.00 GB/step`** | `DSPARK_MODE=off` default under `--memory 112g` (override `adaptive` w/ off-node APIServer or 2L MTP), `FULL_DECODE_ONLY`, `1.1 GiB` KV (`1,057,209` tok) | Maximum single-pass weight fidelity (0 error on `L0/1/20/39`) |
| **`native-4.25bpw` (Archival Zero-Quant)** | **100% Raw OCP `MXFP4`** + `DS41EPK2` Mode-2 2-bit E8M0 LUT (`-6.01 GiB/node`) + `uring_expert_io` `O_DIRECT` | **∞ (0.00 dB loss)** | Cold `L21..39` streamed @ `~22 GiB/s` agg | `DSPARK_MODE=adaptive`, `PIECEWISE` (`breakable=1`), `ENC_PIN_RATIO=1.0` | Bit-exact unquantized reference & quality verification |

Across **all three profiles**, the `188.83 GiB` Engram conditional memory tables (`L1` & `L14`) live 100% on DGX Spark's PCIe Gen5 x4 NVMe SSD (`242,493 IOPS` / `0.100–0.37 ms` via `io_uring` + `preadv2(RWF_NOWAIT)` with `SPARK_DS41F_ENGRAM_PACKED_DIR=""` + `EngramDiskRows(pin_scales=False)`, reclaiming `+5.72 GiB/node` CPU `AnonPages`).

---

## Why Hybrid `3.14 bpw` TrellisMX P8 Won (Empirical `1214` Quantization Study)

### 1. Memory Physics & Why Scalar/VQ 3-Bit Loses to `1017`

Raw `DeepSeek-V4.1-Flash-1214` weights total `475.265 GiB` (`286.41 GiB` backbone+ViT+MTP excl. `188.83 GiB` Engram → **`144.90 GiB/node`** under TP=2, overflowing `121.69 GiB/node` GB10 UMA). Native FP4 nibbles carry `3.896 / 4.0 bits` entropy (`lz4 = 100%`), so 100% RAM-resident 2× Spark serving requires `~3.04–3.14 bpw` on routed experts while keeping Dense/Attn/Indexer/Shared/Head/ViT/MTP 100% native (`10.43 GiB/node`).

We empirically benchmarked every candidate `≥ 3.0 bpw` format on **6 real `DeepSeek-V4.1-Flash-1214` expert weight matrices** (`L0_e0` + `L18_e0`) on an NVIDIA DGX Spark GB10 node:

| Format (Routed Experts; `+10.43 GiB/n` 100% Native Dense/Attn/Indexer/ViT/MTP) | Avg BPW | Total UMA/node | **SQNR (dB)** | **W_RelL2** | **W_Cos** | **vs `1017` (`16.38 dB`)** |
|---|---:|---:|---:|---:|---:|---|
| Direct `INT3` + `UE8M0/32` | `3.0625` | `107.33 GiB` | `11.84` | `0.2558` | `0.9669` | `-4.54 dB` (**FAIL**) |
| `Hadamard-1S E2M1-3b` (FP4 TC) | `3.0625` | `107.33 GiB` | `13.82` | `0.2036` | `0.9791` | `-2.56 dB` (**FAIL**) |
| `Hadamard-2S LM3-E4M3` (`g128` / `g32`) | `3.066` / `3.25` | `107.4` / `113.3 GiB` | `14.48` / `15.09` | `0.1887` / `0.1760` | `0.9822` / `0.9845` | `-1.90` / `-1.29 dB` (**FAIL**) |
| `Hadamard-2S 2D-6b` / `4D-12b` E4M3 VQ | `3.003` / `3.066` | `105.5` / `107.4 GiB` | `15.14` / `15.73` | `0.1749` / `0.1636` | `0.9846` / `0.9866` | `-1.24` / `-0.65 dB` (**FAIL**) |
| *`1017` EXL3 2-bit (`L18..22`!)* / **`1017` Avg (`35×3b+5×2b`)** | `2.00` / **`2.878`** | **`103.84 GiB`** | `11.85` / **`16.38`** | `0.2555` / **`0.1517`** | `0.9668` / — | **Baseline** *(also quantized Attn/Shared/Head/MTP)* |
| **`TrellisMX 3-bit` (`NPK E4M3` + `UE8M0/CSF`)** (`ram-3.04bpw`) | **`3.039`** | **`106.59 GiB`** | **`17.52`** | **`0.1331`** | **`0.99114`** | **`+1.14 dB`** (`+5.67 dB` on `L18..22`!) |
| `EXL3 3-bit` (`mul1`, all 40L) | `3.003` | `105.45 GiB` | `17.70` | `0.1303` | `0.99149` | `+1.32 dB` *(hits `80–96 TF` FP16 dequant wall)* |
| **`Hybrid 36L TrellisMX-3b + 4L Native MXFP4` (`L0,1,20,39`)** (`ram-3.14bpw`) | **`3.141`** | **`109.83 GiB`** | **`17.98`** | **`0.1262`** | **`0.9920+`** | **`+1.60 dB`** *(0 err `L0/1/20/39` & all Dense/MTP!)* |

**Why `TrellisMX P8` crushes EXL3 on GB10 (`sm_121a`):**
- Scalar 3-bit and 2D/4D vector quantization cannot beat `1017`'s `16.38 dB`; only 16-bit Trellis coding (`TrellisMX` / `EXL3`) clears `17.5+ dB`.
- `1017` EXL3 crushed **`L18..L22`** (spanning the critical CED `L20` KV/indexer root!) down to **2-bit (`11.85 dB`)** AND quantized Attn/Shared/Head/MTP. Our **`ram-3.14bpw`** keeps `L0, L1, L20, L39` in 100% lossless native `MXFP4`, keeps all Dense/Attn/Indexer/Shared/Head/ViT/MTP 100% native, and uses 3-bit `TrellisMX` everywhere else (`+5.67 dB` recovery on `L18..22`!).
- Unlike EXL3's FP16 register dequantization (capped at **`80–96 TF/GB10`**), `local-inference-lab/flashinfer` (**`b12x`**, Apache-2.0) ships `sm_121` CuTe DSL 4.8 **`TrellisMX P8`** kernels that decode 3-bit `procedural-npk` weights **in-register straight to `E4M3` FP8**, unlocking **`185–196 TF/GB10` Blackwell FP8 Tensor Cores** (**`2.14×–2.44×` prefill**, **`4.20×–5.07×` decode** vs BF16/FP16)!
- Quantizing all 36 (or 40) layers on 2× GB10 with our compiled `sm_121a` `half2` 16-bit Viterbi kernel (`csrc/trellismx_viterbi.cu` + `tools/quantize_trellismx.py`) was benchmarked on **all 384 real Layer 33 experts** at **`12.73 min/layer` (`764.1 s`)** → **`3.82 hours` (36L Hybrid `3.141 bpw`, `109.82 GiB/node`)** / **`4.24 hours` (40L Uniform `3.039 bpw`, `106.58 GiB/node`)** across 2× Spark (`./start.sh quantize`)!

---

## Verified Real GB10 (`sm_121a`) Hardware Microbenchmarks & Patch Parity

All custom kernels, `io_uring` engines, production quantizer, and `-1214` patches have been compiled and verified on real NVIDIA GB10 silicon (`spark-head` & `spark-worker`, 48 SMs, 24 MiB L2, Samsung `MZALC4T0HBL1-00B07` PCIe Gen5 x4 NVMe):

| Component | Real GB10 Measurement | Verification Status |
|---|---|---|
| **`csrc/fused_hadamard_mxfp8.cu`** (Fused `SwiGLU(±10)*rw → H128/H512 → MXFP8`) | `w13 H512` @ `M=4096`: **`311.2 µs`** vs `683.7 µs` unfused (**`2.20×` speedup**, **`204.3 GB/s` = `96.3%`** of GB10 `212.2 GB/s` streaming BW!); `M=6`: **`5.9 µs`** (`4.3 µs` graphed); `w2 SwiGLU+H128`: **`2.08×–2.40×`** vs 3-stage (`191.8 GB/s`) | **9/9 GPU tests PASS** (`sf_mm=0, fp8_mm=0`, `CUDAGraph` bit-exact replay) |
| **`tools/quantize_trellismx.py` + `csrc/trellismx_viterbi.cu`** (All 40/40 Real `1214` Layers = `543.582B` Routed Params) | Full 40L (`80/80` sidecars = `192.307 GiB` / `96.153 GiB/rank` = `3.0389 bpw`): **`53 / 16,986,931,200` (`0.0000003%`) CSF exceptions** globally; `W_SQNR` **`min=17.13 / mean=17.17 / max=17.17 dB`** (zero outlier collapse); `+4.80 dB` LDLQ `Out_SQNR` (`3.02×` lower MSE); `~4.2h` 40L + `~6m` `--include-mtp` on 2× Spark | **80/80 sidecars SHA-256 verified (`0` mismatches)** + ALL 3 official `b12x` validators + `0.0` decode diff + `15/15` canonical image GB10 GPU tests PASS |
| **`sm_121a` FP8 E4M3 vs BF16 GEMM** (`[M, 5120]×[5120, 2304]`) | **`185–196 TF/node`** FP8 vs `80–96 TF/node` BF16 (**`2.14×–2.44×`** prefill, **`4.20×–5.07×`** decode) | Measured on GB10 |
| **`csrc/e8m0_lut_unpack.cu`** (`DS41EPK2` Mode-2 2-bit LUT) | `c=1 (E=6)`: **`30.7 µs`** (`9.1 µs` warm L2) · `c=8 (E=48)`: **`175.8 µs`** · `c=32 (E=192)`: **`614.1 µs`** · `c=64 (E=384)`: **`1,200.9 µs` (`221.0 GB/s`, 81% LPDDR5X)** | **100.000% bit-exact** (incl. 384/384 real `1214` MTP experts & overflow scatter) |
| **`csrc/uring_expert_io.cpp`** (`O_DIRECT` + raw `io_uring` → UVA) | Cold-NAND `8.57 MiB` random: **`11.24 GiB/s` (`QD=2`)** / **`11.03 GiB/s` (`QD=4`)**; `LayerStreamRing`: **`13.08 GiB/s`**; cold-NAND `EngramBatchReader`: **`242,493 IOPS` (`3,973 MB/s`, `QD=32`)**, warm `RWF_NOWAIT`: **`0.100 ms`** | **128/128 GPU zero-copy CRC32 PASS** (`host_ptr == device_ptr`, zero page-cache bloat) |
| **`patches/deepseek_v41_1214_encoding.py`** (`#16` Gotchas #2/#3) | Fixes all 4 gaps in canonical vLLM `de7cf7f8` + `spark-ds41f` patch `0009` (`_Prompt` + `_literal_tokenizer()`, assistant-only grounding `129271..129278`, multimodal `role="tool"` `content_blocks`, strict raw `<｜deepseek_image｜>` rejection) | **`11/11 PASS`** on real `1214` golden fixtures (`test_input_{1..5}.json`) |

### Real-Silicon GB10 MoE Roofline: `b12x TrellisMX P8` vs. Native `TileLang MXFP4` (`E=384, H=5120, I_local=1152 [TP=2], topk=6`)

Measured inside `deepseek-v41-1214-spark:latest` on real `DeepSeek-V4.1-Flash-1214` Layer 33 rank-0 weights with 64 MiB cold-L2 flush (`tests/kernels/bench_b12x_vs_tilelang_moe.py`, ALL 11/11 batch sizes `FULL` CUDA Graph `bit_exact=PASS`):

- **Per-layer GPU footprint (`compact + csf_inline`):** **`2,461.5 MiB`** (**`-13.33 GiB/node`** across 36 layers vs stock `b12x` `2,840.6 MiB/layer`; `-6.16 GiB/node` vs `compact+nocsf`).
- **Critical GB10 discovery (`SPARK_TRELLISMX_PREFILL_CHUNK=0`):** Chunking prefill at `512` re-streams all 384 experts per chunk from LPDDR5X; setting `0` delivers **`5.55×` faster prefill at `M=4096`** (`97.28 → 17.54 ms`, **`49.60 TFLOPS`**) for only `+252.6 MiB` shared workspace across all 36 layers!

| `M` | Active Experts | `b12x P8` Cold Graph (`µs`) | `TileLang MXFP4` Cold Graph (`µs`) | `b12x P8` Cold Eager (`µs`, `chunk=0`) | `TileLang` Cold Eager (`µs`) | `b12x` vs `TileLang` | `b12x` TFLOPS | `TileLang` TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | **267.0** *(warm `219.8`)* | 266.9 *(warm `227.7`)* | 415.6 | 269.0 | **1.00×** *(`1.04×` warm)* | 0.80 | 0.80 |
| 6 | 36 | **1,205.2** | 1,367.7 | 1,347.3 | 1,383.1 | **1.13×** | 1.06 | 0.93 |
| 16 | 86 | **2,928.3** | 3,151.6 | 3,066.6 | 3,171.2 | **1.08×** | 1.16 | 1.08 |
| 32 | 149 | **4,665.1** | 5,412.9 | 4,782.8 | 5,357.3 | **1.16×** | 1.46 | 1.26 |
| 48 | 213 | **6,611.7** | 7,589.6 | 6,724.3 | 7,593.7 | **1.15×** | 1.54 | 1.34 |
| 96 | 294 | **9,125.6** | 10,410.7 | 9,239.3 | 10,402.5 | **1.14×** | 2.23 | 1.96 |
| 192 | 361 | **11,184.8** | 12,798.7 | 11,306.7 | 12,807.9 | **1.14×** | 3.64 | 3.19 |
| 384 | 384 | **12,039.9** | 13,805.3 | 12,160.7 | 13,804.3 | **1.15×** | 6.77 | 5.91 |
| 768 | 384 | *(eager prefill)* | 14,833.7 | **13,114.1** *(chunk=512: `24,029.9`)* | 14,812.9 | **1.13×** | **12.44** | 11.01 |
| 2048 | 384 | *(eager prefill)* | 16,007.9 | **14,695.1** *(chunk=512: `48,735.0`)* | 16,249.5 | **1.11×** | **29.59** | 26.76 |
| 4096 | 384 | *(eager prefill)* | 18,115.3 | **17,535.7** *(chunk=512: `97,278.8`)* | 18,871.0 | **1.08×** | **49.60** | 46.09 |

---

## Architecture Diagrams

### Dual-Rail 200GbE ConnectX-7 RoCEv2 Cluster Topology

```text
                    OpenAI API Clients (LAN / deepseek-1017-gateway :8089)
                                     │
                                     │  HTTP 127.0.0.1:8001 (0.0.0.0:8001)
                                     ▼
        ┌────────────────────────────────────────────────────────┐
        │  Head Spark — Rank 0 (TP=0, vLLM + spark-ds41f API)    │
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

### Measured GB10 `0.1 GiB`-Accurate UMA Ledger (`121.69 GiB` Host, Per Node, `PROFILE=ram-3.04bpw`)

Live forensic accounting from real 763B 2× Spark TP=2 bring-up (`VLLM_CUDA_PREALLOC_POOL_MIB=0`, `SPARK_DS41F_ENGRAM_PACKED_DIR=""` + `EngramDiskRows(pin_scales=False)` reclaiming `+5.72 GiB/node`, zero-mmap `P8NativeTPMoE` sequential pinned load eliminating `+86.5 GiB` private-mmap leak, lazy autoload reclaiming `+0.57 GiB` `resource_tracker` RSS):

| Memory Component (Per Node, `121.69 GiB` Host) | Measured Baseline (`DSPARK=off`, TCP-Ring, `KV=2.0`, ViT ON) | **Measured Production (`ram-3.04bpw` + FULL 3L 5-Tok `DSpark`, Direct RoCE, `ENABLE_VISION=0`, `KV=1.1 GiB`, 512K)** |
|---|---:|---:|
| `40L` `b12x P8` CSF TrellisMX (`2.404 GiB/L × 40`, 0 double-alloc) | `96.15 GiB` | **`96.15 GiB`** |
| Native Dense / MLA / Indexer / Shared / Embed / `lm_head` / Engram-proj | `6.20 GiB` *(incl. `0.53` ViT + `0.16` packed LM head)* | **`5.51 GiB`** *(`--language-model-only` + `VLLM_DS41_PACKED_BF16_LM_HEAD=0`)* |
| Resident 3L 5-Token `DSpark` (`mtp.0..2`, `3×128` experts + dense) | `0.00 GiB` *(off)* | **`2.75 GiB`** *(`2.42 GiB` measured `mtp.0..2` TrellisMX + `0.33 GiB` dense; **`+0.94 GiB` saved**, lossless verify!)* |
| Packed CSA2 KV Cache (`890 B/tok` global) | `2.00 GiB` (`2.07M` tok) | **`1.10 GiB`** (**`1,057,209` live KV tok** = `2.02×` 512K ctx) |
| `FULL_DECODE_ONLY` CUDA Graphs + CUDA ctx + allocator/workspaces | `3.98 GiB` *(dense `M<=128` + PyNCCL TCP)* | **`~3.4–3.8 GiB`** *(sparse `[1..60]`, `max_drafts=7` 24 shapes ≈ `1.05 GiB`, direct RoCE `sparknet`)* |
| `Worker_TP` CPU `RssAnon` + Kernel Slab + Host OS baseline | `9.05 GiB` *(incl. `0.57` pre-Fix-F + `0.45` dl)* | **`~8.4–8.8 GiB`** *(Fix F lazy autoload + `-0.10` CPU scales + `nvmap`/host OS)* |
| Head-Only Overhead (`APIServer` + `EngineCore` + Slab) | `+2.41 GiB` *(Head only)* | **`+1.6–1.9 GiB`** *(Head only)* |
| **Total Steady Host Used / `MemAvailable` (Worker · Rank 1)** | `117.38 / 4.31 GiB` *(live `4.25`)* | **`117.69–117.75 GiB` steady (`3.94–4.00 GiB` live avail · `0` swap)** |
| **Total Steady Host Used / `MemAvailable` (Head · Rank 0)** | `119.79 / 1.90 GiB` *(live `1.96`)* | **`119.25–119.64 GiB` steady (`2.05–2.44 GiB` live avail · transient `1.68 GiB` graph-capture / `1.78 GiB` 502K dips · `0` swap)** |

*(Both containers enforce `--memory 112g --memory-swap 112g` plus the built-in zero-fork host `memguard` watchdog at `1200 MiB` (`0.25s` poll), guaranteeing the host OS and SSH remain 100% responsive even across GB10 CUDA `nvmap` cgroup bypass.)*

### Primary RAM-Resident `ram-3.04bpw` Pipeline (Per Node, TP=2, `0.00 GB` NVMe MoE)

```text
┌────────────────────────────────────────────────────────────────────────────┐
│      GB10 Unified DRAM (121.69 GiB / Node · --memory 112g + memguard)      │
├────────────────────────────────────────┬──────────────────┬────────────────┤
│ 100% RAM-Resident Weights (~104.4 GiB) │ CSA2 Global KV   │ OS / Runtime   │
│  • 40L Uniform TrellisMX K=3 (96.15 G) │  1.10 GiB/node   │ + Sparse       │
│    → b12x TrellisMX P8 (196 TF FP8 TC) │  890 B/tok       │ FULL_DECODE_   │
│  • 100% Native Dense+Attn+Indexer+Head │  (1,057,209 tok  │ ONLY Graphs    │
│    (5.51 GiB; Vision toggleable +0.53) │   = 2.02× 512K)  │ [1,2,4,6,8,12, │
│  • FULL 3L 5-Tok DSpark MTP (2.75 GiB  │ + SWA-128 Local  │  16,18,24,30,  │
│    w/ mtp.0..2 TrellisMX; lossless!)   │ + APC Prefix     │  36..60](brk=0)│
└───────────────────┬────────────────────┴─────────┬────────┴────────────────┘
                    ▼                              │
   [vLLM v1 Batching (max_num_seqs=32, max_batched=4096, prefill-yield=short) + CED 21L Skip]
     ──► TileKernels 2.0 Mega-mHC + CSA2 Sparse MLA + L2Prefetcher
     ──► 40L Routed MoE: Fused SwiGLU+H128+MXFP8 ──► b12x TrellisMX P8 (FP8 TC, chunk=0)
     ──► sparknet v0.6.0 Dual-Rail One-Shot RoCE AllReduce (13–19 µs; or TCP-Ring fallback)
     ──► Resident 5-Tok DSpark + CopyDrafter (row_cost=0.035, max_drafts=7)
                                                   ▲
   ┌───────────────────────────────────────────────┴─────────────────────────┐
   │ PCIe Gen5 x4 NVMe SSD: Engram L1/L14 Tables (188.83 GiB, O_DIRECT       │
   │ io_uring + pin_scales=False: 242K IOPS / 0.10–0.37 ms; 0 MoE reads!)    │
   └─────────────────────────────────────────────────────────────────────────┘
```

*(In archival `PROFILE=native-4.25bpw`, `GlobalExpertSlotPool` + `DS41EPK2` Mode-2 2-bit E8M0 LUT + `uring_expert_io` streams cold `L21..39` experts zero-copy into GB10 UMA with `VLLM_USE_BREAKABLE_CUDAGRAPH=1` and `PIECEWISE` graphs.)*

---

## Quick Start

### Prerequisites (Run from Head Spark)

- Two NVIDIA DGX Sparks (GB10 / SM121, ≥ 110 GiB UMA each), Docker on both nodes
- Passwordless SSH from head to worker (`WORKER_HOST` / `WORKER_SSH`)
- Direct dual-rail ConnectX-7 QSFP link with **MTU 9000** (`active_mtu: 4096`), RoCEv2 GID 3
- `earlyoom` disabled (`sudo systemctl disable --now earlyoom`), `io_uring` enabled (`/proc/sys/kernel/io_uring_disabled == 0`)

```bash
git clone https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark.git && cd DeepSeek-V4.1-Flash-1214-2x-DGX-Spark
cp .env.example .env             # configure HEAD_CX7_IP, WORKER_CX7_IP, WORKER_HOST, MODEL_DIR
./start.sh doctor                # strict GB10, UMA, SSH, dual-rail MTU 9000, io_uring, earlyoom check
./start.sh download              # multi-node zero-disk 200GbE ring download + SHA256 verify + sync
./start.sh quantize              # 2-Spark TrellisMX K=3 quantization (default ram-3.04bpw + --include-mtp)
./start.sh serve                 # lock clocks -> worker-first TP=2 launch (--memory 112g, FULL_DECODE_ONLY) -> ready
./start.sh smoke                 # greedy + SM121 token-0 guard check
./start.sh eval                  # determinism, NIAH, Gotcha #2 literal tokens, parallel DSML, multimodal tool blocks
./start.sh bench --suite full    # 11 baseline cases + c=64/c=128 + APC multi-turn
```

To switch profiles without editing `.env`:

```bash
PROFILE=ram-3.14bpw ./start.sh serve      # Max-SQNR Hybrid (36L TrellisMX + 4L Native MXFP4, DSPARK=off default)
PROFILE=native-4.25bpw ./start.sh pack    # Build archival DS41EPK2 4 KiB-aligned stores
PROFILE=native-4.25bpw ./start.sh serve   # Zero-quantization archival mode
```

Preview and validate any command safely on macOS or Linux without GPUs/SSH:

```bash
DRY_RUN=1 ./start.sh doctor
DRY_RUN=1 ./start.sh serve
DRY_RUN=1 ./start.sh quantize
bash scripts/ci-validate.sh
```

---

## Drop-In `1017` Gateway Compatibility & Instant Rollback

`./start.sh serve` defaults to `PORT=8001` (matching `deepseek-1017-gateway.service`'s upstream `http://127.0.0.1:8001`) and registers **all 6 model aliases** simultaneously via `SERVED_MODEL_ALIASES`:

- `DeepSeek-V4.1-Flash-1214` (new canonical ID)
- `DeepSeek-V4.1-Flash-1017`, `DeepSeek-V4.1-Flash-TF`, `deepseek-v4.1-flash`, `deepseek-v4.1-flash-1017`, `deepseek-flash` (100% drop-in for existing clients calling `:8089` with Bearer auth)

To run behind an existing Bearer-auth gateway (e.g. `<head-ip>:8089`), leave `API_KEY=` empty in `.env`, launch `./start.sh serve`, and start `systemctl --user start deepseek-1017-gateway.service`.

**Instant Rollback to `1017`** (all `1017` runtime files and Docker images remain untouched):

```bash
./start.sh stop
systemctl --user start deepseek-1017.service deepseek-1017-gateway.service
```

---

## Commands

| Command | Description |
|---|---|
| `./start.sh doctor` | Strict preflight: GB10, UMA ≥ 110 GiB, passwordless SSH, dual-rail CX7 MTU 9000 (`ping -M do -s 8972`), `ibv_devices`, `ulimit -l`, `io_uring`, `earlyoom`, matched clocks, SM121 env pins |
| `./start.sh download` | Multi-node zero-disk 200GbE ring download (`tools/ring_download.py`, ModelScope/HF) + full SHA256 verification + 200GbE sync |
| `./start.sh quantize [args...]` | 2-Spark parallel `TrellisMX K=3` quantizer (`tools/quantize_trellismx.py`, `--native-layers`, incremental `--resume`, 200GbE sync) |
| `./start.sh pack` | Build rank-0 & rank-1 `DS41EPK2` 4 KiB-aligned stores (`tools/pack_expert_store.py`, archival `native-4.25bpw`) |
| `./start.sh serve` | Preflight → matched GPU clock lock → worker-first TP=2 Docker launch (`seccomp=unconfined`, `memlock=-1`) → wait for API readiness |
| `./start.sh stop` | Stop & remove head + worker containers and background log followers |
| `./start.sh status` | Container state, `/v1/models`, GPU util/clock/temp/power, and `MemAvailable` on both nodes |
| `./start.sh logs [head\|worker] [N]` | Tail logs (saved owner-only `chmod 600` in `.vllm-head.log` / `.vllm-worker.log`) |
| `./start.sh smoke` | Greedy completion sanity check with abort & SM121 token-0 `!` loop guard |
| `./start.sh bench [args...]` | Run `scripts/benchmark_1214.py` (outputs raw JSON + dated `results/RESULTS-YYYY-MM-DD.md`) |
| `./start.sh eval [args...]` | Run `evals/eval_1214.py` (temp-0 determinism, NIAH, Gotcha #2/#3, parallel DSML) |

---

## Key Tunables (`.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `PROFILE` | `ram-3.04bpw` | `ram-3.04bpw` (Uniform 40L TrellisMX + FULL 3L 5-Tok DSpark) \| `ram-3.14bpw` (Hybrid 36L + 4L Native MXFP4, `DSPARK=off` default) \| `native-4.25bpw` (Zero-Quant archival) |
| `DOCKER_MEMORY_LIMIT` / `MEMGUARD_MIN_AVAIL_MIB` | `112g` / `1200` | Container `--memory`/`--memory-swap` cap **plus** zero-fork host `memguard` watchdog polling `/proc/meminfo` every `0.25s` (instantly SIGKILLs container if `MemAvailable < 1200 MiB`, clearing transient `1,722 MiB` graph-capture & `1,825 MiB` 502K dips while guarding GB10 CUDA `nvmap` cgroup bypass!) |
| `TRANSPORT_MODE` | `roce` | `roce` (direct dual/single-rail 200GbE ConnectX-7 RoCEv2 + `sparknet` RDMA) \| `tcp-ring` (routed L3 200GbE TCP socket ring: `NCCL_IB_DISABLE=1`, `NCCL_NET=Socket`, `NCCL_RUNTIME_CONNECT=0`, `1×2` socket threads, `2 MiB` buffer, `--disable-custom-all-reduce`, no Rail 1 / `/dev/infiniband`) |
| `SERVED_MODEL_ALIASES` | *(6 aliases)* | Drop-in `1017` gateway model IDs + `DeepSeek-V4.1-Flash-1214` |
| `MAX_MODEL_LEN` / `KV_CACHE_GIB` / `ENABLE_VISION` | `524288` / `1.1` / `0` | 512K context (`> 500K`), `--kv-cache-memory-bytes` (`1.1 GiB` = `1,057,209` live KV tokens = `2.02×` 512K), `--language-model-only` default (`ENABLE_VISION=1` re-enables Vision `+0.53 GiB/n`) |
| `CUDAGRAPH_MODE` / `CUDAGRAPH_CAPTURE_SIZES` | `FULL_DECODE_ONLY` / `1..60` | Exact `c=1..10 × 6-tok` DSpark buckets `[1,2,4,6,8,12,16,18,24,30,36,42,48,54,60]` (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`; never emits `max_decode_cudagraph_capture_requests`) |
| `MAX_NUM_SEQS` / `MAX_NUM_BATCHED_TOKENS` / `MAX_PARALLEL_PREFILLS` | `32` / `4096` / `1` | Low-latency `c<=10` defaults (`4096` + `--prefill-yield short` eliminates second `~1.0 GiB` `moe_runner` scratch lane; set `MAX_PARALLEL_PREFILLS=4` for multi-lane parallel prefills) |
| `VLLM_DS41_PACKED_BF16_LM_HEAD` / `VLLM_CUDA_PREALLOC_POOL_MIB` | `0` / `0` | Keep `0`: prevents DSpark `W_q` screen `CUDA_ERROR_ILLEGAL_ADDRESS` (`+158 MiB`) & bypasses 14.2 GiB buddy sponge (Fix C) |
| `SPARK_DS41F_ENGRAM_PACKED_DIR` | *(empty)* | Host-ext4 `O_DIRECT` Engram + `EngramDiskRows(pin_scales=False)` (reclaims `+5.72 GiB/node` CPU `AnonPages`) |
| `DSPARK_MODE` / `ADAPTIVE_VERIFICATION_ROW_COST` / `COPY_DRAFTS_MAX_DRAFTS` | *(profile)* / `0.035` / `7` | `adaptive` (5-tok) on `ram-3.04bpw` (`COPY_DRAFTS_MAX_DRAFTS=7` captures 24 shapes ≈ `1.05 GiB`, saving `+2.15 GiB` vs `31`; `QUANTIZE_INCLUDE_MTP=1` saves `+0.94 GiB/n`, lossless verify) |
| `SPARK_TRELLISMX_CSF_INLINE_SCALES` | `auto` | Auto-enables inline CSF scale decode when sidecar has `w13_scale_csf_base` (`0.00000%` exc → `2,461.5 MiB/L`, `-13.33 GiB/node` vs stock `b12x`) |
| `SPARK_TRELLISMX_GROUPED_TILE_M` | `32` | Keeps `tile_m=32` on non-CSF UE8M0 sidecars (auto-falls back to `0` on uniform-rate CSF sidecars) |
| `SPARK_TRELLISMX_PREFILL_CHUNK` | `0` | Unchunked prefill (`5.55×` faster at `M=4096` vs `512`: `97.28 → 17.54 ms`, `49.60 TFLOPS`; `+252 MiB` shared workspace across 36L) |
| `SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS` / `SPARK_TRELLISMX_MAC_OVERRIDE` | `16` / *(empty)* | Keep `16` under `csf_inline` (`32` raises upstream arm error); empty = native 48-SM auto-detection |
| `ENABLE_1214_ENCODING_PATCH` / `VLLM_DSV41_STRUCTURAL_DSML` | `1` / `1` | Applies `patches/deepseek_v41_1214_encoding.py` (`#16` Gotchas #2/#3) + token-ID DSML parser |
| `SPARKNET_ROCE_TIMEOUT_MS` | `30000` | `sparknet v0.6.0` dual-rail RoCEv2 collective fail-stop timeout (ms) |
| `NVME_URING_QD` | `4` | Optimal PCIe Gen5 x4 `O_DIRECT` queue depth (`11.03–11.24 GiB/s` cold NAND, `242K IOPS` Engram) |
| `CPUSET` / `GPU_LOCK_CLOCK` | `0-9,15-19` / `2450` | Official `cluster.json` CPU split (`0-4` A725 NCCL proxy, `5-9,15-19` X925 vLLM/sparknet, `10-14` OS/SSH) + matched GB10 clocks |
| `ENC_PIN_RATIO` / `ENABLE_E8M0_LUT2` / `ENABLE_TWO_WAVE_MOE` / `ENABLE_L1_STREAM_RING` | `1.0` / `1` / `1` / `1` | Archival `native-4.25bpw` NVMe streaming & lossless 2-bit E8M0 LUT levers |

---

## Live Measured Benchmarks & Quality Evals: `1017` Baseline vs. Genuine `1214` (2026-12-15)

> **100% Real-Silicon Measurements (Zero Fabricated Numbers):**
> - **`1017` Baseline (2026-12-14):** Live measurements on a dedicated 2× DGX Spark pair (`cached_tokens = 0`, `err = 0` across 85 requests; [`results/BASELINE-1017-2026-12-14.md`](results/BASELINE-1017-2026-12-14.md)).
> - **Genuine `1214` (`PROFILE=ram-3.04bpw`, 2026-12-15):** Live measurements via `./start.sh serve` on 2× NVIDIA DGX Spark (`40L` backbone + `3L` MTP `TrellisMX K=3`, dual-rail 200GbE ConnectX-7 RoCEv2 striped `49.8% / 50.2%`, `MAX_MODEL_LEN=524288`, `KV_CACHE_GIB=1.1` = **`1,057,209` KV tokens = `2.02×` 512K**, `DSPARK_MODE=adaptive`, `COPY_DRAFTS_MAX_DRAFTS=7`, `2470–2515 MHz` boost, warm boot `220s`, `Head 2.05–2.44 GiB` / `Worker 3.94–4.00 GiB` avail, `0` swap, `err = 0` across every run). Raw JSON + Markdown artifacts live in [`results/`](results/).

### Quality, Long-Context `502K` NIAH & Gateway Drop-In Gate (`100% PASS`)

| Gate | Live Result (2026-12-15) | Key Telemetry | Artifact |
|---|---:|---|---|
| **`evals/eval_1214.py --niah-suite full`** | **`19/19 PASS`** | Temp-0 determinism `3/3`, NIAH `1k–64k` (`0%/50%/100%`) `13/13`, Gotcha #2 literal tokenization `3/3` (0 leaks, HTTP 400 on raw image tag), parallel V4.1 DSML tool calls PASS, Gotcha #3 tool guard PASS | [`eval-1214-2026-12-15.json`](results/eval-1214-2026-12-15.json) |
| **467K Cold NIAH (`cached=0`, 50% depth)** | **EXACT PASS** | `467,336` actual tokens, `TTFT = 132.57s`, **`3,525.2 tok/s`** prefill, `head_min_mem_avail = 2,043.8 MiB`, `0` swap | [`niah-500k-2026-12-15.json`](results/niah-500k-2026-12-15.json) |
| **502K Exact NIAH (`>500,000` tok, `cached=0`, 50% depth)** | **EXACT PASS** | **`502,130`** actual tokens, `TTFT = 143.54s`, **`3,498.2 tok/s`** prefill, `head_min_mem_avail = 1,824.6 MiB`, `0` swap | [`niah-500k-exact-2026-12-15.json`](results/niah-500k-exact-2026-12-15.json) |
| **`:8089` Drop-In `1017` Gateway Compatibility** | **`10/10 PASS`** | Unauth `401`, auth `/health` `200`, `/v1/models` all aliases, `/v1/chat/completions` verified for both legacy `DeepSeek-V4.1-Flash-1017` & `DeepSeek-V4.1-Flash-1214` | Verified live |

### Suite A: Single-Request (`c = 1`) Cold Scaling (`cached = 0`, `err = 0`)

| Case (`cached=0`) | `1017` TTFT (s) | `1017` Prefill (tok/s) | `1017` Decode (tok/s) | **`1214` TTFT (s)** | **`1214` Prefill (tok/s)** | **vs `1017` Prefill** | **`1214` Decode (tok/s)** | **`1214` MTP Acc** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_in512_out256_nothink` (T=0) | 0.565 | 1,040 | 66.0 | **0.46** *(1.23×)* | **1,120** | **1.08×** | 50.0 | 69.3% |
| `c1_in512_out256_think_t1` (T=1, think) | 0.545 | 1,135 | 70.5 | **0.47** *(1.16×)* | **1,224** | **1.08×** | 45.2 | 58.7% |
| `c1_in2048_out256_nothink` | 1.236 | 1,724 | 64.4 | **0.89** *(1.39×)* | **2,301** | **1.33×** | 47.1 | 61.7% |
| `c1_in4096_out512_nothink` | 2.009 | 2,128 | 67.1 | **1.60** *(1.26×)* | **2,586** | **1.22×** | 53.2 | 69.5% |
| `c1_in16384_out256_nothink` | 8.633 | 1,964 | 56.1 | **5.17** *(1.67×)* | **3,179** | **1.62×** | 53.2 | 70.9% |

*(Full raw measurements: [`results/RESULTS-2026-12-15.md`](results/RESULTS-2026-12-15.md) & [`results/bench-1214-2026-12-15.json`](results/bench-1214-2026-12-15.json). Note `1214` also carries higher weight quality — `+1.14 dB` avg / `+5.67 dB` on `L18..22` with 100% native Dense/Attn/Indexer/Head — while beating `1017` on TTFT across all `c=1` lengths and pulling ahead `1.32×` on E2E wall time at `16K`.)*

### Suite B, C & D: Concurrency (`c = 1..32`) & Multi-Turn APC (`8K` Shared Prefix, `err = 0`)

| Case | Conc | `1017` TTFT Med / Max (s) | `1017` Eff. Prefill (tok/s) | `1017` Agg E2E / Win (tok/s) | **`1214` TTFT Med / Max (s)** | **`1214` Eff. Prefill (tok/s)** | **`1214` Agg E2E / Win (tok/s)** | **vs `1017` (Prefill / Agg)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_in2048_out256_nothink` | 1 | 1.24 / 1.24 | 1,724 | 49.3 / 64.6 | **0.89 / 0.89** | **2,301** | 40.4 / 47.1 | **1.33×** / 0.82× |
| `c4_in2048_out256_nothink` | 4 | 5.87 / 9.68 | 890 | 65.4 / 75.3 | **3.04 / 3.04** | **2,736** | **72.8 / 83.8** | **3.07× / 1.11×** |
| `c8_in2048_out256_nothink` | 8 | 15.13 / 28.05 | 610 | 59.0 / 62.8 | **4.54 / 6.64** | **2,520** | **109.3 / 121.4** | **4.13× / 1.85×** |
| `c16_in2048_out256_nothink` | 16 | 31.53 / 58.30 | 588 | 63.1 / 67.0 | **7.07 / 11.65** *(4.46×)* | **2,857** | **137.3 / 144.9** | **4.86× / 2.18×** |
| `c32_in2048_out256_nothink` | 32 | 57.86 / 111.07 | 621 | 70.0 / 71.6 | **7.60 / 18.66** *(7.61×)* | **3,577** | **151.4 / 155.9** | **5.76× / 2.16×** |
| `c16_in512_out256_nothink` | 16 | 5.08 / 9.89 | 947 | 135.1 / 137.5 | **2.67 / 3.02** | **2,968** | **184.5 / 197.4** | **3.13× / 1.37×** |
| `c8_in4096_out256_nothink` | 8 | 17.17 / 31.99 | 1,065 | 52.8 / 57.9 | **6.85 / 10.96** | **3,017** | **90.2 / 106.2** | **2.83× / 1.71×** |
| `c16_apc_in8192_delta256_out256` | 16 | *(APC 8K shared)* | — | — | **2.26 / 2.38** | **57,438** | **203.0 / 221.0** | `72.5%` MTP acc |
| `c32_apc_in8192_delta256_out256` | 32 | *(APC 8K shared)* | — | — | **2.87 / 2.99** | **91,180** | **202.3 / 211.4** | `80.3%` MTP acc |
| `c64` / `c128_in2048_out256` | 64 / 128 | *(n/a — `--parallel 16` cap)* | — | — | *(not run — default `MAX_NUM_SEQS=32` profile)* | — | — | *(raise `MAX_NUM_SEQS=128` to run)* |

### Suite E: `c <= 10` Extreme-Speed, Long-Prefix APC (`21.5K` / `85.9K`) & CopyDrafter Showcase (`err = 0`)

Measured on the same live cluster ([`results/RESULTS-C10-2026-12-15.md`](results/RESULTS-C10-2026-12-15.md) & [`results/bench-1214-c10-2026-12-15.json`](results/bench-1214-c10-2026-12-15.json)):

| Workload / Case | Conc | Avg In (Cache Hit%) | TTFT Med / Max (s) | Eff. Prefill (tok/s) | User Decode Med (tok/s) | Agg E2E / Dec-Win (tok/s) | MTP Acc (`tok/step`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cold_c1_in2k_out256_nothink` | 1 | 5,348 (0.0%) | **1.71** / 1.71 | 3,128 | **58.9** | 42.4 / **59.1** | 71.6% (`3.82`) |
| `cold_c4_in2k_out256_nothink` | 4 | 5,343 (0.0%) | **4.86** / 4.86 | **4,396** | **28.1** | 69.8 / **96.1** | 68.5% (`3.45`) |
| `cold_c10_in2k_out256_nothink` | 10 | 5,349 (0.0%) | **10.27** / 14.78 | 3,619 | **17.6** | 88.3 / **103.4** | 68.6% (`3.35`) |
| `think_c10_out512` (reasoning) | 10 | 89 (0.0%) | **0.81** / 0.81 | 1,104 | **19.0** | **179.0 / 183.6** | 61.4% (`2.75`) |
| `apc8k_c1_delta64_out256` (`21.5K` ctx) | 1 | 21,462 (**99.0%**) | **0.44** / 0.44 | **49,065** | **62.3** | 56.5 / **62.6** | 73.5% (`4.18`) |
| `apc8k_c4_delta64_out256` (`21.5K` ctx) | 4 | 21,462 (**99.0%**) | **1.00** / 1.00 | **85,980** | **33.8** | 112.0 / **123.6** | 73.8% (`3.82`) |
| `apc8k_c8_delta64_out256` (`21.5K` ctx) | 8 | 21,462 (**99.0%**) | **1.24** / 1.24 | **138,502** | **26.7** | 177.9 / **197.6** | 75.2% (`3.93`) |
| `apc8k_c10_delta64_out256` (`21.5K` ctx) | 10 | 21,462 (**99.0%**) | **1.39** / 1.39 | **154,587** | **26.0** | **202.9 / 225.9** | 78.4% (`3.95`) |
| `apc32k_c1_delta64_out256` (`85.9K` ctx) | 1 | 85,873 (**99.6%**) | **0.56** / 0.56 | **154,558** | **51.7** | 46.6 / **51.9** | 68.4% (`3.08`) |
| `apc32k_c10_delta64_out256` (`85.9K` ctx) | 10 | 85,873 (**99.6%**) | **2.62** / 2.63 | **326,994** | **23.0** | **172.8 / 207.9** | 72.2% (`3.21`) |
| `copydraft_edit_c1_out512` (code edit) | 1 | 850 (0.0%) | **0.57** / 0.57 | 1,479 | **90.4** | **82.2 / 90.5** | **97.4%** (`7.48`) |
| `copydraft_edit_c4_out512` (code edit) | 4 | 850 (0.0%) | **1.33** / 1.33 | 2,557 | **72.4** | **244.1 / 284.4** | **98.0%** (`7.48`) |
| `copydraft_edit_c8_out512` (code edit) | 8 | 850 (0.0%) | **2.04** / 2.15 | 3,166 | **51.2** | **337.8 / 379.0** | **98.6%** (`7.15`) |
| `copydraft_edit_c10_out512` (code edit) | 10 | 850 (0.0%) | **2.45** / 2.82 | 3,015 | **38.1** | **306.8 / 333.7** | **98.9%** (`6.06`) |

---

## GB10 Memory Cliff & Known Quirks (Read Before Filing a Bug)

1. **GB10 CUDA `nvmap` / Graph Cgroup Bypass — ALWAYS Keep Host `memguard` Armed (`MEMGUARD_ENABLE=1`, `1200 MiB`, `0.25s`) + Docker `--memory 112g --memory-swap 112g --security-opt seccomp=unconfined --ulimit memlock=-1 --cap-add IPC_LOCK`:** On GB10 UMA, CUDA driver `nvmap` and CUDA Graph allocations **bypass Docker's `--memory` cgroup limit** (`213` 3L-DSpark graphs can add `+3.2 GiB` outside cgroup accounting and swap-wedge `sshd`). `./start.sh serve` therefore arms a zero-fork `/proc/meminfo` watchdog on BOTH head and worker that immediately `docker kill -s SIGKILL`s the container if `MemAvailable < 1200 MiB` before the kernel touches swap (measured safe floor: graph capture dips transiently to `1,722 MiB` and 502K prefill dips to `1,825 MiB` before reclaiming to `2.3–2.4 GiB` steady; `./start.sh stop` tears it down cleanly). Docker's default seccomp blocks `io_uring_setup` (`EPERM`), breaking NVMe Engram (`EngramDiskRows`) and archival `DS41EPK2` streaming; host `ulimit -l` can default to ~15.2 GiB.
2. **GB10 Hard Power-Cycle PMU Clock Latch (`./start.sh doctor` warns automatically):** After an abrupt hard power-cycle (long power-button hold / USB-C unplug), GB10's GPU PMU can boot latched at `~637 MHz / 16.8 W` (`4×` throttled). `./start.sh doctor` queries `clocks.max.graphics,clocks.current.graphics` on both nodes and warns if `< 1000 MHz`; a clean soft `sudo reboot` immediately restores full `2470–2515 MHz / 96 W` boost.
3. **Keep `SPARK_TRELLISMX_PREFILL_CHUNK=0` (`5.55×` Prefill Win) & `COPY_DRAFTS_MAX_DRAFTS=7` (`+2.15 GiB` Graph Savings):** Chunking `b12x P8` prefill at `512` re-streams all 384 experts per chunk from GB10's `212.2 GB/s` LPDDR5X (`97.28 → 17.54 ms` at `M=4096` when `0`). Meanwhile `COPY_DRAFTS_MAX_DRAFTS=31` makes `dense_varlen_decode_shapes()` capture `71 × 3 = 213` graphs (`~3.2 GiB`); setting `7` captures `24` shapes (`~1.05 GiB`, saving `+2.15 GiB`) while delivering `90.4 tok/s` single-stream / `379.0 tok/s` dec-win CopyDrafter edits!
4. **SP-Prefill (`T >= 205`) MXFP8 Dequant & Odd-`T` Pad-Row Fix (`patches/spark_ds41_trellismx/hybrid_moe.py`):** Under sequence-parallel prefill (`T >= 205`), `spark_ds41` passes an uninitialized `MXFP8Rows.rows` shell alongside quantized `(values, scales)` via `provide_mxfp8`. `_maybe_resolve_sp_prefill_mxfp8` dequantizes directly into BF16 and zero-fills odd-`T` pad rows (verified across all `19/19` evals and `502,130`-token NIAH!).
5. **Honest GB10 Memory-Bandwidth Roofline (`212.2 GB/s` LPDDR5X per Spark):** Each DGX Spark sustains `~212 GB/s` DRAM bandwidth (vs `3.35–8 TB/s` HBM3e). At `c=1` (`104.7 GiB` resident), single-stream prose decode is DRAM-bandwidth-bound (`47–59 tok/s` via 3L DSpark, `62.3 tok/s` APC `21.5K`, `90.4 tok/s` CopyDrafter), while concurrent prefill & batched decode break free into Blackwell's `196 TF` FP8 Tensor Cores (`3,577–4,396 tok/s` cold prefill, `57K–327K tok/s` APC prefill, `151–379 tok/s` aggregate decode!).
6. **Never pass `--load-format dummy`, buffered `mmap`, `expandable_segments:True`, or `VLLM_DS41_PACKED_BF16_LM_HEAD=1` (with DSpark) on GB10:** dummy init upcasts tables to FP16 and hard-freezes GB10 UMA; buffered `mmap` over 475 GiB triggers page-cache OOM; `expandable_segments:True` is unstable on GB10; `VLLM_DS41_PACKED_BF16_LM_HEAD=1` triggers `CUDA_ERROR_ILLEGAL_ADDRESS` under DSpark + sink rejection. All four are hard-blocked by `./start.sh` and `scripts/ci-validate.sh`.
7. **Always launch both nodes with `vllm serve /models/raw` (worker with `--headless`) and keep `VLLM_CUDA_PREALLOC_POOL_MIB=0` + `SPARK_DS41F_ENGRAM_PACKED_DIR=""`:** `python3 -m vllm.entrypoints.openai.api_server` does not accept `--headless`; `VLLM_CUDA_PREALLOC_POOL_MIB=0` bypasses the 14.2 GiB order-13 buddy sponge; empty `SPARK_DS41F_ENGRAM_PACKED_DIR` enables `EngramDiskRows(pin_scales=False)` (`+5.72 GiB/node` saved).
8. **Never enable TRT-LLM sparse decode on SM121:** silently emits token ID 0 (`!!!!!!`) at long context while returning HTTP 200 (`sglang#36537`). Pinned off via `FLASHINFER_DISABLE_TRTLLM_SPARSE_SM121=1`.
9. **Keep `VLLM_USE_BREAKABLE_CUDAGRAPH=0` on RAM-resident profiles and disable `earlyoom`:** `ram-3.04bpw` / `ram-3.14bpw` run `FULL_DECODE_ONLY` (or `FULL`) CUDA graphs with zero graph breaks; `earlyoom` kills healthy unified-memory inference under deep context.
10. **`DeepSeek-V4.1-Flash-1214` Compatibility Gotchas (`1017 → 1214`):**
   - **Gotcha #1 (Vision Shards Moved):** All 256 `vision.blocks.i.*` tensors moved from `model-00001` into `model-{i+3:05d}` (`03..34`). Verified PASS in `spark-ds41f` and `tools/pack_expert_store.py`.
   - **Gotcha #2 (Boundary-Safe Literal Tokenization):** `<think>`, `</think>`, `<｜User｜>`, `<｜Assistant｜>`, `<｜System｜>`, `｜DSML｜`, and `<｜deepseek_image｜>` all have `special=False` in `tokenizer.json`. Fixed via `patches/deepseek_v41_1214_encoding.py` (`11/11` golden parity) and checked by `./start.sh eval`.
   - **Gotcha #3 (Multimodal `role="tool"` + V4.1 DSML Leading Space):** Preserves structured `content_blocks` in `role="tool"`, strictly rejects raw `<｜deepseek_image｜>` in tool text, and enforces leading-space DSML tags (`<｜DSML｜ calls>`).

---

## Repository Layout

```text
.
├── start.sh                             # Single-entrypoint Mia-style cluster CLI (3 profiles, DRY_RUN=1)
├── .env.example                         # Dual-profile, dual-rail CX7, gateway alias & GB10 tunables
├── tools/
│   ├── ring_download.py                 # 2-N node 200GbE zero-disk ModelScope/HF downloader
│   ├── quantize_trellismx.py            # 2-Spark sm_121a TrellisMX K=3 quantizer (Hybrid 3.14 / 3.04 bpw)
│   └── pack_expert_store.py             # Archival DS41EPK2 4 KiB-aligned Mode-2 2-bit E8M0 LUT packer
├── csrc/                                # Custom sm_121a CUDA & io_uring C++ kernels
├── patches/                             # -1214 encoding patch & spark-ds41f + b12x TrellisMX P8 plug-in
├── docker/                              # Integrated spark-ds41f-1209 + b12x Dockerfile
├── scripts/
│   ├── benchmark_1214.py                # 11 baseline + c64/c128 + APC benchmark harness
│   └── ci-validate.sh                   # CPU-only syntax, 3-profile DRY_RUN, GB10 guards & offline tests
├── evals/
│   └── eval_1214.py                     # Determinism, NIAH, Gotcha #2/#3, parallel DSML gate
├── tests/
│   ├── test_repo_offline.py             # Offline tests (ring downloader, bench, eval, env)
│   ├── test_1214_encoding_patch.py      # 1214 literal-tokenization & multimodal tool-result tests
│   └── kernels/                         # Kernel bit-exactness & GB10 microbenchmark tests
├── results/
│   ├── BASELINE-1017-2026-12-14.md      # Exact measured 2026-12-14 1017 baseline snapshot
│   ├── RESULTS-2026-12-15.md            # Live 1214 11-case apples-to-apples benchmark table (+ JSON)
│   ├── RESULTS-APC-2026-12-15.md        # Live 1214 c=16/32 8K APC results (+ JSON)
│   ├── RESULTS-C10-2026-12-15.md        # Live 1214 c<=10 extreme-speed, APC 21K/86K & CopyDrafter (+ JSON)
│   ├── eval-1214-2026-12-15.json        # Live 19/19 quality, NIAH 1k-64k, Gotcha #2/#3, DSML gate
│   └── niah-500k-exact-2026-12-15.json  # Live 502,130-token (>500K) exact NIAH passkey result
├── .github/workflows/validate.yml       # GitHub Actions CPU-only validation workflow
├── README.md / README_CN.md             # English & Chinese documentation
├── CREDITS.md                           # Full upstream attribution (Apache-2.0 lineage)
└── LICENSE                              # MIT license (repo scripts, kernels, docs)
```

## License & Credits

Repo operational scripts, `csrc/trellismx_viterbi.{h,cu,cpp}`, and documentation are released under the **MIT License** ([`LICENSE`](LICENSE)). Custom `sm_121a` `DS41EPK2`/`io_uring`/fused-Hadamard kernels under `csrc/` (`SPDX-License-Identifier: Apache-2.0`) and upstream engine patches under `patches/` & `docker/` are released under **Apache-2.0**; see [`CREDITS.md`](CREDITS.md) for full attribution to `local-inference-lab/flashinfer` (`b12x`), `christopherowen/spark-ds41f` & `sparknet`, MiaAI-Lab, Keys (`drowzeys`), vLLM, TileLang, ExLlamaV3, SGLang, and DeepSeek-AI.
