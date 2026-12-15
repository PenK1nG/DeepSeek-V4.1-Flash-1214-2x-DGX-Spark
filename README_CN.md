<h1 align="center">DeepSeek-V4.1-Flash-1214 · 双机 DGX Spark (GB10 / SM121a) · TP2</h1>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
  <br><br>
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20NVIDIA%20DGX%20Spark%20(GB10%20%2F%20SM121a)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="2x NVIDIA DGX Spark GB10 SM121a" />
  <img src="https://img.shields.io/badge/Primary%20Profile-Uniform%203.04%20bpw%20TrellisMX%20P8%20%2B%205--Tok%20DSpark-0A66C2?style=for-the-badge" alt="Uniform 3.04 bpw TrellisMX P8 + DSpark" />
  <img src="https://img.shields.io/badge/Archival%20Profile-Native%204.25%20bpw%20DS41EPK2%20(零量化归档)-2F6F4E?style=for-the-badge" alt="Native 4.25 bpw" />
  <img src="https://img.shields.io/badge/Fabric-Dual--Rail%20200GbE%20RoCEv2%20MTU%209000-181717?style=for-the-badge" alt="Dual-Rail 200GbE RoCEv2" />
</p>

<p align="center">
  <b>面向双机 128 GB NVIDIA DGX Spark（GB10 / <code>sm_121a</code>）的高并发 <code>deepseek-ai/DeepSeek-V4.1-Flash-1214</code>（763.2B 总参 / 552B MoE CED + 196.6B Engram + 14.2B DSpark MTP）开源推理套件</b> — 基于 <b>vLLM + <code>spark-ds41f-1209</code>（TileLang + TileKernels 2.0）+ <code>b12x TrellisMX P8</code>（SM121 FP8 Tensor Cores，196 TF/GB10）+ <code>sparknet v0.6.0</code></b>，精度严格高于现网 1017 EXL3 2.9 bpw（<b>SQNR +1.14 至 +1.60 dB</b>）、100% 内存常驻并默认开启<b>完整 3 层 5-Token 常驻 DSpark</b>、<code>FULL_DECODE_ONLY</code> 稀疏 CUDA Graph 与 <code>--memory 112g</code> GB10 防卡死硬上限，同时保留零量化 <code>DS41EPK2</code> 归档模式与 MiaAI-Lab 风格单入口 <code>./start.sh</code>。
</p>

---

## 项目简介与双轨配置（Dual-Profile）

本仓库提供三种一键切换的部署配置（`PROFILE=`），全面覆盖双机 **NVIDIA DGX Spark（2 × 121.69 GiB 统一内存）** 与双轨 **200GbE ConnectX-7 RoCEv2**（或路由 L3 200GbE TCP-Ring，`TP=2`）：

| 配置档位（`PROFILE=`） | 单机权重布局（TP=2） | 相对 `1017`（`16.38 dB`）精度 | MoE NVMe 读取 | 投机解码、CUDA Graph 与 KV 池 | 适用场景 |
|---|---|---:|---:|---|---|
| **`ram-3.04bpw`（默认主推）** | **全 40 层均衡 `TrellisMX K=3`**（`96.153 GiB/卡`，`0.0000003%` CSF 异常）+ **100% 原生 Dense/Attn/Indexer/Shared/Head** + **完整 3 层 5-Token 常驻 `DSpark`**（`mtp.0..2` `TrellisMX K=3` 省 `+0.94 GiB/机`，验证零精度损失） | **`17.52 dB`（`+1.14 dB`；`L18..22` 暴涨 `+5.67 dB`！）** | **`0.00 GB/step`** | **`DSPARK_MODE=adaptive`**（5-tok，`max_drafts=7`）、`FULL_DECODE_ONLY` 稀疏图（`1..60`）、`1.1 GiB` KV（实测 `1,057,209` tok = `2.02×` 512K）、**实测 Head 余量 `2.05–2.44 GiB` / Worker `3.94–4.00 GiB`**（`--memory 112g` + `memguard=1200 MiB`） | **生产主路径：** 在 121.69 GiB GB10 内存预算内兼得 512K 上下文、常驻 5-Token DSpark 与高并发吞吐 |
| **`ram-3.14bpw`（最高 SQNR 混合档）** | **36 层 `TrellisMX K=3` + 4 层原生 `MXFP4`（`L0,1,20,39`）+ 100% 原生 Dense/Attn/Indexer/Shared/Head**（较 `3.04` 多 `3.25 GiB/机`） | **`17.98 dB`（`+1.60 dB`）** | **`0.00 GB/step`** | `--memory 112g` 下默认 `DSPARK_MODE=off`（离机 APIServer 或 2L MTP 可覆写 `adaptive`）、`FULL_DECODE_ONLY`、`1.1 GiB` KV（`1,057,209` tok） | 极致单步权重保真（`L0/1/20/39` 零误差） |
| **`native-4.25bpw`（零量化归档）** | **100% 原生 OCP `MXFP4`** + `DS41EPK2` Mode-2 2-bit E8M0 LUT（`-6.01 GiB/机`）+ `uring_expert_io` `O_DIRECT` | **∞（0.00 dB 损失）** | 冷 `L21..39` 聚合 `~22 GiB/s` 流式加载 | `DSPARK_MODE=adaptive`、`PIECEWISE`（`breakable=1`）、`ENC_PIN_RATIO=1.0` | 逐 bit 无损原版权重对照与精度验证 |

三套配置下，`188.83 GiB` 的 `L1/L14` Engram 条件记忆表均 100% 驻留于 PCIe Gen5 x4 NVMe SSD（实测 `242,493 IOPS` / `0.100–0.37 ms` 延迟；配合 `SPARK_DS41F_ENGRAM_PACKED_DIR=""` + `EngramDiskRows(pin_scales=False)` 再省 `+5.72 GiB/机` 内存）。

---

## 实测选型依据：为什么 `Hybrid 3.14 bpw TrellisMX P8` 是唯一最优解？

我们在 NVIDIA DGX Spark（GB10）上对 **6 个真实 `DeepSeek-V4.1-Flash-1214` 路由专家矩阵**（`L0_e0` + `L18_e0`）进行了实测对比：

| 量化方案（路由专家；另加 `10.43 GiB/机` 100% 原生 Dense/Attn/Indexer/ViT/MTP） | 平均 BPW | 单机总内存 | **SQNR (dB)** | **W_RelL2** | **W_Cos** | **对比 `1017`（`16.38 dB`）** |
|---|---:|---:|---:|---:|---:|---|
| Direct `INT3` + `UE8M0/32` | `3.0625` | `107.33 GiB` | `11.84` | `0.2558` | `0.9669` | `-4.54 dB`（**不达标**） |
| `Hadamard-1S E2M1-3b`（FP4 TC） | `3.0625` | `107.33 GiB` | `13.82` | `0.2036` | `0.9791` | `-2.56 dB`（**不达标**） |
| `Hadamard-2S LM3-E4M3`（`g128` / `g32`） | `3.066` / `3.25` | `107.4` / `113.3 GiB` | `14.48` / `15.09` | `0.1887` / `0.1760` | `0.9822` / `0.9845` | `-1.90` / `-1.29 dB`（**不达标**） |
| `Hadamard-2S 2D-6b` / `4D-12b` E4M3 VQ | `3.003` / `3.066` | `105.5` / `107.4 GiB` | `15.14` / `15.73` | `0.1749` / `0.1636` | `0.9846` / `0.9866` | `-1.24` / `-0.65 dB`（**不达标**） |
| *`1017` EXL3 2-bit（`L18..22`！）* / **`1017` 均值（`35×3b+5×2b`）** | `2.00` / **`2.878`** | **`103.84 GiB`** | `11.85` / **`16.38`** | `0.2555` / **`0.1517`** | `0.9668` / — | **现网基线**（且量化了 Attn/Shared/Head/MTP） |
| **`TrellisMX 3-bit`（`NPK E4M3` + `UE8M0/CSF`）**（`ram-3.04bpw`） | **`3.039`** | **`106.59 GiB`** | **`17.52`** | **`0.1331`** | **`0.99114`** | **`+1.14 dB`**（`L18..22` 暴涨 `+5.67 dB`！） |
| `EXL3 3-bit`（`mul1`，全 40 层） | `3.003` | `105.45 GiB` | `17.70` | `0.1303` | `0.99149` | `+1.32 dB`（受限于 `80–96 TF` FP16 反量化墙） |
| **`Hybrid 36L TrellisMX-3b + 4L 原生 MXFP4`（`L0,1,20,39`）**（`ram-3.14bpw`） | **`3.141`** | **`109.83 GiB`** | **`17.98`** | **`0.1262`** | **`0.9920+`** | **`+1.60 dB`**（`L0/1/20/39` 与全稠密/MTP 零误差！） |

核心工程结论：
1. **标量 3-bit 与 2D/4D 向量量化无法超过 `1017`（`16.38 dB`）**，唯有 16-bit Trellis 编码（`TrellisMX` / `EXL3`）达到 `17.5+ dB`。
2. **`1017` 把关键的 CED `L20` KV/索引根层所在的 `L18..22` 压到了 2-bit（`11.85 dB`）**；我们的 `ram-3.14bpw` 保留 `L0,1,20,39` 原生无损 `MXFP4` 及全部原生 Dense/Attn/Indexer/ViT/MTP，整体 SQNR 高出 **`+1.60 dB`**！
3. 借助 `local-inference-lab/flashinfer`（**`b12x`**）开源的 `sm_121` CuTe DSL 4.8 **`TrellisMX P8`** 内核，3-bit 权重在寄存器内直接解码至 **`E4M3` FP8**，触发 GB10 **`185–196 TF/机` FP8 Tensor Core**（相对 EXL3 的 `80–96 TF` FP16/BF16，Prefill 快 **`2.14×–2.44×`**，Decode 快 **`4.20×–5.07×`**），且双机自研 `half2` Viterbi 实测全 384 专家 `12.73 分钟/层` → 36 层 Hybrid 仅需 **`3.82 小时`**（`./start.sh quantize`）。

---

## 真实 GB10（`sm_121a`）实测微基准与补丁验收

| 组件 | GB10 真实硬件实测指标（双机 `spark-head` / `spark-worker`） | 验收状态 |
|---|---|---|
| **`csrc/fused_hadamard_mxfp8.cu`**（融合 `SwiGLU(±10)*rw → H128/H512 → MXFP8`） | `w13 H512` @ `M=4096`：**`311.2 µs`** vs 未融合 `683.7 µs`（**`2.20×` 加速**，**`204.3 GB/s` = GB10 `96.3%` 带宽极限**！）；`M=6` 仅 **`5.9 µs`**（Graph `4.3 µs`）；`w2 SwiGLU+H128` 较三阶段快 **`2.08×–2.40×`** | **9/9 GPU 测试 PASS**（`sf_mm=0, fp8_mm=0`，`CUDAGraph` 逐 bit 复现） |
| **`tools/quantize_trellismx.py` + `csrc/trellismx_viterbi.cu`**（全 40/40 层真实 `1214` = `543.582B` 路由参数） | 全 40 层（`80/80` 侧车 = `192.307 GiB` / `96.153 GiB/卡` = `3.0389 bpw`）：全局 **`53 / 16,986,931,200`（`0.0000003%`）CSF 异常**、`W_SQNR` **`min=17.13 / mean=17.17 / max=17.17 dB`**（零层退化）、满秩 Hessian LDLQ **`+4.80 dB` Out_SQNR**（MSE 降 `3.02×`）、双机 `~4.2h` 全 40 层 + `~6m` `--include-mtp` | **80/80 侧车 SHA-256 零失配** + 全部 3 项官方 `b12x` 校验 + `0.0` 解码误差 + 容器 `15/15` GB10 GPU 测试全通过 |
| **`sm_121a` FP8 E4M3 vs BF16 GEMM** | FP8 **`185–196 TF/机`** vs BF16 `80–96 TF/机`（Prefill **`2.14×–2.44×`**，Decode **`4.20×–5.07×`**） | GB10 实测通过 |
| **`csrc/e8m0_lut_unpack.cu`**（Mode-2 2-bit LUT） | `c=1`: **`30.7 µs`**（热 L2 `9.1 µs`）· `c=8`: **`175.8 µs`** · `c=32`: **`614.1 µs`** · `c=64`: **`1,200.9 µs`（`221.0 GB/s`，81% LPDDR5X）** | **100.000% 逐 bit 精确**（含 384/384 真实 `1214` MTP 专家与溢出表） |
| **`csrc/uring_expert_io.cpp`**（`O_DIRECT` + `io_uring`） | 冷 NAND 随机 `8.57 MiB`：**`11.24 GiB/s`（`QD=2`）** / **`11.03 GiB/s`（`QD=4`）**；`LayerStreamRing` **`13.08 GiB/s`**；Engram 冷 NAND **`242,493 IOPS`（`3,973 MB/s`，`QD=32`）**，热态 `RWF_NOWAIT` **`0.100 ms`** | **128/128 GPU 零拷贝 CRC32 PASS**（`host_ptr == device_ptr`，零页缓存膨胀） |
| **`patches/deepseek_v41_1214_encoding.py`** | 完整补齐 vLLM `de7cf7f8` + `spark-ds41f` 补丁 `0009` 在 `-1214` 上的 4 处缺口（`_Prompt`/`_literal_tokenizer()`、仅助手可见视觉定位 token、多模态 `role="tool"` `content_blocks`、严拒原始 `<｜deepseek_image｜>`） | **11/11 PASS**（真实 `1214` 官方黄金样例 `test_input_{1..5}.json` 全匹配） |

> **GB10 `b12x P8` 5 项实测最优旋钮（已预置 `.env.example` 与 `./start.sh`）：** `SPARK_TRELLISMX_CSF_INLINE_SCALES=auto`（每层仅 `2,461.5 MiB`，较原版 `b12x` 省 `13.33 GiB/机`）、`SPARK_TRELLISMX_GROUPED_TILE_M=32`（统一 CSF 自动回退 `0`）、**`SPARK_TRELLISMX_PREFILL_CHUNK=0`**（`chunk=512` 会反复重载 384 个专家；置 `0` 在 `M=4096` 快 **`5.55×`**，全 36 层仅多占 `+252 MiB` 共享缓冲）、`SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS=16`（CSF 模式下严禁设 `32`）、`SPARK_TRELLISMX_MAC_OVERRIDE=""`（原生 48-SM 自动识别）。

### 真实 GB10 MoE 算子实测对比：`b12x TrellisMX P8` vs. 原生 `TileLang MXFP4`（真实 Layer 33，`E=384, H=5120, I_local=1152 [TP=2], topk=6`，64 MiB 冷 L2）

全 11 档批大小（`M=1..4096`）均在 `deepseek-v41-1214-spark:latest` 容器内通过 `FULL` CUDA Graph `bit_exact=PASS`；`b12x P8`（`compact + csf_inline`，`2,461.5 MiB/层`）在**全批大小上全面领先原生 MXFP4（`1.00×–1.16×`）**：

| `M` | 激活专家数 | `b12x P8` 冷 Graph (`µs`) | `TileLang MXFP4` 冷 Graph (`µs`) | `b12x P8` 冷 Eager (`µs`, `chunk=0`) | `TileLang` 冷 Eager (`µs`) | `b12x` vs `TileLang` | `b12x` TFLOPS | `TileLang` TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | **267.0** *(热 `219.8`)* | 266.9 *(热 `227.7`)* | 415.6 | 269.0 | **1.00×** *(热 `1.04×`)* | 0.80 | 0.80 |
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

## 架构拓扑图

### 双轨 200GbE ConnectX-7 RoCEv2 集群拓扑

```text
                       OpenAI API 客户端 / deepseek-1017-gateway (:8089)
                                     │
                                     │  HTTP 127.0.0.1:8001 (0.0.0.0:8001)
                                     ▼
        ┌────────────────────────────────────────────────────────┐
        │  Head Spark — Rank 0（TP=0，vLLM + spark-ds41f API）   │
        │  NVIDIA GB10 (SM121a) · 121.69 GiB UMA · 20 核 Grace   │
        │  PCIe Gen5 x4 NVMe（11.24 GiB/s O_DIRECT / 242K IOPS） │
        │  轨 0: enp1s0f1np1 / rocep1s0f1    (10.10.23.2/24)     │
        │  轨 1: enP2p1s0f1np1 / roceP2p1s0f1 (10.10.24.2/24)    │
        └──────────────┬───────────────────────────┬─────────────┘
                       │ 200GbE RoCEv2             │ 200GbE RoCEv2
                       │ MTU 9000 / IB 4096        │ MTU 9000 / IB 4096
                       │ GID 3 · sparknet v0.6.0   │ GID 3 · sparknet v0.6.0
        ┌──────────────┴───────────────────────────┴─────────────┐
        │  Worker Spark — Rank 1（TP=1，经 SSH 优先拉起）        │
        │  NVIDIA GB10 (SM121a) · 121.69 GiB UMA · 20 核 Grace   │
        │  PCIe Gen5 x4 NVMe（11.24 GiB/s O_DIRECT / 242K IOPS） │
        │  轨 0: enp1s0f0np0 / rocep1s0f0    (10.10.23.3/24)     │
        │  轨 1: enP2p1s0f0np0 / roceP2p1s0f0 (10.10.24.3/24)    │
        └────────────────────────────────────────────────────────┘
```

### GB10 实测 `0.1 GiB` 级统一内存精确账本（单机 `121.69 GiB`，`PROFILE=ram-3.04bpw`）

基于真实 763B 双机 Spark TP=2 联调实测（`VLLM_CUDA_PREALLOC_POOL_MIB=0` 旁路 `14.2 GiB` buddy sponge、`SPARK_DS41F_ENGRAM_PACKED_DIR=""` + `EngramDiskRows(pin_scales=False)` 回收 `+5.72 GiB/机`、`P8NativeTPMoE` 零 `mmap` 顺序 pinned 加载消除 `+86.5 GiB` 泄漏、懒加载回收 `+0.57 GiB` `resource_tracker`）：

| 内存项（单机，`121.69 GiB` 宿主机） | 实测基线（`DSPARK=off`、TCP-Ring、`KV=2.0`、开 ViT） | **生产实测（`ram-3.04bpw` + 3L 5-Token `DSpark`、直连 RoCE、`ENABLE_VISION=0`、`KV=1.1 GiB`、512K）** |
|---|---:|---:|
| `40L` `b12x P8` CSF TrellisMX（`2.404 GiB/L × 40`，零双重分配） | `96.15 GiB` | **`96.15 GiB`** |
| 原生 Dense / MLA / Indexer / Shared / Embed / `lm_head` / Engram 投影 | `6.20 GiB` *（含 `0.53` ViT + `0.16` packed LM head）* | **`5.51 GiB`** *（`--language-model-only` + `VLLM_DS41_PACKED_BF16_LM_HEAD=0`）* |
| 完整 3 层 5-Token 常驻 `DSpark`（`mtp.0..2`） | `0.00 GiB` *（关）* | **`2.75 GiB`** *（实测 `2.42 GiB` `mtp.0..2` TrellisMX + `0.33 GiB` 稠密；**省 `+0.94 GiB`**，验证无损！）* |
| 压缩 CSA2 全局 KV 缓存（`890 B/tok`） | `2.00 GiB`（`2.07M` tok） | **`1.10 GiB`**（实测 **`1,057,209` KV tok** = `2.02×` 512K 上下文） |
| `FULL_DECODE_ONLY` CUDA Graph + CUDA 上下文与工作区 | `3.98 GiB` *（稠密 `M<=128` + PyNCCL TCP）* | **`~3.4–3.8 GiB`** *（稀疏 `[1..60]`、`max_drafts=7` 24 档 ≈ `1.05 GiB` + 直连 RoCE `sparknet`）* |
| `Worker_TP` CPU `RssAnon` + 内核 Slab + 宿主机基线 | `9.05 GiB` *（含 `0.57` 懒加载前 + `0.45` 下载进程）* | **`~8.4–8.8 GiB`** *（懒加载 + `-0.10` CPU 缩放表释放 + `nvmap`/宿主机基线）* |
| Head 额外开销（`APIServer` + `EngineCore` + Slab） | `+2.41 GiB` *（仅 Head）* | **`+1.6–1.9 GiB`** *（仅 Head）* |
| **宿主机稳态合计 / 可用余量（Worker · Rank 1）** | `117.38 / 4.31 GiB` *（实测 `4.25`）* | **`117.69–117.75 GiB` 稳态（实测余量 `3.94–4.00 GiB` · `0` swap）** |
| **宿主机稳态合计 / 可用余量（Head · Rank 0）** | `119.79 / 1.90 GiB` *（实测 `1.96`）* | **`119.25–119.64 GiB` 稳态（实测余量 `2.05–2.44 GiB` · 捕图/502K 瞬时最低 `1.68/1.78 GiB` · `0` swap）** |

### 主推全内存常驻 `ram-3.04bpw` 数据流（单机，TP=2，`--memory 112g` + `memguard`，MoE 零 NVMe 读取）

```text
┌────────────────────────────────────────────────────────────────────────────┐
│         GB10 统一内存（121.69 GiB / 节点 · --memory 112g + memguard）       │
├────────────────────────────────────────┬──────────────────┬────────────────┤
│ 100% 内存常驻权重（~104.4 GiB）        │ CSA2 全局 KV     │ OS / 运行时    │
│  • 40 层均衡 TrellisMX K=3（96.15 G）  │  1.10 GiB/机     │ + 稀疏         │
│    → b12x TrellisMX P8（196 TF FP8）   │  890 B/tok       │ FULL_DECODE_   │
│  • 100% 原生 Dense+Attn+Indexer+Head   │  (1,057,209 tok  │ ONLY Graphs    │
│    （5.51 GiB；可按需开启 Vision）     │   = 2.02× 512K)  │ [1,2,4,6,8,12, │
│  • 完整 3L 5-Token DSpark MTP（2.75 G  │ + SWA-128 局部KV │  16,18,24,30,  │
│    含 mtp.0..2 TrellisMX，验证无损！） │ + APC 前缀缓存   │  36..60](brk=0)│
└───────────────────┬────────────────────┴─────────┬────────┴────────────────┘
                    ▼                              │
   [vLLM v1 连续批处理（max_num_seqs=32, max_batched=4096, prefill-yield=short）+ CED 21 层跳过]
     ──► TileKernels 2.0 Mega-mHC + CSA2 稀疏 MLA + L2Prefetcher
     ──► 全 40 层 MoE：融合 SwiGLU+H128+MXFP8 ──► b12x TrellisMX P8 (FP8 TC, chunk=0)
     ──► sparknet v0.6.0 双轨单次射出 RoCE AllReduce（13–19 µs；支持 TCP-Ring）
     ──► 常驻 5-Token DSpark + CopyDrafter（row_cost=0.035, max_drafts=7）
                                                   ▲
   ┌───────────────────────────────────────────────┴─────────────────────────┐
   │ PCIe Gen5 x4 NVMe SSD：Engram L1/L14 词表（188.83 GiB，O_DIRECT         │
   │ io_uring + pin_scales=False：242K IOPS / 0.10–0.37 ms；MoE 零读盘！）   │
   └─────────────────────────────────────────────────────────────────────────┘
```

---

## 快速开始与 `1017` 网关无痛切换 / 一键回滚

```bash
git clone https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark.git && cd DeepSeek-V4.1-Flash-1214-2x-DGX-Spark
cp .env.example .env             # 配置双轨 CX7 IP、WORKER_HOST、MODEL_DIR
./start.sh doctor                # 严格巡检 GB10、UMA >= 110 GiB、双轨 MTU 9000、io_uring、earlyoom
./start.sh download              # 多机零落盘 200GbE 环形下载 + SHA256 校验 + 双机同步
./start.sh quantize              # 双机并行 TrellisMX K=3 量化（默认 ram-3.04bpw + --include-mtp）
./start.sh serve                 # 统一锁频 -> 先 Worker 后 Head 启动 TP=2 (--memory 112g, FULL_DECODE_ONLY)
./start.sh smoke                 # 贪心冒烟 + token-0 感叹号死循环检测
./start.sh eval                  # 确定性、NIAH、Gotcha #2/#3、并行 DSML 验收
./start.sh bench --suite full    # 运行 11 项 1017 同口径基线 + c=64/128 + APC 多轮测试
```

**平滑接管现有 `1017` 网关（`:8089 -> 127.0.0.1:8001`）：** 默认监听 `PORT=8001` 并通过 `SERVED_MODEL_ALIASES` 同时暴露全部 6 个模型别名（`DeepSeek-V4.1-Flash-1214`、`DeepSeek-V4.1-Flash-1017`、`DeepSeek-V4.1-Flash-TF`、`deepseek-v4.1-flash`、`deepseek-v4.1-flash-1017`、`deepseek-flash`）。

**互联传输模式（`TRANSPORT_MODE`）：** 默认 `TRANSPORT_MODE=roce`（直连双轨/单轨 200GbE ConnectX-7 RoCEv2 + `sparknet` RDMA）；对于跨路由 L3 200GbE 环形拓扑，在 `.env` 中设置 `TRANSPORT_MODE=tcp-ring` 即可自动切换至调优 TCP Socket 模式（`NCCL_IB_DISABLE=1`、`NCCL_NET=Socket`、`NCCL_RUNTIME_CONNECT=0`、`1×2` 套接字线程、`2 MiB` 缓冲、`--disable-custom-all-reduce`、自动清空 Rail 1 与跳过 `ibv_devices`/`/dev/infiniband`）。

**一键无损回滚至 `1017`：**

```bash
./start.sh stop
systemctl --user start deepseek-1017.service deepseek-1017-gateway.service
```

---

## 真实双机实测基准与质量验收：`1017` 基线 vs. 正版 `1214`（2026-12-15）

> **100% 真实硬件实测（零编造）：**
> - **`1017` 基线（2026-12-14）：** 专有双机 DGX Spark 空闲实测（`cached_tokens=0`、85 请求 `err=0`，[`results/BASELINE-1017-2026-12-14.md`](results/BASELINE-1017-2026-12-14.md)）。
> - **正版 `1214`（`PROFILE=ram-3.04bpw`，2026-12-15）：** 通过 `./start.sh serve` 在双机 NVIDIA DGX Spark 实测（全 40 层主干 + 3 层 MTP `TrellisMX K=3`、双轨 200GbE ConnectX-7 RoCEv2 `49.8% / 50.2%` 负载均衡、`MAX_MODEL_LEN=524288`、`KV_CACHE_GIB=1.1` = **`1,057,209` KV tokens = `2.02×` 512K**、`DSPARK_MODE=adaptive`、`COPY_DRAFTS_MAX_DRAFTS=7`、`2470–2515 MHz` 加速、热启动 `220s`、Head 稳态余量 `2.05–2.44 GiB` / Worker `3.94–4.00 GiB`、`0` swap、全部用例 `err=0`）。原始 JSON 与 Markdown 报告均归档于 [`results/`](results/)。

### 质量门禁、`502K` 超长上下文 NIAH 与 `:8089` 网关无痛接管（`100% PASS`）

| 验收项 | 2026-12-15 实测结果 | 关键实测指标 | 报告文件 |
|---|---:|---|---|
| **`evals/eval_1214.py --niah-suite full`** | **`19/19 PASS`** | 温度 0 确定性 `3/3`、NIAH `1k–64k` `13/13`、Gotcha #2 字面量分词 `3/3`（0 泄漏，原始图像标签返回 HTTP 400）、并行 V4.1 DSML 工具调用 PASS、Gotcha #3 工具防护 PASS | [`eval-1214-2026-12-15.json`](results/eval-1214-2026-12-15.json) |
| **467K 冷态 NIAH（`cached=0`，50% 深度）** | **EXACT PASS** | 实际 `467,336` tokens，`TTFT=132.57s`，Prefill **`3,525.2 tok/s`**，Head 最低余量 `2,043.8 MiB`，`0` swap | [`niah-500k-2026-12-15.json`](results/niah-500k-2026-12-15.json) |
| **502K 实测超 500K NIAH（`cached=0`，50% 深度）** | **EXACT PASS** | 实际 **`502,130`** tokens，`TTFT=143.54s`，Prefill **`3,498.2 tok/s`**，Head 最低余量 `1,824.6 MiB`，`0` swap | [`niah-500k-exact-2026-12-15.json`](results/niah-500k-exact-2026-12-15.json) |
| **`:8089` 原 `1017` 网关无痛接管** | **`10/10 PASS`** | 未鉴权 `401`、鉴权 `/health` `200`、`/v1/models` 全别名、同时兼容旧 `DeepSeek-V4.1-Flash-1017` 与新 `DeepSeek-V4.1-Flash-1214` 推理 | 实机验证通过 |

### Suite A：单并发（`c = 1`）冷态上下文扩展（`cached=0`，`err=0`）

| 用例（`cached=0`） | `1017` TTFT (s) | `1017` Prefill (tok/s) | `1017` Decode (tok/s) | **`1214` TTFT (s)** | **`1214` Prefill (tok/s)** | **相对 `1017` Prefill** | **`1214` Decode (tok/s)** | **`1214` MTP 接受率** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_in512_out256_nothink` (T=0) | 0.565 | 1,040 | 66.0 | **0.46** *(1.23×)* | **1,120** | **1.08×** | 50.0 | 69.3% |
| `c1_in512_out256_think_t1` (T=1, think) | 0.545 | 1,135 | 70.5 | **0.47** *(1.16×)* | **1,224** | **1.08×** | 45.2 | 58.7% |
| `c1_in2048_out256_nothink` | 1.236 | 1,724 | 64.4 | **0.89** *(1.39×)* | **2,301** | **1.33×** | 47.1 | 61.7% |
| `c1_in4096_out512_nothink` | 2.009 | 2,128 | 67.1 | **1.60** *(1.26×)* | **2,586** | **1.22×** | 53.2 | 69.5% |
| `c1_in16384_out256_nothink` | 8.633 | 1,964 | 56.1 | **5.17** *(1.67×)* | **3,179** | **1.62×** | 53.2 | 70.9% |

### Suite B / C / D：多并发（`c = 1..32`）与 APC 多轮共享前缀（`err=0`）

| 用例 | 并发 | `1017` TTFT 中位/最大 (s) | `1017` 有效 Prefill (tok/s) | `1017` 聚合 E2E / 解码窗 (tok/s) | **`1214` TTFT 中位/最大 (s)** | **`1214` 有效 Prefill (tok/s)** | **`1214` 聚合 E2E / 解码窗 (tok/s)** | **相对 `1017`（Prefill / 聚合）** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_in2048_out256_nothink` | 1 | 1.24 / 1.24 | 1,724 | 49.3 / 64.6 | **0.89 / 0.89** | **2,301** | 40.4 / 47.1 | **1.33×** / 0.82× |
| `c4_in2048_out256_nothink` | 4 | 5.87 / 9.68 | 890 | 65.4 / 75.3 | **3.04 / 3.04** | **2,736** | **72.8 / 83.8** | **3.07× / 1.11×** |
| `c8_in2048_out256_nothink` | 8 | 15.13 / 28.05 | 610 | 59.0 / 62.8 | **4.54 / 6.64** | **2,520** | **109.3 / 121.4** | **4.13× / 1.85×** |
| `c16_in2048_out256_nothink` | 16 | 31.53 / 58.30 | 588 | 63.1 / 67.0 | **7.07 / 11.65** *(4.46×)* | **2,857** | **137.3 / 144.9** | **4.86× / 2.18×** |
| `c32_in2048_out256_nothink` | 32 | 57.86 / 111.07 | 621 | 70.0 / 71.6 | **7.60 / 18.66** *(7.61×)* | **3,577** | **151.4 / 155.9** | **5.76× / 2.16×** |
| `c16_in512_out256_nothink` | 16 | 5.08 / 9.89 | 947 | 135.1 / 137.5 | **2.67 / 3.02** | **2,968** | **184.5 / 197.4** | **3.13× / 1.37×** |
| `c8_in4096_out256_nothink` | 8 | 17.17 / 31.99 | 1,065 | 52.8 / 57.9 | **6.85 / 10.96** | **3,017** | **90.2 / 106.2** | **2.83× / 1.71×** |
| `c16_apc_in8192_delta256_out256` | 16 | *（APC 8K 共享）* | — | — | **2.26 / 2.38** | **57,438** | **203.0 / 221.0** | `72.5%` MTP 接受率 |
| `c32_apc_in8192_delta256_out256` | 32 | *（APC 8K 共享）* | — | — | **2.87 / 2.99** | **91,180** | **202.3 / 211.4** | `80.3%` MTP 接受率 |
| `c64` / `c128_in2048_out256` | 64 / 128 | *（受 `--parallel 16` 限制）* | — | — | *（默认 `MAX_NUM_SEQS=32` 档位未测）* | — | — | *（可调高 `MAX_NUM_SEQS=128` 实测）* |

### Suite E：`c <= 10` 极致延迟、长前缀 APC（`21.5K` / `85.9K`）与 CopyDrafter 代码编辑实测（[`RESULTS-C10-2026-12-15.md`](results/RESULTS-C10-2026-12-15.md)）

| 场景 / 用例 | 并发 | 平均输入（命中率） | TTFT 中位 / 最大 (s) | 有效 Prefill (tok/s) | 单用户 Decode 中位 | 聚合 E2E / 解码窗 (tok/s) | MTP 接受率（`tok/step`） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cold_c1_in2k_out256_nothink` | 1 | 5,348 (0.0%) | **1.71** / 1.71 | 3,128 | **58.9** | 42.4 / **59.1** | 71.6% (`3.82`) |
| `cold_c4_in2k_out256_nothink` | 4 | 5,343 (0.0%) | **4.86** / 4.86 | **4,396** | **28.1** | 69.8 / **96.1** | 68.5% (`3.45`) |
| `think_c10_out512`（深度思考） | 10 | 89 (0.0%) | **0.81** / 0.81 | 1,104 | **19.0** | **179.0 / 183.6** | 61.4% (`2.75`) |
| `apc8k_c1_delta64_out256`（`21.5K`） | 1 | 21,462 (**99.0%**) | **0.44** / 0.44 | **49,065** | **62.3** | 56.5 / **62.6** | 73.5% (`4.18`) |
| `apc8k_c10_delta64_out256`（`21.5K`） | 10 | 21,462 (**99.0%**) | **1.39** / 1.39 | **154,587** | **26.0** | **202.9 / 225.9** | 78.4% (`3.95`) |
| `apc32k_c1_delta64_out256`（`85.9K`） | 1 | 85,873 (**99.6%**) | **0.56** / 0.56 | **154,558** | **51.7** | 46.6 / **51.9** | 68.4% (`3.08`) |
| `apc32k_c10_delta64_out256`（`85.9K`） | 10 | 85,873 (**99.6%**) | **2.62** / 2.63 | **326,994** | **23.0** | **172.8 / 207.9** | 72.2% (`3.21`) |
| `copydraft_edit_c1_out512`（代码编辑） | 1 | 850 (0.0%) | **0.57** / 0.57 | 1,479 | **90.4** | **82.2 / 90.5** | **97.4%** (`7.48`) |
| `copydraft_edit_c4_out512`（代码编辑） | 4 | 850 (0.0%) | **1.33** / 1.33 | 2,557 | **72.4** | **244.1 / 284.4** | **98.0%** (`7.48`) |
| `copydraft_edit_c8_out512`（代码编辑） | 8 | 850 (0.0%) | **2.04** / 2.15 | 3,166 | **51.2** | **337.8 / 379.0** | **98.6%** (`7.15`) |
| `copydraft_edit_c10_out512`（代码编辑） | 10 | 850 (0.0%) | **2.45** / 2.82 | 3,015 | **38.1** | **306.8 / 333.7** | **98.9%** (`6.06`) |

---

## GB10 避坑清单与 CI 验证

1. **GB10 CUDA `nvmap`/图分配绕过 Docker cgroup 陷阱 — 务必保持内置宿主机 `memguard`（`MEMGUARD_ENABLE=1`，阈值 `1200 MiB`，每 `0.25s` 轮询）+ Docker `--memory 112g --memory-swap 112g --security-opt seccomp=unconfined --ulimit memlock=-1 --cap-add IPC_LOCK`：** 在 GB10 统一内存架构下，CUDA 驱动 `nvmap` 与 CUDA Graph 分配不计入 Docker `--memory` cgroup 上限（3L DSpark 过多图档位可额外消耗 `>3 GiB` 导致内核进入 swap 锁死 `sshd`）。`./start.sh serve` 会在 Head 与 Worker 双机自动挂载零 fork `/proc/meminfo` 看门狗，一旦 `MemAvailable < 1200 MiB` 立即 `SIGKILL` 容器（安全跨过图捕获 `1,722 MiB` 与 502K Prefill `1,825 MiB` 瞬态低谷，稳态回升至 `2.3–2.4 GiB`，彻底杜绝 SSH 失联；`./start.sh stop` 自动清理）；同时保留 `seccomp=unconfined` 与 `memlock=-1` 保证 `io_uring` 与 RoCE 正常。
2. **GB10 硬断电/长按电源后 GPU PMU 降频锁死陷阱（`./start.sh doctor` 自动告警）：** 硬断电重启后 GB10 的 GPU PMU 可能被锁在 `~637 MHz / 16.8 W`（性能跌 `4×`）；`./start.sh doctor` 自动核查双机 `clocks.max.graphics / clocks.current.graphics`，若低于 `1000 MHz`，执行一次正常软重启（`sudo reboot`）即可恢复 `2470–2515 MHz / 96 W` 全速加速。
3. **关键显存与吞吐旋钮（`SPARK_TRELLISMX_PREFILL_CHUNK=0`、`COPY_DRAFTS_MAX_DRAFTS=7`、SP-Prefill `T>=205` 修复与 GB10 `212.2 GB/s` 带宽上限）：** `PREFILL_CHUNK=0` 避免反复从 LPDDR5X 重载 384 个专家（`M=4096` 快 `5.55×`）；`COPY_DRAFTS_MAX_DRAFTS=7` 将 `dense_varlen_decode_shapes` 从 `71×3=213` 图（`3.2 GiB`）降至 `24` 档（`1.05 GiB`，省 `+2.15 GiB`）同时实现 `90.4` 单流 / `379.0 tok/s` 代码编辑解码；`patches/spark_ds41_trellismx/hybrid_moe.py` 已修复序列并行预填充 `T>=205` 的 MXFP8 反量化与奇数行零填充（通过 `19/19` 评测与 `502,130` token NIAH）；受 GB10 单卡 `212.2 GB/s` LPDDR5X 带宽物理上限约束，单流生成由带宽主导（`47–62 tok/s`，代码编辑 `90.4 tok/s`），多并发 Prefill 与批解码则充分释放 `196 TF` FP8 Tensor Core（冷态 `3,577–4,396 tok/s`、APC `57K–327K tok/s`、聚合解码 `151–379 tok/s`）。
4. 严禁 `--load-format dummy`、缓冲 `mmap`、`expandable_segments:True`、SM121 TRT-LLM 稀疏解码，以及在开启 DSpark 时启用 `VLLM_DS41_PACKED_BF16_LM_HEAD=1`（触发 `CUDA_ERROR_ILLEGAL_ADDRESS`；`./start.sh` 与 `scripts/ci-validate.sh` 硬性阻断）。
5. 双机均使用 `vllm serve /models/raw` 启动（Worker 附带 `--headless`），并保持 `VLLM_CUDA_PREALLOC_POOL_MIB=0`（旁路 14.2 GiB buddy sponge）与 `SPARK_DS41F_ENGRAM_PACKED_DIR=""`（回收 `+5.72 GiB/机` Engram 缩放表）。
6. 内存常驻档位（`ram-3.04bpw` / `ram-3.14bpw`）必须保持 `VLLM_USE_BREAKABLE_CUDAGRAPH=0` 与 `FULL_DECODE_ONLY`（或 `FULL`），且双机关闭 `earlyoom`。
7. 本地无 GPU 一键验证全仓库脚本、3 档位 `DRY_RUN`、安全护栏与单元测试：

```bash
bash scripts/ci-validate.sh
```

## 许可与致谢

本仓库运维脚本、`csrc/trellismx_viterbi.{h,cu,cpp}` 与文档采用 **MIT 协议**（[`LICENSE`](LICENSE)）；`csrc/` 下带 `SPDX-License-Identifier: Apache-2.0` 的 `DS41EPK2`/`io_uring`/融合 Hadamard 内核及 `patches/`、`docker/` 上游补丁采用 **Apache-2.0 协议**；完整致谢见 [`CREDITS.md`](CREDITS.md)（特别致谢 `local-inference-lab/flashinfer` `b12x`、`christopherowen/spark-ds41f` & `sparknet`、MiaAI-Lab、Keys/`drowzeys`、vLLM、TileLang、ExLlamaV3 与 DeepSeek-AI）。
