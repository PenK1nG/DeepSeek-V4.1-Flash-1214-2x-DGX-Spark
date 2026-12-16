<h1 align="center">DeepSeek-V4.1-Flash-1214 · 双机 NVIDIA DGX Spark（GB10 / SM121a · TP=2）</h1>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
  <br><br>
  <img src="https://img.shields.io/badge/Release-v0.3.0%20%2B%2043L%20LDLQ-0A66C2?style=for-the-badge" alt="v0.3.0 + 43L LDLQ" />
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20NVIDIA%20DGX%20Spark%20(GB10%20%2F%20SM121a)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="2x NVIDIA DGX Spark GB10 SM121a" />
  <img src="https://img.shields.io/badge/Context-512K%20%2B%201.02s%20NVMe%20KV%20Prewarm-2F6F4E?style=for-the-badge" alt="512K + 1.02s NVMe KV Prewarm" />
  <img src="https://img.shields.io/badge/Fabric-Dual--Rail%20200GbE%20RoCEv2-181717?style=for-the-badge" alt="Dual-Rail 200GbE RoCEv2" />
</p>

在 **两台 NVIDIA DGX Spark**（GB10 `sm_121a`，双机 2 × 121.69 GiB 可用统一内存，双轨 200GbE ConnectX-7 RoCEv2 或路由 TCP-Ring，`TP=2`）上以 OpenAI 兼容 API 全内存常驻部署 **`deepseek-ai/DeepSeek-V4.1-Flash-1214`**（总参 763.2B：552B MoE CED + 196.6B Engram + 14.2B DSpark MTP），专为 **`c <= 10` 并发** 与 **512K 长上下文** 极致优化。

- **零专家裁剪精度优势：** 全 40 层主干 + 3 层 MTP **`3.0389 bpw` 均衡 `TrellisMX K=3` + 全 43 层真实激活 Hessian Block-32/16 LDLQ**（`9/9` 未见测试集全胜：主干 **`-12.2%` / MTP `-27.5%` MSE**；相对 `1017` EXL3 均值 **`+1.14 dB`**、`L18..22` **`+5.67 dB`**），**100% 原生 FP8/BF16 注意力、Indexer、共享专家、稠密层与在线 MXFP8 `lm_head`**（`EXPERT_TOPP=1.0`，完整 Top-6 路由不丢专家）。
- **定制内核与推理引擎：** `vLLM` + `spark-ds41f`（TileLang + TileKernels 2.0）+ **`b12x` P8 Gen-2 48-SM 补丁**（解码/验证提速 `+8%–25.3%`）+ **在线 MXFP8 `lm_head`**（每卡省 `315 MiB`、单步延迟降 `-12.1%`）+ **`aux_stream` 共享专家重叠** + **融合 SP MXFP8 反量化** + **稀疏 `CopyDrafter=31`** + **抗扫描 SLRU+Bloom Engram L1 缓存**。
- **512K 上下文 + 秒级 NVMe 持久化 KV：** 内存驻留 `681,790` KV token（`KV_CACHE_GIB=0.90` = `1.30×` 524K），底层挂载零依赖 Linux `io_uring` `O_DIRECT` **64 GiB 持久化 NVMe KV 环**（524K 裸 GPU 回载 `66.8 ms`）与 `POST /v1/kv/prewarm`（**跨重启 500K 预热查询仅 `1.023s` = 较冷启动提速 `135.4×`**）。
- **多模态视觉 + PyAV 视频（`ENABLE_VISION=1`）：** 按需启用原生 ViT + Aligner，容器内置 **PyAV (`av`) MP4 解码**，已在完整 `524,288` 上下文下实机跑通多图理解、多模态 `role="tool"` `content_blocks` 与 3 帧时序视频测试。
- **一键运维与 GB10 内存保护：** 单入口 `./start.sh` 覆盖 `doctor`、200GbE `download`、`quantize`、`serve`（`--memory 112g` + 宿主机零 fork `memguard` 防卡死）、`smoke`、`eval`、`bench`、`realworld`，并 100% 无缝兼容 `:8089` 网关（6 个模型别名）。

---

## 实测性能总览（`v0.3.0 + 43L LDLQ` 真机成绩单）

> **100% 真机实测（零估算）：** 测于双机 NVIDIA DGX Spark（`GB10 / sm_121a`，双轨 200GbE RoCEv2，`MAX_NUM_SEQS=10`，`MAX_MODEL_LEN=524288`，`COPY_DRAFTS_MAX_DRAFTS=31`，全程 `0` 错误、`0` swap，Head 稳定余量 `>= 2.41 GiB` / Worker `3.78 GiB`）。所有数字与 [`results/`](results/) 原始 JSON 逐位一致。

### 一眼看清核心指标（Hero Scorecard）

| 核心能力 | **`v0.3.0 + 43L LDLQ`** 真机实测 | 对比与提速倍数 | 原始佐证 |
|---|---:|---|---|
| **500K 冷预填充 & 精确 NIAH（`499,363` tok）** | **`3,603.8 tok/s`**（`138.56s` TTFT，**100% 精确命中**） | 较 `v0.2`（`143.61s`）再快 **`5.05s`**；较 256K EXL3 快 `~1.5×` | [`niah-502k-v0.3-cold-and-hot.json`](results/niah-502k-v0.3-cold-and-hot.json) |
| **500K 跨重启 NVMe KV 恢复（`/v1/kv/prewarm`）** | **`1.205s` 预热 → `1.023s` 查询（`488,082 tok/s`）** | 较冷启动提速 **`115.0×` / `135.4×`**（NVMe 实读 `1.026 GB` 仅 `143 ms` = `7.16 GB/s`，`99.97%` 命中） | [`niah-502k-v0.3-nvme-cold-restart.json`](results/niah-502k-v0.3-nvme-cold-restart.json) |
| **`CopyDrafter=31` 代码编辑解码（`c=1 / c=4 / c=10`）** | **`210.7` / `335.9` / `395.0 tok/s`**（解码窗聚合） | 较 `v0.1` `c=1`（`90.4`）提速 **`2.33×`**；`99.0%` 接受率（`19.65 tok/step`） | [`bench-1214-v0.3-c10.json`](results/bench-1214-v0.3-c10.json) |
| **单并发与 `c=10` 深度思考 / 暖前缀 APC 解码** | **`62.4–87.2 tok/s`（`c=1`）· `205.9–234.5 tok/s`（`c=10`）** | 较 `v0.2` 提速 **`+12.2%`–`+31.9%`**（`c=1` 思考 / `85.9K` APC）；单步延迟 **`50.83 → 44.70 ms`（`-12.1%`）** | [`bench-1214-v0.3-c10.json`](results/bench-1214-v0.3-c10.json) |
| **真实业务 `c <= 10` 评测 + `ENABLE_VISION=1` 视频** | **`4/4` 核心 + `3/3` 视觉/PyAV 全过**（10 并发混压 `10/10`） | `499K` 代码库回访 **`140.9×`**；`13/13` 快速质检 + `2/2` 视觉门禁，`19/19` `c<=10` 基准 | [`RESULTS-V0.3-REALWORLD.md`](results/RESULTS-V0.3-REALWORLD.md) · [`RESULTS-V0.3-VISION.md`](results/RESULTS-V0.3-VISION.md) |

### 四代同场对比（`cached = 0`，`err = 0`，对标 `1017` EXL3 基线）

| 场景（`cached=0`） | `1017` EXL3 (`TTFT / 预填充 / 单路 / 聚合`) | `v0.1` (`TTFT / 预填充 / 单路 / 聚合`) | `v0.2` (`TTFT / 预填充 / 单路 / 聚合`) | **`v0.3 + 43L LDLQ` (`TTFT / 预填充 / 单路 / 聚合`)** | **`v0.3` 对比 `1017`** (`TTFT / 预填充 / 聚合`) |
|---|---:|---:|---:|---:|---:|
| `c1_in512_out256` | `0.57s / 1,040 / 66.0 / 57.8` | `0.46s / 1,120 / 50.0 / 45.9` | `0.44s / 1,323 / 53.7 / 49.1` | **`0.44s / 1,245 / 58.8 / 53.4`** | **`1.29×` / `1.20×`** / `0.92×` |
| `c1_in2048_out256` | `1.24s / 1,724 / 64.4 / 49.3` | `0.89s / 2,301 / 47.1 / 40.4` | `0.98s / 2,156 / 54.5 / 45.1` | **`0.80s / 2,543 / 61.0 / 51.2`** | **`1.54×` / `1.47×` / `1.04×`** |
| `c1_in4096_out512` | `2.01s / 2,128 / 67.1 / 53.2` | `1.60s / 2,586 / 53.2 / 45.6` | `1.55s / 2,663 / 73.2 / 59.9` | **`1.48s / 2,790 / 60.8 / 51.7`** | **`1.36×` / `1.31×`** / `0.97×` |
| `c1_in16384_out256` | `8.63s / 1,964 / 56.1 / 19.4` | `5.17s / 3,179 / 53.2 / 25.6` | `5.11s / 3,225 / 68.0 / 28.9` | **`4.85s / 3,370 / 72.4 / 30.5`** | **`1.78×` / `1.72×` / `1.57×`** |
| `c4_in2048_out256` | `5.87s / 890 / 34.2 / 65.4` | `3.04s / 2,736 / 25.1 / 72.8` | `2.58s / 2,716 / 34.2 / 93.6` | **`2.66s / 3,124 / 30.3 / 88.9`** *(101.8 解码窗)* | **`2.21×` / `3.51×` / `1.36×`** |
| `c8_in2048_out256` | `15.13s / 610 / 23.2 / 59.0` | `4.54s / 2,520 / 19.9 / 109.3` | `4.59s / 2,683 / 21.7 / 117.4` | **`4.81s / 2,521 / 21.6 / 112.8`** *(127.5 解码窗)* | **`3.14×` / `4.13×` / `1.91×`** |
| `c8_in4096_out256` | `17.17s / 1,065 / 21.4 / 52.8` | `6.85s / 3,017 / 18.4 / 90.2` | `6.65s / 3,104 / 19.6 / 95.0` | **`6.94s / 3,115 / 20.1 / 96.0`** *(116.8 解码窗)* | **`2.47×` / `2.93×` / `1.82×`** |

*（完整原始数据见 [`BASELINE-1017-2026-12-14.md`](results/BASELINE-1017-2026-12-14.md)、[`RESULTS-2026-12-15.md`](results/RESULTS-2026-12-15.md)、[`RESULTS-V0.2-BASELINE-C8.md`](results/RESULTS-V0.2-BASELINE-C8.md)、[`RESULTS-V0.3-BASELINE-C8.md`](results/RESULTS-V0.3-BASELINE-C8.md)。）*

### `c <= 10` 并发扩展、长前缀 APC（`21K` / `86K`）与 `CopyDrafter=31`（`v0.3.0 + 43L LDLQ`）

| 负载场景（`bench-1214-v0.3-c10.json`，`err=0`） | 并发 | TTFT 中位 (s) | 有效预填充 (tok/s) | 单路解码 (tok/s) | 端到端 / 解码窗聚合 (tok/s) | MTP 接受率 (`tok/step`) |
|---|---:|---:|---:|---:|---:|---:|
| 冷启动 `5.3K`（`in=5.3K, out=256`） | `1 / 4 / 10` | `1.66 / 5.12 / 9.67` | `3,225 / 4,187 / 3,830` | `68.3 / 35.5 / 16.9` | `43.2/68.7 · 70.5/106.5 · 88.0/105.1` | `67.4%–68.7%` |
| 深度思考（`out=512`，`<think>`） | `1 / 4 / 10` | **`0.32 / 0.61 / 0.80`** | `288 / 594 / 1,143` | **`62.4 / 34.9 / 21.8`** | **`60.2/62.5 · 123.2/127.3 · 200.2/205.9`** | `62.3%–64.5%` |
| 暖前缀 APC `21.4K`（`98.9%` 命中） | `1 / 4 / 10` | **`0.42 / 0.92 / 1.42`** | **`50.9K / 93.5K / 151.7K`** | **`74.8 / 41.3 / 24.9`** | **`66.8/75.1 · 139.8/157.9 · 209.2/234.5`** | `71.9%–76.9%` |
| 暖前缀 APC `85.9K`（`99.9%` 命中） | `1 / 4 / 10` | **`0.49 / 1.52 / 4.04`** | **`174.4K / 146.1K / 112.5K`** | **`87.2 / 41.8 / 25.4`** | **`74.9/87.5 · 125.9/140.0 · 158.4/174.2`** | `69.8%–72.3%` (`5.04`) |
| **`CopyDrafter=31` 代码编辑** | `1 / 4 / 8 / 10` | **`0.53 / 1.25 / 2.03 / 2.42`** | `1.6K / 2.7K / 3.2K / 3.1K` | **`210.7 / 94.9 / 52.2 / 44.7`** | **`173/211 · 282/336 · 317/353 · 358/395`** | **`94.5%–99.0%`** (`19.65`) |

### 真实业务 `c <= 10` 场景套件与按需视觉/PyAV 视频（`5/5 PASS`）

| # | 业务场景（`scripts/eval_realworld_scenarios.py`） | 状态 | 实测速度与延迟 | 正确率与验收门禁 |
|---|---|---|---|---|
| 1 | **多轮 Agent 编程 + `<｜DSML｜>` 并行工具调用** | **PASS** | 首轮 `0.42s` / 三轮 `0.43s`；改文件 **`161.2 tok/s`**（TPOT `6.21 ms`） | `3/3` 轮全过、并行工具调用、`5/5` 实时单测通过、`85.6%` 接受率 |
| 2 | **499K 代码库深度检索（`498,585` tok）** | **PASS** | 冷加载 `149.23s` (`3,341 tok/s`) → 回访 **`1.059s` (`140.87×`)**；预热 `1.007s` | `3/3` 埋点事实（15%/50%/85% 深度）+ 文件路径引用 + 跨段求和 |
| 3 | **`<think>` 离散数学 + 中英双语系统分析** | **PASS** | 数学 **`68.1 tok/s`**，自由文本 **`47.0 tok/s`**（TPOT `21.34 ms`） | `3/3` 任务全过（精确组合数学 `68`、双语 KV/NVMe 计算、无 `<think>` 泄漏） |
| 4 | **10 路混合办公并发（`c=10` 同时压测）** | **PASS** | TTFT p50 `1.16s` / p95 **`9.62s`**；TPOT p50 `46.4ms`；聚合 **`98.4 tok/s`** | **`10/10` (`100%`)**（3 编程 + 3 长文 RAG + 2 推理 + 2 工具代理），`0` 错 |
| 5 | **多模态视觉 + PyAV 视频（`ENABLE_VISION=1`，524K）** | **PASS** | 三图 `0.609s` / 3 帧 `libx264` PyAV MP4 **`0.481s`**（`84.4%` 接受率） | `3/3` 通过（三图 + `role="tool"` 图文块 + 时序视频）+ `2/2` 工具门禁 |

*（43 层真实 Hessian LDLQ 未见测试集验证 [`results/ldlq-43l-v0.3-heldout-eval.json`](results/ldlq-43l-v0.3-heldout-eval.json)：**`9/9` 评测层全胜零退化** — 主干 6 层均值 **`+0.565 dB`（`-12.2%` MSE；最终层 `L39 +1.086 dB / -22.1%` MSE）**，MTP 3 层均值 **`+1.398 dB`（`-27.5%` MSE）**，全局 CSF 异常率 `0.000005%`，`86/86` 分片 SHA-256 与官方 `b12x` 校验全过。）*

---

## 核心技术差异与架构亮点

| 优化项 | 真机实测收益 | 核心实现 |
|---|---|---|
| **43 层真实 Hessian Block-32/16 均衡 `K=3` LDLQ** | 相对各向同性主干 **`-12.2%` / MTP `-27.5%` MSE**；**零专家裁剪（`EXPERT_TOPP=1.0`）**，100% 原生非 MoE | [`tools/collect_hessians.py`](tools/collect_hessians.py), [`tools/quantize_trellismx.py`](tools/quantize_trellismx.py), [`csrc/trellismx_viterbi.cu`](csrc/trellismx_viterbi.cu) |
| **`b12x` P8 Gen-2 48-SM 内核补丁** | 为均衡 `K=3` 解锁 4-CTA/SM PDL 内核：**均匀 `+8%–15.8%` / 偏斜 `+25.3%`**（达 GB10 `93%–100%` 带宽屋顶） | [`csrc/b12x_gb10_opt.patch`](csrc/b12x_gb10_opt.patch) |
| **在线 MXFP8 `lm_head` + `aux_stream` 重叠 + 融合 SP 反量化** | 每卡释放 **`315.32 MiB`**、单步延迟 **`50.83 → 44.70 ms`（`-12.1%`）**，SP 预填充带宽省 `2.31×`（`-80 MiB/层` 抖动） | [`patches/spark_ds41_trellismx/lm_head_fp8_hook.py`](patches/spark_ds41_trellismx/lm_head_fp8_hook.py), [`hybrid_moe.py`](patches/spark_ds41_trellismx/hybrid_moe.py), [`csrc/fused_hadamard_mxfp8.cu`](csrc/fused_hadamard_mxfp8.cu) |
| **持久化 NVMe 500K KV 环 + `POST /v1/kv/prewarm`** | 524K 裸 GPU 回载 `66.8 ms`（`450.5 MiB`）；**跨重启实战查询 `1.023s`（较冷启动快 `135.4×`）** | [`csrc/kv_nvme_store.cpp`](csrc/kv_nvme_store.cpp), [`nvme_kv_connector.py`](patches/spark_ds41_trellismx/nvme_kv_connector.py), [`kv_prewarm_hook.py`](patches/spark_ds41_trellismx/kv_prewarm_hook.py) |
| **稀疏 `CopyDrafter=31` CUDA Graph + SLRU Engram 缓存** | `213 → 54` 张 FULL 图（`210.7` `c=1` / `395.0` `c=10` tok/s）；`19.6 ns/row` 抗扫描 SLRU+Bloom 热点保护 | [`sparse_cudagraph_hook.py`](patches/spark_ds41_trellismx/sparse_cudagraph_hook.py), [`csrc/engram_lru_cache.cpp`](csrc/engram_lru_cache.cpp) |
| **离机 `APIServer` + 宿主机 `memguard` 防卡死** | Head 释放 `+1.57 GiB` 统一内存（`0 MiB` 显存）；零 fork `/proc/meminfo` 看门狗防 GB10 `nvmap` 绕过 cgroup | [`start.sh`](start.sh), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |

*（详细量化研究、GB10 `0.1 GiB` 内存精确账本、`b12x` 微基准、双轨 CX7 拓扑图、Mixed-K/Chained-DSpark 实测取舍及 GB10 避坑清单请参阅 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) 与 [`CHANGELOG.md`](CHANGELOG.md)。）*

---

## 环境要求与快速开始

- **硬件与系统：** 两台 NVIDIA DGX Spark（GB10 / `sm_121a`，单机可用内存 `>= 110 GiB`）、双机 Docker + NVIDIA Container Toolkit、Head 到 Worker 免密 SSH、双轨直连 200GbE ConnectX-7 QSFP（`MTU 9000`、RoCEv2 GID 3；无直连可设 `TRANSPORT_MODE=tcp-ring`）、禁用 `earlyoom`、开启 `io_uring`。

```bash
git clone https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark.git && cd DeepSeek-V4.1-Flash-1214-2x-DGX-Spark
cp .env.example .env             # 配置 HEAD_CX7_IP、WORKER_CX7_IP、WORKER_HOST、MODEL_DIR、TRELLISMX_DIR
./start.sh doctor                # 严格巡检 GB10、UMA、SSH、双轨 MTU 9000、io_uring、PMU 锁频异常
./start.sh download              # 多机零落盘 200GbE 环形下载 + SHA256 校验 + 双机同步
./start.sh quantize              # 双机并行 TrellisMX K=3 量化（配合 --hessian-dir 生成 43L LDLQ）
./start.sh serve                 # 统一锁频 -> 先 Worker 后 Head 启动 TP=2（--memory 112g + memguard）
./start.sh smoke                 # 贪心冒烟 + SM121 token-0 感叹号死循环检测
./start.sh eval                  # 确定性、NIAH、Gotcha #2/#3 字面分词保护、并行 DSML 工具验收
./start.sh realworld             # 运行 4 大真实 c<=10 场景（开启视觉时追加 --vision）
```

按需启用 **多模态视觉 + PyAV 视频（`524K` 上下文）** 与 **离线 CPU 校验**：

```bash
ENABLE_VISION=1 KV_CACHE_GIB=0.68 MAX_NUM_SEQS=6 MAX_NUM_BATCHED_TOKENS=2048 \
  SPARK_ENGRAM_SLRU=0 MEMGUARD_MIN_AVAIL_MIB=768 ./start.sh serve
./start.sh realworld --scenarios vision --vision    # 3 图 + 多模态工具块 + PyAV libx264 MP4 时序验证
DRY_RUN=1 ./start.sh serve && bash scripts/ci-validate.sh   # 在 macOS/Linux 上无 GPU 离线校验
```

*（`:8089` 网关一键回滚旧版 `1017`：`./start.sh stop && systemctl --user start deepseek-1017.service deepseek-1017-gateway.service`；默认 `PORT=8001` 同时暴露 6 个 `1017`/`1214` 兼容模型名。）*

---

## 核心配置项（`.env.example`）

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `PROFILE` | `ram-3.04bpw` | `ram-3.04bpw`（40L 均衡 TrellisMX + 3L DSpark）\| `ram-3.14bpw`（36L + 4L 原生）\| `native-4.25bpw`（零量化归档） |
| `MAX_NUM_SEQS` / `MAX_MODEL_LEN` / `KV_CACHE_GIB` | `10` / `524288` / `0.90` | `c <= 10` 与 512K 上下文（内存 `681,790` KV tok = `1.30×` 524K + 64 GiB 持久化 NVMe KV 环） |
| `KV_NVME_ENABLE` / `KV_NVME_CAPACITY_GIB` | `1` / `64` | 零依赖 `io_uring` `O_DIRECT` 持久化 NVMe 500K KV（`SparkNVMeOffloadingSpec` + `POST /v1/kv/prewarm`） |
| `COPY_DRAFTS_MAX_DRAFTS` / `DSPARK_MODE` | `31` / `adaptive` | 54 张稀疏图 `CopyDrafter=31`（`210.7` `c=1` / `395.0` `c=10` tok/s）+ 3 层 5-Token DSpark |
| `B12X_P8_UNIFORM_GEN2` / `SPARK_LM_HEAD_FP8` | `1` / `auto` | Gen-2 48-SM P8（`+8%–25.3%`；保持 `FC1_PREFILL_CTAS_PER_SM=1`）+ 在线 MXFP8 `lm_head`（`-315 MiB/卡`） |
| `SPARK_TRELLISMX_OVERLAP_SHARED` / `FUSED_SP_DEQUANT` | `1` / `1` | 解码期 `aux_stream` 共享专家并发重叠 + SP 预填充单趟 `ds41_mxfp8_dequant_bf16` |
| `SPARK_ENGRAM_SLRU` / `SPARK_ENGRAM_SLRU_BUDGET_MIB` | `1` / `128` | Engram 抗扫描 SLRU + Bloom L1 内存热缓存（`19.6 ns/row`；开启视觉时设 `0`） |
| `ENABLE_VISION` | `0` | `0` = 纯文本模式；`1` = 原生 ViT + PyAV 视频（搭配 `KV=0.68`, `MAX_NUM_SEQS=6`, `M=2048`, `SLRU=0`, `MEMGUARD=768`） |
| `APISERVER_MODE` / `TRANSPORT_MODE` | `colocated` / `roce` | `offnode` 将 `APIServer` 移至独立 CPU 宿主机（Head 省 `+1.57 GiB`）；`tcp-ring` 为路由 L3 200GbE 回退 |
| `DOCKER_MEMORY_LIMIT` / `MEMGUARD_MIN_AVAIL_MIB` | `112g` / `1200` | 容器硬上限 + 零 fork `/proc/meminfo` 看门狗（`0.25s` 轮询），防止 GB10 CUDA `nvmap` 绕过 cgroup 卡死 |

---

## 仓库目录结构

```text
start.sh, .env.example          单入口 TP=2 运维 CLI（三档位、memguard、DRY_RUN=1）
docs/ARCHITECTURE.md            量化选型研究、GB10 UMA 账本、b12x/NVMe 微基准与避坑清单
CHANGELOG.md                    v0.1.0 -> v0.2.0 -> v0.3.0 真机迭代记录
csrc/                           sm_121a CUDA 与 C++17 io_uring 内核（NVMe KV、Engram SLRU、b12x Gen-2 等）
patches/                        -1214 分词补丁与 15 项 vLLM/spark-ds41f/b12x 运行时优化钩子
tools/                          ring_download.py、collect_hessians.py、quantize_trellismx.py、pack_expert_store.py
scripts/                        benchmark_1214.py、eval_realworld_scenarios.py（5 大业务场景）、ci-validate.sh
evals/, tests/, results/        质量/NIAH/DSML 验收、离线与 GPU 单测、全部真机 JSON/MD 原始数据
docker/Dockerfile.1214          可复现 spark-ds41f + b12x + PyAV + C++/CUDA 容器构建文件
```

## 开源许可与致谢

运维脚本、`csrc/trellismx_viterbi.{h,cu,cpp}` 与文档采用 **MIT 协议**（[`LICENSE`](LICENSE)）；`csrc/` 下定制 `sm_121a` 内核（`SPDX-License-Identifier: Apache-2.0`）及 `patches/`、`docker/` 引擎补丁采用 **Apache-2.0 协议**。完整上游致谢（`local-inference-lab/flashinfer` (`b12x`)、`christopherowen/spark-ds41f` & `sparknet`、MiaAI-Lab、Keys (`drowzeys`)、vLLM、TileLang、ExLlamaV3、SGLang、DeepSeek-AI）见 [`CREDITS.md`](CREDITS.md)。
