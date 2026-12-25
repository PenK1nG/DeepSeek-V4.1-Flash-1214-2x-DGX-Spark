<h1 align="center">DeepSeek-V4.1-Flash-1214 · 双机 NVIDIA DGX Spark（GB10 / SM121a · TP=2）</h1>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
  <br><br>
  <img src="https://img.shields.io/badge/Release-v0.6.2%20%2B%2043L%20LDLQ-0A66C2?style=for-the-badge" alt="v0.6.2 + 43L LDLQ" />
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20NVIDIA%20DGX%20Spark%20(GB10%20%2F%20SM121a)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="2x NVIDIA DGX Spark GB10 SM121a" />
  <img src="https://img.shields.io/badge/Prefill-7%2C320%20tok%2Fs%20(%2B90%25)-D9534F?style=for-the-badge" alt="7,320 tok/s Prefill (+90%)" />
  <img src="https://img.shields.io/badge/Decode%20c%3D10-206.9%20tok%2Fs%20(100%25%20%E6%97%A0%E6%8D%9F)-8A2BE2?style=for-the-badge" alt="206.9 tok/s c=10 Decode" />
  <img src="https://img.shields.io/badge/Multimodal-512K%20%2B%20Vision%20%2B%20PyAV%20Video-2F6F4E?style=for-the-badge" alt="512K + Vision + PyAV Video" />
</p>

在 **两台 NVIDIA DGX Spark**（GB10 `sm_121a`，双机 2 × 121.69 GiB 可用统一内存，双轨 200GbE ConnectX-7 RoCEv2 或路由 TCP-Ring，`TP=2`）上全内存常驻部署 **`deepseek-ai/DeepSeek-V4.1-Flash-1214`**（总参 763.2B：552B MoE CED + 196.6B Engram + 14.2B DSpark MTP + 原生 ViT/Aligner），并支持通过 **三层多对 Spark 缓存复用架构** 横向扩展至 **`N` 对集群**，提供完整 **512K 上下文** 与 **文本 + 多图 + PyAV 视频** OpenAI 兼容 API。

- **`v0.6.2` `ExchangeLease` 零竞态 `BandedSP`+`PrepackSP`（`7,240–7,320 tok/s` `100/100` 位精确）+ 原生整数优先级抢占（热 `87K` TTFT `-64.8%`）+ 混布解码 `+40.1%` + `<19 MiB` `mmap` `kvpeer` + `0 ms` 二进制召回（Rank-0 最低空闲 UMA `+908 MiB`）：** 双机锁频真机认证的双层 `:v0.6.2` 镜像（`docker/Dockerfile.v062`，`23` 项运行时钩子 `off=0, fallbacks=0`，[`RESULTS-V0.6.2.md`](results/RESULTS-V0.6.2.md)）：
  - **`100/100` 贪心位精确、全长上下文冷预填充达 `7,240–7,320 tok/s`（`13K` → `464K`）：** 引入 CUDA 事件围栏 `ExchangeLease` + `DirectMesh` 独立子竞技场 `BandedSP` + 解耦 `PrepackSP` + Layer-20 `_PausedCandidateSnapshot` 暂停快照（`patches/v061_upstream/`），锁频同机对比 `:v0.6.1` 在 `13K` 达 **`6,217–6,363 tok/s`**（`+16.6%..+19.3%`）、`103K–109K` 达 **`7,240–7,320 tok/s`**（`+12.2%..+13.4%`）、`180K / 361K` 持续 **`7,244 / 7,181 tok/s`**、**`463.8K` 冷启 NIAH `66.76 s`（`6,948 tok/s`）→ 热 RAM APC `1.082 s`（`428.6K tok/s`，`99.95%` 命中，`PASS`）**，100 题贪心对比 **`0` 差异（`max_lp0_diff = 0.00000`）** 且 Layer-20 `276` 路穿插压测 **`6/6` 完全一致**！
  - **原生整数优先级抢占 + RAM 前缀盲区修复 + 混布解码 `+40.1%`：** 修复 `self.connector is None` 时的 vLLM RAM 前缀长度盲区，新增 `-10/0/+5/+10` 层边界与跨 `8,192` 对齐块抢占（`scheduler_priority_hook.py`）及三通道 `api_gateway_v062.py`，在后台 `+10` `30K–51K` 压缩任务运行中，将 `-10` 路由 TTFT 压至 **`0.770 s`（`-50.0%`，`3/3 <1.0s`）**、热 `87K` 对话（`81.9K` 命中 + `5.1K` 增量）TTFT 从 `7.176 s` 压至 **`2.529 s`（`-64.8%`，`3/3 <3.0s`）**、跨边界增量从 `7.98 s` 压至 **`1.75–2.02 s`（`-75%..-78%`）**；两级动态分块（`8192/4096/2048`）将 `c=4` + `110K` 混布下的并发解码从 `15.55` 提至 **`21.79 tok/s/路`（`+40.1%`）** 且 `p95` 延迟暴降 **`-35.0%`（`206.2 → 134.1 ms`）**！
  - **`<19 MiB` 零字典 `kvpeer_v062.py`、`DS41QHB2` 零卡顿二进制召回与 `+908 MiB` UMA 安全余量：** 基于 `mmap` 有序索引的 `kvpeer_v062.py` 托管 `260K` KV 块仅占 **`18.16 MiB` `RssAnon`**（严苛 `--memory 48m` cgroup 下 300 并发突发仅占 `15.26 MiB`、`0` OOM）；`DS41QHB2` 二进制召回快照（`0.461 MiB`）实现 **`0.149 ms` p50 查询、`0.00 ms` 主线程卡顿** 与 `2,000/2,000` 跨进程命中；配合 16 档 `[1..60]` CUDA 图、PEP-562 惰性加载（每进程省 `17.3 MiB`）、`OMP_NUM_THREADS=1` 与默认 0-ULP BF16 `lm_head`，将高压最低空闲 UMA 从 `:v0.6.1` 的 `1,084.7 MiB` 抬升至 **`1,777.3–3,859.6 MiB`**（全程 `0` `memguard`、`0` 重启，[`bench-v0.6.2-armG-final.json`](results/bench-v0.6.2-armG-final.json)、[`quality-gates-v0.6.2.json`](results/quality-gates-v0.6.2.json)）。

- **`v0.6.0` 零拷贝 P8 DirectMesh RoCE + 10 分带 SP + 寄存器直通 Prepack + 动态混布分块（冷启动 Prefill `+83.3%` 破 `7,000+ tok/s` / `c=10` 破 `206.9 tok/s` / `396K` 破 `7,003 tok/s`，100% 无损）：** 自研 `sm_121a` CUDA 内核将 `b12x` P8 直接融合写入 SparkNet DirectMesh RoCE（`p8_direct_roce.py`，Blackwell PDL，0-ULP）、10 分带序列并行重叠归约（`SPARK_TRELLISMX_BANDED_SP=1`）、零拷贝 SP-MXFP8 → P8 寄存器直通预打包（`p8_prepack_input.py`，每 `8192`-tok 块省 `3.20 GB` DRAM 搬运、`0.415 ms`、**0-ULP 比特完全一致**）、`ADAPTIVE_VERIFICATION_C1_SCALE=1.09375`、动态混布预填充分块（`SPARK_DYNAMIC_MIXED_PREFILL=1` + `PREFILL_LAYER_SEGMENTS_MIN_TOKENS=2048`）、短上下文闪电索引跳过与 `CopyFirst` 免草稿前向（[`RESULTS-V0.6.0.md`](results/RESULTS-V0.6.0.md)）：
  - **全长上下文冷启动预填充全线突破 `7,000+ tok/s`：** `14K` 达 **`6,242 tok/s`**（较 `v0.5.0` `+20.3%`）、`106K` 达 **`7,044–7,069 tok/s`**（**`14.94s`**）、`211K` 达 **`7,040 tok/s`**（**`29.998s`**，较 `v0.4.3` `+83.3%`）、**`395.7K` 冷启动 NIAH 仅 `56.50s`（`7,003.1 tok/s`）→ 热 RAM APC 跌破 1 秒达 `0.985s`（`401.8K tok/s`，`99.96%` 命中，`PASS`）**！
  - **完全无损 `c=10` 突破 `200+ tok/s`、混布解码吞吐暴涨 `+49%`：** `c=1` **`64.5 tok/s`**（较 `v0.5.0` `+12.4%`，Long-Copy **`260.5–298.9 tok/s`**）、`c=4` **`121.4 tok/s`**（`+7.4%`）、**`c=10` `196.9–206.9 tok/s`**（较 `v0.5.0` `+8.6%..+14.2%`、较 `v0.4.3` `+23.1%`）；`c=4` 解码叠加 `110K` 冷预填充时，预填充提至 **`4,750 tok/s`**（`+8.7%`），并发解码速度同步暴涨 **`+49%`（`11.85 → 17.66 tok/s/路`）** 且中位延迟暴降 **`-29.8%`（`198.8 → 139.4 ms`）**！
  - **单层精简生产镜像与 `5/5` 实时质检全通：** 发布压平后的 **单层 `26.88 GB` NGC 26.07 CUDA 13.3** 镜像（相比上游 `cu135-nightly` 多出 `+1.22 GiB` 安全 UMA 且解码快 `+2.6%–8.0%`），在 **`741,566` RAM KV（`1.41×` 524K）** 下跑完 396K NIAH 仍余 **`3.57 / 4.58 GiB`** 空闲内存，全通 **5/5 实时质检门**（Long-Copy、并行 Tool/DSML、`0.327s` 三图视觉、`0.677s` PyAV `libx264` MP4、`396K` 冷+热 NIAH、`/v1/spark/status` `on=17, off=0, fallbacks=0`，[`quality-gates-v0.6.0.json`](results/quality-gates-v0.6.0.json)）。
- **`v0.5.0` 引擎大升级（`spark-ds41f-1221` + DirectMesh 零 SM RoCE + `AB_FFN` 重叠预填充 + 层边界抢占）：** 将全 43 层全内存常驻 `b12x` TrellisMX P8 完整变基至 TileLang `v0.1.16` + `sparknet v0.9.4`（`VLLM_DISABLE_PYNCCL=1`），开启 `AB_FFN`、`display_carveout_weights`（`+1.35 GiB/卡`）、`draft_quantization`、`ced.prefix_extend(128)` 与层边界抢占（[`RESULTS-V0.5.0.md`](results/RESULTS-V0.5.0.md)）。
- **默认零专家裁剪精度：** 全 40 层主干 + 3 层 MTP **`3.0389 bpw` 均衡 `TrellisMX K=3` + 全 43 层真实激活 Hessian Block-32/16 LDLQ**（`9/9` 未见测试集全胜：主干 **`-12.2%` / MTP `-27.5%` MSE**；相对 `1017` EXL3 均值 **`+1.14 dB`**、`L18..22` **`+5.67 dB`**），**100% 原生 FP8/BF16 注意力、Indexer、共享专家、稠密层与在线 MXFP8 `lm_head`**（默认 `SPARK_EXPERT_BUDGET=0` 完全无损，并支持零重启热切换 `p=0.95/0.90` 单 CTA CUDA 图预算内核）。
- **零同步投机加速栈（`v0.4.0–v0.4.2`）：** `b12x` P8 Gen-2 48-SM 补丁（`+8%–25.3%`）+ 在线 MXFP8 `lm_head`（每卡省 `315 MiB`、单步降 `-12.1%`）+ `aux_stream` 共享专家重叠 + **位精确 `eager_shared` 原地预填充别名**（`-20.4 ms/40L`, `-40 MiB`）+ **无损设备侧 `DeadRows` 死行跳过（`ROW_COST=0.08, c1_scale=2.8, tau=0.20`，GB10 安全矩阵 `60/60` 全过，接受率 `52.4% → 65.2%`，解码最高 `+24.6%`、`c=10` `182.4 tok/s`，[`RESULTS-V0.4.2-OPT.md`](results/RESULTS-V0.4.2-OPT.md)）** + 稀疏 `CopyDrafter=31`（**`210.7` `c=1` / `395.0 tok/s` `c=10`**）+ **零主机同步跨会话召回 & 4 级 `qhash`**（**`287.85 tok/s` `2.85×` JSON 位精确**、**`160.91 tok/s` `1.82×` Python**、**`T=0.7` 无损 27-tok 连发**，支持 `./start.sh seed-recall` / `POST /v1/recall/seed` 与 Prompt 自动索引）。
- **512K 上下文、秒级 NVMe KV 与多对集群复用：** 零依赖 `io_uring` `O_DIRECT` **64 GiB 持久化 NVMe KV 环** + `POST /v1/kv/prewarm`（**跨重启 500K 查询仅 `1.023s` = 较冷启动快 `135.4×`**），叠加 **三层多对 Spark 缓存复用**（`./start.sh router` 前缀亲和 SSE 路由 + L3 共享/对等 `SKVB` KV 拉取 + 多副本 `qhash` 同步）。
- **多模态视觉 + PyAV 视频（`ENABLE_VISION=1`）：** 在完整 **`524,288`** 上下文下实机跑通 `SLRU=64 MiB` + 离机 `--memory 8g` APIServer 生产配置（三图 `0.557s`、PyAV `libx264` 视频 `0.477s`，**`14/14` 快速质检 + `3/3` 视觉全过**）。
- **一键运维、稳态压测与 F4 工程套件：** 已通过 **`14 小时`真实生产压测（`2,580` 次请求、`12.77M` 输入 / `879K` 输出、`0` 错误/OOM/`memguard` 强杀、`74.9%` RAM APC、`76.4%` NVMe KV 命中、`69.6%` 步命中 `pos>=5`、`SLRU=64M` 将 NVMe IOPS 从 `4,459` 降至 `1,674`）** 及 **10 分钟 `c=10/12` 多模态长上下文高压压测（`129/129` 全过、`1.89M` 输入 / 均值 `14.7K`、`0` 抢占/OOM、Head 最低 `1,278 MiB`、完整三级 `autoshed` `1.0→0.95→0.90→1.0`，[`RESULTS-V0.4.1-SOAK-10M.md`](results/RESULTS-V0.4.1-SOAK-10M.md)）**。`./start.sh` 覆盖 `doctor`、`download`、`quantize`、`serve`（`--memory 112g`、`100m×3` 日志轮转、宿主机 `memguard`）、`probe`、`attach`（跨节点 `GET /v1/spark/status` 心跳聚合）、`autoshed`（滞回队列泄压守护进程）、`breakdown`、`tune`、`router`、`eval`、`bench` 与 `realworld`。

---

## `v0.6.0` vs `v0.5.0` vs `v0.4.3` 满频同机对比（`ENABLE_VISION=1`, `c <= 10`, `512K`）

```text
冷启动 211K 预填充 (满频)     │ v0.4.3 3,841 (56.5s) ████████████████████       vs  v0.5.0 6,677 (32.1s) ███████████████████████████████████    vs  v0.6.0 7,040 tok/s (29.99s!) ████████████████████████████████████████ (+83.3%)
396K 冷启动 -> 热 APC NIAH    │ 冷启 56.50s (7,003 tok/s!) ████████████████████ vs  热 RAM APC 0.985s (401.8K tok/s!) ▏ (57.4×, 99.96% 命中, PASS)
纯文本并发解码 c=10 (聚合)    │ v0.4.3 168.1 █████████████████████████████      vs  v0.5.0 181.2 ████████████████████████████████               vs  v0.6.0 206.9 tok/s (196.9–206.9) ████████████████████████████████████████ (+23.1%)
混布 c=4 解码 + 110K 预填充   │ v0.5.0 解码 11.9/路 (p50 198.8ms) █████████████ vs  v0.6.0 解码 17.7/路 (+49%!, p50 139.4ms -30%) + PF 4,750 tok/s ████████████████████████████████████████
Long-Copy (CopyFirst+CD=31)   │ c=1 260.5–298.9 tok/s █████████████████████████ │   c=10 代码编辑聚合 395.0 tok/s ████████████████████████████████████████ (97.6% 接受)
500K 跨重启 NVMe KV 恢复      │ 冷启动 138.56s ████████████████████████████████ vs  NVMe 预热 1.02s ▏ (135.4×)
零同步 qhash 召回 (T=0)       │ JSON COPY=0 101.1 tok/s ██████████████          vs  qhash 287.85 tok/s ████████████████████████████████████████ (2.85× 位精确)
```

| 实测场景（双机满频锁频，`ENABLE_VISION=1`） | `v0.4.3` (`M=4096, KV=0.80G`) | `v0.5.0` (`M=8320, KV=1.20G`) | **`v0.6.0` 默认 (`M=8320, KV=1.20G`)** | **对比 `v0.5.0` / `v0.4.3`** |
|---|---:|---:|---:|---:|
| **冷启动预填充 `14K` / `54K`**（`cached=0`） | `3,619` / `3,873 tok/s` | `5,187` / `6,550 tok/s` | **`6,242` / `6,931–6,939 tok/s`** | **`+20.3%` / `+5.8%`** (`+72.5%` / `+79%`) |
| **冷启动预填充 `106K` / `211K`**（`cached=0`） | `3,883` (`28.0s`) / `3,841` (`56.5s`) | `6,703` (`16.0s`) / `6,677` (`32.1s`) | **`7,044–7,069` (`14.9s`) / `7,040 tok/s` (`30.0s`)** | **`+5.5%` / `+5.4%`** (**`+82%` / `+83.3%`**) |
| **`396K` 冷启动 → 热 APC NIAH** | `~3,604` (`~110s`) | `6,476` (`61.2s`) → `1.06s` | **`7,003 tok/s` (`56.5s`) → `0.985s` (`401.8K`)** | **冷启 `+8.1%` · 热启破 1 秒** · `PASS` ([`quality-gates-v0.6.0.json`](results/quality-gates-v0.6.0.json)) |
| **纯文本解码 `c=1` / `c=4`**（`out=160`） | `59.2` / `111.6 聚合` | `57.4` / `113.0 聚合` | **`59.6–64.5` / `118.6–121.4 聚合`** (`p99 87.8ms`) | **`+12.4%` / `+7.4%`** |
| **纯文本并发解码 `c=8` / `c=10`**（`out=160`） | `150.9` / `168.1 聚合` (`p99 249ms`) | `175.7` / `181.2 聚合` (`p99 141ms`) | **`173.7–178.9` / `196.9–206.9 tok/s`** (`22.2–23.1/路`) | **`c=10` `+14.2%`** (**较 `v0.4.3` `+23.1%`!**) |
| **混布 `c=4` 解码 + `110K` 冷预填充**（`PF \| 单路 \| p50`） | `3,094` \| — \| `p99 406ms` | `4,370` \| `11.85` \| `198.8 ms` | **`4,628–4,750`** \| **`16.8–17.7/路`** \| **`139.4–140.8 ms`** | **预填充 `+8.7%` \| 解码 `+49%` \| p50 `-30%`** |
| **RAM KV & 396K 后剩余 UMA（Head/Worker）** | `579.2K` · `2.14 / 3.29 GiB` | `741.6K` · `3.63 / 4.87 GiB` | **`741.6K` (`1.41×`) · `3.57 / 4.58 GiB`** | **单层镜像 · `5/5` 质检全过** |

*（完整 `v0.6.2` `ExchangeLease` 位精确阶梯、优先级抢占、`<19 MiB` `kvpeer_v062` 与 `DS41QHB2` 实测见 [`results/RESULTS-V0.6.2.md`](results/RESULTS-V0.6.2.md)；`v0.6.0` Phase 0–2C 消融数据与 CUDA 13.5 vs 13.3 实测见 [`results/RESULTS-V0.6.0.md`](results/RESULTS-V0.6.0.md)；6 大典型场景可复制 `curl` 与命令见 [`docs/SPEED_SHOWCASE.md`](docs/SPEED_SHOWCASE.md)。）*

## 实测速度展示与典型示例（`v0.4.0–v0.5.0` 双机 GB10 真机实测）

| # | 真实场景展示（`v0.4.0` 双机 GB10 实测） | 真机实测指标 | 提速倍数 / 原始佐证 |
|---|---|---|---|
| 1 | **零同步 `qhash` + 跨会话召回**（`COPY=1`, `LAG=1`, 4-tok 锚点） | JSON **`287.85 tok/s`**（`28.12/步`，SHA-256 位精确）；Python **`160.91 tok/s`**；`T=0.7` **27-tok 无损连发**；冷纯文本 **`53.36 tok/s`** | JSON **`2.85×`** / Python **`1.82×`** / 冷文本 **`+5.75%`** ([`ab-cross-session-v0.4.json`](results/ab-cross-session-v0.4.json)) |
| 2 | **`CopyDrafter=31` 代码重构**（`c=1 / c=4 / c=10`） | **`210.7`**（`c=1`, `99.0%`）/ **`335.9`**（`c=4`）/ **`395.0 tok/s`**（`c=10`, `97.6%`）；3 轮实时补丁 **`161.2 tok/s`** | 较 `v0.1` **`2.33×`**；`5/5` 实时单测通过 ([`bench-1214-v0.3-c10.json`](results/bench-1214-v0.3-c10.json) · [`RESULTS-V0.3-REALWORLD.md`](results/RESULTS-V0.3-REALWORLD.md)) |
| 3 | **500K 跨重启 NVMe KV（`POST /v1/kv/prewarm`）**（`499,363` tok） | 冷加载 `138.56s`（`3,604 tok/s`）→ 预热 **`1.205s`**（`7.16 GB/s`, `99.97%` 命中）→ 查询 **`1.023s`**（`488K` 有效预填充） | 较冷启动快 **`115.0×` / `135.4×`** ([`niah-502k-v0.3-nvme-cold-restart.json`](results/niah-502k-v0.3-nvme-cold-restart.json)) |
| 4 | **多模态 `ENABLE_VISION=1` + `PyAV` 视频 + `SLRU=64M`**（`524K`） | 三图 **`0.557s`**（`130.8 tok/s`）、`role="tool"` 图文块 `0.393s`、`libx264` PyAV MP4 **`0.477s`**（`156.9 tok/s`, `79.4%` 接受率） | **`14/14` 快速质检 + `3/3` 视觉全过** ([`eval-1214-v0.4-quick.json`](results/eval-1214-v0.4-quick.json) · [`eval-realworld-v0.4-vision.json`](results/eval-realworld-v0.4-vision.json)) |
| 5 | **按需零重启 `expert_budget` 帕累托**（单 CTA `sm_121a`, `c=6`） | FULL CUDA Graph 内热切换：`p=1.00` `123.06` → `p=0.95` **`128.87`** → `p=0.90` **`133.29 tok/s`**（透传仅 `1.01 µs`） | `c=6` 提速 **`+4.7%` / `+8.3%`**、**`6/6` 质检全过**、解除后位精确 ([`ab-expert-budget-v0.4.json`](results/ab-expert-budget-v0.4.json) · [`expert-budget-kernel-v0.4-gb10.json`](results/expert-budget-kernel-v0.4-gb10.json)) |
| 6 | **三层多对 Spark 集群缓存复用**（`N` 对 × `2× Spark`） | L1 `./start.sh router`（Rendezvous 前缀亲和 + 有界溢出 + `fanout=all`）+ L2 L3/对等 `SKVB` KV + L3 多副本 `qhash` | 彻底消除 `135×` 轮询失效率（524K 跨对 200GbE `~25–45 ms` / 10GbE `~0.4s`；[`docs/MULTI_PAIR_CLUSTER.md`](docs/MULTI_PAIR_CLUSTER.md)） |

*（上述 6 大场景的完整可复制 `curl` 与命令行脚本见 [`docs/SPEED_SHOWCASE.md`](docs/SPEED_SHOWCASE.md)。）*

---

## 基线与并发压测成绩单（`43L LDLQ`，全程 `0` 错误、`0` Swap）

### 四代同场对比（`cached = 0`，对标 `1017` EXL3 基线）

| 场景（`cached=0`） | `1017` EXL3 (`TTFT / 预填充 / 单路 / 聚合`) | `v0.1` (`TTFT / 预填充 / 单路 / 聚合`) | `v0.2` (`TTFT / 预填充 / 单路 / 聚合`) | **`v0.3+ / 43L LDLQ` (`TTFT / 预填充 / 单路 / 聚合`)** | **对比 `1017`** (`TTFT / 预填充 / 聚合`) |
|---|---:|---:|---:|---:|---:|
| `c1_in512_out256` | `0.57s / 1,040 / 66.0 / 57.8` | `0.46s / 1,120 / 50.0 / 45.9` | `0.44s / 1,323 / 53.7 / 49.1` | **`0.44s / 1,245 / 58.8 / 53.4`** | **`1.29×` / `1.20×`** / `0.92×` |
| `c1_in2048_out256` | `1.24s / 1,724 / 64.4 / 49.3` | `0.89s / 2,301 / 47.1 / 40.4` | `0.98s / 2,156 / 54.5 / 45.1` | **`0.80s / 2,543 / 61.0 / 51.2`** | **`1.54×` / `1.47×` / `1.04×`** |
| `c1_in4096_out512` | `2.01s / 2,128 / 67.1 / 53.2` | `1.60s / 2,586 / 53.2 / 45.6` | `1.55s / 2,663 / 73.2 / 59.9` | **`1.48s / 2,790 / 60.8 / 51.7`** | **`1.36×` / `1.31×`** / `0.97×` |
| `c1_in16384_out256` | `8.63s / 1,964 / 56.1 / 19.4` | `5.17s / 3,179 / 53.2 / 25.6` | `5.11s / 3,225 / 68.0 / 28.9` | **`4.85s / 3,370 / 72.4 / 30.5`** | **`1.78×` / `1.72×` / `1.57×`** |
| `c4_in2048_out256` | `5.87s / 890 / 34.2 / 65.4` | `3.04s / 2,736 / 25.1 / 72.8` | `2.58s / 2,716 / 34.2 / 93.6` | **`2.66s / 3,124 / 30.3 / 88.9`** *(101.8 解码窗)* | **`2.21×` / `3.51×` / `1.36×`** |
| `c8_in2048_out256` | `15.13s / 610 / 23.2 / 59.0` | `4.54s / 2,520 / 19.9 / 109.3` | `4.59s / 2,683 / 21.7 / 117.4` | **`4.81s / 2,521 / 21.6 / 112.8`** *(127.5 解码窗)* | **`3.14×` / `4.13×` / `1.91×`** |
| `c8_in4096_out256` | `17.17s / 1,065 / 21.4 / 52.8` | `6.85s / 3,017 / 18.4 / 90.2` | `6.65s / 3,104 / 19.6 / 95.0` | **`6.94s / 3,115 / 20.1 / 96.0`** *(116.8 解码窗)* | **`2.47×` / `2.93×` / `1.82×`** |

### `c <= 10` 并发扩展、长前缀 APC（`21K` / `86K`）与 `CopyDrafter=31`（`bench-1214-v0.3-c10.json`）

| 负载场景（`err=0`） | 并发 | TTFT 中位 (s) | 有效预填充 (tok/s) | 单路解码 (tok/s) | 端到端 / 解码窗聚合 (tok/s) | MTP 接受率 (`tok/step`) |
|---|---:|---:|---:|---:|---:|---:|
| 冷启动 `5.3K`（`in=5.3K, out=256`） | `1 / 4 / 10` | `1.66 / 5.12 / 9.67` | `3,225 / 4,187 / 3,830` | `68.3 / 35.5 / 16.9` | `43.2/68.7 · 70.5/106.5 · 88.0/105.1` | `67.4%–68.7%` |
| 深度思考（`out=512`，`<think>`） | `1 / 4 / 10` | **`0.32 / 0.61 / 0.80`** | `288 / 594 / 1,143` | **`62.4 / 34.9 / 21.8`** | **`60.2/62.5 · 123.2/127.3 · 200.2/205.9`** | `62.3%–64.5%` |
| 暖前缀 APC `21.4K`（`98.9%` 命中） | `1 / 4 / 10` | **`0.42 / 0.92 / 1.42`** | **`50.9K / 93.5K / 151.7K`** | **`74.8 / 41.3 / 24.9`** | **`66.8/75.1 · 139.8/157.9 · 209.2/234.5`** | `71.9%–76.9%` |
| 暖前缀 APC `85.9K`（`99.9%` 命中） | `1 / 4 / 10` | **`0.49 / 1.52 / 4.04`** | **`174.4K / 146.1K / 112.5K`** | **`87.2 / 41.8 / 25.4`** | **`74.9/87.5 · 125.9/140.0 · 158.4/174.2`** | `69.8%–72.3%` (`5.04`) |
| **`CopyDrafter=31` 代码编辑** | `1 / 4 / 8 / 10` | **`0.53 / 1.25 / 2.03 / 2.42`** | `1.6K / 2.7K / 3.2K / 3.1K` | **`210.7 / 94.9 / 52.2 / 44.7`** | **`173/211 · 282/336 · 317/353 · 358/395`** | **`94.5%–99.0%`** (`19.65`) |

*（43 层真实 Hessian LDLQ 未见测试集 [`results/ldlq-43l-v0.3-heldout-eval.json`](results/ldlq-43l-v0.3-heldout-eval.json)：`9/9` 全胜零退化 — 主干 `-12.2%` MSE [`L39 +1.086 dB / -22.1%` MSE]，MTP `-27.5%` MSE。完整 `v0.1`–`v0.4` 内存账本、`b12x`/`expert_budget` 微基准与 GB10 避坑清单请参阅 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) 与 [`CHANGELOG.md`](CHANGELOG.md)。）*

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

**生产多模态（`ENABLE_VISION=1` + `SLRU=64M`）、F4 工程诊断套件与 F5 多对集群路由：**

```bash
# 多模态 524K 生产启动（保守 0-ULP 默认：priority 优先级调度、16 档 [1..60] CUDA 图、OMP=1、memguard=1280 MiB）
ENABLE_VISION=1 ./start.sh serve

# 双机真机认证的 v0.6.2 Arm G 满血生产预设（7,240–7,320 tok/s 100/100 位精确 BandedSP+PrepackSP + 双窗口 CopyDrafter）
ENABLE_VISION=1 SPARK_TRELLISMX_BANDED_SP=1 SPARK_TRELLISMX_PREPACK_SP=1 \
  SPARK_COPY_FIRST_PARTIAL=1 SPARK_COPY_DRAFTER_DUAL_WINDOW=1 SPARK_SCHEDULER_POLICY=priority \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,garbage_collection_threshold:0.5 ./start.sh serve

# 低延迟混布预设（将 c=4 解码 + 110K 预填充下的解码 p99 ITL 压至 183.3 ms，空闲 UMA 4.66/5.49 GiB）
ENABLE_VISION=1 KV_CACHE_GIB=0.80 MAX_NUM_BATCHED_TOKENS=4224 LONG_PREFILL_TOKEN_THRESHOLD=4096 \
  SPARK_TRELLISMX_AB_FFN=0 ./start.sh serve

./start.sh probe                 # 无 GPU 静态预检（16 个钩子模块 / 23 个运行时钩子、6 个底层库与引擎 AST）
./start.sh attach                # 实时查询钩子挂载状态（GET /v1/spark/status 或 SPARK_ATTACH_DIR）
./start.sh seed-recall --paths . # 将热仓库文件、工具 schema 或问答对注入 DS41QHB2 二进制召回库
./start.sh breakdown <traces>    # 多卡 PyTorch Chrome trace 解码步耗时与 RoCE 通信偏斜分析
./start.sh tune --mode plan      # 业务 JSONL 负载自动化消融调优（plan|run|report|auto -> best.env）
./start.sh router                # Layer 1 多对 Spark 前缀亲和 + 有界负载 SSE 路由（配合 scripts/kvpeer_v062.py 与 api_gateway_v062.py）
./start.sh autoshed              # 滞回队列泄压 expert_budget 守护进程（空闲保持完全无损）
DRY_RUN=1 ./start.sh serve && bash scripts/ci-validate.sh   # 在 macOS/Linux 上无 GPU 离线校验
```

---

## 核心配置项（`.env.example`）

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `PROFILE` | `ram-3.04bpw` | `ram-3.04bpw`（40L 均衡 TrellisMX + 3L DSpark，`M=8320, LPTT=8192, KV=1.20G`）\| `ram-3.14bpw` \| `native-4.25bpw` |
| `ENABLE_DIRECT_MESH` / `SPARK_TRELLISMX_AB_FFN` | `1` / `1` | `sparknet v0.9.4` 零 SM DirectMesh RoCE（`VLLM_DISABLE_PYNCCL=1`）+ `AB_FFN` 半批重叠预填充 |
| `SPARK_TRELLISMX_DIRECT_ROCE` / `BANDED_SP` / `PREPACK_SP` | `1` / `0` / `0` | **`v0.6.2`：** 零拷贝 P8 → DirectMesh PDL（0-ULP）；按需开启 `ExchangeLease` 10 分带 SP + 解耦寄存器预打包（认证 Arm G 设 `1`/`1` 达 `7,240–7,320 tok/s`、`100/100` 位精确） |
| `SPARK_DYNAMIC_MIXED_PREFILL` / `SHORT_INDEXER_SKIP` / `COPY_FIRST` | `1` / `1` / `1` | **`v0.6.2`：** 两级动态混布分块 `8192/4096/2048`（混布解码 `+40.1%`、p95 `-35%`）、短上下文索引跳过、CopyFirst 及按需 `PARTIAL` 与双窗口 `COPY_DRAFTER_DUAL_WINDOW`（`[0..16,384)` 首部窗口） |
| `SPARK_SCHEDULER_POLICY` / `PRIORITY_AGING_S` / `UMA_ADMISSION_FLOOR_MIB` | `priority` / `30` / `1536` | **`v0.6.2`：** 原生 `-10/0/+5/+10` 整数优先级抢占 + RAM 前缀盲区修复（热 `87K` TTFT `-64.8%`）+ UMA 准入水位保护 + `OMP_NUM_THREADS=1` |
| `ADAPTIVE_VERIFICATION_ROW_COST` / `C1_SCALE` | `0.08` / `1.09375` | **`v0.6.0`：** GB10 Phase-0 帕累托最优标定（`c=10` `206.9 tok/s`，`c=1` `+12.4%`，完全无损）+ 16 档 `[1..60]` CUDA 图 |
| `SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS` / `ENABLE_PREFILL_LAYER_SEGMENTS` | `1` / `1` | 每卡回收 `+1.35 GiB` 显示预留 UMA + 每 2 层预填充抢占（`[2..38]`，含 Layer-20 `_PausedCandidateSnapshot` 位精确快照） |
| `ENABLE_VISION` / `SPARK_ENGRAM_SLRU_BUDGET_MIB` | `0` / `128`（视觉 `64`） | `1` = 原生 ViT + PyAV 视频（`v0.5.0` 下满 `524K` & `KV=1.20G` 全通 `3/3`）；纯文本默认 `128 MiB` |
| `KV_NVME_ENABLE` / `KV_NVME_SPEC_NAME` | `1` / `TrellisMXNVMeOffloadingSpec` | 零依赖 `io_uring` `O_DIRECT` 持久化 NVMe 500K KV 环（调度器 `(job_id, generation, op_id)` 世代围栏 + `POST /v1/kv/prewarm`） |
| `SPARK_CROSS_SESSION_COPY` / `QHASH` / `NONGREEDY` | `0` / `1` / `1` | 零主机同步跨会话召回 + `DS41QHB2` `0 ms` 卡顿二进制快照 + 无损非贪心（默认 `0` 多租户隔离；单租户设 `1` 解锁 `2.85×` 提速） |
| `SPARK_EXPERT_BUDGET` / `P` / `CTRL` | `0` / `0.95` / `""` | 按需单 CTA `sm_121a` 批热点专家预算（默认 `0` 100% 无损；挂载 `CTRL` 支持 CUDA 图内零重启热切） |
| `COPY_DRAFTS_MAX_DRAFTS` / `B12X_P8_UNIFORM_GEN2` | `31` / `1` | 稀疏 `CopyDrafter=31`（`210.7`/`395.0 tok/s`）+ Gen-2 48-SM P8（`+8%–25.3%`；保持 `FC1_PREFILL_CTAS_PER_SM=1`） |
| `SPARK_LM_HEAD_FP8` / `OVERLAP_SHARED` / `FUSED_SP_DEQUANT` | `0` / `1` / `1` | **默认 `0` 严格 0-ULP BF16 `lm_head`**（设 `auto`/`carveout_mxfp8` 按需省 `-315 MiB/卡`）+ `aux_stream` 重叠 + SP 单趟反量化 |
| `SPARK_KV_SHARED_DIR` / `SPARK_KV_PEER_URLS` / `ROUTER_BACKENDS` | `""` / `""` / `""` | F5 三层多对缓存复用：L3 共享 KV、`<19 MiB` `mmap` `scripts/kvpeer_v062.py`（`150 ms` 探测上限）与 `./start.sh router` / `api_gateway_v062.py` |
| `APISERVER_MODE` / `APISERVER_MEMORY_LIMIT` | `colocated` / `8g` | `offnode` 将 CPU `APIServer`（`--memory 8g`）移至第 3 台宿主机（Head 省 `+1.57 GiB`）；`TRANSPORT_MODE=tcp-ring` 为 L3 回退 |
| `DOCKER_MEMORY_LIMIT` / `MEMGUARD_MIN_AVAIL_MIB` | `112g` / `1280` | 容器硬上限 + 零 fork `/proc/meminfo` 看门狗（`0.25s` 轮询、`1280 MiB` 安全线），防止 GB10 CUDA `nvmap` 绕过 cgroup 卡死 |

---

## 仓库目录结构

```text
start.sh, .env.example          单入口 TP=2 与多对集群运维 CLI（三档位、memguard、F4/F5、DRY_RUN=1）
docs/ARCHITECTURE.md            量化选型研究、GB10 UMA 账本、b12x/NVMe/expert_budget 微基准与避坑清单
docs/SPEED_SHOWCASE.md          v0.4.0 真机速度可视化展示与 6 大可复制端到端示例
docs/MULTI_PAIR_CLUSTER.md      多对 2× Spark 集群三层缓存复用架构、跨对传输物理与路由部署指南
CHANGELOG.md                    v0.1.0 -> v0.6.2 真机迭代记录与 14 小时生产稳态压测总结
csrc/                           sm_121a CUDA 与 C++17 io_uring/mmap 内核（expert_budget_kernel、NVMe KV、Engram SLRU、b12x Gen-2 等）
patches/                        -1214 分词补丁 + v061_upstream 同步 + 23 项 vLLM/spark-ds41f/b12x 运行时钩子
tools/                          ring_download.py、collect_hessians.py、quantize_trellismx.py、pack_expert_store.py
scripts/                        benchmark_1214.py、eval_realworld_scenarios.py、spark_probe.py、step_breakdown.py、
                                spark_tune.py、prefix_router.py、api_gateway_v062.py、kvpeer_v062.py、expert_budget_autoshed.py、ci-validate.sh
evals/, tests/, results/        质量/NIAH/DSML 验收、离线与 GPU 单测、全部真机 JSON/MD 原始数据
docker/Dockerfile.v062          基于 :v0.6.0 的双层 BuildKit 生产镜像（ExchangeLease BandedSP/PrepackSP、优先级抢占、kvpeer、DS41QHB2）
```

## 开源许可与致谢

运维脚本、`csrc/trellismx_viterbi.{h,cu,cpp}` 与文档采用 **MIT 协议**（[`LICENSE`](LICENSE)）；`csrc/` 下定制 `sm_121a` 内核（`SPDX-License-Identifier: Apache-2.0`）及 `patches/`、`docker/` 引擎补丁采用 **Apache-2.0 协议**。完整上游致谢（`local-inference-lab/flashinfer` (`b12x`)、`christopherowen/spark-ds41f` & `sparknet`、MiaAI-Lab、Keys (`drowzeys`)、vLLM、TileLang、ExLlamaV3、SGLang、DeepSeek-AI）见 [`CREDITS.md`](CREDITS.md)。
