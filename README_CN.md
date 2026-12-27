<h1 align="center">DeepSeek-V4.1-Flash-1214 · 双机 NVIDIA DGX Spark（GB10 / SM121a · TP=2）</h1>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
  <br><br>
  <img src="https://img.shields.io/badge/Release-v0.8.0%20%2B%2043L%20LDLQ-0A66C2?style=for-the-badge" alt="v0.8.0 + 43L LDLQ" />
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20NVIDIA%20DGX%20Spark%20(GB10%20%2F%20SM121a)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="2x NVIDIA DGX Spark GB10 SM121a" />
  <img src="https://img.shields.io/badge/Prefill-7%2C368%E2%80%937%2C426%20tok%2Fs%20(%2B92%25)-D9534F?style=for-the-badge" alt="7,368-7,426 tok/s Prefill (+92%)" />
  <img src="https://img.shields.io/badge/Decode%208K%20c%3D10-420.4%20tok%2Fs%20(%2B22.2%25%20%E6%97%A0%E6%8D%9F)-8A2BE2?style=for-the-badge" alt="420.4 tok/s 8K c=10 Decode" />
  <img src="https://img.shields.io/badge/Multimodal-512K%20%2B%20Vision%20%2B%20PyAV%20Video-2F6F4E?style=for-the-badge" alt="512K + Vision + PyAV Video" />
</p>

在 **两台 NVIDIA DGX Spark**（GB10 `sm_121a`，双机 2 × 121.69 GiB 可用统一内存，双轨 200GbE ConnectX-7 RoCEv2 或路由 TCP-Ring，`TP=2`）上全内存常驻部署 **`deepseek-ai/DeepSeek-V4.1-Flash-1214`**（总参 763.2B：552B MoE CED + 196.6B Engram + 14.2B DSpark MTP + 原生 ViT/Aligner），并支持通过 **三层多对 Spark 缓存复用架构** 横向扩展至 **`N` 对集群**，提供完整 **512K 上下文** 与 **文本 + 多图 + PyAV 视频** OpenAI 兼容 API。

- **`v0.8.0`（`+ v0.7.1`）32 头统一 `SMLA32` + `.cs` 流式写回 `FC2_CS` + 48-CTA L2 环 `INDEX_STRIP_V2` + 持久化协同 `MHC_PERSIST`（`8K c=10` `420.4 tok/s` `+22.2%` / 双机空闲 UMA `+951 / +466 MiB` / `780.6 MiB/s` `2.0×` `kvpeer_v080` / P0 `#528` `SLRU=1` `10/10` `0.000000` 位精确）：** 双机锁频真机 `13/13` 质检门全绿认证的 4 层 `:v0.8.0` 镜像（`docker/Dockerfile.v080`，`sha256:89944176`，`30` 项运行时钩子 `on=22, idle=9, off=0, fallbacks=0`，100% Prompt 无关 & 0-ULP 无损，[`RESULTS-V0.8.0.md`](results/RESULTS-V0.8.0.md)）：
  - **P0 `#528` `264-v1` 压缩 Engram Scale 位精确恢复（`SPARK_ENGRAM_SLRU=1` `10/10` `0.000000`）与 `+951 / +466 MiB` 双机 UMA 净回收：** 在 `ds41_engram_cache_create_v2` 每个 SLRU 槽位中完整保存并恢复 `96 B` UE8M0 缩放因子（`PLE_SLRU_PACKED_SCALES_V080` + `SPARK_V071_SLRU_EXACT_BUDGET=1`），开启 `SPARK_ENGRAM_SLRU=1` 后 `aba10` **`10/10` `0.000000` 位精确**对齐 `SLRU=0` 且 `parity_100` **`100/100` `0.000000` 零差异**；`SPARK_V080_INDEX_STRIP_V2=1`（48-CTA 协同 L2 环分条打分 + 128T 基数选择 + L20 候选块分数直存零重算，`L20 6/6 exact 0.0`）将空闲 UMA 推高 **`+950.7 / +465.5 MiB`（压测前 `4,001 / 5,107 MiB`、压测后 `3,704 / 4,792 MiB` = `1,536 MiB` 安全线的 `2.4×–3.1×`）**，同时保持 **`7,255–7,368 tok/s`** 冷预填充（`K3 FC2_CS=1` 单项峰值 **`7,422 / 7,426 tok/s`** @ `109K / 180K`）与 **`324.8K` NIAH 冷启 `45.00 s`（`7,218 tok/s`）→ 热 RAM APC `0.874 s`（`371,606 tok/s`，`99.95%` 命中）**！
  - **`8K c=10` `420.4 tok/s`（`+22.2%`）与 `100K c=10` `338.3 tok/s`（`+10.3%`）无损解码突破 + `135.0 ms` 混布极限平滑 ITL：** 联合 `SPARK_V080_SMLA32=1`（消除 `M=7..19` 双倍 KV 反量化 16H `extend_compact` 的 32 头统一稀疏 MLA）、`SPARK_V080_FC2_CS=1`（避免 24 MiB L2 污染的 `.cs` 流式 MoE FC2 写回）与 `SPARK_V080_MHC_PERSIST=1`，在锁频 `2418 MHz` 同机对比 `v0.7.0` 全线提速（`8K` `c=1` **`86.3 tok/s` `+6.2%`** `49.7 ms`、`c=4` **`234.3 tok/s` `+6.4%`**、`c=8` **`350.9 tok/s` `+10.9%`** `85.9 ms` 单步 `-10.2%`、**`c=10` `420.4 tok/s` `+22.2%`** `95.8 ms` 单步 `-10.0%`；`100K` `c=4` **`214.3 tok/s` `+12.0%`**、`c=10` **`338.3 tok/s` `+10.3%`**），并将 `c=4 + 110K` 混布解码尾延迟压平至 **`ITL p50/p95/p99/max = 109.5/125.3/129.6/135.0 ms`**。
  - **结构化 `COPY_V3` + `RECALL_SLRU`（`+18.3%`）、防饥饿 `PRIORITY_FAIRNESS`、`780.6 MiB/s`（`2.0×`）`kvpeer_v080` 与三级 `NVME_QOS`：** `SPARK_V080_COPY_V3=1` + `SPARK_V080_RECALL_SLRU=1`（默认 `SPARK_RECALL_SINGLE_TENANT=0` 强认证租户隔离）将 `copy_v3` 提至 **`240.0 tok/s`（`+18.3%`，单项 `241.0`，`Y=21.39`）** 及 `Long-Copy` **`274.5 tok/s`**；`SPARK_V071_PRIORITY_FAIRNESS=1` 使 `priority_flood` 从 Arm 0 失败跃升为 **`5/5` 抢占全通**（`0 ms` 零间隔 `-10` 洪泛下前台 `fg <= 1.00 s`、`<5%` 控制流最高 `0.311 s`）；`scripts/kvpeer_v080.py`（`SPARK_V080_KVPEER_V2=1`, `SPARK_V080_NVME_QOS=1`）在 `--memory 64m` 下以 **`24.45 MiB` `RssAnon`** 实现 4 并发条带 ARM64 `crc32c` **`780.6 MiB/s`（`v0.7.0` 的 `2.00×`）** 流式传输，并支持 `QD 16 → 2 → 16` 三级 NVMe 写节流与死进程租约自动回收（`SPARK_V071_PREFIX_ROUTER=1` + `SPARK_V071_UMA_TIER_GUARD=1` 全通）。

- **`v0.7.0` DirectMesh `WQA_MESH`（单步延迟 `-6.6%..-10.0%` / `8K c=10` `343.9 tok/s`）+ `P0-Bubble` 零气泡（`7,364 tok/s` `100/100` `0.000000`）+ 可缓存 `MTP_FRM`（`+540 MiB/卡`）+ 全 `524K` `CopyDrafter` + `391.3 MiB/s` C++ 流式 `kvpeer_v070`：** 双机锁频真机认证的 3 层 `:v0.7.0` 镜像（`docker/Dockerfile.v070`，`sha256:4e013212`，`27` 项运行时钩子 `on=21, idle=7, off=0, fallbacks=0`，[`RESULTS-V0.7.0.md`](results/RESULTS-V0.7.0.md)）：
  - **DirectMesh `fused_wqa_wkv` 解码（`SPARK_V070_WQA_MESH=1`）与 `P0-Bubble` 消除（`L2_ONCE=1`, `PREFILL_POOL=1`, `COPY_ELISION=1`, `RP2_HIST=1`, `OUTPUT_SLICE=1`）：** 预冻结双阶段 `fused_wqa_wkv` 在全 43 层实现 `0` 回退融合通信，将 `8K` 解码单步耗时直降 **`-3.7 至 -8.6 ms/步`（`-6.6%..-10.0%`）**（`c=1` **`51.42 ms`**、`c=2` **`135.2 tok/s`** 单步 `-10.0%`、`c=4` **`220.2 tok/s` `+10.0%`**、`c=8` **`316.5 tok/s`**、`c=10` **`343.9 tok/s` `+6.7%`** 单步 `-7.5%`；`bench_v05` 纯文本 `c=8` **`+9.1%`** `155.2 → 169.25 tok/s`、`p99 131.3 → 118.5 ms`；`100K` `c=1` **`51.88 ms`** / `c=10` **`306.6 tok/s`**）；配合跨度感知无重叠 `DirectMesh` 交换/AG 环形租约与每上下文单次持久化 L2，冷预填充达 **`6,371`（`13K`，较 `:v0.6.1` `+19.4%`）→ `7,247`（`52K`）→ `7,364`（`104K`，`+14.1%`）→ `7,337`（`208K`）→ `7,238`（`368K`）→ `7,144 tok/s`（`473K`）**，`c=4` + `107K` 混布预填充达 **`4,883 tok/s`（`+15.7%`）+ 并发解码 `23.12 tok/s/路`（较 `:v0.6.1` `+48.7%`、`p95 126.5 ms` `-38.7%`）**，100 题贪心对比 **`0` 差异（`max_lp0_diff = 0.000000`）** 且 Layer-20 穿插压测 **`6/6` 完全一致**！
  - **可缓存 `DISPLAY_FRM` MTP 显存回收（`+540 MiB/卡`）、Engram TP=2 精准缩容（`+59.4 MiB/卡`）与按需 `-573 MiB/卡` UMA-Saver：** 将 `mtp.0..2` `w2_trellis` 迁入闲置 `DISPLAY_FRM`（`SPARK_V070_MTP_FRM=1` + 必配 **`SPARK_V070_MTP_FRM_CACHEABLE=1`**，总计 `1,889.3 MiB/卡` 7 个缓冲区、`0` 孤儿句柄，消除 `CACHEABLE=0` 的 `-13.6%` 非缓存惩罚并反超基线 `+2.3%..+13.1%`）+ `ENGRAM_RIGHTSIZE=1`（`PAR_QD=64`）；并提供真机认证的按需 UMA 节流模式 `SPARK_V070_INDEX_STRIP=1`（省 `-184 MiB/卡`、`501K` Worker 余量 `+930 MiB`）与 `SPARK_V070_FC2_STRIP=1`（省 `-389 MiB/卡`）。
  - **全 `524K` `CopyDrafter`、`391.3 MiB/s` 流式 `kvpeer_v070.py`、多模态优先级淘汰修复与 `1,931+` 请求真实生产回放验收：** `SPARK_V070_COPY_524K=1` 将 `80.5K` 中段拷贝提速 **`+3.1%`（`272.65 tok/s`、`A_ver 99.43%`）** 并在 `147.8K` 上下文回溯 `100K` 处保持 **`273.23 tok/s`（`Y=27.78`）**；`kvpeer_v070.py` 流式传输 256 键 `SKVB` `/fetch-batch` 达 **`391.3 MiB/s`**（`--memory 64m` 下 **`RssAnon = 20.45 MiB`**、`0` OOM）；修复上游 `vLLM` 在 `PRIORITY` 调度叠加多模态视觉编码器缓存淘汰时的 `UnboundLocalError` 及 3 项抢占边界缺陷（`scheduler.py` / `mixin.py`），并全通 **6 阶段真实生产多轮流量回放（36 个真实会话 `118/118` 轮最高 `238.9K` 上下文、44 张真实图片、`600 s` `c=10` 优先级满载压测、28 次 TCP `RST` 流中断零 KV 泄漏、全程 `1,931+` 请求 `0` NaN/`0` 报错、最低空闲 UMA `1,606.4 / 3,253.6 MiB`）**（[`bench-v0.7.0-final.json`](results/bench-v0.7.0-final.json)、[`quality-gates-v0.7.0.json`](results/quality-gates-v0.7.0.json)）。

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

*（完整 `v0.7.0` 14 项特性晋升表、`WQA_MESH=1` `8K`/`100K` 解码、`COPY_524K=1` `148K` 中段拷贝与 `391.3 MiB/s` `kvpeer_v070` 实测见 [`results/RESULTS-V0.7.0.md`](results/RESULTS-V0.7.0.md)；`v0.6.2` `ExchangeLease` 位精确阶梯、优先级抢占、`<19 MiB` `kvpeer_v062` 与 `DS41QHB2` 实测见 [`results/RESULTS-V0.6.2.md`](results/RESULTS-V0.6.2.md)；`v0.6.0` Phase 0–2C 消融数据见 [`results/RESULTS-V0.6.0.md`](results/RESULTS-V0.6.0.md)；6 大典型场景可复制 `curl` 与命令见 [`docs/SPEED_SHOWCASE.md`](docs/SPEED_SHOWCASE.md)。）*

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
# 多模态 524K 生产启动（保守 0-ULP 默认：priority 优先级调度、16 档 [1..60] CUDA 图、OMP=1、memguard/准入线=1536 MiB）
ENABLE_VISION=1 ./start.sh serve

# 双机真机 13/13 全绿认证的 v0.8.0 Winning 满血生产预设（8K c=10 420.4 tok/s +22.2% + 7,368 tok/s 预填充 + +951/+466 MiB UMA + 780.6 MiB/s kvpeer_v080；详见 results/RESULTS-V0.8.0.md）
IMAGE=deepseek-v41-1214-spark:v0.8.0 ENABLE_VISION=1 SPARK_ENGRAM_SLRU=1 \
  SPARK_TRELLISMX_BANDED_SP=1 SPARK_TRELLISMX_PREPACK_SP=1 \
  SPARK_COPY_FIRST_PARTIAL=1 SPARK_COPY_DRAFTER_DUAL_WINDOW=1 SPARK_SCHEDULER_POLICY=priority \
  MEMGUARD_MIN_AVAIL_MIB=1536 SPARK_UMA_ADMISSION_FLOOR_MIB=1536 \
  SPARK_V070_L2_ONCE=1 SPARK_V070_L2_PERSIST_MB=12 SPARK_V070_PREFILL_POOL=1 SPARK_V070_COPY_ELISION=1 \
  SPARK_V070_MTP_FRM=1 SPARK_V070_MTP_FRM_CACHEABLE=1 \
  SPARK_V070_ENGRAM_RIGHTSIZE=1 SPARK_V070_ENGRAM_PAR_QD=64 \
  SPARK_V070_OUTPUT_SLICE=1 SPARK_V070_RP2_HIST=1 \
  SPARK_V070_WQA_MESH=1 SPARK_V070_COPY_524K=1 SPARK_V070_KVPEER_STREAM=1 \
  SPARK_V071_EAGER_DIAG=1 SPARK_V071_PREFIX_ROUTER=1 SPARK_V071_SLRU_EXACT_BUDGET=1 \
  SPARK_V071_UMA_TIER_GUARD=1 SPARK_V071_PRIORITY_FAIRNESS=1 \
  SPARK_V080_MHC_PERSIST=1 SPARK_V080_INDEX_STRIP_V2=1 SPARK_V080_FC2_CS=1 SPARK_V080_SMLA32=1 \
  SPARK_V080_COPY_V3=1 SPARK_V080_RECALL_SLRU=1 SPARK_V080_KVPEER_V2=1 SPARK_V080_NVME_QOS=1 \
  SPARK_RECALL_SINGLE_TENANT=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,garbage_collection_threshold:0.5 ./start.sh serve

# 高余量 UMA-Saver 变体（通过 FC2_STRIP + INDEX_STRIP 每卡额外释放 +389..+573 MiB 空闲 UMA，建议配对 SPARK_UMA_ADMISSION_FLOOR_MIB=2048）
#   追加: SPARK_V070_INDEX_STRIP=1 SPARK_V070_FC2_STRIP=1 SPARK_UMA_ADMISSION_FLOOR_MIB=2048

# 低延迟混布预设（将 c=4 解码 + 110K 预填充下的解码 p99 ITL 压至 183.3 ms，空闲 UMA 4.66/5.49 GiB）
ENABLE_VISION=1 KV_CACHE_GIB=0.80 MAX_NUM_BATCHED_TOKENS=4224 LONG_PREFILL_TOKEN_THRESHOLD=4096 \
  SPARK_TRELLISMX_AB_FFN=0 ./start.sh serve

./start.sh probe                 # 无 GPU 静态预检（27 个运行时钩子、底层动态库与上游引擎 AST）
./start.sh attach                # 实时查询钩子挂载状态（GET /v1/spark/status 或 SPARK_ATTACH_DIR）
./start.sh seed-recall --paths . # 将热仓库文件、工具 schema 或问答对注入 DS41QHB2 二进制召回库
./start.sh breakdown <traces>    # 多卡 PyTorch Chrome trace 解码步耗时与 RoCE 通信偏斜分析
./start.sh tune --mode plan      # 业务 JSONL 负载自动化消融调优（plan|run|report|auto -> best.env）
./start.sh router                # Layer 1 多对 Spark 前缀亲和 + 有界负载 SSE 路由（配合 scripts/kvpeer_v070.py 与 api_gateway_v062.py）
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
| `SPARK_SCHEDULER_POLICY` / `PRIORITY_AGING_S` / `UMA_ADMISSION_FLOOR_MIB` | `priority` / `30` / `1536` | **`v0.7.0`：** 原生 `-10/0/+5/+10` 整数优先级抢占 + RAM 前缀盲区修复 + 分配感知 UMA 准入保护（Max-Speed 默认 `1536`；开启 `FC2_STRIP`/`INDEX_STRIP` 时设 `2048`）+ `OMP_NUM_THREADS=1` |
| `SPARK_V070_WQA_MESH` / `L2_ONCE` / `PREFILL_POOL` / `COPY_ELISION` | `0`（`v0.7.0` 预设设 `1`） | **`v0.7.0`：** DirectMesh `fused_wqa_wkv` 解码（单步 `-6.6%..-10.0%`、`8K c=10` `343.9 tok/s`）+ 单次持久化 L2 + 预填充池复用 + 跨度感知 `DirectMesh` 零拷贝租约（`7,364 tok/s`, `100/100 0.000000`） |
| `SPARK_V070_MTP_FRM` / `MTP_FRM_CACHEABLE` / `ENGRAM_RIGHTSIZE` | `0` / `0` / `0`（预设 `1`/`1`/`1`） | **`v0.7.0`：** `+540 MiB/卡` 可缓存 `DISPLAY_FRM` MTP 回收（**`MTP_FRM=1` 必须同时配对 `MTP_FRM_CACHEABLE=1`**）+ `+59.4 MiB/卡` Engram 缩容（`ENGRAM_PAR_QD=64`）；按需 `INDEX_STRIP`（`-184 MiB`）与 `FC2_STRIP`（`-389 MiB`） |
| `SPARK_V070_COPY_524K` / `KVPEER_STREAM` / `RP2_HIST` / `OUTPUT_SLICE` | `0`（`v0.7.0+` 预设设 `1`） | **`v0.7.0`：** 全 `524K` 18 位双步长 `CopyDrafter`（`100K` 回溯 `273.2 tok/s`）、`391.3 MiB/s` C++ 流式 `kvpeer_v070.py`（`20.45 MiB` `RssAnon`）、O(1) RP2 直方图与活跃行 `AsyncOutput` 切片 |
| `SPARK_V071_PRIORITY_FAIRNESS` / `PREFIX_ROUTER` / `UMA_TIER_GUARD` / `SLRU_EXACT_BUDGET` / `EAGER_DIAG` | `0`（`v0.8.0` 预设设 `1`） | **`v0.7.1` Wave 1（`5/5` 全部晋升）：** 零饥饿 `-10/0/+10` 优先级公平调度（`0 ms` 洪泛下前台 `fg <= 1.00 s`）、LPM TTFT 最小化 + 双节点 UMA 健康路由、事务级 UMA 扩容守卫与精确 SLRU 内存账本 |
| `SPARK_V080_SMLA32` / `FC2_CS` / `INDEX_STRIP_V2` / `MHC_PERSIST` | `0`（`v0.8.0` 预设设 `1`） | **`v0.8.0` Wave 2 内核：** 32 头统一稀疏 MLA + `.cs` 流式 MoE FC2 + 48-CTA L2 环 Indexer v2 + 持久化 `mhc`（**`8K c=10` `420.4 tok/s` `+22.2%`、`100K c=10` `338.3 tok/s` `+10.3%`、空闲 UMA `+951/+466 MiB`**，[`RESULTS-V0.8.0.md`](results/RESULTS-V0.8.0.md)） |
| `SPARK_V080_COPY_V3` / `RECALL_SLRU` / `KVPEER_V2` / `NVME_QOS` / `SPARK_RECALL_SINGLE_TENANT` | `0`（预设 `1`/`1`/`1`/`1`/`0`） | **`v0.8.0` Wave 2 投机与存储：** 结构化 `CopyDrafter` v3 + 双段 SLRU 召回（`+18.3%`，默认 `SINGLE_TENANT=0` 强认证多租户隔离）、**`780.6 MiB/s`（`2.0×`）** 4 条带 ARM64 `crc32c` `kvpeer_v080.py`（`24.45 MiB` `RssAnon`）、`QD 16→2→16` 三级 NVMe QoS |
| `ADAPTIVE_VERIFICATION_ROW_COST` / `C1_SCALE` | `0.08` / `1.09375` | **`v0.6.0`：** GB10 Phase-0 帕累托最优标定（`c=10` `206.9 tok/s`，`c=1` `+12.4%`，完全无损）+ 16 档 `[1..60]` CUDA 图 |
| `SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS` / `ENABLE_PREFILL_LAYER_SEGMENTS` | `1` / `1` | 每卡回收 `+1.35 GiB` 显示预留 UMA + 每 2 层预填充抢占（`[2..38]`，含 Layer-20 `_PausedCandidateSnapshot` 位精确快照） |
| `ENABLE_VISION` / `SPARK_ENGRAM_SLRU_BUDGET_MIB` | `0` / `128`（视觉 `64`） | `1` = 原生 ViT + PyAV 视频（`v0.5.0` 下满 `524K` & `KV=1.20G` 全通 `3/3`）；纯文本默认 `128 MiB` |
| `KV_NVME_ENABLE` / `KV_NVME_SPEC_NAME` | `1` / `TrellisMXNVMeOffloadingSpec` | 零依赖 `io_uring` `O_DIRECT` 持久化 NVMe 500K KV 环（调度器 `(job_id, generation, op_id)` 世代围栏 + `POST /v1/kv/prewarm`） |
| `SPARK_CROSS_SESSION_COPY` / `QHASH` / `NONGREEDY` | `0` / `1` / `1` | 零主机同步跨会话召回 + `DS41QHB2` `0 ms` 卡顿二进制快照 + 无损非贪心（默认 `0` 多租户隔离；单租户设 `1` 解锁 `2.85×` 提速） |
| `SPARK_EXPERT_BUDGET` / `P` / `CTRL` | `0` / `0.95` / `""` | 按需单 CTA `sm_121a` 批热点专家预算（默认 `0` 100% 无损；挂载 `CTRL` 支持 CUDA 图内零重启热切） |
| `COPY_DRAFTS_MAX_DRAFTS` / `B12X_P8_UNIFORM_GEN2` | `31` / `1` | 稀疏 `CopyDrafter=31`（`210.7`/`395.0 tok/s`）+ Gen-2 48-SM P8（`+8%–25.3%`；保持 `FC1_PREFILL_CTAS_PER_SM=1`） |
| `SPARK_LM_HEAD_FP8` / `OVERLAP_SHARED` / `FUSED_SP_DEQUANT` | `0` / `1` / `1` | **默认 `0` 严格 0-ULP BF16 `lm_head`**（设 `auto`/`carveout_mxfp8` 按需省 `-315 MiB/卡`）+ `aux_stream` 重叠 + SP 单趟反量化 |
| `SPARK_KV_SHARED_DIR` / `SPARK_KV_PEER_URLS` / `ROUTER_BACKENDS` | `""` / `""` / `""` | F5 三层多对缓存复用：L3 共享 KV、`391.3 MiB/s` C++ 流式 `scripts/kvpeer_v070.py`（`20.45 MiB` `RssAnon`、`150 ms` 探测上限）与 `./start.sh router` / `api_gateway_v062.py` |
| `APISERVER_MODE` / `APISERVER_MEMORY_LIMIT` | `colocated` / `8g` | `offnode` 将 CPU `APIServer`（`--memory 8g`）移至第 3 台宿主机（Head 省 `+1.57 GiB`）；`TRANSPORT_MODE=tcp-ring` 为 L3 回退 |
| `DOCKER_MEMORY_LIMIT` / `MEMGUARD_MIN_AVAIL_MIB` | `112g` / `1536` | 容器硬上限 + 零 fork `/proc/meminfo` 看门狗（`0.25s` 轮询、`1536 MiB` 安全线），防止 GB10 CUDA `nvmap` 绕过 cgroup 卡死 |

---

## 仓库目录结构

```text
start.sh, .env.example          单入口 TP=2 与多对集群运维 CLI（三档位、memguard、F4/F5、DRY_RUN=1）
docs/ARCHITECTURE.md            量化选型研究、GB10 UMA 账本、b12x/NVMe/expert_budget 微基准与避坑清单
docs/SPEED_SHOWCASE.md          v0.4.0 真机速度可视化展示与 6 大可复制端到端示例
docs/MULTI_PAIR_CLUSTER.md      多对 2× Spark 集群三层缓存复用架构、跨对传输物理与路由部署指南
CHANGELOG.md                    v0.1.0 -> v0.7.0 真机迭代记录与 14 小时生产稳态压测总结
csrc/                           sm_121a CUDA 与 C++17 io_uring/mmap 内核（expert_budget_kernel、NVMe KV、Engram SLRU、b12x Gen-2 等）
patches/                        -1214 分词补丁 + v061/v070_upstream 覆盖层 + 27 项 vLLM/spark-ds41f/b12x 运行时钩子
tools/                          ring_download.py、collect_hessians.py、quantize_trellismx.py、pack_expert_store.py
scripts/                        benchmark_1214.py、eval_realworld_scenarios.py、spark_probe.py、step_breakdown.py、
                                spark_tune.py、prefix_router.py、api_gateway_v062.py、kvpeer_v062.py、kvpeer_v070.py、expert_budget_autoshed.py、ci-validate.sh
evals/, tests/, results/        质量/NIAH/DSML 验收、离线与 GPU 单测、全部真机 JSON/MD 原始数据
docker/Dockerfile.v062, .v070   BuildKit 生产镜像（:v0.6.2 双层；:v0.7.0 三层 WQA_MESH/P0-Bubble/MTP_FRM/COPY_524K/kvpeer_v070）
```

## 开源许可与致谢

运维脚本、`csrc/trellismx_viterbi.{h,cu,cpp}` 与文档采用 **MIT 协议**（[`LICENSE`](LICENSE)）；`csrc/` 下定制 `sm_121a` 内核（`SPDX-License-Identifier: Apache-2.0`）及 `patches/`、`docker/` 引擎补丁采用 **Apache-2.0 协议**。完整上游致谢（`local-inference-lab/flashinfer` (`b12x`)、`christopherowen/spark-ds41f` & `sparknet`、MiaAI-Lab、Keys (`drowzeys`)、vLLM、TileLang、ExLlamaV3、SGLang、DeepSeek-AI）见 [`CREDITS.md`](CREDITS.md)。
