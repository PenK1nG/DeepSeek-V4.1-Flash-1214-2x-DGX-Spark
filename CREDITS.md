# Credits & Attribution

This repository builds on open-source systems, kernel, quantization, and recipe
work across the NVIDIA DGX Spark (`GB10 / sm_121a`) and DeepSeek inference
communities. Please preserve attribution when reusing scripts, kernels,
quantizers, or benchmark methodologies.

## Operational UX & DGX Spark Recipe Lineage

- **[MiaAI-Lab](https://github.com/MiaAI-Lab)** (`https://mia-ai.net`,
  [@MiaAI_lab](https://x.com/MiaAI_lab)) — single-entrypoint `./start.sh`
  cluster orchestration, worker-first SSH control flow, strict ConnectX-7
  MTU-9000 / GB10 UMA preflight (`doctor`), CPU-only CI regression gates,
  dated benchmark tables, and GB10 memory-cliff post-mortems across:
  - `MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks`
  - `MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark`
  - `MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks`
  - `MiaAI-Lab/DeepSeek-V4.1-Flash-1017-2x-DGX-Sparks`

## Core Serving Engine, `sparknet`, TileLang & `b12x` TrellisMX P8

- **[Christopher Owen](https://github.com/christopherowen)** —
  [`spark-ds41f`](https://github.com/christopherowen/spark-ds41f) (`spark-ds41f-1209`,
  Apache-2.0) and [`dgx-spark-networking` / `sparknet v0.6.0`](https://github.com/christopherowen/dgx-spark-networking)
  (Apache-2.0): pure TileLang + DeepSeek TileKernels 2.0 `DeepseekV4MoE`,
  `--load-format direct`, `ExpertScaleCodes`, `EngramDiskRows`, `L2Prefetcher`,
  `DSparkSpeculator` + `AdaptiveVerificationManager` + `CopyDrafter`, and
  futex-parked one-shot dual-rail RoCEv2 collectives with `SPARKNET_ROCE_TIMEOUT_MS`.
- **[local-inference-lab / FlashInfer (`b12x`)](https://github.com/local-inference-lab/flashinfer)**
  (Apache-2.0) — open-source **`sm_120`/`sm_121` CuTe DSL 4.8 `TrellisMX P8` kernels**
  (`b12x/moe/fused_moe/trellismx_p8.py`, `moe/_shared/p8/`, `npk_state_law.py`)
  decoding 3-bit `procedural-npk` trellis weights in-register directly to `E4M3` FP8
  for Blackwell `m16n8k32` `MXFP8` Tensor Cores, plus `FLASHINFER_MLA_SPARSE_DSV41`.
- **[vLLM](https://github.com/vllm-project/vllm)** (Apache-2.0) — v1
  continuous batching, chunked prefill, automatic prefix caching (APC),
  `DeepseekV41ForCausalLM`, and DSpark speculative decoding framework.
- **[TileLang](https://github.com/tile-ai/tilelang)** (MIT / Apache-2.0) &
  **DeepSeek TileKernels 2.0** — block-scaled SM121 MoE, Mega-mHC, CSA2/MLA,
  and RoCE collective kernels.
- **[drowzeys ("Keys")](https://github.com/drowzeys)** —
  [`Keys-Concurrency-Patch-for-DSpark-DeepSeek-V4-Flash`](https://github.com/drowzeys/Keys-Concurrency-Patch-for-DSpark-DeepSeek-V4-Flash)
  (Apache-2.0): request-stable DSpark draft KV slot mapping and ragged
  `query_start_loc` mixed prefill/decode batching.
- **[turboderp / ExLlamaV3](https://github.com/turboderp/exllamav3)** (MIT) &
  **[NVIDIA / Flare (`flare-local-inference`)](https://github.com/NVIDIA/flare-local-inference)** —
  trellis quantization theory, `trellismx_tp2` sidecar interoperability, and
  GB10 inference research.
- **[SGLang](https://github.com/sgl-project/sglang)** (Apache-2.0) —
  contiguous aligned `expert_pack` storage concept and SM121 sparse-attention
  correctness work (`#36537`, `#36806`, `#36845`).
- **[Anemll](https://github.com/Anemll)**, **Fraser Price**, **Rafael Caricio**,
  **TonyD2Wild**, and **[blake-snc/sm121-kernels](https://github.com/blake-snc/sm121-kernels)** —
  pioneering GB10 / SM121 DSpark runtime builds and `nvfp4_ds_mla` KV cache.
- **[DeepSeek-AI](https://github.com/deepseek-ai)** —
  `DeepSeek-V4.1-Flash-1214` weights, CED asymmetric architecture, CSA2,
  Mega-mHC, Engram conditional memory, DSpark MTP, and boundary-safe `encoding.py`.

## License Notes

- Repo-local operational scripts (`start.sh`, `tools/ring_download.py`,
  `tools/pack_expert_store.py`, `tools/quantize_trellismx.py`, `scripts/*`,
  `evals/*`, `tests/test_repo_offline.py`, `tests/test_trellismx_quantizer.py`),
  `csrc/trellismx_viterbi.{h,cu,cpp}`, and documentation (`README*.md`,
  `results/*`) are **MIT-licensed** under [`LICENSE`](LICENSE).
- Custom `sm_121a` CUDA/C++ kernels carrying `SPDX-License-Identifier: Apache-2.0`
  (`csrc/ds41epk2_format.h`, `csrc/e8m0_lut_unpack*`, `csrc/uring_expert_io*`,
  `csrc/fused_hadamard_mxfp8*`, `csrc/bench_*`, `csrc/Makefile`, `csrc/setup.py`)
  and vLLM, `spark-ds41f`, `sparknet`, `b12x`/FlashInfer, and Keys-derived patches
  under `patches/` and `docker/` are distributed under **Apache-2.0**.
- Model weights (`deepseek-ai/DeepSeek-V4.1-Flash-1214`), NGC/vLLM base images,
  and third-party packages remain under their respective upstream licenses.
