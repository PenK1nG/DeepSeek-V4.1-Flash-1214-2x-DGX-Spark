# DeepSeek-V4.1-Flash-1214 Runtime Patches

This directory holds the self-contained runtime patches installed into
`deepseek-v41-1214-spark:latest` (`docker/Dockerfile.1214`) on top of
`christopherowen/spark-ds41f` + `local-inference-lab/flashinfer` (`b12x`).

## 1. `deepseek_v41_1214_encoding.py` — `-1214` Encoding & Multimodal Tool-Result Parity

Ports the two breaking differences between DeepSeek-V4.1-Flash-1017 (`spark-ds41f`)
and DeepSeek-V4.1-Flash-1214's official `encoding/encoding.py` + `chat_template.jinja`:

1. **Boundary-safe structural `<|DSML|>` token emission (`VLLM_DSV41_STRUCTURAL_DSML=1`):**
   Literal `<|DSML|>` markers inside user/tool text remain plain-text tokens, while
   structural protocol boundaries emit the reserved special tokens — eliminating tool
   injection and grounding regressions.
2. **Multimodal `role="tool"` `content_blocks` rendering:**
   Supports image/media blocks inside tool results (`<image>` tokens + grounding spans)
   without flattening to lossy strings.

Verified `11/11` bit-exact against the live `DeepSeek-V4.1-Flash-1214` checkpoint
golden fixtures (`test_input_{1..5}.json`) + adversarial tests via
`tests/test_1214_encoding_patch.py`.

## 2. `spark_ds41_trellismx/` — Hybrid TrellisMX P8 + Native MXFP4 TileLang MoE Plugin

Thin `vllm.general_plugins` integration (`deepseek_v41_1214`) connecting `spark-ds41f`
(`TileLangExperts`) with `b12x` CuTe DSL 4.8 `P8NativeTPMoE` (`local-inference-lab/flashinfer`):

- **`config.py` (`TrellisMXHybridConfig`):**
  - `PROFILE=ram-3.14bpw` (`NATIVE_MXFP4_LAYERS=0,1,20,39`): 36 backbone layers on
    `b12x` TrellisMX P8 (`K=3`) + 4 sensitive layers (`0, 1, 20, 39`) and all draft/MTP
    layers (`>= 40`) on Native MXFP4 TileLang.
  - `PROFILE=ram-3.04bpw` (`NATIVE_MXFP4_LAYERS=""`): all 40 backbone layers on
    TrellisMX P8 (`K=3`), draft/MTP on Native MXFP4.
  - `PROFILE=native-4.25bpw` (`NATIVE_MXFP4_LAYERS=all` or no sidecar): 100% Native
    MXFP4 TileLang fallback.
  - Sidecar contract (`E=384, H=5120, I_local=1152, topk=6, bits=3`):
    `layer_{idx:02d}_rank{rank}.safetensors` in `glm53-p8-coupled-h512-h128-tp2-rank.v1`
    format (`w13_trellis` `gate-up`, `w13_scale_ue8m0` `up-gate`).
- **`hybrid_moe.py` (`SparkTrellisMXHybridMoEMethod` + `TrellisMXTileLangHybridExperts`):**
  - Registers meta/no-op placeholders for native MXFP4 weights on TrellisMX layers so
    zero wasted MXFP4 VRAM is allocated during loading.
  - Pre-compiles P8 arms and shares one 16-byte-aligned CUDA scratch arena across all
    TrellisMX layers (zero runtime allocations; `FULL` CUDA Graph safe).
  - Supports `spark-ds41f` `fold_shared` (via `P8NativeTPMoE(..., skip_zero_scatter=True)`
    accumulating reducer) and `defer_combine` for SP prefill.
- **`plugin_hook.py` (`register_1214_stack`):**
  - Registers `--trellismx-dir` / `--expert-pack-dir` on vLLM `EngineArgs` via a
    zero-cost lazy `sys.meta_path` watcher.
  - Installs `deepseek_v41_1214_encoding`, hooks `DeepseekV41FP8Config.get_quant_method`,
    and filters skipped native expert shards out of `DirectModelLoader` NVMe reads.

Verified offline (`tests/test_trellismx_integration.py`) and live on NVIDIA GB10 (`sm_121a`)
with `RUN_GB10_GPU_TESTS=1` inside `deepseek-v41-1214-spark:latest`.
