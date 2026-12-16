# SPDX-License-Identifier: Apache-2.0
"""Hybrid TrellisMX P8 + Native MXFP4 TileLang MoE plug-in for spark-ds41f."""

from .config import (
    DEFAULT_ENCODER_TRANSFORM_SHA256,
    DEFAULT_NATIVE_MXFP4_LAYERS,
    DS41_GLOBAL_INTERMEDIATE,
    DS41_HIDDEN_SIZE,
    DS41_MTP_NUM_EXPERTS,
    DS41_MTP_TOPK,
    DS41_NUM_BACKBONE_LAYERS,
    DS41_NUM_EXPERTS,
    DS41_NUM_MTP_LAYERS,
    DS41_SWIGLU_LIMIT,
    DS41_TOPK,
    P8_COUPLED_SCHEMA_TEMPLATE,
    P8_PER_EXPERT_SCHEMA_V2,
    P8_REQUIRED_UNIFORM_TENSORS,
    TrellisMXHybridConfig,
    build_p8_coupled_metadata,
    expected_sidecar_tensor_specs,
    extract_layer_index_from_prefix,
    extract_mtp_index_from_prefix,
    is_draft_or_mtp_prefix,
    parse_native_mxfp4_layers,
    tensor_bytes_sha256,
)
from .cross_session_copy_hook import (
    CrossSessionCopyBank,
    CrossSessionCopyConfig,
    CrossSessionCopyStats,
    get_cross_session_copy_bank,
    install_cross_session_copy_hook,
)
from .dspark_chained_hook import (
    ChainedDSparkConfig,
    ChainedDSparkStats,
    apply_chained_block2_to_copy_output,
    calibrate_block2_joint_confidences,
    get_chained_dspark_stats,
    install_dspark_chained_hook,
    maybe_extend_dspark_with_block2,
    resolve_verify_width,
    select_chain_eligible_requests,
)
from .engram_prefetch_hook import (
    EngramSlruConfig,
    OffNodeAPIServerPlan,
    build_offnode_apiserver_plan,
    collect_engram_wait_stats,
    install_engram_early_prefetch_hook,
    split_engram_prefetch_by_layer,
)
from .engram_slru_patch import (
    apply_engram_slru_patch_file,
    patch_row_plan_source,
)
from .kv_prewarm_hook import (
    KVPrewarmStats,
    attach_kv_prewarm_router,
    execute_kv_prewarm,
    get_kv_prewarm_stats,
    install_kv_prewarm_router_hook,
    normalize_prewarm_messages,
)
from .lm_head_fp8_hook import (
    FP8LMHeadRuntime,
    LMHeadFP8Config,
    install_lm_head_fp8_hook,
    maybe_quantize_model_lm_head,
    quantize_lm_head_block32_mxfp8,
    quantize_lm_head_module,
    quantize_lm_head_rowwise_fp8,
)
from .plugin_hook import (
    install_1214_encoding_hook,
    install_cli_arg_hook,
    install_direct_loader_skip_hook,
    install_engram_pin_scales_hook,
    install_lazy_cli_import_hook,
    install_post_load_memory_trim_hook,
    install_pynccl_uint32_hook,
    install_quant_config_hook,
    install_sink_merge_slice_hook,
    is_native_routed_expert_weight_for_trellismx_layer,
    register_1214_stack,
)
from .sparse_cudagraph_hook import (
    DEFAULT_SPARSE_VARLEN_BUCKETS,
    SparseCudaGraphConfig,
    compute_sparse_varlen_decode_shapes,
    estimate_cudagraph_savings,
    install_sparse_cudagraph_hook,
)

_HYBRID_MOE_EXPORTS = frozenset(
    {
        "SparkTrellisMXHybridMoEMethod",
        "TrellisMXTileLangHybridExperts",
        "build_p8_runtime_from_sidecar",
        "get_shared_p8_workspace_pool",
        "reclaim_post_load_host_memory",
    }
)

_NVME_KV_EXPORTS = frozenset(
    {
        "DS41_512K_FULL_ATTN_BYTES",
        "DS41_512K_TOTAL_WITH_SWA_BYTES",
        "DS41_FULL_ATTN_ALIGNED_BLOCK_BYTES",
        "DS41_FULL_ATTN_BYTES_PER_BLOCK",
        "DS41_KV_BLOCK_SCHEMA",
        "DS41_KV_BLOCK_SIZE",
        "SparkIOUringFSWorker",
        "SparkNVMeOffloadingManager",
        "SparkNVMeOffloadingSpec",
        "SparkNVMeOffloadingWorker",
        "build_nvme_kv_transfer_config",
        "install_nvme_kv_connector_hook",
        "offload_key_to_sha256",
        "open_kv_nvme_store",
    }
)


def __getattr__(name: str):
    """Lazily import ``hybrid_moe`` and ``nvme_kv_connector`` (which import
    torch/vLLM) on demand so ``spark_ds41_1214_autoload.pth`` adds zero
    torch/vLLM RSS (~585 MiB) to lightweight Python helper processes such as
    ``multiprocessing.resource_tracker``.
    """
    if name in _HYBRID_MOE_EXPORTS:
        from . import hybrid_moe

        val = getattr(hybrid_moe, name)
        globals()[name] = val
        return val
    if name in _NVME_KV_EXPORTS:
        from . import nvme_kv_connector

        val = getattr(nvme_kv_connector, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ChainedDSparkConfig",
    "ChainedDSparkStats",
    "CrossSessionCopyBank",
    "CrossSessionCopyConfig",
    "CrossSessionCopyStats",
    "DEFAULT_ENCODER_TRANSFORM_SHA256",
    "DEFAULT_NATIVE_MXFP4_LAYERS",
    "DEFAULT_SPARSE_VARLEN_BUCKETS",
    "DS41_512K_FULL_ATTN_BYTES",
    "DS41_512K_TOTAL_WITH_SWA_BYTES",
    "DS41_FULL_ATTN_ALIGNED_BLOCK_BYTES",
    "DS41_FULL_ATTN_BYTES_PER_BLOCK",
    "DS41_GLOBAL_INTERMEDIATE",
    "DS41_HIDDEN_SIZE",
    "DS41_KV_BLOCK_SCHEMA",
    "DS41_KV_BLOCK_SIZE",
    "DS41_MTP_NUM_EXPERTS",
    "DS41_MTP_TOPK",
    "DS41_NUM_BACKBONE_LAYERS",
    "DS41_NUM_EXPERTS",
    "DS41_NUM_MTP_LAYERS",
    "DS41_SWIGLU_LIMIT",
    "DS41_TOPK",
    "EngramSlruConfig",
    "FP8LMHeadRuntime",
    "KVPrewarmStats",
    "LMHeadFP8Config",
    "OffNodeAPIServerPlan",
    "P8_COUPLED_SCHEMA_TEMPLATE",
    "P8_PER_EXPERT_SCHEMA_V2",
    "P8_REQUIRED_UNIFORM_TENSORS",
    "SparkIOUringFSWorker",
    "SparkNVMeOffloadingManager",
    "SparkNVMeOffloadingSpec",
    "SparkNVMeOffloadingWorker",
    "SparkTrellisMXHybridMoEMethod",
    "SparseCudaGraphConfig",
    "TrellisMXHybridConfig",
    "TrellisMXTileLangHybridExperts",
    "apply_chained_block2_to_copy_output",
    "apply_engram_slru_patch_file",
    "attach_kv_prewarm_router",
    "build_nvme_kv_transfer_config",
    "build_offnode_apiserver_plan",
    "build_p8_coupled_metadata",
    "build_p8_runtime_from_sidecar",
    "calibrate_block2_joint_confidences",
    "collect_engram_wait_stats",
    "compute_sparse_varlen_decode_shapes",
    "estimate_cudagraph_savings",
    "execute_kv_prewarm",
    "expected_sidecar_tensor_specs",
    "extract_layer_index_from_prefix",
    "extract_mtp_index_from_prefix",
    "get_chained_dspark_stats",
    "get_cross_session_copy_bank",
    "get_kv_prewarm_stats",
    "get_shared_p8_workspace_pool",
    "install_1214_encoding_hook",
    "install_cli_arg_hook",
    "install_cross_session_copy_hook",
    "install_direct_loader_skip_hook",
    "install_dspark_chained_hook",
    "install_engram_early_prefetch_hook",
    "install_engram_pin_scales_hook",
    "install_kv_prewarm_router_hook",
    "install_lazy_cli_import_hook",
    "install_lm_head_fp8_hook",
    "install_nvme_kv_connector_hook",
    "install_post_load_memory_trim_hook",
    "install_pynccl_uint32_hook",
    "install_quant_config_hook",
    "install_sink_merge_slice_hook",
    "install_sparse_cudagraph_hook",
    "is_draft_or_mtp_prefix",
    "is_native_routed_expert_weight_for_trellismx_layer",
    "maybe_extend_dspark_with_block2",
    "maybe_quantize_model_lm_head",
    "normalize_prewarm_messages",
    "offload_key_to_sha256",
    "open_kv_nvme_store",
    "parse_native_mxfp4_layers",
    "patch_row_plan_source",
    "quantize_lm_head_block32_mxfp8",
    "quantize_lm_head_module",
    "quantize_lm_head_rowwise_fp8",
    "reclaim_post_load_host_memory",
    "register_1214_stack",
    "resolve_verify_width",
    "select_chain_eligible_requests",
    "split_engram_prefetch_by_layer",
    "tensor_bytes_sha256",
]
