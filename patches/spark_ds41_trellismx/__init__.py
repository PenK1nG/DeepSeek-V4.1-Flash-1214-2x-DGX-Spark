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

_HYBRID_MOE_EXPORTS = frozenset(
    {
        "SparkTrellisMXHybridMoEMethod",
        "TrellisMXTileLangHybridExperts",
        "build_p8_runtime_from_sidecar",
        "get_shared_p8_workspace_pool",
        "reclaim_post_load_host_memory",
    }
)


def __getattr__(name: str):
    """Lazily import ``hybrid_moe`` (which imports torch/vLLM) on demand so
    ``spark_ds41_1214_autoload.pth`` adds zero torch/vLLM RSS (~585 MiB) to
    lightweight Python helper processes such as ``multiprocessing.resource_tracker``.
    """
    if name in _HYBRID_MOE_EXPORTS:
        from . import hybrid_moe

        val = getattr(hybrid_moe, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "DEFAULT_ENCODER_TRANSFORM_SHA256",
    "DEFAULT_NATIVE_MXFP4_LAYERS",
    "DS41_GLOBAL_INTERMEDIATE",
    "DS41_HIDDEN_SIZE",
    "DS41_MTP_NUM_EXPERTS",
    "DS41_MTP_TOPK",
    "DS41_NUM_BACKBONE_LAYERS",
    "DS41_NUM_EXPERTS",
    "DS41_NUM_MTP_LAYERS",
    "DS41_SWIGLU_LIMIT",
    "DS41_TOPK",
    "P8_COUPLED_SCHEMA_TEMPLATE",
    "P8_PER_EXPERT_SCHEMA_V2",
    "P8_REQUIRED_UNIFORM_TENSORS",
    "SparkTrellisMXHybridMoEMethod",
    "TrellisMXHybridConfig",
    "TrellisMXTileLangHybridExperts",
    "build_p8_coupled_metadata",
    "build_p8_runtime_from_sidecar",
    "expected_sidecar_tensor_specs",
    "extract_layer_index_from_prefix",
    "extract_mtp_index_from_prefix",
    "get_shared_p8_workspace_pool",
    "install_1214_encoding_hook",
    "install_cli_arg_hook",
    "install_direct_loader_skip_hook",
    "install_engram_pin_scales_hook",
    "install_lazy_cli_import_hook",
    "install_post_load_memory_trim_hook",
    "install_pynccl_uint32_hook",
    "install_quant_config_hook",
    "install_sink_merge_slice_hook",
    "is_draft_or_mtp_prefix",
    "is_native_routed_expert_weight_for_trellismx_layer",
    "parse_native_mxfp4_layers",
    "reclaim_post_load_host_memory",
    "register_1214_stack",
    "tensor_bytes_sha256",
]
