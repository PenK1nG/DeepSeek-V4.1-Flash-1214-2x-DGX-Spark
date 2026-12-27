# SPDX-License-Identifier: Apache-2.0
"""Hybrid TrellisMX P8 + Native MXFP4 TileLang MoE plug-in for spark-ds41f.

Uses PEP 562 lazy export resolution so ``spark_ds41_1214_autoload.pth`` loads
only ``plugin_hook`` + ``config`` at interpreter startup (saving ~15.6 MiB
Python module RSS + ~585 MiB torch/vLLM RSS on lightweight helper processes
such as ``kvpeer_v062.py`` and ``multiprocessing.resource_tracker``).
"""

from __future__ import annotations

import importlib

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "attach_ledger": (
        "AttachLedger",
        "HookStatusEntry",
        "build_spark_status_payload",
        "emit_startup_attach_summary",
        "flush_attach_ledger",
        "flush_deferred_heartbeat_reporter",
        "get_attach_ledger",
        "increment_hook_fallback",
        "is_heartbeat_deferred",
        "merge_process_ledgers",
        "read_attach_directory",
        "record_hook_status",
        "should_defer_heartbeat_reporter",
        "stop_attach_heartbeat_reporter",
    ),
    "config": (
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
        "TrellisMXHybridConfig",
        "build_p8_coupled_metadata",
        "expected_sidecar_tensor_specs",
        "extract_layer_index_from_prefix",
        "extract_mtp_index_from_prefix",
        "is_draft_or_mtp_prefix",
        "parse_native_mxfp4_layers",
        "tensor_bytes_sha256",
    ),
    "copy_drafter_dual_window_hook": (
        "Copy524KStride2Index",
        "DualWindowCopyConfig",
        "DualWindowCopyStats",
        "DualWindowHeadIndex",
        "compute_head_limit",
        "compute_mid_window_bounds",
        "get_copy_drafter_dual_window_stats",
        "hash_6gram_py",
        "install_copy_drafter_dual_window_hook",
        "pack_copy_score",
        "reset_copy_drafter_dual_window_stats",
        "unpack_copy_score",
    ),
    "copy_first_hook": (
        "CopyFirstStats",
        "classify_copy_first_requests",
        "get_copy_first_stats",
        "install_copy_first_hook",
        "reset_copy_first_stats",
        "should_skip_dspark_for_copy_first",
    ),
    "cross_session_copy_hook": (
        "AsyncSnapshotRing",
        "CrossSessionCopyBank",
        "CrossSessionCopyConfig",
        "CrossSessionCopyStats",
        "FlatNgramSLRUBank",
        "QHashMatch",
        "QHashStore",
        "ZeroSyncCrossSessionCoordinator",
        "compute_qhash_keys",
        "decode_ds41ngb2",
        "decode_ds41qhb2",
        "delete_recall_seed_snapshot",
        "device_merge",
        "encode_ds41ngb2",
        "encode_ds41qhb2",
        "get_cross_session_copy_bank",
        "get_existing_cross_session_copy_bank",
        "install_cross_session_copy_hook",
        "list_recall_seed_namespaces",
        "realign_qhash_continuation",
        "sanitize_seed_namespace",
        "verify_onehot_rejection_sampling_distribution",
        "write_recall_seed_snapshot",
    ),
    "cuda133_compat_hook": (
        "detect_cuda_toolkit_version",
        "install_cuda133_cp_async_compat_hook",
        "needs_cuda133_cp_async_guard",
        "sanitize_cp_async_cache_hint_header",
    ),
    "dspark_chained_hook": (
        "ChainedDSparkConfig",
        "ChainedDSparkStats",
        "apply_chained_block2_to_copy_output",
        "calibrate_block2_joint_confidences",
        "get_chained_dspark_stats",
        "install_dspark_chained_hook",
        "maybe_extend_dspark_with_block2",
        "resolve_verify_width",
        "select_chain_eligible_requests",
    ),
    "dynamic_mixed_prefill_hook": (
        "DynamicMixedPrefillConfig",
        "compute_dynamic_mixed_chunk_threshold",
        "install_dynamic_mixed_prefill_hook",
    ),
    "engram_prefetch_hook": (
        "EngramSlruConfig",
        "OffNodeAPIServerPlan",
        "build_offnode_apiserver_plan",
        "collect_engram_wait_stats",
        "install_engram_early_prefetch_hook",
        "split_engram_prefetch_by_layer",
    ),
    "engram_slru_patch": (
        "apply_engram_reader_patch_file",
        "apply_engram_slru_patch_file",
        "compute_slru_exact_capacity_rows",
        "patch_reader_source",
        "patch_row_plan_source",
        "resolve_engram_par_qd",
    ),
    "expert_budget_hook": (
        "ExpertBudgetConfig",
        "ExpertBudgetController",
        "get_expert_budget_controller",
        "get_expert_budget_stats",
        "install_expert_budget_hook",
        "parse_control_file_payload",
        "should_apply_expert_budget",
    ),
    "headless_inline_core_hook": (
        "HeadlessInlineCoreConfig",
        "install_headless_inline_core_hook",
        "reap_zombie_children",
        "should_run_inline",
        "trim_process_host_heap",
    ),
    "hybrid_moe": (
        "SparkTrellisMXHybridMoEMethod",
        "TrellisMXTileLangHybridExperts",
        "build_p8_runtime_from_sidecar",
        "get_shared_p8_workspace_pool",
        "reclaim_post_load_host_memory",
    ),
    "kv_prewarm_hook": (
        "KVPrewarmStats",
        "attach_kv_prewarm_router",
        "execute_kv_prewarm",
        "execute_kv_stats",
        "execute_recall_delete",
        "execute_recall_seed",
        "execute_recall_stats",
        "get_kv_prewarm_stats",
        "install_kv_prewarm_router_hook",
        "normalize_prewarm_messages",
    ),
    "lm_head_fp8_hook": (
        "FP8LMHeadRuntime",
        "LMHeadFP8Config",
        "install_lm_head_fp8_hook",
        "maybe_quantize_model_lm_head",
        "quantize_lm_head_block32_mxfp8",
        "quantize_lm_head_module",
        "quantize_lm_head_rowwise_fp8",
    ),
    "mtp_carveout": (
        "CONSOLE_FB0_FLOOR_BYTES",
        "DEFAULT_GRANULE_BYTES",
        "ELIGIBLE_MTP_LAYER_INDICES",
        "ELIGIBLE_TENSOR_NAME",
        "ELIGIBLE_TENSOR_NAMES",
        "MIN_OVER_RESERVED_CARVEOUT_BYTES",
        "MIN_WATCHDOG_UMA_FLOOR_MIB",
        "MtpCarveoutFallbackRefusedError",
        "check_ordinary_uma_fallback_preflight",
        "compute_carveout_tensor_checksum",
        "get_mtp_carveout_stats",
        "is_mtp_frm_cacheable",
        "is_mtp_frm_enabled",
        "maybe_allocate_mtp_w2",
        "probe_fb0_active_bytes",
        "read_mem_available_mib",
        "register_mtp_w2_ownership",
        "reset_mtp_carveout_ledger_for_tests",
        "validate_scanout_state",
        "verify_mtp_w2_pointer_ownership",
        "verify_registered_mtp_checksums",
    ),
    "nvme_kv_connector": (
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
    ),
    "plugin_hook": (
        "install_1214_encoding_hook",
        "install_cli_arg_hook",
        "install_direct_loader_skip_hook",
        "install_engram_pin_scales_hook",
        "install_lazy_cli_import_hook",
        "install_post_load_memory_trim_hook",
        "install_pynccl_uint32_hook",
        "install_quant_config_hook",
        "install_sink_merge_slice_hook",
        "is_native_routed_expert_weight_for_trellismx_layer",
        "register_1214_stack",
    ),
    "scheduler_priority_hook": (
        "SchedulerPriorityConfig",
        "SchedulerPriorityStats",
        "apply_priority_aging_to_queue",
        "compute_aged_priority",
        "estimate_waiting_admission_headroom_mib",
        "get_ram_cached_tokens",
        "get_scheduler_priority_stats",
        "install_cpu_thread_cap_hook",
        "install_scheduler_priority_hook",
        "read_host_mem_available_mib",
        "reorder_waiting_intra_priority_by_cache",
        "reset_scheduler_priority_stats",
        "should_preempt_prefill_for_priority",
    ),
    "short_indexer_skip_hook": (
        "ShortIndexerSkipStats",
        "fill_short_iota_indices",
        "get_short_indexer_skip_stats",
        "install_short_indexer_skip_hook",
    ),
    "sink_request_error_hook": (
        "SinkRequestErrorStats",
        "coerce_to_request_error",
        "get_sink_request_error_stats",
        "install_sink_request_error_hook",
        "reset_sink_request_error_stats",
    ),
    "sparse_cudagraph_hook": (
        "DEFAULT_SPARSE_VARLEN_BUCKETS",
        "SparseCudaGraphConfig",
        "V062_CAP60_16_BUCKETS",
        "compute_sparse_varlen_decode_shapes",
        "estimate_cudagraph_savings",
        "install_sparse_cudagraph_hook",
    ),
    "uma_tier_guard": (
        "BASELINE_FLOOR_MIB",
        "BASELINE_IDLE_MIN_MIB",
        "CONTINGENCY_MIB",
        "EXPANDED_FLOOR_MIB",
        "MAX_VALID_LOADED_IDLE_MIB",
        "OBSERVED_EXCURSION_MIB",
        "POST_EXPANSION_EXPANDED_IDLE_MIN_MIB",
        "TIER_125_IDLE_MIN_MIB",
        "TIER_125_INCREMENT_MIB",
        "TIER_150_IDLE_MIN_MIB",
        "TIER_150_INCREMENT_MIB",
        "UMATierDecision",
        "UMATierSpec",
        "evaluate_uma_tier",
        "has_manual_storage_expansion",
        "normalize_expanded_kv_tier",
        "normalize_running_idle_to_baseline_mib",
        "requires_measured_expansion_admission",
        "verify_deployed_tier_matches_latched",
    ),
    "v070_spec_hooks": (
        "HOOK_ADAPTIVE_TAU",
        "HOOK_COPY_524K",
        "HOOK_COPY_V3",
        "HOOK_OUTPUT_SLICE",
        "HOOK_ROW_PRICE",
        "V070SpecConfig",
        "compute_c1_dinkelbach_tau_step",
        "compute_v070_calibrated_row_cost",
        "compute_v070_step_cost",
        "extract_sink_events_fast",
        "install_v070_adaptive_tau_hook",
        "install_v070_copy_524k_hook",
        "install_v070_output_slice_hook",
        "install_v070_row_price_hook",
        "install_v070_spec_hooks",
        "install_v080_copy_v3_hook",
        "install_v080_spec_hooks",
        "should_broadcast_tp_confidences",
        "slice_async_output_tokens",
    ),
    "v080_online_spec_controller": (
        "HOOK_V080_SPEC_EWMA",
        "OnlineSpecEwmaController",
        "V080SpecEwmaConfig",
        "install_v080_online_spec_controller_hook",
    ),
    "vision_mxfp8_hook": (
        "VisionLinearMXFP8Meta",
        "VisionMXFP8Config",
        "install_vision_mxfp8_hook",
        "is_eligible_vision_linear",
        "prepare_vision_linear_for_direct_mxfp8",
        "prepare_vision_module_tree_for_direct_mxfp8",
        "quantize_block32_mxfp8",
        "vision_mxfp8_project",
    ),
}

_EXPORT_TO_MODULE: dict[str, str] = {
    sym: mod_name
    for mod_name, syms in _MODULE_EXPORTS.items()
    for sym in syms
}

_SUBMODULES: frozenset[str] = frozenset(
    set(_MODULE_EXPORTS) | {"p8_direct_roce", "p8_prepack_input"}
)


def __getattr__(name: str):
    mod_name = _EXPORT_TO_MODULE.get(name)
    if mod_name is not None:
        mod = importlib.import_module(f".{mod_name}", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = sorted(_EXPORT_TO_MODULE)
