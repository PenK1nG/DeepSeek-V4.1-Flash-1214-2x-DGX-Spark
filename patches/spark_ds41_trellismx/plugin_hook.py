# SPDX-License-Identifier: Apache-2.0
"""vLLM & spark_ds41 plugin integration hooks for DeepSeek-V4.1-Flash-1214.

Provides one idempotent entry point ``register_1214_stack()`` (also exported as a
``vllm.general_plugins`` entry point) that wires together:
1. ``--trellismx-dir`` CLI argument support on vLLM ``EngineArgs`` (propagates
   into ``SPARK_TRELLISMX_DIR`` before model construction).
2. DeepSeek-V4.1-Flash-1214 boundary-safe ``<|DSML|>`` encoding + multimodal
   ``role="tool"`` ``content_blocks`` patch (``patches/deepseek_v41_1214_encoding.py``)
   when ``ENABLE_1214_ENCODING_PATCH != "0"``.
3. ``SparkTrellisMXHybridMoEMethod`` dispatch inside ``spark_ds41``'s
   ``DeepseekV41FP8Config.get_quant_method`` so TrellisMX backbone and optional
   ``SPARK_TRELLISMX_MTP=auto`` draft/MTP layers load directly from
   ``SPARK_TRELLISMX_DIR`` while ``NATIVE_MXFP4_LAYERS`` (and MTP without
   sidecars) remain on stock TileLang MXFP4.
4. DirectModelLoader checkpoint-skip filter so native MXFP4 expert shards for
   TrellisMX-backed layers are skipped on NVMe reads (zero wasted I/O or UMA).
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from .config import (
    TrellisMXHybridConfig,
    extract_layer_index_from_prefix,
    extract_mtp_index_from_prefix,
    is_draft_or_mtp_prefix,
)

logger = logging.getLogger(__name__)

_STATE: dict[str, bool] = {
    "cli_hook": False,
    "encoding_hook": False,
    "quant_hook": False,
    "loader_hook": False,
    "pynccl_uint32_hook": False,
    "engram_pin_scales_hook": False,
    "sink_merge_slice_hook": False,
    "sink_request_error_hook": False,
    "post_load_trim_hook": False,
    "sparse_cudagraph_hook": False,
    "dspark_chained_hook": False,
    "nvme_kv_connector_hook": False,
    "engram_early_prefetch_hook": False,
    "kv_prewarm_router_hook": False,
    "lm_head_fp8_hook": False,
    "cross_session_copy_hook": False,
    "expert_budget_hook": False,
    "headless_inline_core_hook": False,
    "dynamic_mixed_prefill_hook": False,
    "short_indexer_skip_hook": False,
    "copy_first_hook": False,
    "scheduler_priority_hook": False,
    "copy_drafter_dual_window_hook": False,
    "v070_adaptive_tau_hook": False,
    "v070_row_price_hook": False,
    "v070_output_slice_hook": False,
    "v070_copy_524k_hook": False,
    "v080_copy_v3_hook": False,
    "v080_spec_ewma_hook": False,
    "vision_mxfp8_hook": False,
}

_ROUTED_EXPERT_WEIGHT_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:mlp|ffn)\.experts\."
)
_MTP_ROUTED_EXPERT_WEIGHT_RE = re.compile(
    r"(?:^|\.)mtp\.(\d+)\.(?:mlp|ffn)\.experts\."
)


def _current_tp_rank_for_skip() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:
        pass
    for env_key in ("NODE_RANK", "RANK", "LOCAL_RANK"):
        raw = os.environ.get(env_key)
        if raw is not None and raw.strip().isdigit():
            return int(raw.strip())
    return 0


def is_native_routed_expert_weight_for_trellismx_layer(
    weight_name: str,
    config: TrellisMXHybridConfig,
    *,
    tp_rank: int | None = None,
    world_size: int = 2,
) -> bool:
    """Return True if ``weight_name`` is a checkpoint routed-expert tensor
    belonging to a layer served by a TrellisMX P8 sidecar (safe to skip during
    DirectModelLoader NVMe streaming)."""
    if not config.enabled:
        return False
    mtp_match = _MTP_ROUTED_EXPERT_WEIGHT_RE.search(weight_name)
    if mtp_match is not None:
        if config.mtp_mode == "off":
            return False
        mtp_idx = int(mtp_match.group(1))
        rank = _current_tp_rank_for_skip() if tp_rank is None else int(tp_rank)
        return (
            config.resolve_mtp_sidecar_path(
                mtp_idx, tp_rank=rank, world_size=world_size
            )
            is not None
        )
    if is_draft_or_mtp_prefix(weight_name, num_backbone_layers=config.num_backbone_layers):
        return False
    match = _ROUTED_EXPERT_WEIGHT_RE.search(weight_name)
    if match is None:
        return False
    layer_idx = int(match.group(1))
    if layer_idx >= config.num_backbone_layers or layer_idx in config.native_layers:
        return False
    if config.allow_missing_fallback or (
        config.sidecar_dir is not None and config.sidecar_dir.is_dir()
    ):
        rank = _current_tp_rank_for_skip() if tp_rank is None else int(tp_rank)
        return (
            config.resolve_sidecar_path(
                layer_idx, tp_rank=rank, world_size=world_size
            )
            is not None
        )
    return True


def install_cli_arg_hook(engine_args_cls: Any | None = None) -> bool:
    """Idempotently register ``--trellismx-dir`` on vLLM's ``EngineArgs`` parser.

    Works with either the live ``vllm.engine.arg_utils.EngineArgs`` class or a
    supplied stand-in class for offline unit tests.
    """
    if engine_args_cls is None:
        if _STATE["cli_hook"]:
            return True
        try:
            from vllm.engine.arg_utils import EngineArgs as _EngineArgs
        except ImportError:
            return False
        engine_args_cls = _EngineArgs

    if getattr(engine_args_cls, "_ds41_1214_trellismx_cli_patched", False):
        if engine_args_cls.__name__ == "EngineArgs":
            _STATE["cli_hook"] = True
        return True

    orig_add_cli_args = engine_args_cls.add_cli_args
    orig_from_cli_args = engine_args_cls.from_cli_args
    orig_add_fn = getattr(orig_add_cli_args, "__func__", None)
    orig_from_fn = getattr(orig_from_cli_args, "__func__", None)

    @classmethod  # type: ignore[misc]
    def _patched_add_cli_args(cls: Any, parser: Any, *args: Any, **kwargs: Any) -> Any:
        if orig_add_fn is not None:
            parser = orig_add_fn(cls, parser, *args, **kwargs)
        else:
            parser = orig_add_cli_args(parser, *args, **kwargs)
        existing_opts = getattr(parser, "_option_string_actions", {})
        if "--trellismx-dir" not in existing_opts:
            parser.add_argument(
                "--trellismx-dir",
                type=str,
                default=os.environ.get("SPARK_TRELLISMX_DIR"),
                help=(
                    "Directory containing TP-sharded b12x TrellisMX P8 safetensors "
                    "sidecars (layer_XX_rankR.safetensors) for DeepSeek-V4.1-Flash-1214."
                ),
            )
        if "--expert-pack-dir" not in existing_opts:
            parser.add_argument(
                "--expert-pack-dir",
                type=str,
                default=os.environ.get("SPARK_EXPERT_PACK_DIR"),
                help=(
                    "Directory containing DS41EPK2 native MXFP4 expert packs "
                    "(used by archival PROFILE=native-4.25bpw)."
                ),
            )
        return parser

    @classmethod  # type: ignore[misc]
    def _patched_from_cli_args(cls: Any, args: Any, *rest: Any, **kwargs: Any) -> Any:
        trellismx_dir = getattr(args, "trellismx_dir", None)
        if trellismx_dir:
            os.environ["SPARK_TRELLISMX_DIR"] = str(trellismx_dir)
        expert_pack_dir = getattr(args, "expert_pack_dir", None)
        if expert_pack_dir:
            os.environ["SPARK_EXPERT_PACK_DIR"] = str(expert_pack_dir)
        if orig_from_fn is not None:
            return orig_from_fn(cls, args, *rest, **kwargs)
        return orig_from_cli_args(args, *rest, **kwargs)

    # Ensure dataclass/attribute lookup on EngineArgs (and AsyncEngineArgs) does not choke
    if hasattr(engine_args_cls, "__annotations__"):
        engine_args_cls.__annotations__.setdefault("trellismx_dir", str | None)
        engine_args_cls.__annotations__.setdefault("expert_pack_dir", str | None)
    if not hasattr(engine_args_cls, "trellismx_dir"):
        setattr(engine_args_cls, "trellismx_dir", None)
    if not hasattr(engine_args_cls, "expert_pack_dir"):
        setattr(engine_args_cls, "expert_pack_dir", None)

    engine_args_cls.add_cli_args = _patched_add_cli_args
    engine_args_cls.from_cli_args = _patched_from_cli_args
    engine_args_cls._ds41_1214_trellismx_cli_patched = True

    if engine_args_cls.__name__ == "EngineArgs":
        _STATE["cli_hook"] = True
    return True


def install_1214_encoding_hook() -> bool:
    """Apply the verified DeepSeek-V4.1-Flash-1214 encoding patch when enabled."""
    if _STATE["encoding_hook"]:
        return True
    if os.environ.get("ENABLE_1214_ENCODING_PATCH", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False

    try:
        from deepseek_v41_1214_encoding import install_vllm_1214_encoding_patch
    except ImportError:
        try:
            from patches.deepseek_v41_1214_encoding import (
                install_vllm_1214_encoding_patch,
            )
        except ImportError:
            logger.debug("deepseek_v41_1214_encoding module not on sys.path")
            return False

    applied = install_vllm_1214_encoding_patch()
    _STATE["encoding_hook"] = bool(applied)
    if applied:
        logger.info("Installed DeepSeek-V4.1-Flash-1214 encoding & tool-result patch")
    return bool(applied)


def install_quant_config_hook(quant_config_cls: Any | None = None) -> bool:
    """Hook ``DeepseekV41FP8Config.get_quant_method`` to route TrellisMX layers."""
    if quant_config_cls is None:
        if _STATE["quant_hook"]:
            return True
        try:
            from spark_ds41.model.quant_config import (
                DeepseekV41FP8Config as _QuantConfig,
                SparkMxfp4MoEMethod as _NativeMoEMethod,
            )
        except ImportError:
            return False
        quant_config_cls = _QuantConfig
        native_factory = _NativeMoEMethod.create
    else:
        native_factory = getattr(quant_config_cls, "_native_moe_factory", None)

    if getattr(quant_config_cls, "_ds41_1214_trellismx_quant_patched", False):
        _STATE["quant_hook"] = True
        return True

    orig_get_quant_method = quant_config_cls.get_quant_method

    def _patched_get_quant_method(self: Any, layer: Any, prefix: str) -> Any:
        is_routed = bool(getattr(layer, "_is_routed_experts", False))
        if not is_routed:
            try:
                from vllm.model_executor.layers.fused_moe import RoutedExperts

                is_routed = isinstance(layer, RoutedExperts)
            except ImportError:
                pass

        if is_routed:
            cfg = TrellisMXHybridConfig.from_env()
            if cfg.enabled:
                from .hybrid_moe import SparkTrellisMXHybridMoEMethod

                fallback = (
                    native_factory
                    if native_factory is not None
                    else (lambda _mc: orig_get_quant_method(self, layer, prefix))
                )
                return SparkTrellisMXHybridMoEMethod.create_for_layer(
                    layer,
                    prefix,
                    native_factory=fallback,
                    hybrid_config=cfg,
                )
        return orig_get_quant_method(self, layer, prefix)

    quant_config_cls.get_quant_method = _patched_get_quant_method

    orig_override = getattr(quant_config_cls, "override_quantization_method", None)
    if callable(orig_override):
        orig_override_fn = getattr(orig_override, "__func__", orig_override)

        @classmethod  # type: ignore[misc]
        def _patched_override_quantization_method(
            cls: Any,
            hf_quant_cfg: Any,
            user_quant: Any,
            hf_config: Any = None,
        ) -> Any:
            res = orig_override_fn(cls, hf_quant_cfg, user_quant, hf_config=hf_config)
            if res is not None:
                return res
            # When SpeculativeConfig builds draft_model_config for method="dspark",
            # vLLM rewrites draft_hf_config.model_type to "deepseek_mtp" while
            # forwarding quantization="deepseek_v41_fp8" from target_model_config.
            # Mirror built-in DeepseekV4FP8Config by honoring user_quant == cls.get_name()
            # on fp8 checkpoints so DSpark draft quantization verification passes.
            if (
                isinstance(hf_quant_cfg, dict)
                and hf_quant_cfg.get("quant_method") == "fp8"
                and user_quant == cls.get_name()
            ):
                return cls.get_name()
            return None

        quant_config_cls.override_quantization_method = (
            _patched_override_quantization_method
        )

    quant_config_cls._ds41_1214_trellismx_quant_patched = True
    try:
        from .hybrid_moe import install_ab_ffn_control_hook

        install_ab_ffn_control_hook()
    except Exception:
        logger.debug("Optional AB_FFN env gate hook skipped", exc_info=True)
    try:
        from .cuda133_compat_hook import (
            install_cuda133_cp_async_compat_hook,
            install_direct_mesh_startup_sync_hook,
        )

        install_cuda133_cp_async_compat_hook()
        install_direct_mesh_startup_sync_hook()
    except Exception:
        logger.debug("Optional CUDA 13.3 / DirectMesh startup hook skipped", exc_info=True)
    _STATE["quant_hook"] = True
    return True


def install_direct_loader_skip_hook(
    target_modules: tuple[Any, ...] | None = None,
) -> bool:
    """Hook ``should_skip_weight`` on vLLM's ``ep_weight_filter`` and ``spark_ds41``
    loader modules so NVMe reads of native MXFP4 expert weights are skipped for
    layers backed by TrellisMX sidecars.

    Returns True only if at least one module's ``should_skip_weight`` was wrapped.
    """
    if target_modules is None and _STATE["loader_hook"]:
        return True

    modules: list[Any] = []
    if target_modules is not None:
        modules.extend(target_modules)
    else:
        for mod_name in (
            "vllm.model_executor.model_loader.ep_weight_filter",
            "spark_ds41.direct_io.direct_loader",
            "spark_ds41.direct_io.weight_transfer",
        ):
            try:
                modules.append(__import__(mod_name, fromlist=["should_skip_weight"]))
            except ImportError:
                continue

    wrapped_any = False
    for mod in modules:
        orig_skip = getattr(mod, "should_skip_weight", None)
        if orig_skip is None:
            continue
        if getattr(orig_skip, "_ds41_1214_trellismx_wrapped", False):
            wrapped_any = True
            continue

        def _make_wrapper(fn: Any):
            def _wrapped_should_skip_weight(name: str, local_expert_ids: Any) -> bool:
                if fn(name, local_expert_ids):
                    return True
                cfg = TrellisMXHybridConfig.from_env()
                return is_native_routed_expert_weight_for_trellismx_layer(name, cfg)

            _wrapped_should_skip_weight._ds41_1214_trellismx_wrapped = True  # type: ignore[attr-defined]
            return _wrapped_should_skip_weight

        mod.should_skip_weight = _make_wrapper(orig_skip)
        wrapped_any = True

    # Under TrellisMX P8 serving on 121 GiB GB10 UMA, DirectModelLoader's
    # _allocate_order13_sponge soaks ~11.6 GiB of empty GPU memory and retains it
    # throughout process_weights_after_loading (while 36-40 TrellisMX layers stream
    # 86-96 GiB onto GPU), causing unnecessary UMA exhaustion. Skip the sponge when
    # TrellisMX is active unless SPARK_TRELLISMX_ALLOW_BUDDY_SPONGE=1 is set.
    for mod in modules:
        orig_sponge = getattr(mod, "_allocate_order13_sponge", None)
        if callable(orig_sponge) and not getattr(
            orig_sponge, "_ds41_1214_trellismx_wrapped", False
        ):

            def _make_sponge_wrapper(fn: Any):
                def _wrapped_allocate_order13_sponge(*args: Any, **kwargs: Any) -> Any:
                    allow = os.environ.get(
                        "SPARK_TRELLISMX_ALLOW_BUDDY_SPONGE", "0"
                    ).strip().lower() in ("1", "true", "yes", "on")
                    if not allow and TrellisMXHybridConfig.from_env().enabled:
                        return []
                    return fn(*args, **kwargs)

                _wrapped_allocate_order13_sponge._ds41_1214_trellismx_wrapped = True  # type: ignore[attr-defined]
                return _wrapped_allocate_order13_sponge

            mod._allocate_order13_sponge = _make_sponge_wrapper(orig_sponge)

    if target_modules is None:
        _STATE["loader_hook"] = wrapped_any
    return wrapped_any


def install_pynccl_uint32_hook(nccl_enum_cls: Any | None = None) -> bool:
    """Register ``torch.uint32`` / ``torch.uint64`` in vLLM's ``ncclDataTypeEnum``.

    ``spark_ds41``'s Engram ``gather_sp_shards()`` all-gathers packed ``uint32``
    scale words across TP ranks. Under ``TRANSPORT_MODE=tcp-ring`` (PyNCCL Socket
    without RoCE custom all-reduce), vLLM's ``ncclDataTypeEnum._torch_to_nccl_map``
    omits ``torch.uint32`` even though NCCL defines ``ncclUint32 = 3``.
    """
    is_default = nccl_enum_cls is None
    if is_default:
        if _STATE["pynccl_uint32_hook"]:
            return True
        try:
            from vllm.distributed.device_communicators.pynccl_wrapper import (
                ncclDataTypeEnum as _NcclEnum,
            )
        except ImportError:
            return False
        nccl_enum_cls = _NcclEnum

    if getattr(nccl_enum_cls, "_ds41_1214_uint32_patched", False):
        if is_default:
            _STATE["pynccl_uint32_hook"] = True
        return True

    import functools

    try:
        import torch
    except ImportError:
        return False

    orig_map = nccl_enum_cls._torch_to_nccl_map
    orig_fn = getattr(orig_map, "__func__", orig_map)

    @classmethod  # type: ignore[misc]
    @functools.lru_cache(maxsize=1)
    def _patched_torch_to_nccl_map(cls: Any) -> dict[Any, int]:
        mapping = dict(orig_fn(cls))
        if hasattr(torch, "uint32"):
            mapping.setdefault(torch.uint32, int(getattr(cls, "ncclUint32", 3)))
        if hasattr(torch, "uint64"):
            mapping.setdefault(torch.uint64, int(getattr(cls, "ncclUint64", 5)))
        return mapping

    nccl_enum_cls._torch_to_nccl_map = _patched_torch_to_nccl_map
    nccl_enum_cls._ds41_1214_uint32_patched = True
    if is_default:
        _STATE["pynccl_uint32_hook"] = True
    return True


def install_engram_pin_scales_hook(disk_rows_cls: Any | None = None) -> bool:
    """Default ``EngramDiskRows(pin_scales=...)`` to ``False`` under TrellisMX UMA.

    When unpacked checkpoint files are read directly (``SPARK_DS41F_ENGRAM_PACKED_DIR=""``),
    upstream ``EngramDiskRows`` defaults to ``pin_scales=True``, which ``malloc``s and
    reads the full ~5.72 GiB Engram UE8M0 scale planes into CPU ``AnonPages`` per node.
    On 121 GiB GB10 UMA with full-RAM TrellisMX weights, disabling scale pinning
    reclaims ~5.72 GiB/node while keeping ``io_uring`` ``O_DIRECT`` disk reads exact.
    Set ``SPARK_DS41F_ENGRAM_PIN_SCALES=1`` to explicitly opt back into RAM-pinned scales.
    """
    is_default = disk_rows_cls is None
    if is_default:
        if _STATE["engram_pin_scales_hook"]:
            return True
        try:
            from spark_ds41.engram_rows.rows import EngramDiskRows as _DiskRows
        except ImportError:
            return False
        disk_rows_cls = _DiskRows

    if getattr(disk_rows_cls, "_ds41_1214_pin_scales_patched", False):
        if is_default:
            _STATE["engram_pin_scales_hook"] = True
        return True

    orig_init = disk_rows_cls.__init__

    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if "pin_scales" not in kwargs:
            env_val = os.environ.get("SPARK_DS41F_ENGRAM_PIN_SCALES")
            if env_val is not None:
                kwargs["pin_scales"] = env_val.strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
            elif TrellisMXHybridConfig.from_env().enabled:
                kwargs["pin_scales"] = False
        orig_init(self, *args, **kwargs)

    disk_rows_cls.__init__ = _patched_init
    disk_rows_cls._ds41_1214_pin_scales_patched = True
    if is_default:
        _STATE["engram_pin_scales_hook"] = True
    return True


def install_sink_merge_slice_hook(sampling_mod: Any | None = None) -> bool:
    """Guard ``spark_ds41.sampling.tilelang_sampling.sink_merge`` and ``sink_rows``
    against padded ``num_sampled`` / ``sampled`` tensors during mixed chunked-prefill
    steps (where ``input_batch.seq_lens`` is padded to a CUDA graph bucket while
    ``input_batch.idx_mapping`` has the unpadded request count).
    """
    is_default = sampling_mod is None
    if is_default:
        if _STATE["sink_merge_slice_hook"]:
            return True
        try:
            import spark_ds41.sampling.tilelang_sampling as _ts_mod
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False
        sampling_mod = _ts_mod

    wrapped_any = False

    orig_merge = getattr(sampling_mod, "sink_merge", None)
    if callable(orig_merge):
        if getattr(orig_merge, "_ds41_1214_slice_patched", False):
            wrapped_any = True
        else:

            def _patched_sink_merge(
                values: Any,
                indices: Any,
                sampled: Any,
                num_sampled: Any,
                num_alternates: int,
                k: int = 0,
            ) -> Any:
                num_reqs = int(values.shape[0])
                if sampled is not None and int(sampled.shape[0]) > num_reqs:
                    sampled = sampled[:num_reqs]
                if num_sampled is not None and int(num_sampled.shape[0]) > num_reqs:
                    num_sampled = num_sampled[:num_reqs]
                return orig_merge(
                    values, indices, sampled, num_sampled, num_alternates, k=k
                )

            _patched_sink_merge._ds41_1214_slice_patched = True  # type: ignore[attr-defined]
            sampling_mod.sink_merge = _patched_sink_merge
            wrapped_any = True

    orig_rows = getattr(sampling_mod, "sink_rows", None)
    if callable(orig_rows):
        if getattr(orig_rows, "_ds41_1214_slice_patched", False):
            wrapped_any = True
        else:

            def _patched_sink_rows(
                logits: Any,
                cu_num_logits: Any,
                num_sampled: Any,
                alternates: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                num_reqs = int(alternates.shape[0])
                if num_sampled is not None and int(num_sampled.shape[0]) > num_reqs:
                    num_sampled = num_sampled[:num_reqs]
                return orig_rows(
                    logits, cu_num_logits, num_sampled, alternates, *args, **kwargs
                )

            _patched_sink_rows._ds41_1214_slice_patched = True  # type: ignore[attr-defined]
            sampling_mod.sink_rows = _patched_sink_rows
            wrapped_any = True

    if is_default:
        _STATE["sink_merge_slice_hook"] = wrapped_any
    return wrapped_any


def install_post_load_memory_trim_hook(model_runner_cls: Any | None = None) -> bool:
    """Wrap ``GPUModelRunner.load_model`` to reclaim transient P8 compile-cache and
    glibc heap arena memory immediately after backbone + DSpark models finish loading.
    """
    is_default = model_runner_cls is None
    if is_default:
        if _STATE["post_load_trim_hook"]:
            return True
        for mod_name in (
            "vllm.v1.worker.gpu.model_runner",
            "vllm.v1.worker.gpu_model_runner",
        ):
            try:
                mod = __import__(mod_name, fromlist=["GPUModelRunner"])
                cls = getattr(mod, "GPUModelRunner", None)
                if cls is not None:
                    model_runner_cls = cls
                    break
            except (ImportError, AttributeError, RuntimeError, OSError):
                continue
        if model_runner_cls is None:
            return False

    orig_load = getattr(model_runner_cls, "load_model", None)
    if not callable(orig_load):
        return False
    if getattr(orig_load, "_ds41_1214_post_load_trim_wrapped", False):
        if is_default:
            _STATE["post_load_trim_hook"] = True
        return True

    def _wrapped_load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig_load(self, *args, **kwargs)
        trim_enabled = os.environ.get(
            "SPARK_TRELLISMX_POST_LOAD_TRIM", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        if trim_enabled and TrellisMXHybridConfig.from_env().enabled:
            try:
                from .hybrid_moe import reclaim_post_load_host_memory

                reclaim_post_load_host_memory(clear_program_cache=True)
            except Exception:
                logger.debug("Post-load TrellisMX memory trim skipped", exc_info=True)
        try:
            from .attach_ledger import start_attach_heartbeat_reporter

            start_attach_heartbeat_reporter()
        except Exception:
            pass
        return result

    _wrapped_load_model._ds41_1214_post_load_trim_wrapped = True  # type: ignore[attr-defined]
    model_runner_cls.load_model = _wrapped_load_model
    if is_default:
        _STATE["post_load_trim_hook"] = True
    return True


def _record_stack_attach_ledger(results: dict[str, bool]) -> None:
    """Populate the per-PID attach ledger for all non-self-recording hooks and emit one summary line."""
    from .attach_ledger import emit_startup_attach_summary, record_hook_status

    def _env_on(name: str, default: str = "1") -> bool:
        return os.environ.get(name, default).strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    trellismx_enabled = TrellisMXHybridConfig.from_env().enabled
    lm_head_mode = os.environ.get("SPARK_LM_HEAD_FP8", "0").strip().lower()
    lm_head_on = lm_head_mode not in ("", "0", "false", "no", "off")

    # Hooks that do not self-record detailed telemetry are classified here cleanly
    specs: list[tuple[str, bool, str, str, str]] = [
        (
            "cli_hook",
            True,
            "vllm.engine.arg_utils not importable",
            "Run inside vLLM environment",
            "",
        ),
        (
            "encoding_hook",
            _env_on("ENABLE_1214_ENCODING_PATCH", "1"),
            "deepseek_v41_1214_encoding unavailable",
            "Ensure patches/deepseek_v41_1214_encoding.py is on PYTHONPATH",
            "ENABLE_1214_ENCODING_PATCH=0",
        ),
        (
            "quant_hook",
            trellismx_enabled,
            "spark_ds41.model.quant_config not importable",
            "Run inside spark-ds41f worker container",
            "SPARK_TRELLISMX_DIR unset (native MXFP4 mode)",
        ),
        (
            "loader_hook",
            trellismx_enabled,
            "spark_ds41 DirectModelLoader not importable",
            "Run inside spark-ds41f worker container",
            "SPARK_TRELLISMX_DIR unset (native MXFP4 mode)",
        ),
        (
            "pynccl_uint32_hook",
            True,
            "vllm PyNcclCommunicator not importable",
            "Run inside vLLM GPU worker container",
            "",
        ),
        (
            "engram_pin_scales_hook",
            True,
            "spark_ds41 Engram module not importable",
            "Run inside spark-ds41f worker container",
            "",
        ),
        (
            "sink_merge_slice_hook",
            True,
            "spark_ds41 SinkSampler not importable",
            "Run inside spark-ds41f worker container",
            "",
        ),
        (
            "sink_request_error_hook",
            _env_on("SPARK_SINK_REQUEST_ERROR_GUARD", "1"),
            "spark_ds41.scheduler.mixin.SparkSchedulerMixin not importable",
            "Run inside spark-ds41f EngineCore container",
            "SPARK_SINK_REQUEST_ERROR_GUARD=0",
        ),
        (
            "post_load_trim_hook",
            _env_on("SPARK_TRELLISMX_POST_LOAD_TRIM", "1"),
            "vllm GPUModelRunner not importable",
            "Run inside vLLM GPU worker container",
            "SPARK_TRELLISMX_POST_LOAD_TRIM=0",
        ),
        (
            "sparse_cudagraph_hook",
            _env_on("SPARK_SPARSE_CUDAGRAPH", "1"),
            "vllm CudagraphManager not importable",
            "Run inside vLLM GPU worker container",
            "SPARK_SPARSE_CUDAGRAPH=0",
        ),
        (
            "dspark_chained_hook",
            _env_on("SPARK_DSPARK_CHAINED", "0"),
            "spark_ds41 DSparkSpeculator not importable",
            "Run inside spark-ds41f GPU worker container",
            "SPARK_DSPARK_CHAINED=0 (opt-in disabled)",
        ),
        (
            "nvme_kv_connector_hook",
            True,
            "vllm OffloadingSpecFactory not importable",
            "Run inside vLLM container with OffloadingConnector",
            "",
        ),
        (
            "engram_early_prefetch_hook",
            _env_on("SPARK_ENGRAM_EARLY_PREFETCH", "1"),
            "spark_ds41 Engram prefetch target not importable",
            "Run inside spark-ds41f GPU worker container",
            "SPARK_ENGRAM_EARLY_PREFETCH=0",
        ),
        (
            "kv_prewarm_router_hook",
            True,
            "vllm api_server routers not importable in this process",
            "Expected on GPU worker; active on APIServer process",
            "",
        ),
        (
            "lm_head_fp8_hook",
            lm_head_on,
            "vllm LogitsProcessor not importable",
            "Run inside vLLM GPU worker container",
            "SPARK_LM_HEAD_FP8=off",
        ),
        (
            "dynamic_mixed_prefill_hook",
            os.environ.get("SPARK_DYNAMIC_MIXED_PREFILL", "1").strip().lower()
            not in ("0", "false", "no", "off"),
            "Scheduler._spark_context_aware_chunk_threshold not found",
            "Verify spark-ds41f-1221 vLLM scheduler is installed",
            "SPARK_DYNAMIC_MIXED_PREFILL=0",
        ),
        (
            "short_indexer_skip_hook",
            os.environ.get("SPARK_SHORT_INDEXER_SKIP", "1").strip().lower()
            not in ("0", "false", "no", "off"),
            "DeepseekV4Attention._run_indexer not found",
            "Verify spark_ds41 attention module is installed",
            "SPARK_SHORT_INDEXER_SKIP=0",
        ),
        (
            "copy_first_hook",
            os.environ.get("SPARK_COPY_FIRST", "1").strip().lower()
            not in ("0", "false", "no", "off"),
            "DSparkSpeculator.propose not found",
            "Verify spark_ds41 DSparkSpeculator is installed",
            "SPARK_COPY_FIRST=0",
        ),
        (
            "vision_mxfp8_hook",
            _env_on("SPARK_V080_VISION_MXFP8", "0"),
            "spark_ds41.model.tilelang_vision not importable",
            "Run inside spark-ds41f GPU worker container",
            "SPARK_V080_VISION_MXFP8=0 (research opt-in disabled)",
        ),
    ]
    for name, cfg_enabled, off_reason, off_fix, idle_reason in specs:
        ok = bool(results.get(name, False))
        if ok and cfg_enabled:
            record_hook_status(name, "on")
        elif ok:
            record_hook_status(name, "idle", reason=idle_reason)
        elif not cfg_enabled and idle_reason:
            record_hook_status(name, "idle", reason=idle_reason)
        else:
            record_hook_status(name, "off", reason=off_reason, fix=off_fix)

    try:
        emit_startup_attach_summary()
    except Exception:
        logger.debug("Startup attach summary emission skipped", exc_info=True)


def register_1214_stack() -> dict[str, bool]:
    """Entry point registered under ``vllm.general_plugins`` (and safe via sitecustomize)."""
    from .copy_drafter_dual_window_hook import install_copy_drafter_dual_window_hook
    from .copy_first_hook import install_copy_first_hook
    from .cross_session_copy_hook import install_cross_session_copy_hook
    from .dspark_chained_hook import install_dspark_chained_hook
    from .dynamic_mixed_prefill_hook import install_dynamic_mixed_prefill_hook
    from .engram_prefetch_hook import install_engram_early_prefetch_hook
    from .expert_budget_hook import install_expert_budget_hook
    from .headless_inline_core_hook import install_headless_inline_core_hook
    from .kv_prewarm_hook import install_kv_prewarm_router_hook
    from .lm_head_fp8_hook import install_lm_head_fp8_hook
    from .nvme_kv_connector import install_nvme_kv_connector_hook
    from .scheduler_priority_hook import install_scheduler_priority_hook
    from .short_indexer_skip_hook import install_short_indexer_skip_hook
    from .sink_request_error_hook import install_sink_request_error_hook
    from .sparse_cudagraph_hook import install_sparse_cudagraph_hook
    from .v070_spec_hooks import install_v080_spec_hooks
    from .vision_mxfp8_hook import install_vision_mxfp8_hook

    # Install lm_head_fp8_hook BEFORE post_load_trim_hook so on GPUModelRunner.load_model
    # return, online FP8 lm_head drops the 631 MiB BF16 weight first and post_load_trim_hook
    # runs reclaim_post_load_host_memory (gc + empty_cache + malloc_trim) immediately after.
    lm_head_ok = install_lm_head_fp8_hook()
    vision_mxfp8_ok = install_vision_mxfp8_hook()
    v080_spec_res = install_v080_spec_hooks()
    results = {
        "cli_hook": install_cli_arg_hook(),
        "encoding_hook": install_1214_encoding_hook(),
        "quant_hook": install_quant_config_hook(),
        "loader_hook": install_direct_loader_skip_hook(),
        "pynccl_uint32_hook": install_pynccl_uint32_hook(),
        "engram_pin_scales_hook": install_engram_pin_scales_hook(),
        "sink_merge_slice_hook": install_sink_merge_slice_hook(),
        "sink_request_error_hook": install_sink_request_error_hook(),
        "post_load_trim_hook": install_post_load_memory_trim_hook(),
        "sparse_cudagraph_hook": install_sparse_cudagraph_hook(),
        "dspark_chained_hook": install_dspark_chained_hook(),
        "nvme_kv_connector_hook": install_nvme_kv_connector_hook(),
        "engram_early_prefetch_hook": install_engram_early_prefetch_hook(),
        "kv_prewarm_router_hook": install_kv_prewarm_router_hook(),
        "lm_head_fp8_hook": lm_head_ok,
        "cross_session_copy_hook": install_cross_session_copy_hook(),
        "expert_budget_hook": install_expert_budget_hook(),
        "headless_inline_core_hook": install_headless_inline_core_hook(),
        "dynamic_mixed_prefill_hook": install_dynamic_mixed_prefill_hook(),
        "short_indexer_skip_hook": install_short_indexer_skip_hook(),
        "copy_first_hook": install_copy_first_hook(),
        "scheduler_priority_hook": install_scheduler_priority_hook(),
        "copy_drafter_dual_window_hook": install_copy_drafter_dual_window_hook(),
        "vision_mxfp8_hook": vision_mxfp8_ok,
        **v080_spec_res,
    }
    for key in (
        "sink_request_error_hook",
        "sparse_cudagraph_hook",
        "dspark_chained_hook",
        "nvme_kv_connector_hook",
        "engram_early_prefetch_hook",
        "kv_prewarm_router_hook",
        "lm_head_fp8_hook",
        "cross_session_copy_hook",
        "expert_budget_hook",
        "headless_inline_core_hook",
        "dynamic_mixed_prefill_hook",
        "short_indexer_skip_hook",
        "copy_first_hook",
        "scheduler_priority_hook",
        "copy_drafter_dual_window_hook",
        "v070_adaptive_tau_hook",
        "v070_row_price_hook",
        "v070_output_slice_hook",
        "v070_copy_524k_hook",
        "v080_copy_v3_hook",
        "v080_spec_ewma_hook",
        "vision_mxfp8_hook",
    ):
        _STATE[key] = results[key]
    _record_stack_attach_ledger(results)
    return results


class _LazyVllmArgUtilsFinder:
    """Zero-overhead ``sys.meta_path`` hook patching ``EngineArgs``, serve CLI, and API routers on import."""

    _TARGETS = frozenset(
        {
            "vllm.engine.arg_utils",
            "vllm.entrypoints.launchers.api_server.routers",
            "vllm.entrypoints.cli.serve",
        }
    )

    def __init__(self) -> None:
        self._remaining = set(self._TARGETS)

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in self._remaining:
            return None
        import importlib.util
        import sys

        self._remaining.discard(fullname)
        if not self._remaining and self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        orig_loader = spec.loader
        orig_exec = getattr(orig_loader, "exec_module", None)
        if callable(orig_exec):

            class _WrappedLoader:
                def create_module(self, mod_spec: Any) -> Any:
                    creator = getattr(orig_loader, "create_module", None)
                    return creator(mod_spec) if callable(creator) else None

                def exec_module(self, module: Any) -> None:
                    orig_exec(module)
                    if fullname == "vllm.engine.arg_utils":
                        engine_args = getattr(module, "EngineArgs", None)
                        if engine_args is not None:
                            install_cli_arg_hook(engine_args)
                    elif fullname == "vllm.entrypoints.launchers.api_server.routers":
                        from .kv_prewarm_hook import install_kv_prewarm_router_hook

                        install_kv_prewarm_router_hook(module)
                    elif fullname == "vllm.entrypoints.cli.serve":
                        from .headless_inline_core_hook import (
                            install_headless_inline_core_hook,
                        )

                        install_headless_inline_core_hook(module)

            spec.loader = _WrappedLoader()  # type: ignore[assignment]
        return spec


def install_lazy_cli_import_hook() -> bool:
    """Install a zero-cost lazy import watcher for ``EngineArgs``, serve CLI, & API routers."""
    import sys

    try:
        from .cuda133_compat_hook import (
            install_cuda133_cp_async_compat_hook,
            install_direct_mesh_startup_sync_hook,
        )

        install_cuda133_cp_async_compat_hook()
        install_direct_mesh_startup_sync_hook()
    except Exception:
        logger.debug("Optional CUDA 13.3 / DirectMesh startup hook skipped", exc_info=True)

    if "vllm.engine.arg_utils" in sys.modules:
        install_cli_arg_hook()
    if "vllm.entrypoints.launchers.api_server.routers" in sys.modules:
        from .kv_prewarm_hook import install_kv_prewarm_router_hook

        install_kv_prewarm_router_hook()
    if "vllm.entrypoints.cli.serve" in sys.modules:
        from .headless_inline_core_hook import install_headless_inline_core_hook

        install_headless_inline_core_hook()
    if all(t in sys.modules for t in _LazyVllmArgUtilsFinder._TARGETS):
        return True
    if any(isinstance(f, _LazyVllmArgUtilsFinder) for f in sys.meta_path):
        return True
    sys.meta_path.insert(0, _LazyVllmArgUtilsFinder())
    return True
