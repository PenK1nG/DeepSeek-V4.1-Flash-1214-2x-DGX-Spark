# SPDX-License-Identifier: Apache-2.0
"""Research-Only Direct-Load Block-32 MXFP8 Vision Tower & Aligner Hook (v0.8.0).

Controlled strictly by ``SPARK_V080_VISION_MXFP8`` (default ``0`` = disabled,
100% 0-ULP BF16 vision tower + 0-ULP text).

Architectural & Safety Invariants (closing Astra P1-18):
    1. **Two-Phase Atomic Tree Validation Before Parameter Replacement**:
       Before replacing ANY parameter on ``DeepseekV4ViT`` or ``DeepseekV4Aligner``,
       validates complete module-tree eligibility (every required ViT block's
       ``wqkv``, ``wo``, ``mlp.w1``, ``mlp.w2`` or Aligner's ``w1``, ``w2`` must
       satisfy ``N % 128 == 0, K % 64 == 0``, non-arena-backed, and valid dtype)
       AND TP collective capability (``tp_size == 1`` or ``callable(_reduce_rows)``).
       Partial conversions are strictly prohibited.
    2. **100% Contiguous 1-D Arena Workspace Views**:
       ``_VisionMXFP8ExecutionCache`` carves ``xq``, ``sf``, and ``small_out_pad``
       from flat 1-D storage buffers via ``buf[:rows * cols].view(rows, cols)``
       so narrower ``(rows, k)`` / ``(tile_m, n)`` projections always have exact
       contiguous ``(cols, 1)`` strides (never inheriting ``max_k`` / ``max_n``
       parent row strides).
    3. **Fail-Closed TP Reductions & Zero CUDA FP32 Dequant Fallback**:
       ``tp_size > 1`` raises ``RuntimeError`` if ``_reduce_rows`` is missing
       (never leaving ``branch`` or ``out`` unwritten). On CUDA devices,
       ``_VisionMXFP8ExecutionCache`` and ``vision_mxfp8_project`` require bound
       TileLang MXFP8 kernels and strictly forbid falling back to large transient
       FP32 weight/activation dequantization on GB10 UMA.
    4. **Zero BF16 Arena Allocation & Strict 0-ULP Text Isolation**:
       Pre-allocates 1-byte ``float8_e4m3fn`` + packed ``uint8`` UE8M0 scales at
       meta/deferred stage BEFORE ``bind_weight_arena`` (462.45 MiB vs 924.00 MiB,
       saving +461.55 MiB/rank replicated / +230.78 MiB/rank TP=2 sharded with
       zero post-load ``free()``). ``patch_embed.proj`` (``K=588``) and 100% of
       ``language_model`` / text paths remain untouched.

Pure-stdlib at module import time (zero eager ``torch`` / ``numpy`` imports).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import logging
import os
import sys
from typing import Any

logger = logging.getLogger(__name__)

FP8_E4M3_MAX: float = 448.0
_HOOK_INSTALLED: bool = False

_FORBIDDEN_TEXT_SUBSTRINGS: tuple[str, ...] = (
    "language_model",
    "embed_tokens",
    "lm_head",
    "hc_head",
    "mtp",
    "patch_embed",
    "norm",
    "router",
    "gate_proj_bias",
    "image_start",
    "image_end",
    "image_newline",
)


class _VisionMXFP8OnlineQuantMarker:
    """Marks converted vision ``_Linear`` modules as online-quantized for
    ``DefaultModelLoader.track_weights_loading``."""

    uses_meta_device: bool = True


_ONLINE_QUANT_MARKER = _VisionMXFP8OnlineQuantMarker()


@dataclass(frozen=True)
class VisionMXFP8Config:
    """Runtime configuration for research-only Vision Tower + Aligner MXFP8."""

    enabled: bool = False

    @classmethod
    def from_env(cls) -> "VisionMXFP8Config":
        raw = os.environ.get("SPARK_V080_VISION_MXFP8", "0").strip().lower()
        if raw in ("1", "true", "yes", "on", "mxfp8", "auto"):
            return cls(enabled=True)
        return cls(enabled=False)


def packed_scale_u8_cols(k: int) -> int:
    """Number of ``uint8`` bytes per scale row (padded to 4-byte ``uint32`` words)."""
    if k <= 0 or k % 32 != 0:
        raise ValueError(f"Block-32 MXFP8 requires positive K divisible by 32, got {k}")
    words = (k + 127) // 128
    return 4 * words


def is_eligible_vision_linear(module_path: str, linear: Any) -> bool:
    """Return True iff ``linear`` is an eligible 2-D Vision/Aligner projection."""
    lowered = (module_path or "").lower()
    for bad in _FORBIDDEN_TEXT_SUBSTRINGS:
        if bad in lowered:
            return False
    if getattr(linear, "_ds41_vision_mxfp8_meta", None) is not None:
        return False
    shard_dim = getattr(linear, "shard_dim", None)
    if shard_dim not in (None, 0, 1):
        return False
    parts = int(getattr(linear, "parts", 1))
    if parts <= 0 or (shard_dim == 1 and parts != 1):
        return False
    weight = getattr(linear, "weight", None)
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return False
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n < 128 or k < 64 or (n % 128) != 0 or (k % 64) != 0 or (n % parts) != 0:
        return False
    dtype_str = str(getattr(weight, "dtype", "")).lower()
    if not any(dt in dtype_str for dt in ("bfloat16", "float16", "float32")):
        return False
    return True


def quantize_block32_mxfp8(w_2d: Any) -> tuple[Any, Any]:
    """Quantize ``[N, K]`` BF16/FP16/FP32 weight into ``(w_fp8, packed_exp_u8)``."""
    import torch

    if w_2d.ndim != 2:
        raise ValueError(f"Expected 2-D tensor, got shape {tuple(w_2d.shape)}")
    n, k = int(w_2d.shape[0]), int(w_2d.shape[1])
    if n % 32 != 0 or k % 32 != 0:
        raise ValueError(f"Block-32 MXFP8 requires N={n}, K={k} divisible by 32")

    w_blocks = w_2d.float().reshape(n // 32, 32, k // 32, 32)
    amax = w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    exp_u8 = (
        (torch.ceil(torch.log2(amax / FP8_E4M3_MAX)).to(torch.int32) + 127)
        .clamp(1, 254)
        .to(torch.uint8)
    )
    scale_f32 = torch.pow(2.0, exp_u8.to(torch.float32) - 127.0)
    w_q = (w_blocks / scale_f32[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    fp8_dtype = getattr(torch, "float8_e4m3fn", torch.int8)
    w_fp8 = w_q.to(fp8_dtype).reshape(n, k).contiguous()

    u8_cols = packed_scale_u8_cols(k)
    raw_cols = k // 32
    if u8_cols > raw_cols:
        padded_u8 = torch.full(
            (n // 32, u8_cols), 127, dtype=torch.uint8, device=exp_u8.device
        )
        padded_u8[:, :raw_cols].copy_(exp_u8)
    else:
        padded_u8 = exp_u8.contiguous()
    return w_fp8, padded_u8


def quantize_activation_rowblock32_mxfp8(x_2d: Any) -> tuple[Any, Any]:
    """CPU/offline unit-test per-row Block-32 MXFP8 activation cast (1x32 UE8M0)."""
    import torch

    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if k % 32 != 0:
        raise ValueError(f"Activation K={k} must be divisible by 32")
    if m == 0:
        fp8_dtype = getattr(torch, "float8_e4m3fn", torch.int8)
        return (
            torch.empty((0, k), dtype=fp8_dtype, device=x_2d.device),
            torch.empty((0, k // 32), dtype=torch.uint8, device=x_2d.device),
        )
    x_blocks = x_2d.float().reshape(m, k // 32, 32)
    amax = x_blocks.abs().amax(dim=-1).clamp(min=1e-12)
    exp_u8 = (
        (torch.ceil(torch.log2(amax / FP8_E4M3_MAX)).to(torch.int32) + 127)
        .clamp(1, 254)
        .to(torch.uint8)
    )
    scale_f32 = torch.pow(2.0, exp_u8.to(torch.float32) - 127.0)
    fp8_dtype = getattr(torch, "float8_e4m3fn", torch.int8)
    x_fp8 = (
        (x_blocks / scale_f32[:, :, None])
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(fp8_dtype)
        .reshape(m, k)
    )
    return x_fp8, exp_u8


def _materialize_checkpoint_source(loaded_weight: Any) -> Any:
    try:
        from spark_ds41.direct_io.weight_transfer import (
            is_weight_transfer_active,
            materialize_weight,
        )

        if is_weight_transfer_active() or getattr(loaded_weight, "is_meta", False):
            return materialize_weight(loaded_weight)
    except ImportError:
        pass
    return loaded_weight


def _extract_tp_linear_shard(linear: Any, src_weight: Any, n: int, k: int) -> Any:
    import torch

    shard_dim = getattr(linear, "shard_dim", None)
    tp_size = int(getattr(linear, "tp_size", 1))
    tp_rank = int(getattr(linear, "tp_rank", 0))
    parts = int(getattr(linear, "parts", 1))
    full_features = getattr(linear, "full_features", None)

    if shard_dim is None or (tuple(src_weight.shape) == (n, k) and tp_size == 1):
        if tuple(src_weight.shape) != (n, k):
            raise ValueError(
                f"Expected unsharded weight shape {(n, k)}, got {tuple(src_weight.shape)}"
            )
        return src_weight

    out = torch.zeros((n, k), dtype=src_weight.dtype, device=src_weight.device)
    if shard_dim == 1:
        full_in = (
            int(full_features) if full_features is not None else int(src_weight.shape[1])
        )
        start = min(tp_rank * k, full_in)
        end = min((tp_rank + 1) * k, full_in)
        valid = max(0, end - start)
        if valid > 0:
            out[:, :valid].copy_(src_weight[:, start:end])
        return out

    local_part = n // parts
    full_part = (
        int(full_features)
        if full_features is not None
        else int(src_weight.shape[0]) // parts
    )
    start = min(tp_rank * local_part, full_part)
    end = min((tp_rank + 1) * local_part, full_part)
    valid = max(0, end - start)
    for p in range(parts):
        if valid > 0:
            out[p * local_part : p * local_part + valid].copy_(
                src_weight[p * full_part + start : p * full_part + end]
            )
    return out


def _set_param_weight_loader(param: Any, loader_fn: Any) -> None:
    try:
        from vllm.model_executor.utils import set_weight_attrs

        set_weight_attrs(param, {"weight_loader": loader_fn})
    except ImportError:
        param.weight_loader = loader_fn


@dataclass(frozen=True)
class VisionLinearMXFP8Meta:
    """Metadata attached to a pre-allocated MXFP8 Vision/Aligner ``_Linear``."""

    module_path: str
    n: int
    k: int
    orig_dtype: Any
    orig_bf16_bytes: int
    mxfp8_total_bytes: int

    @property
    def saved_bytes(self) -> int:
        return self.orig_bf16_bytes - self.mxfp8_total_bytes


@dataclass
class _StagedVisionLinearMXFP8:
    """Staged replacement for a single ``_Linear`` enabling atomic commit & rollback."""

    linear: Any
    orig_weight: Any
    had_weight_scale: bool
    orig_weight_scale: Any
    had_quant_method: bool
    orig_quant_method: Any
    had_meta: bool
    orig_meta: Any
    new_weight: Any
    weight_scale: Any
    meta: VisionLinearMXFP8Meta

    def commit(self) -> VisionLinearMXFP8Meta:
        try:
            self.linear.weight = self.new_weight
            self.linear.weight_scale = self.weight_scale
            self.linear.quant_method = _ONLINE_QUANT_MARKER
            self.linear._ds41_vision_mxfp8_meta = self.meta
            return self.meta
        except BaseException:
            self.rollback()
            raise

    def rollback(self) -> None:
        self.linear.weight = self.orig_weight
        if self.had_weight_scale:
            self.linear.weight_scale = self.orig_weight_scale
        elif hasattr(self.linear, "weight_scale"):
            delattr(self.linear, "weight_scale")
        if self.had_quant_method:
            self.linear.quant_method = self.orig_quant_method
        elif hasattr(self.linear, "quant_method"):
            delattr(self.linear, "quant_method")
        if self.had_meta:
            self.linear._ds41_vision_mxfp8_meta = self.orig_meta
        elif hasattr(self.linear, "_ds41_vision_mxfp8_meta"):
            delattr(self.linear, "_ds41_vision_mxfp8_meta")


def _stage_vision_linear_for_direct_mxfp8(
    linear: Any,
    *,
    module_path: str = "",
) -> _StagedVisionLinearMXFP8 | None:
    """Stage ``new_weight`` and ``weight_scale`` allocations without mutating ``linear``."""
    import torch

    if not is_eligible_vision_linear(module_path, linear):
        return None
    orig_weight = linear.weight
    if getattr(orig_weight, "_direct_arena_backed", False):
        raise RuntimeError(
            f"Refusing post-arena MXFP8 conversion on {module_path or linear!r}: "
            "vision_mxfp8_hook must pre-allocate FP8+UE8M0 BEFORE bind_weight_arena"
        )

    n, k = int(orig_weight.shape[0]), int(orig_weight.shape[1])
    orig_dtype = orig_weight.dtype
    orig_elem_bytes = int(orig_weight.element_size())
    orig_bf16_bytes = n * k * orig_elem_bytes
    target_device = orig_weight.device
    was_deferred = bool(getattr(orig_weight, "_direct_deferred_alloc", False))
    was_offload = bool(getattr(orig_weight, "_direct_offload_arena", False))

    fp8_dtype = getattr(torch, "float8_e4m3fn", torch.int8)
    u8_cols = packed_scale_u8_cols(k)

    new_weight = torch.nn.Parameter(
        torch.empty((n, k), dtype=fp8_dtype, device=target_device),
        requires_grad=False,
    )
    weight_scale = torch.nn.Parameter(
        torch.empty((n // 32, u8_cols), dtype=torch.uint8, device=target_device),
        requires_grad=False,
    )
    if not getattr(weight_scale, "is_meta", False) and not was_deferred:
        weight_scale.data.fill_(127)

    for p in (new_weight, weight_scale):
        if was_deferred:
            p._direct_deferred_alloc = True  # type: ignore[attr-defined]
        if was_offload:
            p._direct_offload_arena = True  # type: ignore[attr-defined]

    def _direct_mxfp8_weight_loader(param: Any, loaded_weight: Any) -> None:
        if getattr(param, "is_meta", False):
            return
        src = _materialize_checkpoint_source(loaded_weight)
        shard = _extract_tp_linear_shard(linear, src, n, k)
        w_fp8, exp_u8 = quantize_block32_mxfp8(shard)
        linear.weight.data.copy_(w_fp8.to(device=linear.weight.data.device))
        linear.weight_scale.data.copy_(
            exp_u8.to(device=linear.weight_scale.data.device)
        )
        del shard, src, w_fp8, exp_u8

    _set_param_weight_loader(new_weight, _direct_mxfp8_weight_loader)
    _set_param_weight_loader(
        weight_scale,
        lambda param, loaded_weight: param.data.copy_(loaded_weight),
    )

    meta = VisionLinearMXFP8Meta(
        module_path=module_path,
        n=n,
        k=k,
        orig_dtype=orig_dtype,
        orig_bf16_bytes=orig_bf16_bytes,
        mxfp8_total_bytes=int(
            n * k * new_weight.element_size()
            + (n // 32) * u8_cols * weight_scale.element_size()
        ),
    )
    return _StagedVisionLinearMXFP8(
        linear=linear,
        orig_weight=orig_weight,
        had_weight_scale=hasattr(linear, "weight_scale"),
        orig_weight_scale=getattr(linear, "weight_scale", None),
        had_quant_method=hasattr(linear, "quant_method"),
        orig_quant_method=getattr(linear, "quant_method", None),
        had_meta=hasattr(linear, "_ds41_vision_mxfp8_meta"),
        orig_meta=getattr(linear, "_ds41_vision_mxfp8_meta", None),
        new_weight=new_weight,
        weight_scale=weight_scale,
        meta=meta,
    )


def prepare_vision_linear_for_direct_mxfp8(
    linear: Any,
    *,
    module_path: str = "",
) -> VisionLinearMXFP8Meta | None:
    """Convert ``linear`` IN PLACE at meta/deferred stage BEFORE ``bind_weight_arena``."""
    staged = _stage_vision_linear_for_direct_mxfp8(linear, module_path=module_path)
    if staged is None:
        return None
    try:
        return staged.commit()
    except BaseException:
        staged.rollback()
        raise


def _collect_and_validate_required_tree_targets(
    root_module: Any,
    *,
    prefix: str,
    reduce_fn: Any | None = None,
) -> list[tuple[str, Any]]:
    """Two-phase atomic validation: collect EVERY projection that forward_batch
    will execute and verify 100% eligibility + TP reduction capability BEFORE
    mutating any parameter. Raises ``ValueError`` / ``RuntimeError`` on partial
    or unsupported trees."""
    tp_size = int(getattr(root_module, "tp_size", 1))
    if tp_size > 1 and not callable(reduce_fn):
        raise RuntimeError(
            f"Refusing {prefix} MXFP8 conversion for tp_size={tp_size} without callable _reduce_rows"
        )

    targets: list[tuple[str, Any]] = []
    blocks = getattr(root_module, "blocks", None)
    if blocks is not None:
        block_list = list(blocks)
        if not block_list:
            raise ValueError(f"{prefix} has zero transformer blocks")
        for idx, blk in enumerate(block_list):
            attn = getattr(blk, "attn", None)
            mlp = getattr(blk, "mlp", None)
            for rel_name, lin in (
                (f"{prefix}.blocks.{idx}.attn.wqkv", getattr(attn, "wqkv", None)),
                (f"{prefix}.blocks.{idx}.attn.wo", getattr(attn, "wo", None)),
                (f"{prefix}.blocks.{idx}.mlp.w1", getattr(mlp, "w1", None)),
                (f"{prefix}.blocks.{idx}.mlp.w2", getattr(mlp, "w2", None)),
            ):
                if lin is None:
                    raise ValueError(f"Missing required ViT projection {rel_name}")
                targets.append((rel_name, lin))
    elif hasattr(root_module, "w1") and hasattr(root_module, "w2"):
        targets.append((f"{prefix}.w1", getattr(root_module, "w1")))
        targets.append((f"{prefix}.w2", getattr(root_module, "w2")))
    else:
        for sub_name, sub_mod in root_module.named_modules():
            full_path = f"{prefix}.{sub_name}" if sub_name else prefix
            if any(bad in full_path.lower() for bad in _FORBIDDEN_TEXT_SUBSTRINGS):
                continue
            w = getattr(sub_mod, "weight", None)
            if w is not None and getattr(w, "ndim", 0) == 2:
                targets.append((full_path, sub_mod))
        if not targets:
            raise ValueError(f"No 2-D vision projections found under {prefix!r}")

    for full_path, lin in targets:
        orig_w = getattr(lin, "weight", None)
        if orig_w is not None and getattr(orig_w, "_direct_arena_backed", False):
            raise RuntimeError(
                f"Refusing post-arena MXFP8 conversion on {full_path}: "
                "must run before bind_weight_arena"
            )
        if not is_eligible_vision_linear(full_path, lin):
            shape = tuple(getattr(orig_w, "shape", ()))
            raise ValueError(
                f"Ineligible vision projection {full_path} shape={shape}; "
                "aborting entire tree conversion to prevent partial activation"
            )
    return targets


def prepare_vision_module_tree_for_direct_mxfp8(
    root_module: Any,
    *,
    prefix: str = "vision",
    reduce_fn: Any | None = None,
) -> list[VisionLinearMXFP8Meta]:
    """Atomically validate and pre-convert ALL required projections under ``vision`` or ``aligner``.

    Never performs partial conversion: if any required projection or TP reduction
    capability fails validation, zero parameters are modified and
    ``_ds41_vision_mxfp8_active`` remains unset/False.
    """
    if root_module is None:
        return []
    lowered_prefix = prefix.lower()
    if any(bad in lowered_prefix for bad in ("language_model", "mtp", "lm_head")):
        raise ValueError(f"Refusing to convert text module tree {prefix!r}")

    targets = _collect_and_validate_required_tree_targets(
        root_module, prefix=prefix, reduce_fn=reduce_fn
    )
    # Phase 2: Stage ALL tensor/parameter allocations BEFORE mutating any module.
    staged_list: list[_StagedVisionLinearMXFP8] = []
    for full_path, lin in targets:
        staged = _stage_vision_linear_for_direct_mxfp8(lin, module_path=full_path)
        if staged is None:
            raise RuntimeError(
                f"Validated projection {full_path} unexpectedly failed staging"
            )
        staged_list.append(staged)

    # Phase 3: Transactional commit with full reverse-order rollback on any exception.
    committed: list[_StagedVisionLinearMXFP8] = []
    converted: list[VisionLinearMXFP8Meta] = []
    try:
        for staged in staged_list:
            meta = staged.commit()
            committed.append(staged)
            converted.append(meta)
        root_module._ds41_vision_mxfp8_active = True
        root_module._ds41_vision_mxfp8_converted = converted
    except BaseException:
        for staged in reversed(committed):
            staged.rollback()
        if hasattr(root_module, "_ds41_vision_mxfp8_active"):
            root_module._ds41_vision_mxfp8_active = False
        if hasattr(root_module, "_ds41_vision_mxfp8_converted"):
            delattr(root_module, "_ds41_vision_mxfp8_converted")
        raise
    return converted


class _VisionMXFP8ExecutionCache:
    """Pre-compiled TileLang MXFP8 kernels & flat 1-D contiguous activation scratch.

    Carves ``[rows, k]`` and ``[tile_m, n]`` views from flat 1-D buffers so every
    narrower projection gets exact contiguous ``(cols, 1)`` strides. Fails closed
    during ``_bind()`` on CUDA if TileLang MXFP8 binding fails.
    """

    def __init__(
        self,
        *,
        device: Any,
        max_rows: int,
        shapes: list[tuple[int, int]],
        swiglu_two_inter: int = 0,
        tl_ops_override: dict[str, Any] | None = None,
    ) -> None:
        import torch

        self.device = device
        self.max_rows = int(max_rows)
        self.max_k = max((k for _, k in shapes), default=0)
        self.max_n = max((n for n, _ in shapes), default=0)
        self.tl_ops: dict[str, Any] | None = None
        self.gemms_large: dict[tuple[int, int], Any] = {}
        self.gemms_small: dict[tuple[int, int, int], Any] = {}
        self.xq_flat: Any | None = None
        self.sf_flat: Any | None = None
        self.small_out_flat: Any | None = None
        self.swiglu_flat: Any | None = None

        if swiglu_two_inter > 0:
            self.swiglu_flat = torch.empty(
                (self.max_rows * int(swiglu_two_inter),),
                dtype=torch.bfloat16,
                device=device,
            )

        is_cuda = getattr(device, "type", "") == "cuda"
        if (is_cuda or tl_ops_override is not None) and self.max_k > 0:
            if tl_ops_override is not None:
                self.tl_ops = dict(tl_ops_override)
            else:
                try:
                    from spark_ds41.tilelang import pdl as _pdl
                    from spark_ds41.tilelang.gemm import (
                        mxfp8_gemm as _mxfp8_gemm,
                        mxfp8_gemm_decode as _mxfp8_gemm_decode,
                        scale_words as _scale_words,
                    )

                    self.tl_ops = {
                        "pdl": _pdl,
                        "mxfp8_gemm": _mxfp8_gemm,
                        "mxfp8_gemm_decode": _mxfp8_gemm_decode,
                        "scale_words": _scale_words,
                    }
                except Exception as exc:
                    raise RuntimeError(
                        "Failed to bind TileLang MXFP8 vision kernels on CUDA; "
                        "refusing transient FP32 dequant fallback on GB10 UMA"
                    ) from exc

            scale_words_fn = self.tl_ops["scale_words"]
            mxfp8_gemm_fn = self.tl_ops["mxfp8_gemm"]
            mxfp8_gemm_decode_fn = self.tl_ops["mxfp8_gemm_decode"]
            alloc_rows = max(self.max_rows, 64)
            max_sf_u8_cols = 4 * int(scale_words_fn(self.max_k))
            fp8_dtype = getattr(torch, "float8_e4m3fn", torch.int8)

            self.xq_flat = torch.zeros(
                (alloc_rows * self.max_k,), dtype=fp8_dtype, device=device
            )
            self.sf_flat = torch.zeros(
                (alloc_rows * max_sf_u8_cols,), dtype=torch.uint8, device=device
            )
            self.small_out_flat = torch.empty(
                (64 * self.max_n,), dtype=torch.bfloat16, device=device
            )
            for shape_nk in sorted(set(shapes)):
                n_dim, k_dim = shape_nk
                self.gemms_large[shape_nk] = mxfp8_gemm_fn(n_dim, k_dim)
                for tile_m in (16, 32, 64):
                    self.gemms_small[(n_dim, k_dim, tile_m)] = mxfp8_gemm_decode_fn(
                        n_dim, k_dim, tile_m
                    )

    def slice_xq(self, rows: int, k: int) -> Any:
        assert self.xq_flat is not None
        return self.xq_flat[: rows * k].view(rows, k)

    def slice_sf(self, rows: int, sf_u8_cols: int) -> Any:
        assert self.sf_flat is not None
        return self.sf_flat[: rows * sf_u8_cols].view(rows, sf_u8_cols)

    def slice_small_out(self, tile_m: int, n: int) -> Any:
        assert self.small_out_flat is not None
        return self.small_out_flat[: tile_m * n].view(tile_m, n)

    def slice_swiglu(self, rows: int, two_inter: int) -> Any:
        assert self.swiglu_flat is not None
        return self.swiglu_flat[: rows * two_inter].view(rows, two_inter)


def _apply_vision_swiglu(gate_up_bf16: Any, dst_bf16: Any) -> Any:
    import torch

    inter = int(dst_bf16.shape[1])
    g = gate_up_bf16[:, :inter].to(torch.float32)
    u = gate_up_bf16[:, inter : 2 * inter].to(torch.float32)
    silu = (g * torch.sigmoid(g)).to(torch.bfloat16).to(torch.float32)
    dst_bf16.copy_((silu * u).to(torch.bfloat16))
    return dst_bf16


def _apply_vision_gelu_table(biased_bf16: Any, gelu_table: Any, dst_bf16: Any) -> Any:
    import torch

    idx = biased_bf16.view(torch.int16).to(torch.int32) & 0xFFFF
    dst_bf16.copy_(gelu_table.index_select(0, idx.reshape(-1)).reshape(biased_bf16.shape))
    return dst_bf16


def vision_mxfp8_project(
    x_bf16: Any,
    linear: Any,
    out_bf16: Any,
    *,
    cache: _VisionMXFP8ExecutionCache | None = None,
    gelu_table: Any | None = None,
    swiglu_dst: Any | None = None,
) -> Any:
    """Execute ``out = bf16(MXFP8(x_bf16) @ MXFP8(linear.weight)^T [+ bias])``."""
    import torch

    meta: VisionLinearMXFP8Meta | None = getattr(
        linear, "_ds41_vision_mxfp8_meta", None
    )
    if meta is None:
        raise RuntimeError("vision_mxfp8_project called on non-MXFP8 linear")
    rows = int(x_bf16.shape[0])
    n, k = meta.n, meta.k
    if tuple(out_bf16.shape) != (rows, n) or not out_bf16.is_contiguous():
        raise ValueError(
            f"vision_mxfp8_project output must be contiguous {(rows, n)}, "
            f"got shape={tuple(out_bf16.shape)} contiguous={out_bf16.is_contiguous()}"
        )
    if rows == 0:
        return swiglu_dst if swiglu_dst is not None else out_bf16

    x_contig = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
    if x_contig.dtype != torch.bfloat16:
        x_contig = x_contig.to(torch.bfloat16)

    bias = getattr(linear, "bias", None)
    if (
        bias is not None
        and getattr(linear, "shard_dim", None) == 1
        and int(getattr(linear, "tp_rank", 0)) != 0
    ):
        bias = None

    raw_dst = out_bf16
    is_cuda = getattr(x_contig.device, "type", "") == "cuda"
    has_tl = cache is not None and cache.tl_ops is not None

    if is_cuda and not has_tl:
        raise RuntimeError(
            "Refusing transient FP32 dequantization fallback on CUDA device; "
            "TileLang MXFP8 vision execution cache was not bound"
        )

    if has_tl:
        assert cache is not None and cache.tl_ops is not None
        pdl = cache.tl_ops["pdl"]
        scale_words_fn = cache.tl_ops["scale_words"]
        sf_u8_cols = 4 * int(scale_words_fn(k))
        w_scales_u32 = linear.weight_scale.view(torch.uint32)
        if rows <= 64 and (n, k, 16) in cache.gemms_small:
            tile_m = 16 if rows <= 16 else (32 if rows <= 32 else 64)
            xq_tile = cache.slice_xq(tile_m, k)
            sf_tile = cache.slice_sf(tile_m, sf_u8_cols)
            if tile_m > rows:
                xq_tile[rows:tile_m].zero_()
                sf_tile[rows:tile_m].fill_(127)
            pdl.per_token_cast(
                x_contig,
                "e4m3",
                32,
                round_sf=True,
                use_packed_ue8m0=True,
                out=(xq_tile[:rows], sf_tile[:rows]),
            )
            out_pad = cache.slice_small_out(tile_m, n)
            gemm = cache.gemms_small[(n, k, tile_m)]
            gemm(
                xq_tile,
                linear.weight,
                sf_tile.view(torch.uint32),
                w_scales_u32,
                out_pad,
            )
            raw_dst.copy_(out_pad[:rows])
        else:
            if rows <= cache.max_rows:
                xq = cache.slice_xq(rows, k)
                sf = cache.slice_sf(rows, sf_u8_cols)
            else:
                fp8_dtype = getattr(torch, "float8_e4m3fn", torch.int8)
                xq = torch.empty((rows, k), dtype=fp8_dtype, device=x_contig.device)
                sf = torch.empty(
                    (rows, sf_u8_cols), dtype=torch.uint8, device=x_contig.device
                )
            pdl.per_token_cast(
                x_contig,
                "e4m3",
                32,
                round_sf=True,
                use_packed_ue8m0=True,
                out=(xq, sf),
            )
            gemm = cache.gemms_large.get((n, k)) or cache.tl_ops["mxfp8_gemm"](n, k)
            gemm(
                xq,
                linear.weight,
                sf.view(torch.uint32),
                w_scales_u32,
                raw_dst,
            )
        if bias is not None:
            raw_dst.copy_(
                (raw_dst.to(torch.float32) + bias.to(torch.float32)).to(torch.bfloat16)
            )
    else:
        # Strict CPU-only reference Block-32 MXFP8 activation x Block-32 MXFP8 weight path
        x_fp8, x_exp_u8 = quantize_activation_rowblock32_mxfp8(x_contig)
        x_scale_f32 = torch.pow(2.0, x_exp_u8.to(torch.float32) - 127.0)
        x_deq = (
            x_fp8.to(torch.float32).reshape(rows, k // 32, 32)
            * x_scale_f32[:, :, None]
        ).reshape(rows, k)

        w_exp_u8 = linear.weight_scale[:, : k // 32]
        w_scale_f32 = torch.pow(2.0, w_exp_u8.to(torch.float32) - 127.0)
        w_deq = (
            linear.weight.to(torch.float32).reshape(n // 32, 32, k // 32, 32)
            * w_scale_f32[:, None, :, None]
        ).reshape(n, k)

        acc_f32 = torch.matmul(x_deq, w_deq.t())
        if bias is not None:
            acc_f32 = acc_f32 + bias.to(torch.float32)
        raw_dst.copy_(acc_f32.to(torch.bfloat16))

    if gelu_table is not None:
        return _apply_vision_gelu_table(raw_dst, gelu_table, raw_dst)
    if swiglu_dst is not None:
        return _apply_vision_swiglu(raw_dst, swiglu_dst)
    return raw_dst


def _resolve_tlv_reduce_fn(cls: Any, tlv_mod: Any | None) -> Any | None:
    if tlv_mod is not None:
        fn = getattr(tlv_mod, "_reduce_rows", None)
        if callable(fn):
            return fn
    owner_mod = sys.modules.get(getattr(cls, "__module__", ""))
    if owner_mod is not None:
        fn = getattr(owner_mod, "_reduce_rows", None)
        if callable(fn):
            return fn
    return None


def _patch_vit_class(vit_cls: Any, tlv_mod: Any | None = None) -> bool:
    if vit_cls is None or getattr(vit_cls, "_ds41_v080_vision_mxfp8_patched", False):
        return bool(vit_cls is not None)

    orig_init = vit_cls.__init__
    orig_kernel_calls = getattr(vit_cls, "kernel_calls", None)
    orig_bind = getattr(vit_cls, "_bind", None)
    orig_forward_batch = getattr(vit_cls, "forward_batch", None)

    def _wrapped_vit_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if not VisionMXFP8Config.from_env().enabled:
            return
        reduce_fn = _resolve_tlv_reduce_fn(vit_cls, tlv_mod)
        try:
            converted = prepare_vision_module_tree_for_direct_mxfp8(
                self, prefix="vision", reduce_fn=reduce_fn
            )
        except Exception:
            logger.warning(
                "[spark_ds41_trellismx] ViT MXFP8 pre-validation failed; retaining 100%% BF16 ViT",
                exc_info=True,
            )
            return
        if converted:
            saved_mib = sum(m.saved_bytes for m in converted) / (1024.0 * 1024.0)
            logger.info(
                "[spark_ds41_trellismx] Pre-allocated Direct-Load Block-32 MXFP8 for %d ViT projections "
                "(saving %.2f MiB/rank before bind_weight_arena; 0-ULP text untouched)",
                len(converted),
                saved_mib,
            )

    def _wrapped_vit_kernel_calls(self: Any) -> dict[str, Any]:
        calls = orig_kernel_calls(self)
        if not getattr(self, "_ds41_vision_mxfp8_active", False):
            return calls
        drop = {
            "qkv",
            "wo",
            "mlp_in",
            "mlp_out",
            "qkv_rows",
            "wo_rows",
            "mlp_in_rows",
            "mlp_out_rows",
        }
        return {k: v for k, v in calls.items() if k not in drop}

    def _wrapped_vit_bind(self: Any, calls: dict[str, Any]) -> None:
        orig_bind(self, calls)
        if not getattr(self, "_ds41_vision_mxfp8_active", False):
            return
        ws = getattr(self, "_workspace", None)
        if ws is None:
            return
        device = ws.state.device
        shapes = [
            (m.n, m.k)
            for m in getattr(self, "_ds41_vision_mxfp8_converted", ())
        ]
        self._ds41_mxfp8_cache = _VisionMXFP8ExecutionCache(
            device=device,
            max_rows=int(self.capacity),
            shapes=shapes,
            swiglu_two_inter=2 * int(self.local_inter),
        )

    def _wrapped_vit_forward_batch(
        self: Any,
        patches: Any,
        vit_grid: Any,
        *,
        out: Any | None = None,
    ) -> Any:
        if not getattr(self, "_ds41_vision_mxfp8_active", False):
            return orig_forward_batch(self, patches, vit_grid, out=out)

        import torch

        grid = [(int(h), int(w)) for h, w in vit_grid]
        sizes = [h * w for h, w in grid]
        rows = sum(sizes)
        if (
            not grid
            or any(h <= 0 or w <= 0 for h, w in grid)
            or rows != patches.shape[0]
            or rows > self.capacity
        ):
            raise ValueError(
                "vision image grid exceeds capacity or does not match patches"
            )
        if (
            patches.dtype != torch.bfloat16
            or not patches.is_contiguous()
            or patches.data_ptr() % 8
        ):
            raise ValueError("vision patches must be contiguous 8-byte aligned BF16")
        if self._kernels is None or self._workspace is None:
            raise RuntimeError("vision kernels were not prepared")

        sharded = int(self.tp_size) > 1
        reduce_fn = _resolve_tlv_reduce_fn(vit_cls, tlv_mod)
        if sharded and not callable(reduce_fn):
            raise RuntimeError(
                f"TP={self.tp_size} ViT MXFP8 forward requires callable _reduce_rows collective"
            )

        hidden = int(self.config.vision_dim)
        if out is None:
            out = torch.empty(
                (rows, hidden), dtype=torch.bfloat16, device=patches.device
            )
        if tlv_mod is not None and hasattr(tlv_mod, "_bf16_rows"):
            tlv_mod._bf16_rows(out, (rows, hidden), "vision output")

        launch, ws = self._kernels, self._workspace
        cache: _VisionMXFP8ExecutionCache | None = getattr(
            self, "_ds41_mxfp8_cache", None
        )
        state, residual = ws.state[:rows], ws.residual[:rows]
        normalized, branch = ws.normalized[:rows], ws.branch[:rows]
        qkv = ws.qkv[:rows]
        local_attended = ws.local_attended[:rows]
        local_branch = ws.local_branch[:rows]
        local_activated = ws.local_activated[:rows]
        proj = self.patch_embed.proj

        gemv_rows = 8
        if tlv_mod is not None and hasattr(getattr(tlv_mod, "kernels", None), "GEMV_ROWS"):
            gemv_rows = int(tlv_mod.kernels.GEMV_ROWS)
        if rows <= gemv_rows and "patch_rows" in launch:
            launch["patch_rows"](patches.reshape(rows, -1), proj.weight, proj.bias, state)
        else:
            launch["pad"](patches.reshape(rows, -1), ws.patches[:rows])
            launch["pad"](proj.weight, ws.patch_weight)
            launch["patch"](ws.patches[:rows], ws.patch_weight, proj.bias, state)

        norms = [block.norm1.weight for block in self.blocks] + [self.norm.weight]
        launch["norm"](state, norms[0], normalized if len(self.blocks) else out)
        spans: list[tuple[int, int, int]] = []
        offset = 0
        for (_, w), size in zip(grid, sizes):
            spans.append((offset, offset + size, w))
            offset += size

        two_inter = 2 * int(self.local_inter)
        gate_up_buf = (
            cache.slice_swiglu(rows, two_inter)
            if (cache is not None and cache.swiglu_flat is not None and rows <= cache.max_rows)
            else torch.empty(
                (rows, two_inter),
                dtype=torch.bfloat16,
                device=patches.device,
            )
        )

        for index, block in enumerate(self.blocks):
            attn, mlp = block.attn, block.mlp
            if self.valid_heads > 0:
                vision_mxfp8_project(normalized, attn.wqkv, qkv, cache=cache)
                for start, end, width in spans:
                    qkv_slice = qkv[start:end]
                    launch["rope"](qkv_slice, ws.inv_freq, width)
                    launch["attention"](qkv_slice, local_attended[start:end])
                vision_mxfp8_project(
                    local_attended, attn.wo, local_branch, cache=cache
                )
            else:
                local_branch.zero_()
            if sharded:
                assert callable(reduce_fn)
                reduce_fn(local_branch, branch, self.tp_size)
            launch["add_norm"](state, branch, block.norm2.weight, residual, normalized)
            if self.valid_inter > 0:
                vision_mxfp8_project(
                    normalized,
                    mlp.w1,
                    gate_up_buf,
                    cache=cache,
                    swiglu_dst=local_activated,
                )
                vision_mxfp8_project(
                    local_activated, mlp.w2, local_branch, cache=cache
                )
            else:
                local_branch.zero_()
            if sharded:
                assert callable(reduce_fn)
                reduce_fn(local_branch, branch, self.tp_size)
            last = index + 1 == len(self.blocks)
            launch["add_norm"](
                residual, branch, norms[index + 1], state, out if last else normalized
            )
        return out

    vit_cls.__init__ = _wrapped_vit_init
    if callable(orig_kernel_calls):
        vit_cls.kernel_calls = _wrapped_vit_kernel_calls
    if callable(orig_bind):
        vit_cls._bind = _wrapped_vit_bind
    if callable(orig_forward_batch):
        vit_cls.forward_batch = _wrapped_vit_forward_batch
    vit_cls._ds41_v080_vision_mxfp8_patched = True
    return True


def _patch_aligner_class(aligner_cls: Any, tlv_mod: Any | None = None) -> bool:
    if aligner_cls is None or getattr(
        aligner_cls, "_ds41_v080_vision_mxfp8_patched", False
    ):
        return bool(aligner_cls is not None)

    orig_init = aligner_cls.__init__
    orig_kernel_calls = getattr(aligner_cls, "kernel_calls", None)
    orig_bind = getattr(aligner_cls, "_bind", None)
    orig_forward_batch = getattr(aligner_cls, "forward_batch", None)

    def _wrapped_aligner_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if not VisionMXFP8Config.from_env().enabled:
            return
        reduce_fn = _resolve_tlv_reduce_fn(aligner_cls, tlv_mod)
        try:
            converted = prepare_vision_module_tree_for_direct_mxfp8(
                self, prefix="aligner", reduce_fn=reduce_fn
            )
        except Exception:
            logger.warning(
                "[spark_ds41_trellismx] Aligner MXFP8 pre-validation failed; retaining 100%% BF16 Aligner",
                exc_info=True,
            )
            return
        if converted:
            saved_mib = sum(m.saved_bytes for m in converted) / (1024.0 * 1024.0)
            logger.info(
                "[spark_ds41_trellismx] Pre-allocated Direct-Load Block-32 MXFP8 for %d Aligner projections "
                "(saving %.2f MiB/rank before bind_weight_arena; 0-ULP text untouched)",
                len(converted),
                saved_mib,
            )

    def _wrapped_aligner_kernel_calls(self: Any) -> dict[str, Any]:
        calls = orig_kernel_calls(self)
        if not getattr(self, "_ds41_vision_mxfp8_active", False):
            return calls
        drop = {"w1", "w2", "w1_rows", "w2_rows"}
        return {k: v for k, v in calls.items() if k not in drop}

    def _wrapped_aligner_bind(self: Any, calls: dict[str, Any]) -> None:
        orig_bind(self, calls)
        if not getattr(self, "_ds41_vision_mxfp8_active", False):
            return
        ws = getattr(self, "_workspace", None)
        if ws is None:
            return
        device = ws.merged.device
        shapes = [
            (m.n, m.k)
            for m in getattr(self, "_ds41_vision_mxfp8_converted", ())
        ]
        self._ds41_mxfp8_cache = _VisionMXFP8ExecutionCache(
            device=device,
            max_rows=int(self.merged_capacity),
            shapes=shapes,
            swiglu_two_inter=0,
        )

    def _wrapped_aligner_forward_batch(
        self: Any,
        x: Any,
        vit_grid: Any,
        *,
        out: Any | None = None,
    ) -> list[Any]:
        if not getattr(self, "_ds41_vision_mxfp8_active", False):
            return orig_forward_batch(self, x, vit_grid, out=out)

        import torch

        grid = [(int(h), int(w)) for h, w in vit_grid]
        vit_sizes = [h * w for h, w in grid]
        total_vit = sum(vit_sizes)
        r = int(self.downsample_ratio)
        merged_sizes = [((h + r - 1) // r) * ((w + r - 1) // r) for h, w in grid]
        rows = sum(merged_sizes)
        if (
            not grid
            or any(h <= 0 or w <= 0 for h, w in grid)
            or tuple(x.shape) != (total_vit, int(self.hidden_size))
            or total_vit > self.capacity
            or rows > self.merged_capacity
        ):
            raise ValueError(
                "aligner image grid exceeds capacity or does not match input"
            )
        if self._kernels is None or self._workspace is None:
            raise RuntimeError("aligner kernels were not prepared")

        sharded = int(self.tp_size) > 1
        reduce_fn = _resolve_tlv_reduce_fn(aligner_cls, tlv_mod)
        if sharded and not callable(reduce_fn):
            raise RuntimeError(
                f"TP={self.tp_size} Aligner MXFP8 forward requires callable _reduce_rows collective"
            )

        if tlv_mod is not None and hasattr(tlv_mod, "_bf16_rows"):
            tlv_mod._bf16_rows(x, tuple(x.shape), "aligner input")
        if out is None:
            out = torch.empty(
                (rows, int(self.out_dim)), dtype=torch.bfloat16, device=x.device
            )
        if tlv_mod is not None and hasattr(tlv_mod, "_bf16_rows"):
            tlv_mod._bf16_rows(out, (rows, int(self.out_dim)), "aligner output")

        launch, ws = self._kernels, self._workspace
        cache: _VisionMXFP8ExecutionCache | None = getattr(
            self, "_ds41_mxfp8_cache", None
        )
        merged, hidden = ws.merged[:rows], ws.hidden[:rows]
        vit_offset = 0
        merged_offset = 0
        for (h, w), vit_rows, m_rows in zip(grid, vit_sizes, merged_sizes):
            launch["merge"](
                x[vit_offset : vit_offset + vit_rows],
                merged[merged_offset : merged_offset + m_rows],
                h,
                w,
            )
            vit_offset += vit_rows
            merged_offset += m_rows

        if sharded:
            assert ws.local_out is not None and callable(reduce_fn)
            local_out = ws.local_out[:rows]
            if self.valid_out_dim > 0:
                vision_mxfp8_project(
                    merged,
                    self.w1,
                    hidden,
                    cache=cache,
                    gelu_table=ws.gelu,
                )
                vision_mxfp8_project(
                    hidden,
                    self.w2,
                    local_out,
                    cache=cache,
                )
            else:
                local_out.zero_()
            reduce_fn(local_out, out, self.tp_size)
        else:
            vision_mxfp8_project(
                merged,
                self.w1,
                hidden,
                cache=cache,
                gelu_table=ws.gelu,
            )
            vision_mxfp8_project(
                hidden,
                self.w2,
                out,
                cache=cache,
            )
        slices: list[Any] = []
        offset = 0
        for m_rows in merged_sizes:
            slices.append(out[offset : offset + m_rows])
            offset += m_rows
        return slices

    aligner_cls.__init__ = _wrapped_aligner_init
    if callable(orig_kernel_calls):
        aligner_cls.kernel_calls = _wrapped_aligner_kernel_calls
    if callable(orig_bind):
        aligner_cls._bind = _wrapped_aligner_bind
    if callable(orig_forward_batch):
        aligner_cls.forward_batch = _wrapped_aligner_forward_batch
    aligner_cls._ds41_v080_vision_mxfp8_patched = True
    return True


def _patch_vl_causal_lm_class(vl_cls: Any) -> bool:
    if vl_cls is None or getattr(vl_cls, "_ds41_v080_vision_mxfp8_patched", False):
        return bool(vl_cls is not None)

    orig_process = getattr(vl_cls, "_process_image_input", None)
    if not callable(orig_process):
        return False

    def _wrapped_process_image_input(self: Any, image_input: Any) -> Any:
        aligner = getattr(self, "aligner", None)
        if not getattr(aligner, "_ds41_vision_mxfp8_active", False):
            return orig_process(self, image_input)

        import torch

        target_dtype = getattr(self, "embed_dtype", torch.bfloat16)
        patches = image_input.patches
        if patches.dtype == torch.uint8:
            patches = ((patches.to(torch.float32) / 255.0 - 0.5) / 0.5).to(target_dtype)
        else:
            patches = patches.to(target_dtype)
        vit_grid = image_input.vit_grid.tolist()

        offloader = getattr(self, "_vision_offload", None)
        ctx = (
            offloader.materialize()
            if offloader is not None
            else contextlib.nullcontext()
        )
        tp_world = 1
        try:
            from vllm.distributed import get_tensor_model_parallel_world_size

            tp_world = int(get_tensor_model_parallel_world_size())
        except Exception:
            tp_world = 1

        with ctx:
            if getattr(self, "use_data_parallel", False) and tp_world > 1:
                image_embeds_list = self._run_dp_sharded_vision_tower(
                    self.vision, self.aligner, patches, vit_grid
                )
            else:
                image_embeds_list = self._encode_images(
                    self.vision, self.aligner, patches, vit_grid
                )

        embeds: list[Any] = []
        span_offset = 0
        for image_embeds, (n_llm_h, n_llm_w) in zip(
            image_embeds_list, image_input.llm_grid.tolist(), strict=True
        ):
            span_len = n_llm_h * (n_llm_w + 1) + 2
            embeds.append(
                self._build_image_span(
                    image_embeds,
                    image_input.types[span_offset : span_offset + span_len],
                )
            )
            span_offset += span_len
        if patches.is_cuda and not torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream(patches.device).synchronize()
        return tuple(embeds)

    vl_cls._process_image_input = _wrapped_process_image_input
    vl_cls._ds41_v080_vision_mxfp8_patched = True
    return True


def install_vision_mxfp8_hook(
    *,
    vit_cls: Any | None = None,
    aligner_cls: Any | None = None,
    vl_model_cls: Any | None = None,
    tlv_mod: Any | None = None,
) -> bool:
    """Install the research-only Direct-Load Vision MXFP8 hook when enabled."""
    global _HOOK_INSTALLED
    is_default = (
        vit_cls is None and aligner_cls is None and vl_model_cls is None
    )
    if is_default and not VisionMXFP8Config.from_env().enabled:
        return False
    if is_default and _HOOK_INSTALLED:
        return True

    if is_default:
        try:
            from spark_ds41.model import tilelang_vision as _tlv
            from spark_ds41.model import vl_model as _vlm

            tlv_mod = _tlv
            vit_cls = getattr(_tlv, "DeepseekV4ViT", None)
            aligner_cls = getattr(_tlv, "DeepseekV4Aligner", None)
            vl_model_cls = getattr(_vlm, "DeepseekV41ForCausalLM", None)
        except ImportError:
            return False
        if vit_cls is None or aligner_cls is None or vl_model_cls is None:
            return False

    # Validate all requested target classes expose required hook points before mutating any class
    for cls_obj in (vit_cls, aligner_cls):
        if cls_obj is not None:
            if not all(
                callable(getattr(cls_obj, attr, None))
                for attr in ("__init__", "kernel_calls", "_bind", "forward_batch")
            ):
                return False
    if vl_model_cls is not None and not callable(
        getattr(vl_model_cls, "_process_image_input", None)
    ):
        return False

    expected_vit = vit_cls is not None
    expected_al = aligner_cls is not None
    expected_vl = vl_model_cls is not None

    ok_vit = _patch_vit_class(vit_cls, tlv_mod=tlv_mod) if expected_vit else True
    ok_al = (
        _patch_aligner_class(aligner_cls, tlv_mod=tlv_mod)
        if expected_al
        else True
    )
    ok_vl = _patch_vl_causal_lm_class(vl_model_cls) if expected_vl else True

    installed = bool(
        (expected_vit or expected_al or expected_vl) and ok_vit and ok_al and ok_vl
    )
    if is_default and installed:
        _HOOK_INSTALLED = True
    return installed
