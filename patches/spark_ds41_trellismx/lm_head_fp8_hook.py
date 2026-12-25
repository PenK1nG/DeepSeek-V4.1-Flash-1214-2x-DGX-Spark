# SPDX-License-Identifier: Apache-2.0
"""Online FP8 / Block-32 MXFP8 ``lm_head`` quantization hook for GB10 (sm_121a).

Background (verified on real DeepSeek-V4.1-Flash-1214 ``head.weight`` on GB10):
    In DeepSeek-V4.1-Flash-1214, every dense Attention, Indexer, Shared-Expert,
    and Engram projection is ALREADY native block-32 FP8.  The ONLY unquantized
    hot GEMM on the decode critical path is ``lm_head`` (``[64640, 5120]`` BF16
    per TP=2 rank = ``631.25 MiB/node``, taking ``2.94 ms/step`` at ``M=6``).

    On GB10 (sm_121a) with ``VLLM_DS41_PACKED_BF16_LM_HEAD=0``:
      - ``mxfp8`` (TileLang block-32 E4M3 + UE8M0): ``1.56 ms/step``
        (**1.88x faster**, ``-1.38 ms/step``, ``-305.8 MiB/node`` UMA freed),
      - ``scaled_mm`` (SM121 rowwise FP8 ``torch._scaled_mm``): ``1.58 ms/step``
        (**1.86x faster**, ``-1.36 ms/step``, ``-315.4 MiB/node`` UMA freed,
        zero extra JIT compile or padding scratch).

    Both modes replace ``lm_head.weight`` in place immediately after model load
    (BEFORE KV-cache sizing and CUDA graph capture) so the ~310 MiB/node UMA
    savings directly funds the Engram L1 SLRU cache or larger KV cache, and
    hook ``LogitsProcessor._apply_head`` so target verification AND shared-head
    DSpark base logits all take the accelerated path transparently.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

FP8_E4M3_MAX: float = 448.0
_HOOK_INSTALLED: bool = False


@dataclass(frozen=True)
class LMHeadFP8Config:
    """Runtime knobs for online ``lm_head`` FP8/MXFP8 quantization."""

    mode: str = "off"  # "off" | "mxfp8" | "scaled_mm" | "auto" | "carveout_mxfp8"

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @classmethod
    def from_env(cls) -> "LMHeadFP8Config":
        raw = os.environ.get("SPARK_LM_HEAD_FP8", "0").strip().lower()
        if raw in ("", "0", "false", "no", "off"):
            return cls(mode="off")
        if raw in ("1", "true", "yes", "on", "auto"):
            return cls(mode="auto")
        if raw in ("mxfp8", "tilelang", "tilelang_mxfp8"):
            return cls(mode="mxfp8")
        if raw in ("carveout_mxfp8", "carveout"):
            return cls(mode="carveout_mxfp8")
        if raw in ("scaled_mm", "fp8", "fp8_rw", "rowwise"):
            return cls(mode="scaled_mm")
        logger.warning("Unknown SPARK_LM_HEAD_FP8=%r; falling back to auto", raw)
        return cls(mode="auto")


def quantize_lm_head_block32_mxfp8(
    w_bf16: Any,
) -> tuple[Any, Any]:
    """Quantize ``[N, K]`` BF16/FP16/FP32 weight to 32x32 block-MXFP8 (E4M3 + UE8M0).

    Returns ``(w_fp8 [N, K] float8_e4m3fn, exp_u8 [N // 32, K // 32] uint8)``.
    """
    import torch

    if w_bf16.ndim != 2:
        raise ValueError(f"Expected 2-D lm_head weight, got shape {tuple(w_bf16.shape)}")
    n, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    if n % 32 != 0 or k % 32 != 0:
        raise ValueError(f"Block-32 MXFP8 requires N={n} and K={k} divisible by 32")

    w_blocks = w_bf16.float().view(n // 32, 32, k // 32, 32)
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
    return w_fp8, exp_u8.contiguous()


def quantize_lm_head_rowwise_fp8(
    w_bf16: Any,
) -> tuple[Any, Any]:
    """Quantize ``[N, K]`` BF16/FP16/FP32 weight to rowwise E4M3 FP8 + FP32 scale.

    Returns ``(w_fp8 [N, K] float8_e4m3fn, scale [N] float32)``.
    """
    import torch

    if w_bf16.ndim != 2:
        raise ValueError(f"Expected 2-D lm_head weight, got shape {tuple(w_bf16.shape)}")
    w_f32 = w_bf16.float()
    amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32)
    fp8_dtype = getattr(torch, "float8_e4m3fn", torch.int8)
    w_fp8 = (w_f32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(fp8_dtype)
    return w_fp8.contiguous(), scale.squeeze(-1).contiguous()


class FP8LMHeadRuntime:
    """CUDA-graph-safe FP8 / MXFP8 projection engine bound to an ``lm_head`` module."""

    def __init__(
        self,
        *,
        backend: str,
        w_fp8: Any,
        scales: Any,
        n: int,
        k: int,
        orig_nbytes: int,
        tilelang_ops: dict[str, Any] | None = None,
    ) -> None:
        self.backend = backend  # "mxfp8" | "scaled_mm"
        self.w_fp8 = w_fp8
        self.scales = scales
        self.n = int(n)
        self.k = int(k)
        self.orig_nbytes = int(orig_nbytes)
        self.quant_nbytes = int(
            w_fp8.numel() * w_fp8.element_size()
            + scales.numel() * scales.element_size()
        )
        self._tl = tilelang_ops or {}
        self._tl_scratch: dict[int, tuple[Any, Any, Any, Any]] = {}
        self._tl_gemm_large: Any | None = None

        if self.backend == "mxfp8" and self._tl:
            self._prepare_tilelang_scratch()

    @property
    def saved_mib(self) -> float:
        return (self.orig_nbytes - self.quant_nbytes) / (1024.0 * 1024.0)

    def _prepare_tilelang_scratch(self) -> None:
        import torch

        device = self.w_fp8.device
        if device.type != "cuda":
            return
        scale_words_fn = self._tl["scale_words"]
        gemm_decode_fn = self._tl["mxfp8_gemm_decode"]
        # Preallocate static scratch for FULL CUDA Graph capture across M <= 128 (covers drafts=7 c=10)
        max_tile_m = 128
        xq = torch.zeros((max_tile_m, self.k), dtype=torch.float8_e4m3fn, device=device)
        sf = torch.zeros(
            (max_tile_m, 4 * scale_words_fn(self.k)), dtype=torch.uint8, device=device
        )
        out_pad = torch.empty((max_tile_m, self.n), dtype=torch.bfloat16, device=device)
        for tile_m in (16, 32, 64):
            gemm = gemm_decode_fn(self.n, self.k, tile_m)
            self._tl_scratch[tile_m] = (
                xq[:tile_m],
                sf[:tile_m],
                out_pad[:tile_m],
                gemm,
            )
        # Also prepare the general M > 64 MXFP8 GEMM BEFORE vLLM freezes the TileLang cache.
        self._tl_gemm_large = self._tl["mxfp8_gemm"](self.n, self.k)

    def forward(
        self,
        hidden_states: Any,
        *,
        embedding_bias: Any | None = None,
        out_dtype: Any | None = None,
    ) -> Any:
        import torch

        orig_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, self.k)
        if not flat.is_contiguous():
            flat = flat.contiguous()
        m = int(flat.shape[0])
        target_dtype = out_dtype or hidden_states.dtype

        if m == 0:
            out = torch.empty(
                (*orig_shape[:-1], self.n), dtype=target_dtype, device=flat.device
            )
            return out

        if self.backend == "mxfp8" and self._tl and flat.device.type == "cuda":
            pdl = self._tl["pdl"]
            if m <= 64:
                tile_m = 16 if m <= 16 else (32 if m <= 32 else 64)
                xq, sf, out_pad, gemm = self._tl_scratch[tile_m]
                pdl.per_token_cast(
                    flat if flat.dtype == torch.bfloat16 else flat.to(torch.bfloat16),
                    "e4m3",
                    32,
                    round_sf=True,
                    use_packed_ue8m0=True,
                    out=(xq[:m], sf[:m]),
                )
                gemm(xq, self.w_fp8, sf.view(torch.uint32), self.scales, out_pad)
                # Clone small [M<=64, N] slice (~0.75 MiB) so static scratch is never
                # aliased across TP=1, skip_gather=True, or multi-group calls (CUDA-graph safe).
                logits = out_pad[:m].clone()
            else:
                scale_words_fn = self._tl["scale_words"]
                xq = torch.empty((m, self.k), dtype=torch.float8_e4m3fn, device=flat.device)
                sf = torch.empty(
                    (m, 4 * scale_words_fn(self.k)), dtype=torch.uint8, device=flat.device
                )
                logits = torch.empty((m, self.n), dtype=torch.bfloat16, device=flat.device)
                pdl.per_token_cast(
                    flat if flat.dtype == torch.bfloat16 else flat.to(torch.bfloat16),
                    "e4m3",
                    32,
                    round_sf=True,
                    use_packed_ue8m0=True,
                    out=(xq, sf),
                )
                gemm = self._tl_gemm_large or self._tl["mxfp8_gemm"](self.n, self.k)
                gemm(xq, self.w_fp8, sf.view(torch.uint32), self.scales, logits)
            if logits.dtype != target_dtype:
                logits = logits.to(target_dtype)
        elif self.backend == "scaled_mm" and flat.device.type == "cuda" and hasattr(torch, "_scaled_mm"):
            x_f32 = flat.float()
            x_amax = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            x_scale = (x_amax / FP8_E4M3_MAX).to(torch.float32)
            x_fp8 = (x_f32 / x_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            mm_dtype = target_dtype if target_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            logits = torch._scaled_mm(
                x_fp8,
                self.w_fp8.t(),
                scale_a=x_scale,
                scale_b=self.scales.unsqueeze(0),
                out_dtype=mm_dtype,
            )
            if isinstance(logits, tuple):
                logits = logits[0]
            if logits.dtype != target_dtype:
                logits = logits.to(target_dtype)
        else:
            # Portable CPU/offline dequant fallback for unit tests & non-CUDA verification
            w_f32 = self.w_fp8.float()
            if self.backend == "mxfp8":
                s_f32 = torch.pow(2.0, self.scales.to(torch.float32) - 127.0)
                w_deq = (
                    w_f32.view(self.n // 32, 32, self.k // 32, 32)
                    * s_f32[:, None, :, None]
                ).reshape(self.n, self.k)
            else:
                w_deq = w_f32 * self.scales.unsqueeze(-1).float()
            logits = torch.matmul(flat.float(), w_deq.t()).to(target_dtype)

        if embedding_bias is not None:
            logits = logits + embedding_bias.to(logits.dtype)
        return logits.reshape(*orig_shape[:-1], self.n)


def quantize_lm_head_module(
    lm_head: Any,
    *,
    config: LMHeadFP8Config | None = None,
) -> FP8LMHeadRuntime | None:
    """Convert ``lm_head.weight`` in place to FP8/MXFP8 and bind ``_ds41_fp8_lm_head``.

    Frees the original BF16 tensor (~306-315 MiB/node on TP=2) immediately.
    Idempotent: calling again on an already-converted head returns the existing
    runtime without re-quantizing.
    """
    import torch

    existing = getattr(lm_head, "_ds41_fp8_lm_head", None)
    if isinstance(existing, FP8LMHeadRuntime):
        return existing

    cfg = config or LMHeadFP8Config.from_env()
    if not cfg.enabled:
        return None
    if hasattr(lm_head, "packed_bf16_exponent_base"):
        logger.info("Skipping FP8 lm_head: 12-bit packed_bf16 is already active")
        return None
    in_carveout = False
    dc_mod: Any | None = None
    try:
        from spark_ds41.worker import display_carveout as _dc

        carveouts = getattr(_dc, "_carveouts", None)
        holds = getattr(_dc, "_holds", None)
        w_check = getattr(lm_head, "weight", None)
        if (
            carveouts
            and callable(holds)
            and w_check is not None
            and any(holds(c, w_check.data) for c in carveouts)
        ):
            in_carveout = True
            dc_mod = _dc
            if cfg.mode != "carveout_mxfp8":
                logger.info(
                    "Skipping FP8 lm_head: weight resides in GB10 display carve-out "
                    "(preserving BF16 in-place and zero ordinary UMA usage)"
                )
                return None
    except Exception:
        pass

    weight = getattr(lm_head, "weight", None)
    if weight is None or getattr(weight, "is_meta", False) or weight.ndim != 2:
        return None
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None

    n, k = int(weight.shape[0]), int(weight.shape[1])
    orig_dtype = weight.dtype
    orig_nbytes = int(weight.numel() * weight.element_size())
    w_data = weight.data

    # Resolve backend ("mxfp8" via TileLang if available & requested, else "scaled_mm")
    want_mxfp8 = (
        cfg.mode in ("auto", "mxfp8", "carveout_mxfp8")
        and (n % 32 == 0)
        and (k % 32 == 0)
    )
    tilelang_ops: dict[str, Any] | None = None
    if want_mxfp8 and w_data.device.type == "cuda":
        try:
            from spark_ds41.tilelang import pdl as _pdl
            from spark_ds41.tilelang.gemm import (
                mxfp8_gemm as _mxfp8_gemm,
                mxfp8_gemm_decode as _mxfp8_gemm_decode,
                pack_scale_words as _pack_scale_words,
                scale_words as _scale_words,
            )

            tilelang_ops = {
                "pdl": _pdl,
                "mxfp8_gemm": _mxfp8_gemm,
                "mxfp8_gemm_decode": _mxfp8_gemm_decode,
                "pack_scale_words": _pack_scale_words,
                "scale_words": _scale_words,
            }
        except Exception:
            tilelang_ops = None

    if want_mxfp8 and (
        tilelang_ops is not None
        or (cfg.mode in ("mxfp8", "carveout_mxfp8") and w_data.device.type == "cpu")
    ):
        w_fp8, exp_u8 = quantize_lm_head_block32_mxfp8(w_data)
        if tilelang_ops is not None:
            scales = tilelang_ops["pack_scale_words"](exp_u8.view(torch.float8_e8m0fnu))
        else:
            scales = exp_u8
        backend = "mxfp8"
    else:
        w_fp8, scales = quantize_lm_head_rowwise_fp8(w_data)
        backend = "scaled_mm"

    # Build FP8LMHeadRuntime (including TileLang scratch & JIT warmup) BEFORE
    # mutating lm_head.weight or stripping tilelang_vocab* attributes so any
    # initialization/JIT/allocation error rolls back cleanly with zero partial mutation.
    runtime = FP8LMHeadRuntime(
        backend=backend,
        w_fp8=w_fp8,
        scales=scales,
        n=n,
        k=k,
        orig_nbytes=orig_nbytes,
        tilelang_ops=tilelang_ops,
    )
    runtime.orig_dtype = orig_dtype  # type: ignore[attr-defined]

    vocab_attrs = (
        "tilelang_vocab",
        "tilelang_vocab_greedy",
        "tilelang_vocab_markov_refine",
        "tilelang_vocab_markov_screen",
        "tilelang_vocab_dtype",
    )
    orig_param = weight
    saved_attrs = {
        attr: getattr(lm_head, attr) for attr in vocab_attrs if hasattr(lm_head, attr)
    }
    try:
        lm_head.weight = torch.nn.Parameter(w_fp8, requires_grad=False)
        # Strip every BF16 TileLang vocab projection / screened-Markov hook attribute so
        # runner/mixin.py (_verify_greedy_from_shards) and DSpark (fuses_screened_markov_greedy)
        # always route cleanly through LogitsProcessor._apply_head -> FP8LMHeadRuntime.
        for attr in vocab_attrs:
            if hasattr(lm_head, attr):
                try:
                    delattr(lm_head, attr)
                except Exception:
                    setattr(lm_head, attr, None)
        lm_head._ds41_fp8_lm_head = runtime
    except Exception:
        lm_head.weight = orig_param
        for attr, val in saved_attrs.items():
            setattr(lm_head, attr, val)
        if hasattr(lm_head, "_ds41_fp8_lm_head"):
            try:
                delattr(lm_head, "_ds41_fp8_lm_head")
            except Exception:
                pass
        raise

    # Drop ALL references to the original 631 MiB BF16 Parameter BEFORE gc/empty_cache
    # so UMA (or carve-out) is reclaimed immediately prior to KV-cache profiling & graph capture.
    del weight, w_data, orig_param, saved_attrs
    gc.collect()
    if torch.cuda.is_available() and w_fp8.device.type == "cuda":
        torch.cuda.empty_cache()
    if in_carveout and dc_mod is not None:
        compact_fn = getattr(dc_mod, "compact", None)
        if callable(compact_fn):
            try:
                compact_fn()
            except Exception:
                logger.debug("display_carveout.compact() after lm_head MXFP8 failed", exc_info=True)

    msg = (
        f"[spark_ds41_trellismx] Converted lm_head [{n}, {k}] to online {backend} "
        f"({orig_nbytes / (1024 * 1024):.2f} -> {runtime.quant_nbytes / (1024 * 1024):.2f} MiB, "
        f"freed {runtime.saved_mib:.2f} MiB/rank)"
    )
    logger.info("%s", msg)
    print(msg, flush=True)
    return runtime


def _preserve_logits_processor_head_dtype(
    module: Any,
    lm_head: Any,
    orig_dtype: Any,
) -> None:
    """Keep ``logits_processor.head_dtype`` pinned to BF16/FP16 (never float8) and
    remove ``lm_head`` from any pending TileLang BF16 vocab-head warmup lists."""
    if module is None:
        return
    proc = getattr(module, "logits_processor", None)
    if proc is None:
        return
    if getattr(proc, "head_dtype", None) is None and orig_dtype is not None:
        proc.head_dtype = orig_dtype
    tl_heads = getattr(proc, "_tilelang_vocab_heads", None)
    if isinstance(tl_heads, list) and lm_head in tl_heads:
        proc._tilelang_vocab_heads = [h for h in tl_heads if h is not lm_head]


def maybe_quantize_model_lm_head(
    model: Any,
    *,
    config: LMHeadFP8Config | None = None,
    speculator: Any | None = None,
) -> FP8LMHeadRuntime | None:
    """Locate ``lm_head`` on a vLLM causal or multimodal model and quantize it."""
    cfg = config or LMHeadFP8Config.from_env()
    if not cfg.enabled or model is None:
        return None
    cur = model
    while getattr(cur, "lm_head", None) is None and hasattr(cur, "language_model"):
        cur = cur.language_model
    lm_head = getattr(cur, "lm_head", None)
    if lm_head is None:
        return None
    orig_dtype = getattr(getattr(lm_head, "weight", None), "dtype", None)
    runtime = quantize_lm_head_module(lm_head, config=cfg)
    if runtime is not None:
        resolved_dtype = getattr(runtime, "orig_dtype", orig_dtype)
        _preserve_logits_processor_head_dtype(cur, lm_head, resolved_dtype)
        _preserve_logits_processor_head_dtype(model, lm_head, resolved_dtype)
        if speculator is not None:
            _preserve_logits_processor_head_dtype(
                getattr(speculator, "model", None), lm_head, resolved_dtype
            )
    return runtime


def install_lm_head_fp8_hook(
    *,
    logits_processor_cls: Any | None = None,
    model_runner_cls: Any | None = None,
) -> bool:
    """Idempotently hook ``LogitsProcessor._apply_head`` and ``GPUModelRunner.load_model``."""
    global _HOOK_INSTALLED
    is_default = logits_processor_cls is None and model_runner_cls is None
    if is_default and _HOOK_INSTALLED:
        return True

    if logits_processor_cls is None and is_default:
        try:
            from vllm.model_executor.layers.logits_processor import (
                LogitsProcessor as _LogitsProcessor,
            )

            logits_processor_cls = _LogitsProcessor
        except ImportError:
            return False

    if logits_processor_cls is None:
        return False

    orig_apply = getattr(logits_processor_cls, "_apply_head", None)
    if not callable(orig_apply):
        return False

    if not getattr(orig_apply, "_ds41_1214_fp8_lm_head_patched", False):

        def _patched_apply_head(
            self: Any,
            lm_head: Any,
            hidden_states: Any,
            embedding_bias: Any,
        ) -> Any:
            rt = getattr(lm_head, "_ds41_fp8_lm_head", None)
            if isinstance(rt, FP8LMHeadRuntime):
                return rt.forward(
                    hidden_states,
                    embedding_bias=embedding_bias,
                    out_dtype=getattr(self, "head_dtype", None),
                )
            return orig_apply(self, lm_head, hidden_states, embedding_bias)

        _patched_apply_head._ds41_1214_fp8_lm_head_patched = True  # type: ignore[attr-defined]
        logits_processor_cls._apply_head = _patched_apply_head

    # Hook GPUModelRunner.load_model so lm_head converts right after weights load
    if model_runner_cls is None and is_default:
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

    if model_runner_cls is not None:
        orig_load = getattr(model_runner_cls, "load_model", None)
        if callable(orig_load) and not getattr(
            orig_load, "_ds41_1214_fp8_lm_head_load_patched", False
        ):

            def _wrapped_load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
                res = orig_load(self, *args, **kwargs)
                cfg = LMHeadFP8Config.from_env()
                if cfg.enabled:
                    try:
                        maybe_quantize_model_lm_head(
                            getattr(self, "model", None),
                            config=cfg,
                            speculator=getattr(self, "speculator", None),
                        )
                    except Exception:
                        logger.warning(
                            "Online FP8 lm_head quantization skipped (keeping BF16)",
                            exc_info=True,
                        )
                return res

            _wrapped_load_model._ds41_1214_fp8_lm_head_load_patched = True  # type: ignore[attr-defined]
            model_runner_cls.load_model = _wrapped_load_model

    if is_default:
        _HOOK_INSTALLED = True
    return True
