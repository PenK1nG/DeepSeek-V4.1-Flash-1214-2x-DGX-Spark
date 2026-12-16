# SPDX-License-Identifier: Apache-2.0
"""Sparse CUDA Graph capture hook for wide speculative widths (CopyDrafter=31 / Chained DSpark).

Why this exists:
    In vLLM v0.35.0 (``vllm/v1/worker/gpu/cudagraph_utils.py``),
    ``dense_varlen_decode_shapes`` emits EVERY integer token count in
    ``[1 .. 2 * decode_query_len]`` whenever variable-length decode graphs are
    enabled.  With standard DSpark (``decode_query_len = 6``) that is only 12
    dense shapes.  When ``COPY_DRAFTS_MAX_DRAFTS=31`` widens
    ``decode_query_len`` to ``32``, stock vLLM captures 64 dense target shapes
    PLUS 64 ``DSparkContextCudaGraphs`` shapes PLUS uniform/native multiples
    (~213 FULL CUDA graphs total), consuming ~3.2 GiB of GB10 UMA and tripping
    the 112 GiB container memory cap.

What this hook does:
    When ``SPARK_SPARSE_CUDAGRAPH=1`` (default), replaces
    ``dense_varlen_decode_shapes`` in both
    ``vllm.v1.worker.gpu.cudagraph_utils`` and ``spark_ds41.model.dspark`` (as
    well as ``VllmConfig.get_varlen_decode_cudagraph_token_sizes`` when a
    request cap is configured) with a sparse bucket ladder:
      - Preserves exact 1-by-1 coverage for standard single-request DSpark
        (``1..uniform_query_len``, e.g. ``1..6``) so adaptive verification
        never wastes rows padding ``3->4`` or ``5->6``.
      - Uses a clean sparse ladder above ``uniform_query_len`` (default
        ``[1,2,3,4,5,6,8,10,12,16,18,20,24,28,30,32,36,42,48,54,60,64]``)
        covering ``CopyDrafter=31`` (``1+31=32`` at c=1, ``2*32=64`` at c=2)
        and full-depth DSpark up to c=10 (``6,12,18,...,60``) in ~22 shapes
        instead of 64+ — saving ~2.3 GiB/node of CUDA graph UMA.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Default sparse decode token-count ladder tuned for DeepSeek-V4.1-Flash-1214
# with DSpark (block=5 -> 6 rows/req) + Chained DSpark (10 -> 11 rows/req)
# + CopyDrafter=31 (32 rows/req) under c<=10 and 2x DGX Spark 112 GiB cap.
DEFAULT_SPARSE_VARLEN_BUCKETS: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    11,
    12,
    16,
    18,
    20,
    24,
    28,
    30,
    32,
    36,
    42,
    48,
    54,
    60,
    64,
)

_HOOK_INSTALLED: bool = False


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def parse_bucket_csv(raw: str | None) -> tuple[int, ...]:
    """Parse a comma-separated positive integer bucket list into a sorted tuple."""
    if raw is None or not raw.strip():
        return DEFAULT_SPARSE_VARLEN_BUCKETS
    values: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        val = int(token)
        if val <= 0:
            raise ValueError(f"CUDA graph bucket sizes must be > 0, got {val}")
        values.add(val)
    if not values:
        return DEFAULT_SPARSE_VARLEN_BUCKETS
    return tuple(sorted(values))


@dataclass(frozen=True)
class SparseCudaGraphConfig:
    """Configuration controlling sparse variable-length decode graph buckets."""

    enabled: bool = True
    force_for_narrow: bool = False
    buckets: tuple[int, ...] = DEFAULT_SPARSE_VARLEN_BUCKETS
    tail_stride: int = 16
    exact_up_to_uniform: bool = True

    @classmethod
    def from_env(cls) -> "SparseCudaGraphConfig":
        enabled = _env_bool("SPARK_SPARSE_CUDAGRAPH", True)
        force = _env_bool("SPARK_SPARSE_CUDAGRAPH_FORCE", False)
        buckets = parse_bucket_csv(os.environ.get("SPARK_SPARSE_CUDAGRAPH_BUCKETS"))
        stride_raw = os.environ.get("SPARK_SPARSE_CUDAGRAPH_TAIL_STRIDE", "16").strip()
        tail_stride = max(1, int(stride_raw)) if stride_raw else 16
        exact_uniform = _env_bool("SPARK_SPARSE_CUDAGRAPH_EXACT_UNIFORM", True)
        return cls(
            enabled=enabled,
            force_for_narrow=force,
            buckets=buckets,
            tail_stride=tail_stride,
            exact_up_to_uniform=exact_uniform,
        )


def compute_sparse_varlen_decode_shapes(
    max_num_reqs: int,
    decode_query_len: int,
    max_capture_tokens: int,
    uniform_query_len: int | None = None,
    *,
    config: SparseCudaGraphConfig | None = None,
) -> tuple[tuple[int, int], ...]:
    """Compute a compact ``(num_reqs, num_tokens)`` schedule for varlen decode graphs.

    Guarantees:
    - Exact 1-by-1 coverage for ``1 .. min(uniform_query_len, max_capture_tokens)``
      so standard single-stream adaptive DSpark incurs zero graph padding waste.
    - Exact coverage for ``decode_query_len`` (when ``<= max_capture_tokens``) so
      a single-request maximum CopyDrafter-31 burst (32 rows) hits an exact graph.
    - All configured sparse buckets ``<= upper_cap`` plus ``tail_stride`` multiples
      beyond the largest bucket up to ``upper_cap``.
    - Strictly capped to ``min(max_capture_tokens, max_num_reqs * decode_query_len)``.
    """
    cfg = config or SparseCudaGraphConfig.from_env()
    if max_num_reqs <= 0 or decode_query_len <= 0 or max_capture_tokens <= 0:
        return ()

    upper_cap = min(int(max_capture_tokens), int(max_num_reqs) * int(decode_query_len))
    if upper_cap <= 0:
        return ()

    base_width = (
        int(uniform_query_len)
        if uniform_query_len is not None and 1 <= int(uniform_query_len) <= decode_query_len
        else min(int(decode_query_len), 6)
    )

    token_counts: set[int] = set()

    # 1. Exact 1-by-1 coverage for c=1 standard DSpark adaptive verification (e.g. 1..6)
    if cfg.exact_up_to_uniform:
        for t in range(1, min(base_width, upper_cap) + 1):
            token_counts.add(t)

    # 2. Sparse bucket ladder
    for b in cfg.buckets:
        if 1 <= b <= upper_cap:
            token_counts.add(b)

    # 3. Always include exact single-request full copy-draft width (e.g. 32)
    if 1 <= decode_query_len <= upper_cap:
        token_counts.add(int(decode_query_len))

    # 4. Sparse tail above the highest configured bucket (if max_capture_tokens > 64)
    max_bucket = max(cfg.buckets) if cfg.buckets else base_width
    if upper_cap > max_bucket:
        start = ((max_bucket // cfg.tail_stride) + 1) * cfg.tail_stride
        for t in range(start, upper_cap + 1, cfg.tail_stride):
            token_counts.add(t)
        token_counts.add(upper_cap)

    # Ensure monotonic ascending order and valid (num_reqs, num_tokens) pairs
    return tuple(
        (min(num_tokens, int(max_num_reqs)), num_tokens)
        for num_tokens in sorted(token_counts)
    )


def estimate_cudagraph_savings(
    max_num_reqs: int,
    decode_query_len: int,
    max_capture_tokens: int,
    uniform_query_len: int | None = None,
    *,
    gib_per_graph_pair: float = 0.036,
    config: SparseCudaGraphConfig | None = None,
) -> dict[str, Any]:
    """Estimate graph count and UMA memory savings vs stock dense capture."""
    dense_reqs = min(2, max_num_reqs)
    full_depth_reqs = min(16, max_num_reqs)
    has_copy_width = (
        uniform_query_len is not None and 1 < uniform_query_len < decode_query_len
    )
    full_depth_tokens = min(
        max_capture_tokens,
        (
            full_depth_reqs * uniform_query_len + (decode_query_len - uniform_query_len)
            if has_copy_width
            else full_depth_reqs * decode_query_len
        ),
    )
    stock_set: set[int] = set()
    for nr in range(1, dense_reqs + 1):
        for nt in range(nr, nr * decode_query_len + 1):
            if nt <= max_capture_tokens:
                stock_set.add(nt)
    for nr in range(dense_reqs + 1, full_depth_reqs + 1):
        if decode_query_len > 1 and nr * decode_query_len <= full_depth_tokens:
            stock_set.add(nr * decode_query_len)
    if has_copy_width and uniform_query_len is not None:
        for r in range(
            uniform_query_len,
            full_depth_reqs * uniform_query_len + 1,
            uniform_query_len,
        ):
            if r <= full_depth_tokens:
                stock_set.add(r)

    sparse_shapes = compute_sparse_varlen_decode_shapes(
        max_num_reqs,
        decode_query_len,
        max_capture_tokens,
        uniform_query_len,
        config=config,
    )
    stock_count = len(stock_set)
    sparse_count = len(sparse_shapes)
    removed = max(0, stock_count - sparse_count)
    return {
        "stock_varlen_shapes": stock_count,
        "sparse_varlen_shapes": sparse_count,
        "shapes_removed": removed,
        "reduction_pct": round(100.0 * removed / max(1, stock_count), 1),
        # Target + DSpark context graphs both consume dense_varlen_decode_shapes
        "estimated_uma_saved_gib": round(removed * gib_per_graph_pair, 2),
        "sparse_token_sizes": [nt for _, nt in sparse_shapes],
    }


def _should_apply_sparse(
    decode_query_len: int,
    uniform_query_len: int | None,
    cfg: SparseCudaGraphConfig,
) -> bool:
    if not cfg.enabled:
        return False
    if cfg.force_for_narrow:
        return True
    # Trigger automatically whenever CopyDrafter or Chained DSpark widens
    # decode_query_len beyond the ordinary uniform DSpark width (e.g. > 6).
    if uniform_query_len is not None and decode_query_len > uniform_query_len:
        return True
    return decode_query_len > 8


def install_sparse_cudagraph_hook(
    *,
    cudagraph_utils_mod: Any | None = None,
    dspark_model_mod: Any | None = None,
    vllm_config_cls: Any | None = None,
) -> bool:
    """Idempotently patch vLLM + spark_ds41 varlen CUDA graph shape builders.

    Accepts optional stand-in modules/classes for offline unit testing.
    """
    global _HOOK_INSTALLED
    is_default = (
        cudagraph_utils_mod is None
        and dspark_model_mod is None
        and vllm_config_cls is None
    )
    if is_default and _HOOK_INSTALLED:
        return True

    if cudagraph_utils_mod is None and is_default:
        try:
            from vllm.v1.worker.gpu import cudagraph_utils as _cg_mod

            cudagraph_utils_mod = _cg_mod
        except (ImportError, AttributeError, RuntimeError, OSError):
            cudagraph_utils_mod = None

    if dspark_model_mod is None and is_default:
        try:
            from spark_ds41.model import dspark as _dspark_mod

            dspark_model_mod = _dspark_mod
        except (ImportError, AttributeError, RuntimeError, OSError):
            dspark_model_mod = None

    if vllm_config_cls is None and is_default:
        try:
            from vllm.config.vllm import VllmConfig as _VllmConfig

            vllm_config_cls = _VllmConfig
        except ImportError:
            vllm_config_cls = None

    patched_any = False

    # 1. Patch dense_varlen_decode_shapes in vllm cudagraph_utils AND spark_ds41.model.dspark
    orig_dense = (
        getattr(cudagraph_utils_mod, "dense_varlen_decode_shapes", None)
        if cudagraph_utils_mod is not None
        else None
    )
    if orig_dense is None and dspark_model_mod is not None:
        orig_dense = getattr(dspark_model_mod, "dense_varlen_decode_shapes", None)

    if callable(orig_dense):
        if not getattr(orig_dense, "_ds41_1214_sparse_cg_patched", False):
            base_dense = orig_dense

            def _sparse_dense_varlen_decode_shapes(
                max_num_reqs: int,
                decode_query_len: int,
                max_capture_tokens: int,
                uniform_query_len: int | None = None,
            ) -> tuple[tuple[int, int], ...]:
                cfg = SparseCudaGraphConfig.from_env()
                if not _should_apply_sparse(decode_query_len, uniform_query_len, cfg):
                    return base_dense(
                        max_num_reqs,
                        decode_query_len,
                        max_capture_tokens,
                        uniform_query_len,
                    )
                shapes = compute_sparse_varlen_decode_shapes(
                    max_num_reqs,
                    decode_query_len,
                    max_capture_tokens,
                    uniform_query_len,
                    config=cfg,
                )
                logger.info(
                    "Sparse varlen CUDA graph schedule active: %d shapes "
                    "(decode_query_len=%d, uniform_query_len=%s, max_capture=%d): %s",
                    len(shapes),
                    decode_query_len,
                    uniform_query_len,
                    max_capture_tokens,
                    [nt for _, nt in shapes],
                )
                return shapes

            _sparse_dense_varlen_decode_shapes._ds41_1214_sparse_cg_patched = True  # type: ignore[attr-defined]
            _sparse_dense_varlen_decode_shapes._ds41_1214_orig = base_dense  # type: ignore[attr-defined]
            wrapped_dense = _sparse_dense_varlen_decode_shapes
        else:
            wrapped_dense = orig_dense

        if cudagraph_utils_mod is not None:
            cudagraph_utils_mod.dense_varlen_decode_shapes = wrapped_dense
            patched_any = True
        if dspark_model_mod is not None and hasattr(
            dspark_model_mod, "dense_varlen_decode_shapes"
        ):
            dspark_model_mod.dense_varlen_decode_shapes = wrapped_dense
            patched_any = True

    # 2. Patch VllmConfig.get_varlen_decode_cudagraph_token_sizes when present
    if vllm_config_cls is not None:
        orig_get_sizes = getattr(
            vllm_config_cls, "get_varlen_decode_cudagraph_token_sizes", None
        )
        if callable(orig_get_sizes) and not getattr(
            orig_get_sizes, "_ds41_1214_sparse_cg_patched", False
        ):

            def _sparse_get_varlen_sizes(
                self: Any, decode_query_len: int, *args: Any, **kwargs: Any
            ) -> list[int]:
                cfg = SparseCudaGraphConfig.from_env()
                uniform_q = getattr(self, "uniform_decode_query_len", None)
                if not _should_apply_sparse(decode_query_len, uniform_q, cfg):
                    return orig_get_sizes(self, decode_query_len, *args, **kwargs)
                raw_sizes = list(orig_get_sizes(self, decode_query_len, *args, **kwargs))
                if not raw_sizes:
                    return raw_sizes
                max_tok = max(raw_sizes)
                max_reqs = getattr(
                    getattr(self, "scheduler_config", None), "max_num_seqs", max_tok
                )
                shapes = compute_sparse_varlen_decode_shapes(
                    int(max_reqs),
                    int(decode_query_len),
                    int(max_tok),
                    uniform_q,
                    config=cfg,
                )
                return [nt for _, nt in shapes]

            _sparse_get_varlen_sizes._ds41_1214_sparse_cg_patched = True  # type: ignore[attr-defined]
            vllm_config_cls.get_varlen_decode_cudagraph_token_sizes = (
                _sparse_get_varlen_sizes
            )
            patched_any = True
        elif callable(orig_get_sizes):
            patched_any = True

    if is_default and patched_any:
        _HOOK_INSTALLED = True
    return patched_any
