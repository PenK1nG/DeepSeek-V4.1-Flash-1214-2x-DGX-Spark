# SPDX-License-Identifier: Apache-2.0
"""Hybrid TrellisMX P8 + Native MXFP4 TileLang MoE backend for spark-ds41f.

Architecture:
- Layers in ``NATIVE_MXFP4_LAYERS`` (e.g. ``0,1,20,39`` for Hybrid 3.14 bpw)
  execute via stock ``spark_ds41.model.quant_config.SparkMxfp4MoEMethod``
  (TileLang MXFP4). Draft/MTP layers (layer_idx >= 40, ``mtp.0..2``) default to
  ``SPARK_TRELLISMX_MTP=auto``: they use TrellisMX P8 K=3 when
  ``mtp_{00..02}_rank{0,1}.safetensors`` exist, else fall back to TileLang MXFP4.
- All remaining backbone layers (36 layers for Hybrid 3.14 bpw; 40 layers for
  Uniform 3.04 bpw) execute via ``b12x`` ``P8NativeTPMoE`` (CuTe DSL 4.8 sm_121a
  procedural-NPK TrellisMX K=3 kernels with fused coupled H512/H128/SwiGLU/MXFP8).
- A single process-wide 16-byte-aligned CUDA scratch arena is shared across all
  TrellisMX layers (since decoder layers execute sequentially on the compute
  stream), avoiding 36x duplicate scratch allocation and preserving 100% FULL
  CUDA Graph capture compatibility (zero runtime allocations in ``apply``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

from .config import (
    DEFAULT_ENCODER_TRANSFORM_SHA256,
    DS41_NUM_BACKBONE_LAYERS,
    DS41_NUM_EXPERTS,
    DS41_SWIGLU_LIMIT,
    TrellisMXHybridConfig,
    extract_layer_index_from_prefix,
    extract_mtp_index_from_prefix,
)

try:
    from vllm.logger import init_logger as _vllm_init_logger

    logger = _vllm_init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

# Optional runtime dependencies (vLLM + torch + b12x) — guarded so offline unit
# tests on macOS / CPU CI can import and validate routing & lifecycle logic cleanly.
try:
    import torch
except ImportError:  # pragma: no cover - CPU CI without torch
    torch = None  # type: ignore[assignment]

try:
    import vllm.model_executor.layers.fused_moe.modular_kernel as _vllm_mk
    from vllm.model_executor.layers.fused_moe.activation import (
        MoEActivation as _VllmMoEActivation,
    )
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig as _VllmParallelConfig,
        FusedMoEQuantConfig as _VllmQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP as _VllmTopKNoOP,
    )

    _FusedMoEExpertsBase = _vllm_mk.FusedMoEExpertsModular
    _HAS_VLLM_MODULAR = True
except ImportError:
    _vllm_mk = None
    _VllmMoEActivation = None
    _VllmParallelConfig = None
    _VllmQuantConfig = None
    _VllmTopKNoOP = None
    _HAS_VLLM_MODULAR = False

    class _FusedMoEExpertsBase:  # type: ignore[no-redef]
        """Lightweight offline stand-in when vLLM is not installed."""

        def __init__(self, moe_config: Any, quant_config: Any) -> None:
            self.moe_config = moe_config
            self.quant_config = quant_config


# ---------------------------------------------------------------------------
# v0.7.0 Feature Gates (ALL default OFF -> 100% v0.6.2 Arm G parity until promoted)
# ---------------------------------------------------------------------------
P8_MODE_SKIP_REDUCER = 2
P8_MODE_SKIP_INPUT_PREP = 4
P8_MODE_FC1_ONLY = 8
P8_MODE_FC2_STRIP = 16
P8_MODE_RP2_HIST = 32

V070_FC2_STRIP_SMALL_MAX_M = 2560
V070_FC2_STRIP_MAX_M = 8320
V070_VALID_RESERVE_SMS = (0, 2, 4)


def _v070_flag(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _v070_prefill_pool_enabled() -> bool:
    return _v070_flag("SPARK_V070_PREFILL_POOL")


def _v070_prefill_pool_max_tokens() -> int:
    raw = os.environ.get("SPARK_V070_PREFILL_POOL_TOKENS", "").strip()
    if not raw:
        return V070_FC2_STRIP_MAX_M
    val = int(raw)
    return max(512, val)


def _v070_mtp_frm_enabled() -> bool:
    return _v070_flag("SPARK_V070_MTP_FRM")


def _v070_rp2_hist_enabled() -> bool:
    return _v070_flag("SPARK_V070_RP2_HIST")


def _v070_fc2_strip_enabled() -> bool:
    return _v070_flag("SPARK_V070_FC2_STRIP")


def _v080_fc2_cs_enabled() -> bool:
    """Opt-in v0.8.0 K3 cache-streaming (`st.global.cs`) FC2 route stores (`default=0`)."""
    return _v070_flag("SPARK_V080_FC2_CS")


_BASE_P8_NATIVE_COMPILE_VERSION: dict[int, int] = {}
_V080_FC2_CS_COMPILE_VERSION_OFFSET = 10000


def _sync_b12x_fc2_cs_compile_version() -> bool:
    """Keep b12x persistent/memory `KernelCompileSpec` cache isolated across `SPARK_V080_FC2_CS` 0/1.

    Deduplicates aliased `sys.modules` entries (`flashinfer.experimental.b12x...` vs
    `b12x...`) by `id(mod)` and records `_ds41_base_p8_native_compile_version` once per
    distinct module object so toggling `0 <-> 1` never double-offsets the version.
    """
    fc2_cs = _v080_fc2_cs_enabled()
    seen_mod_ids: set[int] = set()
    for mod_name in (
        "flashinfer.experimental.b12x.moe._shared.p8.p8_native_kernel",
        "b12x.moe._shared.p8.p8_native_kernel",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            try:
                mod = __import__(mod_name, fromlist=["P8_NATIVE_COMPILE_VERSION"])
            except Exception:
                continue
        mod_id = id(mod)
        if mod_id in seen_mod_ids:
            continue
        seen_mod_ids.add(mod_id)
        cur = getattr(mod, "P8_NATIVE_COMPILE_VERSION", None)
        if isinstance(cur, int):
            base = getattr(mod, "_ds41_base_p8_native_compile_version", None)
            if not isinstance(base, int):
                base = _BASE_P8_NATIVE_COMPILE_VERSION.setdefault(mod_id, int(cur))
                try:
                    setattr(mod, "_ds41_base_p8_native_compile_version", base)
                except Exception:
                    pass
            else:
                _BASE_P8_NATIVE_COMPILE_VERSION[mod_id] = base
            target = base + (_V080_FC2_CS_COMPILE_VERSION_OFFSET if fc2_cs else 0)
            if cur != target:
                setattr(mod, "P8_NATIVE_COMPILE_VERSION", target)
    return fc2_cs


def _resolve_v070_reserve_sms() -> int:
    raw = os.environ.get("SPARK_V070_RESERVE_SMS")
    if raw is None or not raw.strip():
        return 0
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"SPARK_V070_RESERVE_SMS must be one of {V070_VALID_RESERVE_SMS}, got {raw!r}"
        ) from exc
    if val not in V070_VALID_RESERVE_SMS:
        raise ValueError(
            f"SPARK_V070_RESERVE_SMS must be one of {V070_VALID_RESERVE_SMS}, got {val}"
        )
    return val


def compute_fc2_strip_geometry(
    m: int,
    *,
    topk: int = 6,
    hidden: int = 5120,
    fp16_routes: bool = True,
    wire_bands: int = 10,
    pool_max_m: int = V070_FC2_STRIP_MAX_M,
) -> tuple[int, int, int, int, int]:
    """Compute ``(tiles_per_strip, strip_cols, num_strips, bands_per_strip, strip_nbytes)``.

    Preserves 10x512-col DirectMesh wire bands (<=104 MiB slab cap at M=8320)
    while running 10x512-col FC2 strips for ``m <= 2560`` and 5x1024-col double-band
    FC2 strips for ``m > 2560`` (halving FC2 weight-scale reload passes and sizing
    ``strip_nbytes`` for ``max(m, 8320)`` -> ``97.50 MiB`` at ``M=8320, topk=6``).
    """
    if hidden <= 0 or wire_bands < 2 or (hidden % wire_bands) != 0:
        raise ValueError(
            f"Invalid FC2 strip hidden={hidden} / wire_bands={wire_bands}"
        )
    band_cols = hidden // wire_bands
    if band_cols % 128 != 0:
        raise ValueError(
            f"FC2 strip wire band width {band_cols} must be a multiple of 128"
        )
    if (
        int(m) > V070_FC2_STRIP_SMALL_MAX_M
        and (wire_bands % 2) == 0
        and ((band_cols * 2) % 128) == 0
    ):
        bands_per_strip = 2
    else:
        bands_per_strip = 1
    strip_cols = band_cols * bands_per_strip
    tiles_per_strip = strip_cols // 128
    num_strips = wire_bands // bands_per_strip
    elem_bytes = 2 if fp16_routes else 4
    alloc_m = max(int(m), int(pool_max_m))
    # Allocate at max(strip_cols, 2 * band_cols) when wire_bands % 2 == 0 so
    # M<=2560 and M>2560 chunks share one monotonic 97.50 MiB pre-allocated buffer.
    max_strip_cols = band_cols * (2 if (wire_bands % 2) == 0 else 1)
    strip_nbytes = alloc_m * int(topk) * max_strip_cols * elem_bytes
    return tiles_per_strip, strip_cols, num_strips, bands_per_strip, strip_nbytes


def _is_cuda_stream_capturing() -> bool:
    if torch is None or getattr(torch, "cuda", None) is None:
        return False
    try:
        if torch.cuda.is_available():
            fn = getattr(torch.cuda, "is_current_stream_capturing", None)
            if callable(fn):
                return bool(fn())
    except Exception:
        return False
    return False


def _current_cuda_stream_or_none(device: Any) -> Any | None:
    if torch is None or getattr(torch, "cuda", None) is None:
        return None
    dev_type = getattr(device, "type", str(device).split(":")[0])
    if dev_type != "cuda":
        return None
    try:
        if torch.cuda.is_available():
            fn = getattr(torch.cuda, "current_stream", None)
            if callable(fn):
                return fn(device)
    except Exception:
        return None
    return None


class _PrefillBufferLease:
    """Event-fenced persistent eager-prefill buffer slot isolated from CUDA graphs.

    Enforces explicit acquire -> consume -> release ownership (P0-3):
    - ``acquire`` fences against the *previous* consumer's final completion event
      (and any registered side-stream fences), marks ``in_use = True`` without
      recording a premature pre-compute event, and refuses pooled reacquisition
      by any other scope while ``in_use`` remains ``True``.
    - ``release`` records ``ready_event`` AFTER final GPU work (including
      deferred combines and side-stream joins) has been enqueued, then clears
      ``in_use = False``.
    """

    __slots__ = (
        "tensor",
        "in_use",
        "active_scope_id",
        "active_stream",
        "owner_stream",
        "ready_event",
        "side_fences",
    )

    def __init__(self) -> None:
        self.tensor: Any = None
        self.in_use: bool = False
        self.active_scope_id: int = 0
        self.active_stream: Any | None = None
        self.owner_stream: Any | None = None
        self.ready_event: Any | None = None
        self.side_fences: list[tuple[Any | None, Any | None]] = []

    @staticmethod
    def _wait_fence_on_stream(
        cur_stream: Any | None,
        other_stream: Any | None,
        other_event: Any | None,
    ) -> None:
        if cur_stream is None:
            return
        if other_event is not None:
            query_fn = getattr(other_event, "query", None)
            if callable(query_fn):
                try:
                    if bool(query_fn()):
                        return
                except Exception:
                    pass
            if other_stream is not cur_stream and hasattr(cur_stream, "wait_event"):
                cur_stream.wait_event(other_event)
                return
        if (
            other_stream is not None
            and other_stream is not cur_stream
            and hasattr(cur_stream, "wait_stream")
        ):
            cur_stream.wait_stream(other_stream)

    def fence_for_stream(self, cur_stream: Any | None) -> None:
        if self.owner_stream is not None or self.ready_event is not None:
            self._wait_fence_on_stream(cur_stream, self.owner_stream, self.ready_event)
        if self.side_fences:
            for s_stream, s_event in self.side_fences:
                self._wait_fence_on_stream(cur_stream, s_stream, s_event)
            self.side_fences.clear()

    def record_owner(self, stream: Any | None) -> None:
        self.owner_stream = stream
        if (
            stream is not None
            and torch is not None
            and getattr(torch, "cuda", None) is not None
            and callable(getattr(torch.cuda, "Event", None))
            and hasattr(stream, "cuda_stream")
        ):
            try:
                if self.ready_event is None:
                    self.ready_event = torch.cuda.Event(enable_timing=False)
                self.ready_event.record(stream)
            except Exception:
                self.ready_event = None

    def add_side_fence(self, side_stream: Any | None, event: Any | None = None) -> None:
        if side_stream is None and event is None:
            return
        ev = event
        if (
            ev is None
            and side_stream is not None
            and torch is not None
            and getattr(torch, "cuda", None) is not None
            and callable(getattr(torch.cuda, "Event", None))
            and hasattr(side_stream, "cuda_stream")
        ):
            try:
                ev = torch.cuda.Event(enable_timing=False)
                ev.record(side_stream)
            except Exception:
                ev = None
        self.side_fences.append((side_stream, ev))

    def acquire(
        self,
        cur_stream: Any | None,
        scope_id: int,
        needed_ok: Callable[[Any], bool],
        alloc_fn: Callable[[], Any],
    ) -> tuple[Any, bool]:
        if self.in_use:
            if scope_id == 0 or self.active_scope_id != scope_id:
                # Prevent reacquisition before final-use publication: return an
                # isolated private buffer without disturbing the in-flight lease.
                return alloc_fn(), False
            if (
                self.active_stream is not None
                and cur_stream is not None
                and cur_stream is not self.active_stream
            ):
                self._wait_fence_on_stream(cur_stream, self.active_stream, None)
            if cur_stream is not None:
                self.active_stream = cur_stream
        else:
            self.fence_for_stream(cur_stream)
            self.in_use = True
            self.active_scope_id = int(scope_id)
            self.active_stream = cur_stream

        cur = self.tensor
        if cur is None or not needed_ok(cur):
            if cur is not None and hasattr(cur, "record_stream"):
                for st in (self.owner_stream, self.active_stream, cur_stream):
                    if st is not None:
                        try:
                            cur.record_stream(st)
                        except Exception:
                            pass
            cur = alloc_fn()
            self.tensor = cur
        return cur, True

    def release(
        self,
        stream: Any | None = None,
        *,
        side_stream: Any | None = None,
    ) -> None:
        if side_stream is not None:
            self.add_side_fence(side_stream)
        eff_st = stream if stream is not None else self.active_stream
        if eff_st is not None or self.owner_stream is None:
            self.record_owner(eff_st)
        self.in_use = False
        self.active_scope_id = 0
        self.active_stream = None


class _PrefillLeaseScope:
    """Explicit ownership handle for all prefill pool buffers acquired in one step."""

    __slots__ = ("pool", "device", "scope_id", "leases", "released", "_detached")

    def __init__(self, pool: "_SharedP8WorkspacePool", device: Any, scope_id: int) -> None:
        self.pool = pool
        self.device = device
        self.scope_id = int(scope_id)
        self.leases: list[_PrefillBufferLease] = []
        self.released: bool = False
        self._detached: bool = False

    def register_lease(self, lease: _PrefillBufferLease) -> None:
        if lease not in self.leases:
            self.leases.append(lease)

    def add_side_fence(self, side_stream: Any | None, event: Any | None = None) -> None:
        for lease in self.leases:
            lease.add_side_fence(side_stream, event=event)

    def detach_active_context(self) -> None:
        if not self._detached:
            self._detached = True
            self.pool._pop_prefill_scope(self.device, self)

    def release(
        self,
        stream: Any | None = None,
        *,
        side_stream: Any | None = None,
    ) -> None:
        self.detach_active_context()
        if self.released:
            return
        self.released = True
        eff_st = (
            stream
            if stream is not None
            else _current_cuda_stream_or_none(self.device)
        )
        for lease in self.leases:
            if not lease.in_use or lease.active_scope_id in (0, self.scope_id):
                lease.release(eff_st, side_stream=side_stream)


# ---------------------------------------------------------------------------
# Process-wide shared scratch arena & staging buffers (zero-alloc CUDA graphs)
# ---------------------------------------------------------------------------
class _SharedP8WorkspacePool:
    """Shares one 16-byte-aligned scratch arena and staging buffers per device.

    Because MoE layers execute sequentially on the compute stream, sharing a single
    arena across all 36 (or 40) TrellisMX layers saves ~35x scratch memory while
    remaining 100% safe for FULL CUDA Graph capture and replay.

    CUDA Graph safety invariant: once a pool tensor is allocated for graph-captured
    capacities (``m <= max_tokens``), it is NEVER freed or dropped — if a buffer
    ever grows, the previous tensor is retained in ``self._retired`` so no captured
    CUDA Graph can suffer a use-after-free. For eager prefill exceeding
    ``prepared_max_tokens``, callers pass ``ephemeral=True`` to receive either an
    event-fenced persistent prefill lease (when ``SPARK_V070_PREFILL_POOL=1``) or a
    transient allocation, strictly separate from captured graph buffer addresses.
    """

    def __init__(self) -> None:
        self._arenas: dict[str, Any] = {}
        self._bf16_out: dict[str, Any] = {}
        self._bf16_in: dict[str, Any] = {}
        self._i32_ids: dict[str, Any] = {}
        self._f32_weights: dict[str, Any] = {}
        self._retired: list[Any] = []
        self._prefill_leases: dict[str, _PrefillBufferLease] = {}
        self._prefill_warmed_devices: set[str] = set()
        self._next_prefill_scope_id: int = 1
        self._active_prefill_scopes: dict[str, list[_PrefillLeaseScope]] = {}

    def _use_prefill_pool(self) -> bool:
        return _v070_prefill_pool_enabled() and not _is_cuda_stream_capturing()

    def begin_prefill_scope(self, device: Any) -> _PrefillLeaseScope:
        scope_id = self._next_prefill_scope_id
        self._next_prefill_scope_id += 1
        scope = _PrefillLeaseScope(self, device, scope_id)
        dev_str = str(device)
        self._active_prefill_scopes.setdefault(dev_str, []).append(scope)
        return scope

    def _pop_prefill_scope(self, device: Any, scope: _PrefillLeaseScope) -> None:
        dev_str = str(device)
        stack = self._active_prefill_scopes.get(dev_str)
        if stack:
            self._active_prefill_scopes[dev_str] = [s for s in stack if s is not scope]
            if not self._active_prefill_scopes[dev_str]:
                self._active_prefill_scopes.pop(dev_str, None)

    @contextmanager
    def prefill_scope(self, device: Any) -> Iterator[_PrefillLeaseScope]:
        scope = self.begin_prefill_scope(device)
        try:
            yield scope
        finally:
            scope.release(_current_cuda_stream_or_none(device))

    def _acquire_prefill_buffer(
        self,
        slot_key: str,
        device: Any,
        needed_ok: Callable[[Any], bool],
        alloc_fn: Callable[[], Any],
    ) -> Any:
        lease = self._prefill_leases.get(slot_key)
        if lease is None:
            lease = _PrefillBufferLease()
            self._prefill_leases[slot_key] = lease
        cur_stream = _current_cuda_stream_or_none(device)
        stack = self._active_prefill_scopes.get(str(device))
        cur_scope = stack[-1] if stack else None
        scope_id = cur_scope.scope_id if cur_scope is not None else 0
        buf, leased = lease.acquire(cur_stream, scope_id, needed_ok, alloc_fn)
        if leased and cur_scope is not None:
            cur_scope.register_lease(lease)
        return buf

    @staticmethod
    def _key_matches_device(key: str, dev_str: str) -> bool:
        return (
            key == dev_str
            or key.startswith(f"{dev_str}:")
            or f":{dev_str}:" in key
            or key.endswith(f":{dev_str}")
        )

    def record_prefill_side_stream_fence(
        self, device: Any, side_stream: Any, event: Any | None = None
    ) -> None:
        """Register an active side-stream / segment-pause fence on all prefill leases for ``device``."""
        dev_str = str(device)
        for key, lease in self._prefill_leases.items():
            if self._key_matches_device(key, dev_str):
                lease.add_side_fence(side_stream, event=event)

    def mark_prefill_stream_done(
        self,
        device: Any,
        stream: Any | None = None,
        *,
        side_stream: Any | None = None,
    ) -> None:
        """Publish final-use completion event and release active prefill leases on ``device``."""
        st = stream if stream is not None else _current_cuda_stream_or_none(device)
        dev_str = str(device)
        for key, lease in self._prefill_leases.items():
            if self._key_matches_device(key, dev_str) and lease.tensor is not None:
                lease.release(st, side_stream=side_stream)

    def ensure_arena(
        self, device: Any, min_nbytes: int, *, ephemeral: bool = False
    ) -> Any:
        aligned_bytes = ((int(min_nbytes) + 255) // 256) * 256
        if ephemeral:
            if self._use_prefill_pool():
                return self._acquire_prefill_buffer(
                    f"arena:{device}",
                    device,
                    lambda t: int(t.numel()) >= aligned_bytes,
                    lambda: torch.empty(
                        (aligned_bytes,), dtype=torch.uint8, device=device
                    ),
                )
            return torch.empty((aligned_bytes,), dtype=torch.uint8, device=device)
        key = str(device)
        cur = self._arenas.get(key)
        if cur is None or int(cur.numel()) < aligned_bytes:
            if cur is not None:
                self._retired.append(cur)
            cur = torch.empty((aligned_bytes,), dtype=torch.uint8, device=device)
            self._arenas[key] = cur
        return cur

    def ensure_fc2_strip(
        self, device: Any, min_nbytes: int, *, ephemeral: bool = True
    ) -> Any:
        """Acquire 256B-aligned strip route buffer for ``SPARK_V070_FC2_STRIP=1``."""
        aligned_bytes = ((int(min_nbytes) + 255) // 256) * 256
        if ephemeral and self._use_prefill_pool():
            return self._acquire_prefill_buffer(
                f"fc2_strip:{device}",
                device,
                lambda t: int(t.numel()) >= aligned_bytes,
                lambda: torch.empty((aligned_bytes,), dtype=torch.uint8, device=device),
            )
        return torch.empty((aligned_bytes,), dtype=torch.uint8, device=device)

    def ensure_bf16_out(
        self, device: Any, max_tokens: int, hidden: int, *, ephemeral: bool = False
    ) -> Any:
        if ephemeral:
            if self._use_prefill_pool():
                cap = max(int(max_tokens), _v070_prefill_pool_max_tokens())
                return self._acquire_prefill_buffer(
                    f"bf16_out:{device}:{hidden}",
                    device,
                    lambda t: int(t.shape[0]) >= int(max_tokens),
                    lambda: torch.empty(
                        (cap, hidden), dtype=torch.bfloat16, device=device
                    ),
                )
            return torch.empty((max_tokens, hidden), dtype=torch.bfloat16, device=device)
        key = f"{device}:{hidden}"
        cur = self._bf16_out.get(key)
        if cur is None or int(cur.shape[0]) < max_tokens:
            if cur is not None:
                self._retired.append(cur)
            cur = torch.empty((max_tokens, hidden), dtype=torch.bfloat16, device=device)
            self._bf16_out[key] = cur
        return cur

    def ensure_bf16_in(
        self, device: Any, max_tokens: int, hidden: int, *, ephemeral: bool = False
    ) -> Any:
        if ephemeral:
            if self._use_prefill_pool():
                cap = max(int(max_tokens), _v070_prefill_pool_max_tokens())
                return self._acquire_prefill_buffer(
                    f"bf16_in:{device}:{hidden}",
                    device,
                    lambda t: int(t.shape[0]) >= int(max_tokens),
                    lambda: torch.empty(
                        (cap, hidden), dtype=torch.bfloat16, device=device
                    ),
                )
            return torch.empty((max_tokens, hidden), dtype=torch.bfloat16, device=device)
        key = f"{device}:{hidden}"
        cur = self._bf16_in.get(key)
        if cur is None or int(cur.shape[0]) < max_tokens:
            if cur is not None:
                self._retired.append(cur)
            cur = torch.empty((max_tokens, hidden), dtype=torch.bfloat16, device=device)
            self._bf16_in[key] = cur
        return cur

    def ensure_i32_ids(
        self, device: Any, max_tokens: int, topk: int, *, ephemeral: bool = False
    ) -> Any:
        if ephemeral:
            if self._use_prefill_pool():
                cap = max(int(max_tokens), _v070_prefill_pool_max_tokens())
                return self._acquire_prefill_buffer(
                    f"i32_ids:{device}:{topk}",
                    device,
                    lambda t: int(t.shape[0]) >= int(max_tokens),
                    lambda: torch.empty(
                        (cap, topk), dtype=torch.int32, device=device
                    ),
                )
            return torch.empty((max_tokens, topk), dtype=torch.int32, device=device)
        key = f"{device}:{topk}"
        cur = self._i32_ids.get(key)
        if cur is None or int(cur.shape[0]) < max_tokens:
            if cur is not None:
                self._retired.append(cur)
            cur = torch.empty((max_tokens, topk), dtype=torch.int32, device=device)
            self._i32_ids[key] = cur
        return cur

    def ensure_f32_weights(
        self, device: Any, max_tokens: int, topk: int, *, ephemeral: bool = False
    ) -> Any:
        if ephemeral:
            if self._use_prefill_pool():
                cap = max(int(max_tokens), _v070_prefill_pool_max_tokens())
                return self._acquire_prefill_buffer(
                    f"f32_weights:{device}:{topk}",
                    device,
                    lambda t: int(t.shape[0]) >= int(max_tokens),
                    lambda: torch.empty(
                        (cap, topk), dtype=torch.float32, device=device
                    ),
                )
            return torch.empty((max_tokens, topk), dtype=torch.float32, device=device)
        key = f"{device}:{topk}"
        cur = self._f32_weights.get(key)
        if cur is None or int(cur.shape[0]) < max_tokens:
            if cur is not None:
                self._retired.append(cur)
            cur = torch.empty((max_tokens, topk), dtype=torch.float32, device=device)
            self._f32_weights[key] = cur
        return cur

    def reset(self) -> None:
        self._arenas.clear()
        self._bf16_out.clear()
        self._bf16_in.clear()
        self._i32_ids.clear()
        self._f32_weights.clear()
        self._retired.clear()
        self._prefill_leases.clear()
        self._prefill_warmed_devices.clear()
        self._active_prefill_scopes.clear()


_GLOBAL_WORKSPACE_POOL = _SharedP8WorkspacePool()


def get_shared_p8_workspace_pool() -> _SharedP8WorkspacePool:
    return _GLOBAL_WORKSPACE_POOL


def _import_b12x_p8():
    """Import b12x P8 runtime primitives cleanly (preferring canonical flashinfer.experimental.b12x)."""
    try:
        from flashinfer.experimental.b12x.moe.fused_moe.trellismx_p8_runtime import (
            P8NativeTPMoE,
            P8RuntimeOptions,
            P8TensorSource,
            compile_p8_programs,
            in_tree_p8_backend,
        )
        from flashinfer.experimental.b12x.moe._shared.p8.launch import P8LaunchConfig
    except ImportError:
        from b12x.moe.fused_moe.trellismx_p8_runtime import (
            P8NativeTPMoE,
            P8RuntimeOptions,
            P8TensorSource,
            compile_p8_programs,
            in_tree_p8_backend,
        )
        from b12x.moe._shared.p8.launch import P8LaunchConfig
    return (
        P8NativeTPMoE,
        P8RuntimeOptions,
        P8TensorSource,
        compile_p8_programs,
        in_tree_p8_backend,
        P8LaunchConfig,
    )


_FUSED_MXFP8_DEQUANT_CACHE: dict[str, Any] = {"checked": False, "fn": None}


def _get_fused_mxfp8_dequant_fn() -> Any | None:
    """Lazily resolve ``fused_hadamard_mxfp8.mxfp8_dequant_bf16`` when built."""
    if _FUSED_MXFP8_DEQUANT_CACHE["checked"]:
        return _FUSED_MXFP8_DEQUANT_CACHE["fn"]
    _FUSED_MXFP8_DEQUANT_CACHE["checked"] = True
    if os.environ.get("SPARK_TRELLISMX_FUSED_SP_DEQUANT", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    for mod_name in ("fused_hadamard_mxfp8", "csrc.fused_hadamard_mxfp8"):
        try:
            mod = __import__(mod_name, fromlist=["mxfp8_dequant_bf16", "is_available"])
            if callable(getattr(mod, "is_available", None)) and mod.is_available():
                fn = getattr(mod, "mxfp8_dequant_bf16", None)
                if callable(fn):
                    _FUSED_MXFP8_DEQUANT_CACHE["fn"] = fn
                    logger.info("Enabled sm_121a fused ds41_mxfp8_dequant_bf16 for SP prefill")
                    return fn
        except Exception:
            continue
    return None


def _dequant_mxfp8_to_bf16(
    values: Any,
    scales: Any,
    m: int,
    hidden: int,
    *,
    out_bf16: Any | None = None,
) -> Any:
    """Dequantize TileLang ``MXFP8Rows`` (E4M3 values + UE8M0 block-32 scales) to BF16.

    Prefers the single-pass sm_121a ``ds41_mxfp8_dequant_bf16`` CUDA kernel when
    ``libfused_hadamard_mxfp8.so`` is present (2.31x less LPDDR5X traffic and
    zero transient 80 MiB/layer allocator churn during 500K SP prefill), falling
    back cleanly to the exact bit-equivalent PyTorch UE8M0 shift path.
    """
    if hidden % 32 != 0:
        raise ValueError(f"MXFP8 block-32 dequant requires hidden % 32 == 0, got {hidden}")
    if getattr(values, "is_cuda", False):
        fused_fn = _get_fused_mxfp8_dequant_fn()
        if fused_fn is not None:
            try:
                return fused_fn(values, scales, m=m, k=hidden, out_bf16=out_bf16)
            except Exception:
                logger.debug("Fused MXFP8 dequant fallback to PyTorch", exc_info=True)
    sf_blocks = hidden // 32
    vals_bf16 = values[:m].to(torch.bfloat16).view(m, sf_blocks, 32)
    scales_bf16 = (scales[:m, :sf_blocks].to(torch.int16) << 7).view(torch.bfloat16)
    res = (vals_bf16 * scales_bf16.unsqueeze(-1)).reshape(m, hidden)
    if out_bf16 is not None:
        out_bf16.copy_(res)
        return out_bf16
    return res.contiguous()


def _get_sp_prefill_mxfp8_payload(
    hidden_states: Any, *, strict_when_sp_active: bool = True
) -> Any | None:
    """Return active SP-prefill ``MXFP8Rows`` payload without dequantizing it.

    When ``_sp_prefill.current() is not None`` and ``strict_when_sp_active`` is
    True, ``hidden_states`` is an uninitialized ``MXFP8Rows.rows`` shell; a
    missing ``provide_mxfp8`` payload or lookup failure raises ``RuntimeError``
    (fail-closed) rather than falling back to reading uninitialized memory.
    """
    try:
        from spark_ds41.model import sp_prefill as _sp_prefill
    except ImportError:
        return None
    if _sp_prefill.current() is None:
        return None
    from spark_ds41.tilelang.linear import optional_provided_mxfp8

    payload = optional_provided_mxfp8(hidden_states)
    if payload is None and strict_when_sp_active:
        raise RuntimeError(
            "SP prefill is active (_sp_prefill.current() is not None) without "
            "a provided MXFP8Rows payload; refusing to read uninitialized rows shell"
        )
    return payload


def _maybe_resolve_sp_prefill_mxfp8(
    hidden_states: Any,
    m: int,
    hidden: int,
    *,
    out_bf16: Any | None = None,
    out_bf16_alloc: Any | None = None,
) -> Any:
    """When DeepSeek-V4.1 prefill sequence parallelism (``T >= 205``) is active,
    ``hidden_states`` is an uninitialized ``MXFP8Rows.rows`` shell; dequantize the
    gathered ``provide_mxfp8`` payload on GPU so TrellisMX P8 receives real BF16 rows.

    Returns ``None`` outside SP prefill (zero overhead and zero workspace allocation
    during decode, CUDA graphs, or non-SP prefill steps).
    """
    mxfp8_q = _get_sp_prefill_mxfp8_payload(hidden_states)
    if mxfp8_q is None:
        return None
    target_out = out_bf16
    if target_out is None and callable(out_bf16_alloc):
        target_out = out_bf16_alloc()
    return _dequant_mxfp8_to_bf16(
        mxfp8_q.values, mxfp8_q.scales, m, hidden, out_bf16=target_out
    )


_COMPILED_P8_PROGRAM_CACHE: dict[tuple[Any, int, int], Any] = {}


def _read_self_rss_anon_mib() -> float:
    """Return current process ``RssAnon`` in MiB on Linux (0.0 on other OSes)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


@dataclass(frozen=True)
class _NegotiatedTPCollectivePlan:
    """Cross-rank negotiated TP collective capability plan for one MoE layer."""

    negotiated: bool
    direct_roce_enabled: bool
    banded_sp_enabled: bool
    max_banded_arena_bytes: int
    candidate_bands: tuple[int, ...]
    direct_roce_slot_bytes: int = 0
    fc2_strip_enabled: bool = False
    fc2_strip_min_m: int = 0


def _canonical_bands_from_mask(
    mask: int, explicit_pref_b: int = 0
) -> tuple[int, ...]:
    """Derive a canonical rank-independent band tuple from an agreed bitmask.

    If ``explicit_pref_b`` (from ``SPARK_TRELLISMX_BANDED_SP_BANDS``) is valid
    in ``mask``, it comes first; all remaining valid band counts follow in
    strict descending order so rank-local candidate ordering can never diverge.
    """
    ordered: list[int] = []
    if 2 <= int(explicit_pref_b) <= 30 and (int(mask) & (1 << int(explicit_pref_b))) != 0:
        ordered.append(int(explicit_pref_b))
    for b in range(30, 1, -1):
        if (int(mask) & (1 << b)) != 0 and b not in ordered:
            ordered.append(b)
    return tuple(ordered)


def _resolve_candidate_sp_bands(hidden: int) -> tuple[int, tuple[int, ...]]:
    """Return ``(explicit_preferred_bands, canonical_candidate_bands)`` for ``hidden``.

    ``explicit_preferred_bands`` is ``> 0`` only when ``SPARK_TRELLISMX_BANDED_SP_BANDS``
    is explicitly set in the environment (``0`` otherwise), avoiding dependence on
    any rank-local ``default_moe_bands`` ordering.
    """
    if hidden <= 0 or (hidden % 512) != 0:
        return 0, ()
    n_blocks = hidden // 512
    default_b = 10
    try:
        from spark_ds41.tilelang.moe import default_moe_bands

        default_b = int(default_moe_bands(hidden))
    except Exception:
        default_b = 10
    pref_raw = os.environ.get("SPARK_TRELLISMX_BANDED_SP_BANDS", "").strip()
    explicit_pref_b = int(pref_raw) if pref_raw.isdigit() else 0
    mask = 0
    for b in (explicit_pref_b, default_b, 10, 5, 2):
        if 2 <= b <= 30 and (n_blocks % b) == 0:
            mask |= 1 << int(b)
    return explicit_pref_b, _canonical_bands_from_mask(mask, explicit_pref_b)


def _select_negotiated_band_count(
    *,
    local_rows: int,
    world_size: int,
    hidden: int,
    itemsize: int,
    candidate_bands: tuple[int, ...],
    max_banded_arena_bytes: int,
) -> int:
    """Deterministically pick the TP-agreed band count from TP-invariant integers."""
    if (
        local_rows <= 0
        or world_size < 2
        or hidden <= 0
        or itemsize <= 0
        or max_banded_arena_bytes <= 0
    ):
        return 0
    for b in candidate_bands:
        if b < 2 or (hidden % b) != 0:
            continue
        peer_bytes = int(local_rows) * (int(hidden) // int(b)) * int(itemsize)
        if peer_bytes <= 0:
            continue
        band_bytes = int(world_size) * peer_bytes
        send_stride = (band_bytes + 4095) & ~4095
        total_need = 2 * send_stride + int(b) * band_bytes
        if total_need <= int(max_banded_arena_bytes):
            return int(b)
    return 0


def _gather_tp_collective_vectors(
    local_vec: list[int], world_size: int
) -> list[list[int]] | None:
    """Gather ``local_vec`` across all TP ranks during layer initialization.

    Returns ``None`` if ``world_size > 1`` and no initialized TP process group
    is available so callers fail safe rather than guessing peer capabilities.
    """
    if world_size <= 1:
        return [list(local_vec)]
    if torch is None:
        return None
    dist = getattr(torch, "distributed", None)
    if dist is None or not callable(getattr(dist, "is_initialized", None)):
        return None
    if not dist.is_initialized():
        return None
    try:
        from vllm.distributed import get_tp_group, model_parallel_is_initialized

        if not model_parallel_is_initialized():
            return None
        tp_group = get_tp_group()
    except Exception:
        return None
    pg = getattr(tp_group, "cpu_group", None) or getattr(
        tp_group, "device_group", None
    )
    if pg is None:
        return None
    gathered: list[list[int] | None] = [None] * int(world_size)
    dist.all_gather_object(gathered, [int(x) for x in local_vec], group=pg)
    if any(item is None for item in gathered):
        return None
    return [[int(x) for x in item] for item in gathered if item is not None]


def _release_cpu_scale_component_buffers(runtime: Any) -> int:
    """Drop redundant CPU tensor copies held on ``runtime.scale_component`` after
    ``P8NativeTPMoE.__init__`` has uploaded ``runtime.scale_component_packed`` to GPU.

    ``b12x`` ``p8_native_kernel.py`` only inspects ``self.scale_component is not None``
    at runtime (never reading CPU tensor fields after ``__init__``), so replacing the
    CPU tensor fields with 0-byte placeholders reclaims ~2.53 MiB/layer (~104 MiB
    across 40 backbone + 3 MTP layers) while preserving exact runtime behavior.
    """
    if os.environ.get("SPARK_TRELLISMX_RELEASE_CPU_SCALES", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return 0
    sc = getattr(runtime, "scale_component", None)
    if sc is None or getattr(runtime, "scale_component_packed", None) is None:
        return 0

    reclaimed_bytes = 0
    empty_cpu = (
        torch.empty((0,), dtype=torch.float16) if torch is not None else ()
    )
    for attr in ("intermediate_scales", "gate_up_suh", "down_svh", "coupled_signs"):
        val = getattr(sc, attr, None)
        if val is None:
            continue
        nbytes = 0
        if torch is not None and isinstance(val, torch.Tensor):
            if val.is_cuda:
                continue
            try:
                nbytes = int(val.untyped_storage().nbytes())
            except Exception:
                nbytes = int(val.numel() * val.element_size())
        elif hasattr(val, "nbytes"):
            nbytes = int(val.nbytes)
        if nbytes <= 0:
            continue
        try:
            object.__setattr__(sc, attr, empty_cpu)
            reclaimed_bytes += nbytes
        except Exception:
            pass
    return reclaimed_bytes


def reclaim_post_load_host_memory(
    *, clear_program_cache: bool = True
) -> dict[str, Any]:
    """Reclaim transient build-time host & CUDA cache memory after all MoE layers load.

    Safe for FULL CUDA Graph capture and replay:
    - Each loaded ``P8NativeTPMoE`` retains direct references to its installed
      compiled executables, so clearing ``_COMPILED_P8_PROGRAM_CACHE`` only drops
      duplicate preparation-cache references.
    - ``b12x._lib.compile_plan.evict_planning_artifacts()`` only removes uncompiled
      deferred planning artifacts and never evicts live loaded executables.
    - ``malloc_trim(0)`` returns freed glibc heap arenas directly to Linux UMA.
    """
    rss_before = _read_self_rss_anon_mib()

    cleared_entries = 0
    if clear_program_cache:
        cleared_entries = len(_COMPILED_P8_PROGRAM_CACHE)
        _COMPILED_P8_PROGRAM_CACHE.clear()

    evicted_planning = 0
    for mod_name in (
        "b12x._lib.compile_plan",
        "flashinfer.experimental.b12x._lib.compile_plan",
    ):
        try:
            cp_mod = __import__(mod_name, fromlist=["evict_planning_artifacts"])
            fn = getattr(cp_mod, "evict_planning_artifacts", None)
            if callable(fn):
                evicted_planning += int(fn() or 0)
            break
        except Exception:
            continue

    gc.collect()
    gc.collect()
    if torch is not None and getattr(torch, "cuda", None) is not None:
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            pass

    malloc_trimmed = False
    try:
        libc = ctypes.CDLL("libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
            malloc_trimmed = True
    except Exception:
        pass

    rss_after = _read_self_rss_anon_mib()
    result = {
        "cleared_p8_cache_entries": cleared_entries,
        "evicted_planning_artifacts": evicted_planning,
        "malloc_trimmed": malloc_trimmed,
        "rss_anon_before_mib": round(rss_before, 1),
        "rss_anon_after_mib": round(rss_after, 1),
        "reclaimed_mib": round(max(0.0, rss_before - rss_after), 1),
    }
    logger.info(
        "Post-load TrellisMX UMA trim: cleared_p8_cache=%d evicted_planning=%d "
        "malloc_trim=%s RssAnon=%.1f->%.1f MiB (reclaimed %.1f MiB)",
        cleared_entries,
        evicted_planning,
        malloc_trimmed,
        rss_before,
        rss_after,
        result["reclaimed_mib"],
    )
    return result


def _read_safetensors_header(path: Path | str) -> dict[str, Any]:
    """Read only the JSON header of a safetensors file without mmap'ing its payload."""
    with open(str(path), "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(hdr_len).decode("utf-8"))


def _safetensors_dtype_to_torch(dtype_name: str) -> Any:
    mapping = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }
    for st_name, attr_name in (
        ("U16", "uint16"),
        ("U32", "uint32"),
        ("U64", "uint64"),
        ("F8_E4M3", "float8_e4m3fn"),
        ("F8_E8M0", "float8_e8m0fnu"),
    ):
        if hasattr(torch, attr_name):
            mapping[st_name] = getattr(torch, attr_name)
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported safetensors dtype {dtype_name!r}")
    return mapping[dtype_name]


def _resolve_mtp_carveout_module() -> Any | None:
    """Lazily resolve ``mtp_carveout`` when ``SPARK_V070_MTP_FRM=1``."""
    if not _v070_mtp_frm_enabled():
        return None
    try:
        from . import mtp_carveout as _mtp_mod

        return _mtp_mod
    except ImportError:
        return None


def _validate_mtp_carveout_result_or_raise(
    alloc_res: Any,
    *,
    layer_idx: int,
    tensor_name: str,
    nbytes: int,
) -> tuple[Any | None, dict[str, Any]]:
    """Enforce P0-4 fail-closed UMA floor refusal when ``DISPLAY_FRM`` carveout rejects."""
    if not (isinstance(alloc_res, tuple) and len(alloc_res) == 2):
        raise RuntimeError(
            f"Invalid maybe_allocate_mtp_w2 return for layer={layer_idx} "
            f"{tensor_name}: {alloc_res!r}"
        )
    c_buf, c_meta = alloc_res
    meta_dict = dict(c_meta or {})
    if c_buf is not None:
        return c_buf, meta_dict
    status = str(meta_dict.get("status", ""))
    if status in ("disabled", "ineligible_layer", "ineligible_tensor"):
        return None, meta_dict
    if meta_dict.get("fallback_permitted") is not True:
        raise RuntimeError(
            f"Refusing unsafe UMA fallback for MTP layer={layer_idx} "
            f"{tensor_name} ({nbytes} B): fallback_permitted="
            f"{meta_dict.get('fallback_permitted')!r} meta={meta_dict}"
        )
    mem_avail = meta_dict.get("mem_available_mib")
    try:
        floor_mib = float(
            os.environ.get("SPARK_UMA_ADMISSION_FLOOR_MIB", "1536").strip() or "1536"
        )
    except ValueError:
        floor_mib = 1536.0
    if mem_avail is not None:
        projected_mib = float(mem_avail) - (float(nbytes) / (1024.0 * 1024.0))
        if projected_mib < floor_mib:
            raise RuntimeError(
                f"Refusing unsafe UMA fallback for MTP layer={layer_idx} "
                f"{tensor_name}: MemAvailable={mem_avail} MiB - "
                f"{nbytes / (1024.0 * 1024.0):.2f} MiB = {projected_mib:.2f} MiB "
                f"< floor {floor_mib:.1f} MiB"
            )
    return None, meta_dict


def _load_sidecar_direct_p8_source(
    sidecar_path: Path | str,
    device: Any,
    p8_tensor_source_cls: Any,
    chunk_bytes: int = 32 * 1024 * 1024,
    *,
    layer_idx: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Stream a safetensors sidecar into GPU/CPU tensors with ZERO mmap retention.

    Why this exists: ``safetensors.safe_open(..., device="cpu")`` creates a
    private ``mmap`` over the full 2.404 GiB file and keeps the entire VMA alive
    in ``RssAnon`` as long as ANY slice (even a 2 MiB scale tensor inside
    ``P8NativeTPMoE.scale_component``) remains referenced, doubling GB10 UMA
    usage from 2.404 GiB/layer to 4.82 GiB/layer (+86.5 GiB across 36 layers)
    and causing slow 4 KiB page-fault stalls (~16 s/layer vs ~2.3 s/layer).

    Streaming via unbuffered sequential ``readinto`` into a transient pinned
    chunk buffer eliminates the mmap entirely (~7x faster load, 0 GiB CPU leak)
    and immediately evicts the file from Linux page cache via
    ``posix_fadvise(POSIX_FADV_DONTNEED)``.
    """
    tensors: dict[str, Any] = {}
    carveout_records: list[tuple[str, Any, dict[str, Any]]] = []
    mtp_mod = (
        _resolve_mtp_carveout_module()
        if (layer_idx is not None and int(layer_idx) >= DS41_NUM_BACKBONE_LAYERS)
        else None
    )
    with open(str(sidecar_path), "rb", buffering=0) as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        metadata = dict(hdr.get("__metadata__") or {})
        has_per_rate_w2_banks = any(
            isinstance(k, str) and k.startswith("w2_trellis_") for k in hdr
        )

        # Sort tensor reads by file offset for optimal sequential NVMe throughput
        entries = [
            (name, info)
            for name, info in hdr.items()
            if name != "__metadata__" and isinstance(info, dict)
        ]
        entries.sort(key=lambda item: int(item[1]["data_offsets"][0]))

        slot_bytes = max(1, (int(chunk_bytes) + 1) // 2)
        pinned_bufs = [
            torch.empty((slot_bytes,), dtype=torch.uint8, pin_memory=True),
            torch.empty((slot_bytes,), dtype=torch.uint8, pin_memory=True),
        ]
        pinned_mvs = [memoryview(buf.numpy()) for buf in pinned_bufs]
        has_cuda_events = callable(getattr(getattr(torch, "cuda", None), "Event", None))
        has_current_stream = callable(
            getattr(getattr(torch, "cuda", None), "current_stream", None)
        )
        slot_events: list[Any | None] = [None, None]
        verify_load = os.environ.get(
            "SPARK_TRELLISMX_VERIFY_LOAD", "0"
        ).strip().lower() not in ("", "0", "false", "no", "off")
        try:
            for name, info in entries:
                s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                nbytes = s1 - s0
                dtype = _safetensors_dtype_to_torch(str(info["dtype"]))
                shape = tuple(int(d) for d in info["shape"])
                fh.seek(data_start + s0)

                is_per_rate_mtp_w2_bank = bool(
                    mtp_mod is not None
                    and has_per_rate_w2_banks
                    and name.startswith("w2_trellis_")
                )
                if "trellis" in name and not is_per_rate_mtp_w2_bank:
                    dst = None
                    if (
                        mtp_mod is not None
                        and "w2" in name
                        and not has_per_rate_w2_banks
                    ):
                        alloc_fn = getattr(mtp_mod, "maybe_allocate_mtp_w2", None)
                        if callable(alloc_fn):
                            alloc_res = alloc_fn(
                                int(layer_idx), str(name), int(nbytes), device
                            )
                            c_buf, c_meta = _validate_mtp_carveout_result_or_raise(
                                alloc_res,
                                layer_idx=int(layer_idx),
                                tensor_name=str(name),
                                nbytes=int(nbytes),
                            )
                            if c_buf is not None:
                                dst = c_buf.view(torch.uint8).reshape(-1)[:nbytes]
                                carveout_records.append(
                                    (str(name), c_buf, c_meta)
                                )
                    if dst is None:
                        dst = torch.empty((nbytes,), dtype=torch.uint8, device=device)
                    host_hasher = hashlib.sha256() if verify_load else None
                    stream = (
                        torch.cuda.current_stream(device)
                        if has_current_stream
                        else None
                    )
                    off = 0
                    slot = 0
                    while off < nbytes:
                        ev = slot_events[slot]
                        if ev is not None:
                            ev.synchronize()
                        want = min(nbytes - off, slot_bytes)
                        mv_slice = pinned_mvs[slot][:want]
                        got = fh.readinto(mv_slice)
                        if not got:
                            raise EOFError(
                                f"Unexpected EOF reading {name} from {sidecar_path}"
                            )
                        if host_hasher is not None:
                            host_hasher.update(mv_slice[:got])
                        dst[off : off + got].copy_(
                            pinned_bufs[slot][:got], non_blocking=True
                        )
                        if has_cuda_events:
                            if ev is None:
                                ev = torch.cuda.Event()
                                slot_events[slot] = ev
                            if stream is not None:
                                ev.record(stream)
                            else:
                                ev.record()
                        else:
                            torch.cuda.synchronize(device)
                        off += got
                        slot ^= 1
                    for ev in slot_events:
                        if ev is not None:
                            ev.synchronize()
                    torch.cuda.synchronize(device)
                    if host_hasher is not None:
                        dev_cpu = dst.cpu()
                        dev_digest = hashlib.sha256(
                            memoryview(dev_cpu.numpy())
                        ).hexdigest()
                        host_digest = host_hasher.hexdigest()
                        del dev_cpu
                        if dev_digest != host_digest:
                            raise RuntimeError(
                                f"TrellisMX P8 sidecar load verification failed for "
                                f"{name} in {sidecar_path}: host sha256={host_digest} "
                                f"!= device sha256={dev_digest}"
                            )
                    tensors[name] = dst.view(dtype).reshape(shape)
                else:
                    cpu_raw = torch.empty((nbytes,), dtype=torch.uint8)
                    cpu_mv = memoryview(cpu_raw.numpy())
                    off = 0
                    while off < nbytes:
                        got = fh.readinto(cpu_mv[off:])
                        if not got:
                            raise EOFError(
                                f"Unexpected EOF reading {name} from {sidecar_path}"
                            )
                        off += got
                    tensors[name] = cpu_raw.view(dtype).reshape(shape)
        finally:
            del pinned_mvs, pinned_bufs

        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    per_rate_carveout: tuple[Any, dict[str, Any]] | None = None
    if mtp_mod is not None and has_per_rate_w2_banks and not carveout_records:
        w2_bank_bytes = sum(
            int(t.numel()) * int(t.element_size())
            for k, t in tensors.items()
            if k.startswith("w2_trellis_")
        )
        alloc_fn = getattr(mtp_mod, "maybe_allocate_mtp_w2", None)
        if w2_bank_bytes > 0 and callable(alloc_fn):
            alloc_res = alloc_fn(
                int(layer_idx), "w2_trellis", int(w2_bank_bytes), device
            )
            c_buf, c_meta = _validate_mtp_carveout_result_or_raise(
                alloc_res,
                layer_idx=int(layer_idx),
                tensor_name="w2_trellis",
                nbytes=int(w2_bank_bytes),
            )
            if c_buf is not None:
                per_rate_carveout = (c_buf, c_meta)

    src_obj = p8_tensor_source_cls(tensors, metadata)
    if carveout_records:
        src_obj._v070_mtp_carveout_records = carveout_records  # type: ignore[attr-defined]
    if per_rate_carveout is not None:
        src_obj._v070_mtp_per_rate_carveout = per_rate_carveout  # type: ignore[attr-defined]
    return src_obj, tensors


def _sidecar_has_csf_scales(sidecar: Path | Any) -> bool:
    """Return True if ``sidecar`` stores row-base CSF compressed weight scales."""
    if isinstance(sidecar, (str, Path)):
        try:
            return "w13_scale_csf_base" in _read_safetensors_header(sidecar)
        except Exception:
            return False
    keys_fn = getattr(sidecar, "keys", None)
    if callable(keys_fn):
        try:
            return "w13_scale_csf_base" in set(keys_fn())
        except Exception:
            return False
    return False


def _sidecar_has_per_expert_rates(sidecar: Path | Any) -> bool:
    """Return True if a sidecar carries per-expert variable-rate tables (>1 rate)."""
    keys: set[str] = set()
    if isinstance(sidecar, (str, Path)):
        try:
            keys = {
                k for k in _read_safetensors_header(sidecar).keys() if k != "__metadata__"
            }
        except Exception:
            return False
    else:
        keys_fn = getattr(sidecar, "keys", None)
        if callable(keys_fn):
            try:
                keys = set(keys_fn())
            except Exception:
                return False
    return any("rate" in k for k in keys)


def _read_sidecar_metadata(sidecar: Path | Any) -> dict[str, str]:
    """Read safetensors ``__metadata__`` (or ``P8TensorSource.metadata()``) safely."""
    if isinstance(sidecar, (str, Path)):
        try:
            hdr = _read_safetensors_header(sidecar)
            return dict(hdr.get("__metadata__") or {})
        except Exception:
            return {}
    meta_fn = getattr(sidecar, "metadata", None)
    if callable(meta_fn):
        try:
            return dict(meta_fn() or {})
        except Exception:
            return {}
    return {}


def _resolve_expected_transform_sha256(
    sidecar: Path | Any,
    explicit: str | None = None,
) -> str:
    """Resolve the pinned 64-hex ``encoder_transform_sha256`` required by ``P8NativeTPMoE``.

    Precedence:
    1. Explicit caller / ``SPARK_TRELLISMX_TRANSFORM_SHA256`` override
    2. Sibling ``manifest.json`` ``encoder_transform_sha256`` (if sidecar is a Path)
    3. Sidecar ``__metadata__["encoder_transform_sha256"]`` (verified 64-hex)
    4. Repo-pinned ``DEFAULT_ENCODER_TRANSFORM_SHA256``
    """
    if explicit and len(explicit) == 64:
        return explicit
    if isinstance(sidecar, (str, Path)):
        manifest_path = Path(sidecar).parent / "manifest.json"
        if manifest_path.is_file():
            try:
                import json

                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                m_sha = manifest.get("encoder_transform_sha256")
                if isinstance(m_sha, str) and len(m_sha) == 64:
                    return m_sha
            except Exception:
                pass
    meta = _read_sidecar_metadata(sidecar)
    s_sha = meta.get("encoder_transform_sha256")
    if isinstance(s_sha, str) and len(s_sha) == 64:
        return s_sha
    return DEFAULT_ENCODER_TRANSFORM_SHA256


def build_p8_runtime_from_sidecar(
    sidecar: Path | Any,
    *,
    device: Any,
    layer_idx: int,
    tp_rank: int,
    world_size: int,
    hidden_size: int,
    intermediate_size: int,
    topk: int = 6,
    swiglu_limit: float = DS41_SWIGLU_LIMIT,
    max_tokens: int = 512,
    compact_storage: bool = True,
    csf_inline_scales: str | bool = "auto",
    grouped_tile_m: int = 32,
    prefill_chunk_tokens: int = 0,
    rp2_direct_max_tokens: int = 16,
    mac_override: int | None = None,
    expected_transform_sha256: str | None = None,
    expected_design_sha256: str | None = None,
    compile_token_counts: tuple[int, ...] | None = None,
) -> tuple[Any, Any, int]:
    """Instantiate, compile, and warm up a ``P8NativeTPMoE`` runtime for one layer.

    Returns ``(runtime, launch_config, max_scratch_nbytes)``.
    """
    (
        P8NativeTPMoE,
        P8RuntimeOptions,
        _P8TensorSource,
        compile_p8_programs,
        _in_tree_p8_backend,
        P8LaunchConfig,
    ) = _import_b12x_p8()

    if isinstance(csf_inline_scales, bool):
        use_csf_inline = csf_inline_scales
    elif str(csf_inline_scales).lower() == "auto":
        use_csf_inline = _sidecar_has_csf_scales(sidecar)
    else:
        use_csf_inline = str(csf_inline_scales).lower() in ("1", "true", "yes", "on")

    resolved_xform = _resolve_expected_transform_sha256(
        sidecar, explicit=expected_transform_sha256
    )

    # b12x P8ProgramSpec (plan.py:164) forbids grouped_tile_m=32 with csf_inline_scales=True
    # on uniform-rate sidecars (len(rate_set) == 1, e.g. uniform K=3); the M16 1-plane CSF
    # path requires per-expert multi-rate tables. Automatically defer to grouped_tile_m=0
    # (auto M64 CSF-capable policy) so CSF inline scales work seamlessly out of the box.
    effective_grouped_tile_m = int(grouped_tile_m)
    if (
        use_csf_inline
        and effective_grouped_tile_m == 32
        and not _sidecar_has_per_expert_rates(sidecar)
    ):
        logger.info(
            "Layer %d: sidecar uses uniform-rate CSF scales; falling back "
            "grouped_tile_m=32 -> 0 (b12x plan.py requires per-expert rates for "
            "grouped_tile_m=32 + csf_inline_scales=True)",
            layer_idx,
        )
        effective_grouped_tile_m = 0

    options = P8RuntimeOptions(
        compact_scale_storage=compact_storage,
        compact_input_storage=compact_storage,
        csf_inline_scales=use_csf_inline,
        grouped_tile_m=effective_grouped_tile_m,
        prefill_chunk_tokens=prefill_chunk_tokens,
        rp2_direct_max_tokens=rp2_direct_max_tokens,
        mac_override=mac_override,
    )
    t_load0 = time.perf_counter()
    owned_tensors: dict[str, Any] | None = None
    p8_input: Any = sidecar
    if isinstance(sidecar, (str, Path)):
        p8_input, owned_tensors = _load_sidecar_direct_p8_source(
            sidecar, device, _P8TensorSource, layer_idx=layer_idx
        )
    carveout_records: list[tuple[str, Any, dict[str, Any]]] = list(
        getattr(p8_input, "_v070_mtp_carveout_records", ()) or ()
    )
    per_rate_carveout: tuple[Any, dict[str, Any]] | None = getattr(
        p8_input, "_v070_mtp_per_rate_carveout", None
    )
    # Match b12x p8_coupled_scales metadata["layer"] validation cleanly for both
    # dspark.py's 40/41/42 convention (primary) and legacy 0/1/2 MTP metadata.
    effective_layer = int(layer_idx)
    if effective_layer >= DS41_NUM_BACKBONE_LAYERS:
        meta_layer = _read_sidecar_metadata(p8_input).get("layer")
        if meta_layer is not None:
            try:
                if int(meta_layer) == effective_layer - DS41_NUM_BACKBONE_LAYERS:
                    effective_layer = int(meta_layer)
            except (TypeError, ValueError):
                pass
    p8_nk_mod = sys.modules.get(getattr(P8NativeTPMoE, "__module__", ""))
    orig_pack_cpu = (
        getattr(p8_nk_mod, "pack_per_expert_streams_cpu", None)
        if (per_rate_carveout is not None and p8_nk_mod is not None)
        else None
    )
    if callable(orig_pack_cpu) and per_rate_carveout is not None:
        pr_buf, pr_meta = per_rate_carveout

        def _pack_per_expert_direct_into_carveout(*p_args: Any, **p_kwargs: Any):
            w13_cpu, w2_cpu, rates_cpu, w13_base_cpu, w2_base_cpu = orig_pack_cpu(
                *p_args, **p_kwargs
            )
            w2_nbytes = int(w2_cpu.numel()) * int(w2_cpu.element_size())
            dst_i32 = (
                pr_buf.view(torch.uint8)
                .reshape(-1)[:w2_nbytes]
                .view(w2_cpu.dtype)
                .reshape(-1)
            )
            dst_i32.copy_(w2_cpu.reshape(-1), non_blocking=False)
            del w2_cpu
            # dst_i32 is already contiguous on target device, so P8NativeTPMoE's
            # `w2_cpu.to(device=self.device).reshape(-1).contiguous()` is a 0-byte
            # no-op that binds runtime.w2_stream & runtime.w2_dummy directly in DISPLAY_FRM!
            return w13_cpu, dst_i32, rates_cpu, w13_base_cpu, w2_base_cpu

        setattr(
            p8_nk_mod,
            "pack_per_expert_streams_cpu",
            _pack_per_expert_direct_into_carveout,
        )
    try:
        runtime = P8NativeTPMoE(
            p8_input,
            device=device,
            tp_rank=tp_rank,
            layer=effective_layer,
            expected_design_sha256=expected_design_sha256,
            expected_transform_sha256=resolved_xform,
            topk=topk,
            hidden=hidden_size,
            intermediate=intermediate_size,
            swiglu_limit=swiglu_limit,
            world_size=world_size,
            options=options,
        )
    finally:
        if callable(orig_pack_cpu) and p8_nk_mod is not None:
            setattr(p8_nk_mod, "pack_per_expert_streams_cpu", orig_pack_cpu)
        if owned_tensors is not None:
            owned_tensors.clear()
            if hasattr(p8_input, "_tensors") and isinstance(p8_input._tensors, dict):
                p8_input._tensors.clear()

    if per_rate_carveout is not None:
        pr_buf, pr_meta = per_rate_carveout
        carveout_records.append(("w2_trellis", pr_buf, dict(pr_meta or {})))

    if carveout_records:
        _, expected_cbuf, _ = carveout_records[0]
        live_w2 = getattr(runtime, "w2_stream", None)
        if live_w2 is None or int(live_w2.data_ptr()) != int(expected_cbuf.data_ptr()):
            raise RuntimeError(
                f"MTP DISPLAY_FRM carveout pointer mismatch on layer {layer_idx}: "
                f"runtime.w2_stream={None if live_w2 is None else hex(int(live_w2.data_ptr()))} "
                f"!= carveout={hex(int(expected_cbuf.data_ptr()))}"
            )
        runtime._v070_mtp_carveout_records = carveout_records  # type: ignore[attr-defined]

    _release_cpu_scale_component_buffers(runtime)

    launch_config = P8LaunchConfig.serving()
    try:
        from dataclasses import is_dataclass, replace as _dc_replace

        if is_dataclass(launch_config):
            raw_warps = os.environ.get("SPARK_TRELLISMX_FC1_WARPS", "8").strip()
            raw_stages = os.environ.get("SPARK_TRELLISMX_FC1_STAGES", "2").strip()
            overrides: dict[str, Any] = {}
            if raw_warps and hasattr(launch_config, "fc1_warps"):
                w_val = int(raw_warps)
                if w_val > 0:
                    overrides["fc1_warps"] = w_val
            if raw_stages and hasattr(launch_config, "fc1_pipeline_stages"):
                s_val = int(raw_stages)
                if s_val > 0:
                    overrides["fc1_pipeline_stages"] = s_val
            if overrides:
                launch_config = _dc_replace(launch_config, **overrides)
    except Exception:
        logger.debug("Using default P8LaunchConfig.serving()", exc_info=True)

    # Compile and install all P8 arms (direct small-M + grouped M32/M64 + coupled reducer)
    # up front BEFORE any CUDA graph capture begins, caching compiled programs across
    # identical-spec layers so layers 2..40 install in <1 ms instead of recompiling.
    # b12x compile_p8_programs(spec, tokens, ordinal) requires the 3rd positional arg `ordinal`.
    ordinal = (
        int(device.index)
        if hasattr(device, "index") and device.index is not None
        else 0
    )
    # P1-1: Synchronize P8_NATIVE_COMPILE_VERSION BEFORE constructing runtime.launch_spec(...)
    # so KernelCompileSpec / launch_spec embeds the exact FC2_CS-isolated compile version.
    fc2_cs_flag = int(_sync_b12x_fc2_cs_compile_version())
    prog_spec = (
        runtime.launch_spec(launch_config)
        if hasattr(runtime, "launch_spec")
        else runtime.program_spec
    )
    token_buckets = compile_token_counts or _default_compile_buckets(max_tokens)
    # Under b12x Gen-2 (B12X_P8_UNIFORM_GEN2=1), M<=16 uses grouped-RP2, M=17..256
    # uses M16-1plane, and M>256 uses M64+cold-M16 mixed partition. Ensure the
    # prefill M>256 arm (tokens=512) is always compiled & installed up front while
    # keeping the pinned CUDA-graph scratch arena sized strictly to max_tokens.
    if compile_token_counts is None and max(token_buckets) <= 256:
        token_buckets = tuple(sorted((*token_buckets, 512)))
    max_scratch_nbytes = 0
    for tokens in token_buckets:
        cache_key = (prog_spec, int(tokens), ordinal, fc2_cs_flag)
        programs = _COMPILED_P8_PROGRAM_CACHE.get(cache_key)
        if programs is None:
            programs = compile_p8_programs(prog_spec, tokens, ordinal)
            _COMPILED_P8_PROGRAM_CACHE[cache_key] = programs
        runtime.install_compiled_programs(programs, tokens, config=launch_config)
        if int(tokens) <= int(max_tokens):
            specs = runtime.scratch_specs(device, tokens, launch_config)
            needed = sum(int(spec.nbytes) for spec in specs)
            if needed > max_scratch_nbytes:
                max_scratch_nbytes = needed

    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info(
        "Built TrellisMX P8 runtime L%02d (tp_rank=%d/%d) in %.2fs | cuda_alloc=%.2f GiB",
        layer_idx,
        tp_rank,
        world_size,
        time.perf_counter() - t_load0,
        (
            torch.cuda.memory_allocated(device) / (1024**3)
            if torch is not None and torch.cuda.is_available()
            else 0.0
        ),
    )

    return runtime, launch_config, max_scratch_nbytes


def _default_compile_buckets(max_tokens: int) -> tuple[int, ...]:
    """Select representative token counts covering direct small-M, M32, and M64 arms."""
    buckets = {1, 2, 16, 17, 32, 64, 128, int(max_tokens)}
    capped = sorted(t for t in buckets if 1 <= t <= max(1, int(max_tokens)))
    if not capped:
        return (1,)
    return tuple(capped)


class TrellisMXTileLangHybridExperts(_FusedMoEExpertsBase):
    """FusedMoEExpertsModular adapter running ``b12x`` ``P8NativeTPMoE`` inside spark-ds41f.

    Implements the full ``TileLangExperts`` runner interface so ``spark_ds41``'s
    ``MoERunner``, shared-expert folding (``fold_shared`` / ``combine_addend``),
    SP deferred combine (``defer_combine`` / ``deferred_combine``), and FULL CUDA
    Graph capture operate transparently across hybrid TrellisMX + Native MXFP4 layers.
    """

    # spark-ds41f MoERunner shared-expert & deferred-combine interface flags
    tp_rank: int = 0
    world_size: int = 1
    fold_shared: bool = False
    combine_addend: Any = None
    folds_deferred_shared_output: bool = True
    defer_combine: bool = False
    deferred_combine: Callable[[int, int, Any], None] | None = None
    _direct_roce_handle: Any = None
    _direct_roce_fired: bool = False
    _tp_collective_plan: _NegotiatedTPCollectivePlan | None = None
    _negotiated_roce_mod: Any = None
    _negotiated_roce_spec: Any = None
    _negotiated_banded_mod: Any = None
    _is_zero_shard: bool = False
    _slot_cache: Any = None
    _next_lookahead: Any = None
    _num_experts: int = DS41_NUM_EXPERTS
    _expert_budget_ctrl: Any = None

    def __init__(
        self,
        moe_config: Any,
        quant_config: Any = None,
        *,
        layer_idx: int,
        sidecar_path: Path | Any,
        tp_rank: int = 0,
        world_size: int = 2,
        hybrid_config: TrellisMXHybridConfig | None = None,
        runtime: Any | None = None,
        launch_config: Any | None = None,
        workspace_pool: _SharedP8WorkspacePool | None = None,
    ) -> None:
        if quant_config is None and _VllmQuantConfig is not None:
            quant_config = _VllmQuantConfig.make(
                quant_dtype=None,
                per_act_token_quant=False,
                per_out_ch_quant=False,
            )
        super().__init__(moe_config, quant_config)
        self.layer_idx = int(layer_idx)
        self.sidecar_path = sidecar_path
        self.tp_rank = int(tp_rank)
        self.world_size = int(world_size)
        self.hybrid_config = hybrid_config or TrellisMXHybridConfig.from_env()
        self._runtime = runtime
        self._launch_config = launch_config
        self._workspace_pool = workspace_pool or _GLOBAL_WORKSPACE_POOL
        self._max_scratch_nbytes = 0
        self._prepared_max_tokens = int(self.hybrid_config.max_tokens)
        self._num_experts = int(getattr(moe_config, "num_experts", DS41_NUM_EXPERTS) or DS41_NUM_EXPERTS)
        self._expert_budget_ctrl: Any | None = None
        if self.layer_idx < DS41_NUM_BACKBONE_LAYERS and self._num_experts == DS41_NUM_EXPERTS:
            from .expert_budget_hook import get_expert_budget_controller

            ctrl = get_expert_budget_controller()
            if ctrl.config.hook_active:
                self._expert_budget_ctrl = ctrl

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def supports_expert_map(self) -> bool:
        return False

    @staticmethod
    def _supports_current_device() -> bool:
        return bool(torch is not None and torch.cuda.is_available())

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key: Any, activation_key: Any) -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: Any) -> bool:
        if _VllmMoEActivation is not None:
            return activation == _VllmMoEActivation.SILU
        return True

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: Any) -> bool:
        if moe_parallel_config is None:
            return True
        return (
            not getattr(moe_parallel_config, "use_ep", False)
            and getattr(moe_parallel_config, "ep_size", 1) == 1
            and not getattr(moe_parallel_config, "use_all2all_kernels", False)
            and not getattr(moe_parallel_config, "enable_eplb", False)
        )

    def finalize_weight_and_reduce_impl(self) -> Any:
        if _VllmTopKNoOP is not None:
            return _VllmTopKNoOP()
        return None

    @property
    def folds_shared_output(self) -> bool:
        return True

    @property
    def output_dtype(self) -> Any:
        if self.moe_config is not None and hasattr(self.moe_config, "in_dtype"):
            return self.moe_config.in_dtype
        return torch.bfloat16 if torch is not None else None

    @staticmethod
    def activation_format() -> Any:
        if _vllm_mk is not None:
            return _vllm_mk.FusedMoEActivationFormat.Standard
        return "Standard"

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: Any,
        activation: Any,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """Report minimal vLLM modular workspace shapes (P8 uses its own 16B-aligned pool)."""
        return (0,), (1,), (M, K)

    def process_weights_after_loading(self, layer: Any) -> None:
        """Load the P8 sidecar onto GPU, compile arms, and size the shared scratch pool."""
        if self._runtime is not None:
            return
        if torch is None:
            raise RuntimeError("torch is required to initialize P8NativeTPMoE")

        device = torch.device("cuda", torch.cuda.current_device())
        hidden = int(getattr(self.moe_config, "hidden_dim", 5120))
        intermediate = int(
            getattr(self.moe_config, "intermediate_size_per_partition", 1152)
        )
        topk = int(getattr(self.moe_config, "experts_per_token", 6))

        runtime, launch_cfg, scratch_nbytes = build_p8_runtime_from_sidecar(
            self.sidecar_path,
            device=device,
            layer_idx=self.layer_idx,
            tp_rank=self.tp_rank,
            world_size=self.world_size,
            hidden_size=hidden,
            intermediate_size=intermediate,
            topk=topk,
            swiglu_limit=DS41_SWIGLU_LIMIT,
            max_tokens=self._prepared_max_tokens,
            compact_storage=self.hybrid_config.compact_storage,
            csf_inline_scales=self.hybrid_config.csf_inline_scales,
            grouped_tile_m=self.hybrid_config.grouped_tile_m,
            prefill_chunk_tokens=self.hybrid_config.prefill_chunk_tokens,
            rp2_direct_max_tokens=self.hybrid_config.rp2_direct_max_tokens,
            mac_override=self.hybrid_config.mac_override,
            expected_transform_sha256=self.hybrid_config.expected_transform_sha256,
        )
        self._runtime = runtime
        self._launch_config = launch_cfg
        self._max_scratch_nbytes = scratch_nbytes

        # Pre-allocate shared arena + staging buffers up front (zero alloc during graphs)
        self._workspace_pool.ensure_arena(device, scratch_nbytes)
        self._workspace_pool.ensure_bf16_out(device, self._prepared_max_tokens, hidden)
        self._workspace_pool.ensure_bf16_in(device, self._prepared_max_tokens, hidden)
        self._workspace_pool.ensure_i32_ids(device, self._prepared_max_tokens, topk)
        self._workspace_pool.ensure_f32_weights(device, self._prepared_max_tokens, topk)

        # Eagerly pin device ctrl/sched/stats buffers for opt-in F3 expert budget BEFORE CUDA Graph capture
        if self._expert_budget_ctrl is not None and self._expert_budget_ctrl.config.hook_active:
            self._expert_budget_ctrl.prepare_device(device)

        # Pre-compile P8 DirectMesh & Banded SP CUDA modules up front BEFORE CUDA Graph
        # capture and negotiate collective capability + band count across ALL TP ranks
        # so ranks can never diverge onto mismatched collective paths at runtime.
        self._negotiate_tp_collective_caps(
            device=device,
            topk=topk,
            hidden=hidden,
            runtime=runtime,
        )

        # Preserve 3-D shapes on device="meta" (0 bytes VRAM) so vLLM FusedMoEModularKernel
        # shape inspection (w1.shape -> E, 2I, H/2) remains intact; if any parameter was
        # allocated on CPU/CUDA by a custom loader, move it to meta while keeping its shape.
        for attr in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            param = getattr(layer, attr, None)
            if param is not None and not getattr(param, "is_meta", True):
                try:
                    meta_p = torch.nn.Parameter(
                        torch.empty(tuple(param.shape), dtype=param.dtype, device="meta"),
                        requires_grad=False,
                    )
                    setattr(layer, attr, meta_p)
                except Exception:
                    pass

        # Register MTP FRM carveout nn.Parameter ownership AFTER meta replacement so
        # vllm model_runner.confirm_streamed_weights() sees live parameter ownership,
        # failing closed if registration fails or live runtime/Parameter pointers diverge.
        carveout_recs = getattr(runtime, "_v070_mtp_carveout_records", None)
        if carveout_recs:
            mtp_mod = _resolve_mtp_carveout_module()
            reg_fn = (
                getattr(mtp_mod, "register_mtp_w2_ownership", None)
                if mtp_mod is not None
                else None
            )
            if not callable(reg_fn):
                raise RuntimeError(
                    f"MTP DISPLAY_FRM carveout active on L{self.layer_idx} "
                    "without register_mtp_w2_ownership"
                )
            live_w2 = getattr(runtime, "w2_stream", None)
            for _tname, c_tensor, c_meta in carveout_recs:
                target_tensor = live_w2 if live_w2 is not None else c_tensor
                if int(target_tensor.data_ptr()) != int(c_tensor.data_ptr()):
                    raise RuntimeError(
                        f"MTP DISPLAY_FRM runtime.w2_stream pointer mismatch on "
                        f"L{self.layer_idx}: {hex(int(target_tensor.data_ptr()))} "
                        f"!= {hex(int(c_tensor.data_ptr()))}"
                    )
                if not bool(reg_fn(layer, target_tensor, c_meta)):
                    raise RuntimeError(
                        f"MTP DISPLAY_FRM register_mtp_w2_ownership failed on "
                        f"L{self.layer_idx} (ptr={hex(int(target_tensor.data_ptr()))})"
                    )
                prefix = getattr(
                    mtp_mod, "ownership_param_prefix", "_trellismx_carveout_w2_stream"
                )
                matched_param = None
                named_fn = getattr(layer, "named_parameters", None)
                if callable(named_fn):
                    for p_name, p_val in named_fn(recurse=False):
                        if p_name.startswith(prefix) and p_val is not None:
                            if int(p_val.data_ptr()) == int(target_tensor.data_ptr()):
                                matched_param = p_val
                                break
                if matched_param is None:
                    cand_p = getattr(layer, prefix, None)
                    if cand_p is not None and int(cand_p.data_ptr()) == int(
                        target_tensor.data_ptr()
                    ):
                        matched_param = cand_p
                if matched_param is None:
                    raise RuntimeError(
                        f"MTP DISPLAY_FRM Parameter ownership assertion failed on "
                        f"L{self.layer_idx}: no Parameter matching runtime.w2_stream "
                        f"ptr={hex(int(target_tensor.data_ptr()))}"
                    )

        # Pre-warm the persistent eager-prefill pool once per device when enabled so
        # chunk 0 and non-8192 mixed/tail chunks incur zero runtime cudaMalloc stalls.
        dev_key = str(device)
        if (
            _v070_prefill_pool_enabled()
            and self.layer_idx < DS41_NUM_BACKBONE_LAYERS
            and dev_key not in self._workspace_pool._prefill_warmed_devices
        ):
            self._workspace_pool._prefill_warmed_devices.add(dev_key)
            prefill_cap = _v070_prefill_pool_max_tokens()
            plan = self._tp_collective_plan
            use_strip_warm = bool(
                plan is not None
                and plan.negotiated
                and plan.banded_sp_enabled
                and plan.fc2_strip_enabled
                and hidden == 5120
            )
            with self._workspace_pool.prefill_scope(device):
                if use_strip_warm:
                    non_route_b = _compute_p8_non_route_scratch_nbytes(
                        runtime, prefill_cap, launch_cfg
                    )
                    _, _, _, _, strip_b = compute_fc2_strip_geometry(
                        prefill_cap,
                        topk=topk,
                        hidden=hidden,
                        fp16_routes=True,
                        wire_bands=10,
                        pool_max_m=prefill_cap,
                    )
                    if non_route_b > 0:
                        self._workspace_pool.ensure_arena(
                            device, non_route_b, ephemeral=True
                        )
                        self._workspace_pool.ensure_fc2_strip(
                            device, strip_b, ephemeral=True
                        )
                    else:
                        use_strip_warm = False
                if not use_strip_warm:
                    p_specs = runtime.scratch_specs(device, prefill_cap, launch_cfg)
                    p_bytes = max(scratch_nbytes, sum(int(s.nbytes) for s in p_specs))
                    self._workspace_pool.ensure_arena(device, p_bytes, ephemeral=True)
                self._workspace_pool.ensure_bf16_in(
                    device, prefill_cap, hidden, ephemeral=True
                )
                self._workspace_pool.ensure_bf16_out(
                    device, prefill_cap, hidden, ephemeral=True
                )
                self._workspace_pool.ensure_i32_ids(
                    device, prefill_cap, topk, ephemeral=True
                )
                self._workspace_pool.ensure_f32_weights(
                    device, prefill_cap, topk, ephemeral=True
                )

        logger.info(
            "Loaded TrellisMX P8 layer %d (tp_rank=%d/%d, sidecar=%s, scratch=%.2f MiB)",
            self.layer_idx,
            self.tp_rank,
            self.world_size,
            self.sidecar_path,
            scratch_nbytes / (1024 * 1024),
        )

    def _negotiate_tp_collective_caps(
        self,
        *,
        device: Any,
        topk: int,
        hidden: int,
        runtime: Any,
    ) -> _NegotiatedTPCollectivePlan:
        """Pre-compile P8 collective kernels and unanimously negotiate DirectMesh
        decode RoCE and BandedSP capability/band-count across all TP ranks."""
        _ = device
        can_split = (
            hidden > 0
            and (hidden % 512) == 0
            and hasattr(runtime, "run_routed_fc1_fc2")
            and bool(getattr(runtime, "full_coupled", False))
            and bool(getattr(runtime, "deterministic_output", False))
        )
        want_direct_roce = _env_flag("SPARK_TRELLISMX_DIRECT_ROCE", True)
        want_banded_sp = _env_flag("SPARK_TRELLISMX_BANDED_SP", False)
        want_prepack_sp = _env_flag("SPARK_TRELLISMX_PREPACK_SP", False)
        want_fc2_strip = _v070_fc2_strip_enabled()

        local_roce_ok = False
        local_roce_slot_bytes = 0
        local_banded_ok = False
        local_max_banded_bytes = 0
        explicit_pref_b, cand_bands = _resolve_candidate_sp_bands(hidden)
        cand_mask = 0
        for b in cand_bands:
            cand_mask |= 1 << int(b)

        self._negotiated_roce_mod = None
        self._negotiated_roce_spec = None
        self._negotiated_banded_mod = None

        want_banded_transport = want_banded_sp or want_fc2_strip

        if can_split and (want_banded_transport or want_prepack_sp):
            try:
                from .p8_direct_roce import get_p8_roce_module

                self._negotiated_banded_mod = get_p8_roce_module(
                    topk=topk,
                    hidden=hidden,
                    experts=int(runtime.experts),
                    intermediate=int(runtime.intermediate),
                    direct_roce_spec=None,
                )
            except Exception:
                logger.warning(
                    "P8 banded/prepack reducer warmup failed on L%d rank=%d",
                    self.layer_idx,
                    self.tp_rank,
                    exc_info=True,
                )
                self._negotiated_banded_mod = None

        if can_split and want_prepack_sp:
            try:
                from .p8_prepack_input import get_p8_prepack_module

                get_p8_prepack_module(hidden=hidden)
            except Exception:
                logger.warning(
                    "P8 SP-MXFP8 prepack warmup failed on L%d rank=%d",
                    self.layer_idx,
                    self.tp_rank,
                    exc_info=True,
                )

        if can_split and self.world_size > 1 and want_banded_transport and cand_bands:
            try:
                from spark_ds41.model import sp_prefill as _sp_mod

                mesh = _sp_mod._tp_direct_mesh()
                if mesh is not None and not getattr(mesh, "failed", True):
                    max_b = int(
                        getattr(
                            mesh,
                            "max_banded_arena_bytes",
                            getattr(mesh, "exchange_arena_bytes", 0),
                        )
                        or 0
                    )
                    if self._negotiated_banded_mod is not None and max_b > 0:
                        local_banded_ok = True
                        local_max_banded_bytes = max_b
            except Exception:
                logger.warning(
                    "DirectMesh BandedSP capability probe failed on L%d rank=%d",
                    self.layer_idx,
                    self.tp_rank,
                    exc_info=True,
                )

        if can_split and self.world_size > 1 and want_direct_roce:
            try:
                from spark_ds41.tilelang import roce_direct
                from .p8_direct_roce import get_p8_roce_module

                _comm, _handle = roce_direct.prepare_direct_roce(hidden * 2)
                if _handle is not None:
                    _slot_b = int(getattr(_handle, "slot_bytes", 0) or 0)
                    _spec = roce_direct.direct_spec_from_handle(_handle)
                    _mod = get_p8_roce_module(
                        topk=topk,
                        hidden=hidden,
                        experts=int(runtime.experts),
                        intermediate=int(runtime.intermediate),
                        direct_roce_spec=_spec,
                    )
                    if _mod is not None and _slot_b >= (hidden * 2):
                        local_roce_ok = True
                        local_roce_slot_bytes = _slot_b
                        self._negotiated_roce_mod = _mod
                        self._negotiated_roce_spec = _spec
            except Exception:
                logger.warning(
                    "DirectMesh decode RoCE producer warmup failed on L%d rank=%d",
                    self.layer_idx,
                    self.tp_rank,
                    exc_info=True,
                )

        env_mask = (
            (1 if want_direct_roce else 0)
            | (2 if want_banded_sp else 0)
            | (4 if want_fc2_strip else 0)
        )
        local_fc2_strip_min_m = 0
        if want_fc2_strip and local_banded_ok and hidden == 5120 and (10 in cand_bands):
            local_fc2_strip_min_m = _probe_p8_fc2_strip_arm_min_m(
                runtime,
                getattr(self, "_launch_config", None),
                max_tokens=_v070_prefill_pool_max_tokens(),
            )
        local_fc2_strip_ok = bool(local_fc2_strip_min_m > 0)
        local_vec = [
            1 if local_roce_ok else 0,
            1 if local_banded_ok else 0,
            int(local_max_banded_bytes),
            int(cand_mask),
            int(explicit_pref_b),
            int(env_mask),
            int(local_roce_slot_bytes),
            1 if local_fc2_strip_ok else 0,
            int(local_fc2_strip_min_m),
        ]
        gathered = _gather_tp_collective_vectors(local_vec, self.world_size)
        if gathered is None:
            plan = _NegotiatedTPCollectivePlan(
                negotiated=False,
                direct_roce_enabled=False,
                banded_sp_enabled=False,
                max_banded_arena_bytes=0,
                candidate_bands=(),
                direct_roce_slot_bytes=0,
                fc2_strip_enabled=False,
                fc2_strip_min_m=0,
            )
            self._tp_collective_plan = plan
            return plan

        env_masks = {int(v[5]) for v in gathered}
        if len(env_masks) > 1:
            raise RuntimeError(
                f"TP rank env mismatch on SPARK_TRELLISMX_DIRECT_ROCE / "
                f"SPARK_TRELLISMX_BANDED_SP / SPARK_V070_FC2_STRIP "
                f"across L{self.layer_idx}: {gathered}"
            )
        pref_set = {int(v[4]) for v in gathered}
        if want_banded_transport and len(pref_set) > 1:
            raise RuntimeError(
                f"TP rank env mismatch on SPARK_TRELLISMX_BANDED_SP_BANDS "
                f"across L{self.layer_idx}: {sorted(pref_set)}"
            )

        agreed_roce = all(int(v[0]) != 0 for v in gathered)
        agreed_roce_slot_bytes = (
            min(int(v[6]) if len(v) > 6 else 0 for v in gathered)
            if agreed_roce
            else 0
        )
        if agreed_roce_slot_bytes < (hidden * 2):
            agreed_roce = False
            agreed_roce_slot_bytes = 0

        agreed_banded = all(int(v[1]) != 0 for v in gathered)
        agreed_max_bytes = min(int(v[2]) for v in gathered) if agreed_banded else 0
        agreed_mask = cand_mask
        for v in gathered:
            agreed_mask &= int(v[3])
        agreed_pref_b = int(gathered[0][4]) if gathered else 0
        agreed_cands = _canonical_bands_from_mask(agreed_mask, agreed_pref_b)
        if not agreed_cands or agreed_max_bytes <= 0:
            agreed_banded = False

        if any(int(v[0]) != 0 for v in gathered) and not agreed_roce:
            logger.warning(
                "TP collective negotiation unanimously disabled DirectMesh decode RoCE "
                "on L%d due to asymmetric rank capability: %s",
                self.layer_idx,
                [(v[0], v[6] if len(v) > 6 else 0) for v in gathered],
            )
        if any(int(v[1]) != 0 for v in gathered) and not agreed_banded:
            logger.warning(
                "TP collective negotiation unanimously disabled BandedSP on L%d "
                "due to asymmetric rank capability: %s",
                self.layer_idx,
                [(v[1], v[2]) for v in gathered],
            )

        strip_min_ms = {
            int(v[8]) if len(v) > 8 else 0 for v in gathered
        }
        agreed_fc2_strip = bool(
            agreed_banded
            and want_fc2_strip
            and (10 in agreed_cands)
            and all((int(v[7]) if len(v) > 7 else 0) != 0 for v in gathered)
            and len(strip_min_ms) == 1
            and next(iter(strip_min_ms), 0) > 0
        )
        agreed_fc2_strip_min_m = (
            next(iter(strip_min_ms)) if agreed_fc2_strip else 0
        )
        if any((int(v[7]) if len(v) > 7 else 0) != 0 for v in gathered) and not agreed_fc2_strip:
            logger.warning(
                "TP collective negotiation unanimously disabled FC2_STRIP on L%d "
                "due to asymmetric compiled-arm capability: %s",
                self.layer_idx,
                [
                    (
                        v[7] if len(v) > 7 else 0,
                        v[8] if len(v) > 8 else 0,
                    )
                    for v in gathered
                ],
            )

        plan = _NegotiatedTPCollectivePlan(
            negotiated=True,
            direct_roce_enabled=agreed_roce,
            banded_sp_enabled=agreed_banded,
            max_banded_arena_bytes=agreed_max_bytes,
            candidate_bands=agreed_cands,
            direct_roce_slot_bytes=agreed_roce_slot_bytes,
            fc2_strip_enabled=agreed_fc2_strip,
            fc2_strip_min_m=agreed_fc2_strip_min_m,
        )
        self._tp_collective_plan = plan
        return plan

    def apply(
        self,
        output: Any,
        hidden_states: Any,
        w1: Any = None,
        w2: Any = None,
        topk_weights: Any = None,
        topk_ids: Any = None,
        activation: Any = None,
        global_num_experts: int = -1,
        expert_map: Any = None,
        a1q_scale: Any = None,
        a2_scale: Any = None,
        workspace13: Any = None,
        workspace2: Any = None,
        expert_tokens_meta: Any = None,
        apply_router_weight_on_input: bool = False,
    ) -> None:
        """Execute one MoE layer via ``b12x`` ``P8NativeTPMoE`` (FULL CUDA Graph safe)."""
        m_pre = int(hidden_states.shape[0])
        oversize_pre = m_pre > int(getattr(self, "_prepared_max_tokens", 0))
        ws_pool = getattr(self, "_workspace_pool", None)
        use_pf_fn = getattr(ws_pool, "_use_prefill_pool", None)
        begin_pf_fn = getattr(ws_pool, "begin_prefill_scope", None)
        pf_scope = (
            begin_pf_fn(hidden_states.device)
            if (
                oversize_pre
                and m_pre > 0
                and callable(use_pf_fn)
                and callable(begin_pf_fn)
                and bool(use_pf_fn())
            )
            else None
        )
        pf_handed_off = False
        try:
            pf_handed_off = bool(
                self._apply_impl(
                    output,
                    hidden_states,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                    a1q_scale=a1q_scale,
                    a2_scale=a2_scale,
                    workspace13=workspace13,
                    workspace2=workspace2,
                    expert_tokens_meta=expert_tokens_meta,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    pf_scope=pf_scope,
                )
            )
        finally:
            if pf_scope is not None:
                pf_scope.detach_active_context()
                if not pf_handed_off:
                    pf_scope.release(_current_cuda_stream_or_none(hidden_states.device))

    def _apply_impl(
        self,
        output: Any,
        hidden_states: Any,
        w1: Any = None,
        w2: Any = None,
        topk_weights: Any = None,
        topk_ids: Any = None,
        activation: Any = None,
        global_num_experts: int = -1,
        expert_map: Any = None,
        a1q_scale: Any = None,
        a2_scale: Any = None,
        workspace13: Any = None,
        workspace2: Any = None,
        expert_tokens_meta: Any = None,
        apply_router_weight_on_input: bool = False,
        *,
        pf_scope: _PrefillLeaseScope | None = None,
    ) -> bool:
        """Internal MoE execution returning True iff ``pf_scope`` was transferred to a deferred combine."""
        if expert_map is not None:
            raise ValueError("TrellisMX P8 TP MoE does not support expert_map")
        if apply_router_weight_on_input:
            raise ValueError("TrellisMX P8 applies routing weights inside the reducer")
        if self._runtime is None:
            raise RuntimeError(
                f"TrellisMX P8 runtime for layer {self.layer_idx} was not initialized; "
                "call process_weights_after_loading() before apply()."
            )

        self._direct_roce_fired = False
        m = int(hidden_states.shape[0])
        hidden = int(hidden_states.shape[1])
        topk = int(topk_ids.shape[1])
        device = hidden_states.device

        # Exceeding prepared_max_tokens only occurs in eager prefill (never inside
        # FULL CUDA Graphs); use ephemeral buffers so captured pool addresses stay pinned.
        oversize = m > self._prepared_max_tokens

        # Resolve optional shared-expert addend.
        # When `combine_addend` is a deferred callable (i.e. `shared_experts.wait_output`
        # launched asynchronously on `aux_stream` by vLLM's MoERunner), defer invoking
        # it until AFTER `self._runtime(...)` on decode/graph batches (`not oversize`)
        # so `shared_experts` overlaps the routed `P8NativeTPMoE` GEMMs (~3.3-4.8 ms/step
        # saved, 100% FULL CUDA Graph safe). On large `oversize` prefill batches (e.g.
        # M=4096), retire `shared_experts` first so its activations free before `b12x`
        # allocates its ephemeral prefill scratch arena (prevents GB10 UMA peak stacking).
        overlap_shared = (
            not oversize
            and os.environ.get(
                "SPARK_TRELLISMX_OVERLAP_SHARED", "1"
            ).strip().lower() not in ("0", "false", "no", "off")
        )
        eff_reserve_sms = (
            _resolve_v070_reserve_sms() if (overlap_shared and not oversize) else 0
        )
        use_rp2_hist = bool(not oversize and _v070_rp2_hist_enabled())
        eager_shared = None
        deferred_shared_fn = None
        if self.fold_shared:
            if self.combine_addend is None:
                raise AssertionError("fold_shared=True requires combine_addend")
            if callable(self.combine_addend):
                if overlap_shared:
                    deferred_shared_fn = self.combine_addend
                else:
                    eager_shared = self.combine_addend()
            else:
                eager_shared = self.combine_addend
        if self.defer_combine and not self.fold_shared:
            raise AssertionError("defer_combine=True requires fold_shared=True")

        if m == 0:
            if deferred_shared_fn is not None:
                deferred_shared_fn()
            if self.defer_combine:
                self.deferred_combine = lambda start, stop, rows_out: None
            return False

        # Resolve true unpadded SP token count T (P1-2: when T=8319 is odd, padded
        # M=8320 rows may enter apply(); trailing pad rows [T:M) MUST be zeroed).
        sp_active_cur: Any = None
        if self.defer_combine:
            try:
                from spark_ds41.model import sp_prefill as _sp_cur_mod

                sp_active_cur = _sp_cur_mod.current()
            except ImportError:
                sp_active_cur = None
        sp_valid_tokens = (
            min(m, int(sp_active_cur.num_tokens))
            if (sp_active_cur is not None and hasattr(sp_active_cur, "num_tokens"))
            else m
        )

        # Ensure P8 input contract: contiguous 16-byte-aligned BF16 [m, hidden].
        # During SP prefill, spark_ds41 hands over an uninitialized MXFP8Rows.rows
        # placeholder alongside the gathered (values, scales) MXFP8 cast. Resolve
        # the raw payload first so Fast Path B (Phase 2C prepack) can consume MXFP8
        # directly into P8 packed_a/scale_flat without materializing [M, 5120] BF16.
        sp_mxfp8_q = _get_sp_prefill_mxfp8_payload(hidden_states)

        def _ensure_aligned_bf16_shared(sh: Any) -> Any:
            if sh is None:
                return None
            if (
                sh.dtype != torch.bfloat16
                or not sh.is_contiguous()
                or (int(sh.data_ptr()) & 7) != 0
            ):
                aligned = torch.empty(
                    (m, hidden), dtype=torch.bfloat16, device=device
                )
                aligned.copy_(sh.to(torch.bfloat16) if sh.dtype != torch.bfloat16 else sh)
                return aligned
            return sh

        def _resolve_x_bf16() -> Any:
            if sp_mxfp8_q is not None:
                out_t = _dequant_mxfp8_to_bf16(
                    sp_mxfp8_q.values,
                    sp_mxfp8_q.scales,
                    m,
                    hidden,
                    out_bf16=self._workspace_pool.ensure_bf16_in(
                        device, m, hidden, ephemeral=oversize
                    )[:m],
                )
            else:
                out_t = hidden_states
            if (
                out_t.dtype != torch.bfloat16
                or not out_t.is_contiguous()
                or (out_t.data_ptr() % 16) != 0
            ):
                buf_in = self._workspace_pool.ensure_bf16_in(
                    device, m, hidden, ephemeral=oversize
                )[:m]
                buf_in.copy_(out_t)
                out_t = buf_in
            return out_t

        # Ensure contiguous int32 topk_ids & contiguous float32 topk_weights (zero-alloc in graphs)
        ids_i32 = topk_ids
        if ids_i32.dtype != torch.int32 or not ids_i32.is_contiguous():
            buf_ids = self._workspace_pool.ensure_i32_ids(
                device, m, topk, ephemeral=oversize
            )[:m]
            buf_ids.copy_(ids_i32)
            ids_i32 = buf_ids

        weights_f32 = topk_weights
        if weights_f32.dtype != torch.float32 or not weights_f32.is_contiguous():
            buf_w = self._workspace_pool.ensure_f32_weights(
                device, m, topk, ephemeral=oversize
            )[:m]
            buf_w.copy_(weights_f32)
            weights_f32 = buf_w

        # Opt-in F3 single-CTA batch hot-expert budget (default OFF -> 0 overhead).
        # Strictly skips 128-expert MTP draft layers & batches > effective_max_m.
        eb_ctrl = self._expert_budget_ctrl
        if eb_ctrl is not None and eb_ctrl.config.hook_active:
            # Flush any pending live JSON control update even on eager prefill (M > max_m)
            if eb_ctrl._pending_cmd is not None:
                eb_ctrl.flush_pending_for_device(device)
            if m <= eb_ctrl.effective_max_m:
                eff_experts = (
                    int(global_num_experts) if int(global_num_experts) > 0 else self._num_experts
                )
                if eff_experts == DS41_NUM_EXPERTS:
                    # Stage into workspace pool so caller-owned router buffers are never mutated in-place
                    if ids_i32 is topk_ids:
                        buf_ids = self._workspace_pool.ensure_i32_ids(
                            device, m, topk, ephemeral=oversize
                        )[:m]
                        buf_ids.copy_(ids_i32)
                        ids_i32 = buf_ids
                    if weights_f32 is topk_weights:
                        buf_w = self._workspace_pool.ensure_f32_weights(
                            device, m, topk, ephemeral=oversize
                        )[:m]
                        buf_w.copy_(weights_f32)
                        weights_f32 = buf_w
                    eb_ctrl.apply_in_place(ids_i32, weights_f32, num_experts=eff_experts)

        # Detect spark-ds41f-1221 AB_FFN overlapped Half-A / Half-B SP prefill.
        # Under AB_FFN, shared_experts(Half B) is still running asynchronously on
        # the side stream into eager_shared[Ma:M] until wait_sh_b() completes!
        # Keep p8_out disjoint from eager_shared so b12x P8 overlaps Half-B shared
        # expert cleanly, then wait_sh_b() and fold eager_shared after _runtime().
        # Fail closed: never allow alias_shared_ok=True unless AB_FFN is verified inactive.
        ab_wait_sh_b: Any = None
        ab_state_verified = True
        if eager_shared is not None and self.defer_combine:
            ab_state_verified = False
            try:
                from spark_ds41.model import kernels as _ds41_k
            except ImportError:
                ab_state_verified = True
            else:
                _ab_fn = getattr(_ds41_k, "current_ab_ffn_state", None)
                if callable(_ab_fn):
                    _ab_q, _ab_wait = _ab_fn()
                    if _ab_wait is not None:
                        ab_wait_sh_b = _ab_wait
                    ab_state_verified = (_ab_wait is None and not bool(_ab_q))
                else:
                    ab_state_verified = True

        # Acquire shared 16B-aligned scratch arena (deferred until FC2_STRIP check if oversize)
        world_size = int(getattr(self, "world_size", 1) or 1)
        tp_rank = int(getattr(self, "tp_rank", 0) or 0)
        can_routed_split = (
            hidden % 512 == 0
            and hasattr(self._runtime, "run_routed_fc1_fc2")
            and getattr(self._runtime, "full_coupled", False)
            and getattr(self._runtime, "deterministic_output", False)
        )
        tp_plan = getattr(self, "_tp_collective_plan", None)
        tp_plan_ready = (
            tp_plan is not None and tp_plan.negotiated
            if world_size > 1
            else True
        )
        arena: Any = None
        if not oversize:
            arena = self._workspace_pool.ensure_arena(
                device, self._max_scratch_nbytes, ephemeral=False
            )

        # -------------------------------------------------------------------
        # Fast Path A (v0.6.0): DirectMesh Zero-Copy RoCE FFN Producer (decode)
        # Consumes P8 run_routed_fc1_fc2(mode_flags=2) route_output via PDL,
        # fuses H512 + shared_out (preserving exact eager/deferred rounding),
        # writes BF16x4 directly into send[seq & 1], and rings SparkNet's
        # doorbell so next_layer.mhc.project_streams_roce consumes with zero
        # intermediate buffer and overlapped RDMA.
        # -------------------------------------------------------------------
        direct_handle = getattr(self, "_direct_roce_handle", None)
        roce_mod = None
        step_roce_bytes = m * hidden * 2
        roce_plan_ok = (
            tp_plan.direct_roce_enabled
            if (tp_plan is not None and tp_plan.negotiated)
            else (world_size <= 1 and _env_flag("SPARK_TRELLISMX_DIRECT_ROCE", True))
        )
        agreed_roce_slot_bytes = (
            int(tp_plan.direct_roce_slot_bytes)
            if (tp_plan is not None and tp_plan.negotiated)
            else (
                int(getattr(direct_handle, "slot_bytes", 0) or 0)
                if world_size <= 1
                else 0
            )
        )
        roce_geom_eligible = (
            tp_plan_ready
            and roce_plan_ok
            and step_roce_bytes <= agreed_roce_slot_bytes
            and not self.defer_combine
            and not oversize
            and ab_wait_sh_b is None
            and can_routed_split
            and _env_flag("SPARK_TRELLISMX_DIRECT_ROCE", True)
        )
        if roce_geom_eligible and world_size > 1:
            roce_scope_expected = False
            try:
                from spark_ds41.tilelang import roce_direct as _rd_mod

                _max_rows = int(getattr(_rd_mod, "DIRECT_ROCE_MAX_ROWS", 192))
                _is_allowed = getattr(_rd_mod, "is_direct_roce_allowed", None)
                if callable(_is_allowed) and bool(_is_allowed()) and m <= _max_rows:
                    roce_scope_expected = True
            except ImportError:
                roce_scope_expected = False
            if direct_handle is None and roce_scope_expected:
                raise RuntimeError(
                    f"Fatal post-negotiation DirectMesh RoCE handle divergence on "
                    f"L{self.layer_idx} rank={tp_rank}: _direct_roce_handle is None "
                    f"inside allow_direct_roce scope for {step_roce_bytes} B <= "
                    f"negotiated {agreed_roce_slot_bytes} B"
                )
            if direct_handle is not None:
                local_slot_bytes = int(getattr(direct_handle, "slot_bytes", 0) or 0)
                if local_slot_bytes < step_roce_bytes:
                    raise RuntimeError(
                        f"Fatal post-negotiation DirectMesh RoCE slot_bytes divergence "
                        f"on L{self.layer_idx} rank={tp_rank}: local slot_bytes="
                        f"{local_slot_bytes} < step {step_roce_bytes} B "
                        f"(negotiated={agreed_roce_slot_bytes} B)"
                    )
        use_direct_roce = roce_geom_eligible and direct_handle is not None
        if use_direct_roce:
            try:
                from spark_ds41.tilelang.roce_direct import direct_spec_from_handle
                from .p8_direct_roce import get_p8_roce_module

                spec = direct_spec_from_handle(direct_handle)
                if (
                    self._negotiated_roce_mod is not None
                    and self._negotiated_roce_spec == spec
                ):
                    roce_mod = self._negotiated_roce_mod
                else:
                    roce_mod = get_p8_roce_module(
                        topk=topk,
                        hidden=hidden,
                        experts=int(self._runtime.experts),
                        intermediate=int(self._runtime.intermediate),
                        direct_roce_spec=spec,
                    )
            except Exception as exc:
                if world_size > 1:
                    raise RuntimeError(
                        f"Fatal post-negotiation DirectMesh RoCE divergence on "
                        f"L{self.layer_idx} rank={tp_rank}: {exc}"
                    ) from exc
                logger.warning(
                    "DirectMesh P8 reducer unavailable on L%d; falling back to standard P8",
                    self.layer_idx,
                    exc_info=True,
                )
                roce_mod = None
            if roce_mod is None:
                if world_size > 1:
                    raise RuntimeError(
                        f"Fatal post-negotiation DirectMesh RoCE divergence on "
                        f"L{self.layer_idx} rank={tp_rank}: reducer module is None"
                    )
                use_direct_roce = False

        if use_direct_roce:
            x_bf16 = _resolve_x_bf16()
            if use_rp2_hist:
                route_output, fp16_routes = _launch_p8_routed_with_mode_flags(
                    self._runtime,
                    weights_f32,
                    ids_i32,
                    scratch=arena,
                    x=x_bf16,
                    config=self._launch_config,
                    reserve_sms=eff_reserve_sms,
                    prepacked_input=False,
                    extra_mode_flags=P8_MODE_RP2_HIST,
                )
            else:
                route_output, fp16_routes = self._runtime.run_routed_fc1_fc2(
                    weights_f32,
                    ids_i32,
                    scratch=arena,
                    x=x_bf16,
                    config=self._launch_config,
                    reserve_sms=eff_reserve_sms,
                    prepacked_input=False,
                )
            sh_tensor = None
            sh_mode = 0
            if deferred_shared_fn is not None:
                sh_tensor = _ensure_aligned_bf16_shared(deferred_shared_fn())
                sh_mode = 2  # BF16(BF16(r_fp32) + s_bf16) -> 0-ULP parity
            elif eager_shared is not None:
                sh_tensor = _ensure_aligned_bf16_shared(eager_shared)
                sh_mode = 1  # BF16(r_fp32 + s_bf16) -> 0-ULP parity

            use_pdl = _env_flag("SPARK_P8_ROCE_PDL", True)
            roce_mod.launch_roce(
                route_output=route_output,
                fp16_routes=bool(fp16_routes),
                weights=weights_f32,
                topk_ids=ids_i32,
                scale_component_packed=self._runtime.scale_component_packed,
                shared=sh_tensor,
                shared_mode=sh_mode,
                direct_handle=direct_handle,
                active_m=m,
                hidden=hidden,
                stream_ptr=int(torch.cuda.current_stream(device).cuda_stream),
                use_pdl=use_pdl,
            )
            self._direct_roce_fired = True
            if self.layer_idx == 0 and not getattr(self, "_logged_direct_roce", False):
                self._logged_direct_roce = True
                logger.info(
                    "L0 Fast Path A ACTIVE: DirectMesh P8 RoCE producer (m=%d, fp16=%s, sh_mode=%d, pdl=%s)",
                    m,
                    fp16_routes,
                    sh_mode,
                    use_pdl,
                )
            return

        # -------------------------------------------------------------------
        # Fast Path B (v0.6.0): Banded SP Prefill Combine + DirectMesh Overlap
        # Collective selection and band count are strictly derived from the
        # init-negotiated _tp_collective_plan + TP-invariant step geometry;
        # any post-negotiation local failure aborts cleanly rather than
        # diverging onto mismatched TP collectives.
        # -------------------------------------------------------------------
        want_prepack_sp = (
            can_routed_split
            and sp_mxfp8_q is not None
            and oversize
            and hasattr(self._runtime, "scratch_views")
            and _env_flag("SPARK_TRELLISMX_PREPACK_SP", False)
        )

        banded_sp_bands = 0
        banded_mod = None
        banded_plan_ok = (
            tp_plan.banded_sp_enabled
            if (tp_plan is not None and tp_plan.negotiated)
            else False
        )
        raw_banded_sp_flag = _env_flag("SPARK_TRELLISMX_BANDED_SP", False)
        raw_fc2_strip_flag = _v070_fc2_strip_enabled()
        if (
            tp_plan_ready
            and banded_plan_ok
            and can_routed_split
            and self.defer_combine
            and oversize
            and deferred_shared_fn is None
            and (
                eager_shared is None
                or tuple(eager_shared.shape) == (m, hidden)
            )
            and (raw_banded_sp_flag or raw_fc2_strip_flag)
        ):
            from spark_ds41.model import sp_prefill as _sp_mod
            from .p8_direct_roce import get_p8_roce_module

            sp_cur = _sp_mod.current()
            if (
                sp_cur is not None
                and bool(getattr(sp_cur, "unreduced", False))
                and not torch.cuda.is_current_stream_capturing()
            ):
                assert tp_plan is not None
                banded_sp_bands = _select_negotiated_band_count(
                    local_rows=int(sp_cur.local_rows),
                    world_size=int(sp_cur.world_size),
                    hidden=hidden,
                    itemsize=2,
                    candidate_bands=tp_plan.candidate_bands,
                    max_banded_arena_bytes=tp_plan.max_banded_arena_bytes,
                )
                if banded_sp_bands > 0:
                    local_can = bool(
                        _sp_mod.can_project_exchange_banded_current(
                            banded_sp_bands, hidden, torch.bfloat16
                        )
                    )
                    banded_mod = self._negotiated_banded_mod
                    if banded_mod is None:
                        try:
                            banded_mod = get_p8_roce_module(
                                topk=topk,
                                hidden=hidden,
                                experts=int(self._runtime.experts),
                                intermediate=int(self._runtime.intermediate),
                                direct_roce_spec=None,
                            )
                        except Exception as exc:
                            raise RuntimeError(
                                f"Fatal post-negotiation BandedSP reducer failure on "
                                f"L{self.layer_idx} rank={tp_rank}: {exc}"
                            ) from exc
                    if not local_can or banded_mod is None:
                        raise RuntimeError(
                            f"Fatal post-negotiation BandedSP collective divergence on "
                            f"L{self.layer_idx} rank={tp_rank}: negotiated "
                            f"bands={banded_sp_bands}, local_can={local_can}, "
                            f"mod_ready={banded_mod is not None}"
                        )

        strip_plan_min_m = (
            int(getattr(tp_plan, "fc2_strip_min_m", 0))
            if tp_plan is not None
            else 0
        )
        use_fc2_strip_banded = bool(
            banded_sp_bands == 10
            and banded_mod is not None
            and tp_plan is not None
            and getattr(tp_plan, "fc2_strip_enabled", False)
            and strip_plan_min_m > 0
            and m >= strip_plan_min_m
            and raw_fc2_strip_flag
            and hidden == 5120
        )
        if use_fc2_strip_banded:
            # Fail closed on any post-negotiation arm compile divergence across TP ranks (P0-1)
            _verify_p8_fc2_strip_arm_or_raise(
                self._runtime,
                m,
                self._launch_config,
                layer_idx=self.layer_idx,
                tp_rank=tp_rank,
            )
        if not raw_banded_sp_flag and not use_fc2_strip_banded:
            banded_sp_bands = 0
            banded_mod = None

        if arena is None:
            if use_fc2_strip_banded:
                non_route_req = _compute_p8_non_route_scratch_nbytes(
                    self._runtime, m, self._launch_config
                )
                if non_route_req <= 0:
                    raise RuntimeError(
                        f"Fatal post-negotiation FC2_STRIP layout failure on "
                        f"L{self.layer_idx} rank={tp_rank}: non_route_req={non_route_req}"
                    )
                arena = self._workspace_pool.ensure_arena(
                    device, non_route_req, ephemeral=True
                )
            else:
                specs = self._runtime.scratch_specs(device, m, self._launch_config)
                req_bytes = max(
                    self._max_scratch_nbytes, sum(int(s.nbytes) for s in specs)
                )
                arena = self._workspace_pool.ensure_arena(
                    device, req_bytes, ephemeral=True
                )

        def _prepare_prepacked_launch(
            custom_views: dict[str, Any] | None = None,
        ) -> tuple[Any, Any, Any, Any, Any, Any] | None:
            """Validate all prepack preconditions BEFORE launching any GPU kernel.

            Only pre-launch validation/compilation failures return ``None`` for
            clean BF16 fallback; once a GPU kernel launches, exceptions propagate.
            """
            if not want_prepack_sp:
                return None
            try:
                from .p8_prepack_input import (
                    get_p8_prepack_module,
                    validate_p8_prepack_sp_inputs,
                    validate_p8_prepack_views,
                )

                sp_vals = sp_mxfp8_q.values
                sp_sc = sp_mxfp8_q.scales
                validate_p8_prepack_sp_inputs(
                    sp_vals, sp_sc, m=m, hidden=hidden, device=device
                )
                views = (
                    custom_views
                    if custom_views is not None
                    else self._runtime.scratch_views(m, arena, self._launch_config)
                )
                packed_a, scale_flat, gate_up_suh = validate_p8_prepack_views(
                    views, m=m, hidden=hidden, device=device
                )
                prepack_mod = get_p8_prepack_module(hidden=hidden)
                if prepack_mod is None:
                    return None
                return (
                    prepack_mod,
                    sp_vals,
                    sp_sc,
                    packed_a,
                    scale_flat,
                    gate_up_suh,
                )
            except Exception:
                logger.warning(
                    "P8 SP-MXFP8 prepack pre-launch check failed on L%d; falling back to BF16 dequant",
                    self.layer_idx,
                    exc_info=True,
                )
                return None

        def _execute_prepacked_fc1_fc2(
            prepared: tuple[Any, Any, Any, Any, Any, Any],
        ) -> tuple[Any, bool]:
            prepack_mod, sp_vals, sp_sc, packed_a, scale_flat, gate_up_suh = prepared
            prepack_mod.launch(
                sp_values=sp_vals,
                sp_scales=sp_sc,
                gate_up_suh=gate_up_suh,
                packed_a=packed_a,
                scale_flat=scale_flat,
                active_m=m,
                hidden=hidden,
                stream_ptr=int(torch.cuda.current_stream(device).cuda_stream),
            )
            r_out, r_fp16 = self._runtime.run_routed_fc1_fc2(
                weights_f32,
                ids_i32,
                scratch=arena,
                x=None,
                config=self._launch_config,
                prepacked_input=True,
            )
            return r_out, bool(r_fp16)

        if use_fc2_strip_banded and banded_mod is not None:
            tiles_per_strip, strip_cols, num_strips, bands_per_strip, strip_nbytes = (
                compute_fc2_strip_geometry(
                    m,
                    topk=topk,
                    hidden=hidden,
                    fp16_routes=True,
                    wire_bands=banded_sp_bands,
                    pool_max_m=_v070_prefill_pool_max_tokens(),
                )
            )
            strip_raw = self._workspace_pool.ensure_fc2_strip(
                device, strip_nbytes, ephemeral=True
            )
            strip_views = _build_p8_fc2_strip_views(
                self._runtime, m, arena, strip_raw, strip_cols, self._launch_config
            )
            prepared_prepack = _prepare_prepacked_launch(custom_views=strip_views)
            used_prepack = prepared_prepack is not None
            x_fc1 = None
            if prepared_prepack is not None:
                prepack_mod, sp_vals, sp_sc, packed_a, scale_flat, gate_up_suh = (
                    prepared_prepack
                )
                prepack_mod.launch(
                    sp_values=sp_vals,
                    sp_scales=sp_sc,
                    gate_up_suh=gate_up_suh,
                    packed_a=packed_a,
                    scale_flat=scale_flat,
                    active_m=m,
                    hidden=hidden,
                    stream_ptr=int(torch.cuda.current_stream(device).cuda_stream),
                )
            else:
                x_fc1 = _resolve_x_bf16()

            # Launch Prologue + FC1 once (overlapped with AB_FFN Half-B shared_experts)
            fc2_strip_launcher, strip_route_view = _launch_p8_fc1_and_make_strip_launcher(
                self._runtime,
                weights_f32,
                ids_i32,
                non_route_arena=arena,
                strip_raw=strip_raw,
                strip_cols=strip_cols,
                tiles_per_strip=tiles_per_strip,
                x=x_fc1,
                config=self._launch_config,
                prepacked_input=used_prepack,
            )
            if self.layer_idx == 0 and not getattr(self, "_logged_fc2_strip", False):
                self._logged_fc2_strip = True
                logger.info(
                    "L0 Fast Path B+K2 ACTIVE: FC2_STRIP (%d strips x %d cols -> %d wire bands, prepack=%s, m=%d, ab_ffn=%s)",
                    num_strips,
                    strip_cols,
                    banded_sp_bands,
                    used_prepack,
                    m,
                    ab_wait_sh_b is not None,
                )

            blocks_per_band = (hidden // 512) // banded_sp_bands
            band_width = hidden // banded_sp_bands
            scale_packed = self._runtime.scale_component_packed
            # P1-3: NEVER read or copy eager_shared before wait_sh_b() completes!
            # Defer alignment/dtype conversion lazily until the first post-wait band combine.
            sh_mode_s = (
                0 if eager_shared is None else (2 if ab_wait_sh_b is not None else 1)
            )
            sh_lazy_slot: list[Any] = [None, False]

            def _resolve_post_wait_sh_ref() -> Any:
                if not sh_lazy_slot[1]:
                    sh_lazy_slot[0] = _ensure_aligned_bf16_shared(eager_shared)
                    sh_lazy_slot[1] = True
                return sh_lazy_slot[0]

            _keep_strip_refs = (
                arena,
                strip_raw,
                strip_route_view,
                weights_f32,
                ids_i32,
                eager_shared,
                sh_lazy_slot,
            )
            launched_strips: set[int] = set()

            def _ensure_strip_computed(s_idx: int) -> None:
                if s_idx not in launched_strips:
                    launched_strips.add(s_idx)
                    fc2_strip_launcher(s_idx)

            def _strip_pre_wait() -> None:
                # Launch Strip 0 FC2 BEFORE wait_sh_b() so Half-B shared_experts
                # overlaps FC1 + Strip-0 FC2 before Band-0 combine reads eager_shared.
                _ensure_strip_computed(0)

            def _strip_banded_direct(
                band_idx: int,
                send_buf: Any,
                recv_self: Any,
                self_rank: int,
                world: int,
                local_rows: int,
                ab_remap_val: int,
            ) -> None:
                _ = _keep_strip_refs
                b = int(band_idx)
                s_idx = b // bands_per_strip
                sub_band = b % bands_per_strip
                _ensure_strip_computed(s_idx)
                sh_ref_ready = _resolve_post_wait_sh_ref()
                cur_st = torch.cuda.current_stream(device)
                banded_mod.launch_banded_direct(
                    route_output=strip_route_view,
                    fp16_routes=True,
                    weights=weights_f32,
                    topk_ids=ids_i32,
                    scale_component_packed=scale_packed,
                    shared=sh_ref_ready,
                    shared_mode=sh_mode_s,
                    send_buf=send_buf,
                    recv_self_buf=recv_self,
                    num_tokens_m=sp_valid_tokens,
                    self_rank=int(self_rank),
                    world_size=int(world),
                    local_rows=int(local_rows),
                    ab_remap=int(ab_remap_val),
                    col_block_start=b * blocks_per_band,
                    num_col_blocks=blocks_per_band,
                    stream_ptr=int(cur_st.cuda_stream),
                    route_row_stride_elems=strip_cols,
                    route_col_offset_elems=sub_band * band_width,
                )

            def _run_strip_band_fallback(band_idx: int):
                b = int(band_idx)
                s_idx = b // bands_per_strip
                sub_band = b % bands_per_strip
                col_blk0 = b * blocks_per_band
                _ensure_strip_computed(s_idx)

                def _combine_strip_band(start: int, stop: int, rows_out: Any) -> None:
                    _ = _keep_strip_refs
                    sh_ref_ready = _resolve_post_wait_sh_ref()
                    valid_stop = min(int(stop), sp_valid_tokens)
                    valid_n = max(0, valid_stop - int(start))
                    if valid_n > 0:
                        dst_view = rows_out[:valid_n]
                        banded_mod.launch_banded(
                            route_output=strip_route_view,
                            fp16_routes=True,
                            weights=weights_f32,
                            topk_ids=ids_i32,
                            scale_component_packed=scale_packed,
                            shared=sh_ref_ready,
                            shared_mode=sh_mode_s,
                            dst=dst_view,
                            row_start=int(start),
                            num_rows=valid_n,
                            col_block_start=col_blk0,
                            num_col_blocks=blocks_per_band,
                            dst_row_stride_elems=band_width,
                            stream_ptr=int(
                                torch.cuda.current_stream(device).cuda_stream
                            ),
                            use_pdl=False,
                            route_row_stride_elems=strip_cols,
                            route_col_offset_elems=sub_band * band_width,
                        )
                    if valid_n < (int(stop) - int(start)):
                        rows_out[valid_n:].zero_()

                return _combine_strip_band

            _run_strip_band_fallback._sp_banded_direct = _strip_banded_direct  # type: ignore[attr-defined]
            _run_strip_band_fallback._sp_banded_pre_wait = _strip_pre_wait  # type: ignore[attr-defined]
            if pf_scope is not None:
                _run_strip_band_fallback._sp_on_banded_complete = pf_scope.release  # type: ignore[attr-defined]

            def _fc2_strip_deferred_combine(
                start: int, stop: int, rows_out: Any
            ) -> None:
                raise RuntimeError(
                    "fc2_strip banded deferred combine must run through project_exchange_banded"
                )

            _fc2_strip_deferred_combine._sp_banded_run = _run_strip_band_fallback  # type: ignore[attr-defined]
            _fc2_strip_deferred_combine._sp_banded_count = banded_sp_bands  # type: ignore[attr-defined]
            self.deferred_combine = _fc2_strip_deferred_combine
            return pf_scope is not None

        if banded_sp_bands > 0 and banded_mod is not None:
            prepared_prepack = _prepare_prepacked_launch()
            used_prepack = prepared_prepack is not None
            if prepared_prepack is not None:
                route_output, fp16_routes = _execute_prepacked_fc1_fc2(
                    prepared_prepack
                )
                if self.layer_idx == 0 and not getattr(
                    self, "_logged_prepack_sp", False
                ):
                    self._logged_prepack_sp = True
                    logger.info(
                        "L0 Fast Path B+2C ACTIVE: Banded SP (%d bands) + zero-copy SP-MXFP8 prepack (m=%d, fp16=%s, ab_ffn=%s)",
                        banded_sp_bands,
                        m,
                        fp16_routes,
                        ab_wait_sh_b is not None,
                    )
            if not used_prepack:
                x_bf16 = _resolve_x_bf16()
                route_output, fp16_routes = self._runtime.run_routed_fc1_fc2(
                    weights_f32,
                    ids_i32,
                    scratch=arena,
                    x=x_bf16,
                    config=self._launch_config,
                    prepacked_input=False,
                )
                if self.layer_idx == 0 and not getattr(
                    self, "_logged_banded_sp", False
                ):
                    self._logged_banded_sp = True
                    logger.info(
                        "L0 Fast Path B ACTIVE: Banded SP (%d bands, BF16 input, m=%d, fp16=%s, ab_ffn=%s)",
                        banded_sp_bands,
                        m,
                        fp16_routes,
                        ab_wait_sh_b is not None,
                    )
            # Synchronize AB_FFN Half-B shared_experts AFTER b12x P8 FC1+FC2 finishes
            # (full overlap preserved!) and BEFORE any band reads eager_shared[Ma:M].
            if ab_wait_sh_b is not None:
                ab_wait_sh_b()
            blocks_per_band = (hidden // 512) // banded_sp_bands
            band_width = hidden // banded_sp_bands
            scale_packed = self._runtime.scale_component_packed
            sh_ref = _ensure_aligned_bf16_shared(eager_shared)
            sh_mode_b = (
                0
                if sh_ref is None
                else (2 if ab_wait_sh_b is not None else 1)
            )
            # Keep arena + inputs pinned in closure until project_exchange_banded finishes
            _keep_refs = (arena, route_output, weights_f32, ids_i32, sh_ref)

            def _run_band(band_idx: int):
                col_blk0 = int(band_idx) * blocks_per_band

                def _combine_band(start: int, stop: int, rows_out: Any) -> None:
                    _ = _keep_refs
                    valid_stop = min(int(stop), sp_valid_tokens)
                    valid_n = max(0, valid_stop - int(start))
                    if valid_n > 0:
                        dst_view = rows_out[:valid_n]
                        if (
                            dst_view.dtype == torch.bfloat16
                            and dst_view.is_contiguous()
                            and (dst_view.data_ptr() & 7) == 0
                            and int(dst_view.shape[-1]) == band_width
                        ):
                            banded_mod.launch_banded(
                                route_output=route_output,
                                fp16_routes=bool(fp16_routes),
                                weights=weights_f32,
                                topk_ids=ids_i32,
                                scale_component_packed=scale_packed,
                                shared=sh_ref,
                                shared_mode=sh_mode_b,
                                dst=dst_view,
                                row_start=int(start),
                                num_rows=valid_n,
                                col_block_start=col_blk0,
                                num_col_blocks=blocks_per_band,
                                dst_row_stride_elems=band_width,
                                stream_ptr=int(
                                    torch.cuda.current_stream(device).cuda_stream
                                ),
                                use_pdl=False,
                            )
                        else:
                            tmp = torch.empty(
                                (valid_n, band_width),
                                dtype=torch.bfloat16,
                                device=device,
                            )
                            banded_mod.launch_banded(
                                route_output=route_output,
                                fp16_routes=bool(fp16_routes),
                                weights=weights_f32,
                                topk_ids=ids_i32,
                                scale_component_packed=scale_packed,
                                shared=sh_ref,
                                shared_mode=sh_mode_b,
                                dst=tmp,
                                row_start=int(start),
                                num_rows=valid_n,
                                col_block_start=col_blk0,
                                num_col_blocks=blocks_per_band,
                                dst_row_stride_elems=band_width,
                                stream_ptr=int(
                                    torch.cuda.current_stream(device).cuda_stream
                                ),
                                use_pdl=False,
                            )
                            dst_view.copy_(tmp.to(dst_view.dtype))
                    if valid_n < (int(stop) - int(start)):
                        rows_out[valid_n:].zero_()

                return _combine_band

            if pf_scope is not None:
                _run_band._sp_on_banded_complete = pf_scope.release  # type: ignore[attr-defined]

            def _banded_deferred_combine(start: int, stop: int, rows_out: Any) -> None:
                raise RuntimeError(
                    "banded deferred combine must run through project_exchange_banded"
                )

            _banded_deferred_combine._sp_banded_run = _run_band  # type: ignore[attr-defined]
            _banded_deferred_combine._sp_banded_count = banded_sp_bands  # type: ignore[attr-defined]
            self.deferred_combine = _banded_deferred_combine
            return pf_scope is not None

        # -------------------------------------------------------------------
        # Fast Path 2C Alone (v0.6.2): Decoupled SP-MXFP8 Prepack (BANDED_SP=0)
        # Eliminates the 81.9 MiB BF16 dequant + H512 re-quantize round-trip
        # even when Banded SP is disabled (e.g. qualification Arm E or shapes
        # exceeding DirectMesh banded slab capacity).
        # -------------------------------------------------------------------
        if want_prepack_sp:
            decoupled_reducer = self._negotiated_banded_mod
            if decoupled_reducer is None:
                try:
                    from .p8_direct_roce import get_p8_roce_module

                    decoupled_reducer = get_p8_roce_module(
                        topk=topk,
                        hidden=hidden,
                        experts=int(self._runtime.experts),
                        intermediate=int(self._runtime.intermediate),
                        direct_roce_spec=None,
                    )
                except Exception:
                    logger.warning(
                        "Decoupled PREPACK_SP reducer unavailable on L%d; falling back to BF16 dequant",
                        self.layer_idx,
                        exc_info=True,
                    )
                    decoupled_reducer = None

            if decoupled_reducer is not None:
                prepared_prepack = _prepare_prepacked_launch()
                if prepared_prepack is not None:
                    route_output, fp16_routes = _execute_prepacked_fc1_fc2(
                        prepared_prepack
                    )
                    if ab_wait_sh_b is not None:
                        ab_wait_sh_b()
                    sh_ref_p = None
                    sh_mode_p = 0
                    if deferred_shared_fn is not None:
                        sh_ref_p = _ensure_aligned_bf16_shared(deferred_shared_fn())
                        sh_mode_p = 2
                    elif eager_shared is not None:
                        sh_ref_p = _ensure_aligned_bf16_shared(eager_shared)
                        sh_mode_p = 2 if ab_wait_sh_b is not None else 1

                    direct_out_p = (
                        not self.defer_combine
                        and output is not None
                        and output.dtype == torch.bfloat16
                        and output.is_contiguous()
                        and (int(output.data_ptr()) & 15) == 0
                        and tuple(output.shape) == (m, hidden)
                    )
                    p8_out_p = (
                        output
                        if direct_out_p
                        else self._workspace_pool.ensure_bf16_out(
                            device, m, hidden, ephemeral=oversize
                        )[:m]
                    )
                    decoupled_reducer.launch_banded(
                        route_output=route_output,
                        fp16_routes=bool(fp16_routes),
                        weights=weights_f32,
                        topk_ids=ids_i32,
                        scale_component_packed=self._runtime.scale_component_packed,
                        shared=sh_ref_p,
                        shared_mode=sh_mode_p,
                        dst=p8_out_p,
                        row_start=0,
                        num_rows=m,
                        col_block_start=0,
                        num_col_blocks=hidden // 512,
                        dst_row_stride_elems=hidden,
                        stream_ptr=int(torch.cuda.current_stream(device).cuda_stream),
                        use_pdl=False,
                    )
                    if self.layer_idx == 0 and not getattr(
                        self, "_logged_decoupled_prepack_sp", False
                    ):
                        self._logged_decoupled_prepack_sp = True
                        logger.info(
                            "L0 Fast Path 2C ACTIVE: Decoupled zero-copy SP-MXFP8 prepack (BANDED_SP=0, m=%d, fp16=%s, ab_ffn=%s)",
                            m,
                            fp16_routes,
                            ab_wait_sh_b is not None,
                        )
                    if self.defer_combine:
                        staged_p = p8_out_p

                        def _deferred_copy_prepack(
                            start: int, stop: int, rows_out: Any
                        ) -> None:
                            valid_stop = min(stop, sp_valid_tokens)
                            valid_n = max(0, valid_stop - start)
                            if valid_n > 0:
                                rows_out[:valid_n].copy_(
                                    staged_p[start:valid_stop].to(rows_out.dtype)
                                )
                            if valid_n < (stop - start):
                                rows_out[valid_n:].zero_()

                        if pf_scope is not None:
                            _deferred_copy_prepack._sp_on_combine_complete = (  # type: ignore[attr-defined]
                                lambda st, side_st=None: pf_scope.release(
                                    st, side_stream=side_st
                                )
                            )
                        self.deferred_combine = _deferred_copy_prepack
                        return pf_scope is not None
                    elif not direct_out_p and output is not None:
                        if int(output.shape[0]) > m:
                            output[:m].copy_(p8_out_p)
                            output[m:].zero_()
                        else:
                            output.copy_(p8_out_p)
                    return False

        # Standard P8 fallback path (when DirectMesh RoCE, Banded SP, and Decoupled Prepack do not apply)
        x_bf16 = _resolve_x_bf16()
        direct_out_ok = (
            not self.defer_combine
            and output is not None
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and (output.data_ptr() % 16) == 0
            and tuple(output.shape) == (m, hidden)
        )
        alias_shared_ok = (
            not direct_out_ok
            and ab_state_verified
            and ab_wait_sh_b is None
            and self.defer_combine
            and oversize
            and eager_shared is not None
            and eager_shared.dtype == torch.bfloat16
            and eager_shared.is_contiguous()
            and eager_shared.device == device
            and (eager_shared.data_ptr() % 16) == 0
            and tuple(eager_shared.shape) == (m, hidden)
            and os.environ.get("SPARK_TRELLISMX_ALIAS_SHARED_OUT", "1")
            .strip()
            .lower()
            not in ("0", "false", "no", "off")
        )
        if alias_shared_ok:
            shared_stor = eager_shared.untyped_storage().data_ptr()
            in_stors = {
                x_bf16.untyped_storage().data_ptr(),
                weights_f32.untyped_storage().data_ptr(),
                ids_i32.untyped_storage().data_ptr(),
            }
            if hasattr(hidden_states, "untyped_storage"):
                in_stors.add(hidden_states.untyped_storage().data_ptr())
            if output is not None and hasattr(output, "untyped_storage"):
                in_stors.add(output.untyped_storage().data_ptr())
            if shared_stor in in_stors:
                alias_shared_ok = False
        if direct_out_ok:
            p8_out = output
        elif alias_shared_ok:
            p8_out = eager_shared
        else:
            p8_out = self._workspace_pool.ensure_bf16_out(
                device, m, hidden, ephemeral=oversize
            )[:m]

        skip_zero_scatter = False
        if eager_shared is not None and ab_wait_sh_b is None:
            if p8_out is not eager_shared:
                p8_out.copy_(eager_shared)
            skip_zero_scatter = True

        if use_rp2_hist and hasattr(self._runtime, "_compile"):
            _launch_p8_full_with_mode_flags(
                self._runtime,
                x_bf16,
                weights_f32,
                ids_i32,
                p8_out,
                scratch=arena,
                config=self._launch_config,
                reserve_sms=eff_reserve_sms,
                skip_zero_scatter=skip_zero_scatter,
                extra_mode_flags=P8_MODE_RP2_HIST,
            )
        else:
            self._runtime(
                x_bf16,
                weights_f32,
                ids_i32,
                p8_out,
                scratch=arena,
                config=self._launch_config,
                reserve_sms=eff_reserve_sms,
                skip_zero_scatter=skip_zero_scatter,
            )

        # Synchronize AB_FFN Half-B shared_experts AFTER b12x P8 finishes and fold
        if ab_wait_sh_b is not None:
            ab_wait_sh_b()
            if eager_shared is not None:
                sh_add = (
                    eager_shared.to(p8_out.dtype)
                    if eager_shared.dtype != p8_out.dtype
                    else eager_shared
                )
                p8_out.add_(sh_add)

        # Wait on aux_stream shared_experts AFTER P8NativeTPMoE completes and fold in-place
        if deferred_shared_fn is not None:
            shared_out = deferred_shared_fn()
            if shared_out.dtype != p8_out.dtype:
                shared_out = shared_out.to(p8_out.dtype)
            p8_out.add_(shared_out)

        if self.defer_combine:
            staged = p8_out

            def _deferred_copy(start: int, stop: int, rows_out: Any) -> None:
                # Under SP prefill with odd T, reduce_scatter_rows=Tp=T+1 requests
                # trailing pad rows past sp_valid_tokens; zero-fill them explicitly.
                valid_stop = min(stop, sp_valid_tokens)
                valid_n = max(0, valid_stop - start)
                if valid_n > 0:
                    rows_out[:valid_n].copy_(staged[start:valid_stop].to(rows_out.dtype))
                if valid_n < (stop - start):
                    rows_out[valid_n:].zero_()

            if pf_scope is not None:
                _deferred_copy._sp_on_combine_complete = (  # type: ignore[attr-defined]
                    lambda st, side_st=None: pf_scope.release(
                        st, side_stream=side_st
                    )
                )
            self.deferred_combine = _deferred_copy
            return pf_scope is not None
        elif not direct_out_ok and output is not None:
            if int(output.shape[0]) > m:
                output[:m].copy_(p8_out)
                output[m:].zero_()
            else:
                output.copy_(p8_out)
        return False

    def moe_sum(self, input: Any, output: Any) -> None:
        raise NotImplementedError("LoRA is not supported for TrellisMXTileLangHybridExperts")


def _get_tp_rank_and_world_size() -> tuple[int, int]:
    """Read current vLLM tensor-parallel rank and world size (defaults to 0, 2)."""
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        return (
            int(get_tensor_model_parallel_rank()),
            int(get_tensor_model_parallel_world_size()),
        )
    except Exception:
        return 0, int(os.environ.get("TENSOR_PARALLEL_SIZE", "2"))


class SparkTrellisMXHybridMoEMethod:
    """Factory & QuantizeMethod router selecting TrellisMX P8 vs Native MXFP4 per layer.

    - Native layers (e.g. ``0,1,20,39`` in Hybrid 3.14 bpw, or draft/MTP layers
      when ``SPARK_TRELLISMX_MTP=off`` or ``mtp_*`` sidecars are absent)
      return stock ``spark_ds41.model.quant_config.SparkMxfp4MoEMethod.create(moe_config)``.
    - TrellisMX layers return ``_SparkTrellisMXMoEMethod``, which:
      1. Registers meta/no-op placeholders for checkpoint MXFP4 tensors so
         ``DirectModelLoader`` / ``model.load_weights`` never allocates or copies
         native MXFP4 expert weights onto GPU for TrellisMX layers.
      2. Instantiates ``TrellisMXTileLangHybridExperts`` in ``process_weights_after_loading``
         directly from the rank-local ``trellismx_tp2`` safetensors sidecar.
    """

    @staticmethod
    def create_for_layer(
        layer: Any,
        prefix: str,
        *,
        native_factory: Callable[[Any], Any],
        hybrid_config: TrellisMXHybridConfig | None = None,
        tp_rank: int | None = None,
        world_size: int | None = None,
    ) -> Any:
        cfg = hybrid_config or TrellisMXHybridConfig.from_env()
        if tp_rank is None or world_size is None:
            det_rank, det_world = _get_tp_rank_and_world_size()
            tp_rank = det_rank if tp_rank is None else tp_rank
            world_size = det_world if world_size is None else world_size

        use_trellis, sidecar_path = cfg.should_use_trellismx(
            prefix, tp_rank=tp_rank, world_size=world_size, check_files=True
        )
        if not use_trellis or sidecar_path is None:
            return native_factory(layer.moe_config)

        layer_idx = extract_layer_index_from_prefix(prefix)
        if layer_idx is None:
            mtp_idx = extract_mtp_index_from_prefix(
                prefix, num_backbone_layers=cfg.num_backbone_layers
            )
            assert mtp_idx is not None
            layer_idx = cfg.num_backbone_layers + mtp_idx
        return _build_trellismx_vllm_method(
            layer.moe_config,
            layer_idx=layer_idx,
            sidecar_path=sidecar_path,
            tp_rank=tp_rank,
            world_size=world_size,
            hybrid_config=cfg,
        )


def _noop_weight_loader(*args: Any, **kwargs: Any) -> Any:
    """Discard native MXFP4 checkpoint expert weights for TrellisMX-backed layers."""
    if kwargs.get("return_success"):
        return True
    return None


def _build_trellismx_vllm_method(
    moe_config: Any,
    *,
    layer_idx: int,
    sidecar_path: Path,
    tp_rank: int,
    world_size: int,
    hybrid_config: TrellisMXHybridConfig,
) -> Any:
    """Construct a vLLM ``FusedMoEMethodBase`` subclass backed by ``TrellisMXTileLangHybridExperts``."""
    try:
        from vllm.model_executor.layers.fused_moe import (
            FusedMoEConfig,
            FusedMoEMethodBase,
        )
        from vllm.model_executor.layers.fused_moe import modular_kernel as _mk_mod
        from vllm.model_executor.layers.fused_moe import prepare_finalize as _pf_mod
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEQuantConfig,
        )
        from vllm.model_executor.utils import set_weight_attrs

        _KernelCls = getattr(
            _mk_mod,
            "FusedMoEKernel",
            getattr(_mk_mod, "FusedMoEModularKernel", None),
        )
        _NoEPPrepareFinalizeCls = getattr(
            _pf_mod,
            "MoEPrepareAndFinalizeNoDPEPModular",
            getattr(_pf_mod, "MoEPrepareAndFinalizeNoEP", None),
        )
        if _KernelCls is None or _NoEPPrepareFinalizeCls is None:
            raise ImportError(
                "Unsupported vLLM fused_moe modular_kernel/prepare_finalize API"
            )
    except ImportError:
        # Offline fallback for pure-Python unit tests without vLLM installed
        return _OfflineTrellisMXMoEMethod(
            moe_config=moe_config,
            layer_idx=layer_idx,
            sidecar_path=sidecar_path,
            tp_rank=tp_rank,
            world_size=world_size,
            hybrid_config=hybrid_config,
        )

    class _SparkTrellisMXMoEMethod(FusedMoEMethodBase):
        is_monolithic = False

        def __init__(self, moe: FusedMoEConfig) -> None:
            super().__init__(moe)
            self.layer_idx = layer_idx
            self.sidecar_path = sidecar_path
            self.tp_rank = tp_rank
            self.world_size = world_size
            self.hybrid_config = hybrid_config
            self.uses_meta_device = True
            self.trellismx_experts: TrellisMXTileLangHybridExperts | None = None

        def create_weights(
            self,
            layer: torch.nn.Module,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            """Register zero-VRAM meta placeholders with no-op loaders."""
            self.num_experts = num_experts
            self.hidden_size = hidden_size
            inter = int(
                getattr(
                    self.moe,
                    "intermediate_size_per_partition",
                    intermediate_size_per_partition,
                )
            )
            self.intermediate_size = inter
            self.intermediate_size_per_partition = inter
            extra_weight_attrs.pop("weight_loader", None)

            def _register_meta(name: str, shape: tuple[int, ...]) -> None:
                p = torch.nn.Parameter(
                    torch.empty(shape, dtype=torch.uint8, device=torch.device("meta")),
                    requires_grad=False,
                )
                p._trellismx_skipped = True
                layer.register_parameter(name, p)
                set_weight_attrs(p, extra_weight_attrs)
                set_weight_attrs(p, {"weight_loader": _noop_weight_loader})

            _register_meta(
                "w13_weight",
                (num_experts, self.moe.w13_num_shards * inter, hidden_size // 2),
            )
            _register_meta(
                "w13_weight_scale",
                (num_experts, self.moe.w13_num_shards * inter, hidden_size // 32),
            )
            _register_meta(
                "w2_weight",
                (num_experts, hidden_size, inter // 2),
            )
            _register_meta(
                "w2_weight_scale",
                (num_experts, hidden_size, inter // 32),
            )

        def get_fused_moe_quant_config(
            self, layer: torch.nn.Module
        ) -> FusedMoEQuantConfig:
            return FusedMoEQuantConfig.make(
                quant_dtype=None,
                per_act_token_quant=False,
                per_out_ch_quant=False,
            )

        def maybe_make_prepare_finalize(
            self, routing_tables: Any = None
        ) -> Any:
            return _NoEPPrepareFinalizeCls()

        def select_gemm_impl(
            self,
            prepare_finalize: Any,
            layer: torch.nn.Module,
        ) -> TrellisMXTileLangHybridExperts:
            if self.trellismx_experts is None:
                self.trellismx_experts = TrellisMXTileLangHybridExperts(
                    self.moe,
                    self.get_fused_moe_quant_config(layer),
                    layer_idx=self.layer_idx,
                    sidecar_path=self.sidecar_path,
                    tp_rank=self.tp_rank,
                    world_size=self.world_size,
                    hybrid_config=self.hybrid_config,
                )
            return self.trellismx_experts

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            if getattr(layer, "_already_called_process_weights_after_loading", False):
                return
            prepare_finalize = self.maybe_make_prepare_finalize()
            experts = self.select_gemm_impl(prepare_finalize, layer)
            experts.process_weights_after_loading(layer)
            if _KernelCls.__name__ == "FusedMoEKernel":
                self.moe_kernel = _KernelCls(prepare_finalize, experts)
            else:
                self.moe_kernel = _KernelCls(
                    prepare_finalize,
                    experts,
                    shared_experts=getattr(layer, "shared_experts", None),
                )
            layer._already_called_process_weights_after_loading = True

        def apply(
            self,
            layer: Any,
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            shared_experts: Any = None,
            shared_experts_input: torch.Tensor | None = None,
        ) -> Any:
            assert self.moe_kernel is not None
            if hasattr(self.moe_kernel, "apply"):
                return self.moe_kernel.apply(
                    hidden_states=x,
                    w1=layer.w13_weight,
                    w2=layer.w2_weight,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=layer.activation,
                    global_num_experts=layer.global_num_experts,
                    expert_map=layer.expert_map,
                    apply_router_weight_on_input=layer.apply_router_weight_on_input,
                    shared_experts=shared_experts,
                    shared_experts_input=shared_experts_input,
                )
            return self.moe_kernel(
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                inplace=False,
                activation=layer.activation,
                global_num_experts=layer.global_num_experts,
                expert_map=layer.expert_map,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                shared_experts_input=shared_experts_input,
            )

    return _SparkTrellisMXMoEMethod(moe_config)


class _OfflineTrellisMXMoEMethod:
    """Offline mock-compatible method object returned when vLLM is absent."""

    is_trellismx = True

    def __init__(
        self,
        *,
        moe_config: Any,
        layer_idx: int,
        sidecar_path: Path,
        tp_rank: int,
        world_size: int,
        hybrid_config: TrellisMXHybridConfig,
    ) -> None:
        self.moe_config = moe_config
        self.layer_idx = layer_idx
        self.sidecar_path = sidecar_path
        self.tp_rank = tp_rank
        self.world_size = world_size
        self.hybrid_config = hybrid_config
        self.uses_meta_device = True


def install_ab_ffn_control_hook(kernels_mod: Any | None = None) -> bool:
    """Wrap ``spark_ds41.model.kernels.can_ab_ffn_sp`` with an opt-out env gate.

    In ``spark-ds41f-1221``, ``can_ab_ffn_sp`` automatically enables overlapped
    Half-A / Half-B FFN + Zero-SM DirectMesh AllGather during SP prefill.
    Wrapping it to honor ``SPARK_TRELLISMX_AB_FFN`` (default ``1``; set ``0`` to
    disable) provides a zero-overhead A/B benchmarking lever and production
    kill-switch without modifying upstream ``spark_ds41``.
    """
    if kernels_mod is None:
        try:
            from spark_ds41.model import kernels as _kernels_mod
        except ImportError:
            return False
        kernels_mod = _kernels_mod

    orig_can_ab = getattr(kernels_mod, "can_ab_ffn_sp", None)
    if not callable(orig_can_ab):
        return False
    if getattr(orig_can_ab, "_ds41_1214_ab_ffn_gate_patched", False):
        return True

    def _gated_can_ab_ffn_sp(*args: Any, **kwargs: Any) -> bool:
        raw = os.environ.get("SPARK_TRELLISMX_AB_FFN", "1").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        return bool(orig_can_ab(*args, **kwargs))

    _gated_can_ab_ffn_sp._ds41_1214_ab_ffn_gate_patched = True  # type: ignore[attr-defined]
    kernels_mod.can_ab_ffn_sp = _gated_can_ab_ffn_sp
    return True


def _import_b12x_p8_internals():
    """Resolve b12x P8 layout/launch helpers (preferring canonical flashinfer.experimental.b12x)."""
    try:
        import cutlass
        from flashinfer.experimental.b12x.moe._shared.p8.plan import (
            p8_scratch_layout_for,
            select_arm,
        )
        from flashinfer.experimental.b12x.moe._shared.p8.p8_native_kernel import _gptr
        from flashinfer.experimental.b12x.moe._shared.p8.scratch import (
            INTERMEDIATE,
            ROUTE_OUTPUT,
            p8_clear_spans,
        )
        from flashinfer.experimental.b12x.moe._shared.p8.tile_policy import (
            resolve_grid_cap,
        )
        from flashinfer.experimental.b12x._lib.utils.device import (
            current_cuda_stream,
            effective_cooperative_sms,
            get_visible_sm_count,
        )
    except ImportError:
        import cutlass
        from b12x.moe._shared.p8.plan import p8_scratch_layout_for, select_arm
        from b12x.moe._shared.p8.p8_native_kernel import _gptr
        from b12x.moe._shared.p8.scratch import (
            INTERMEDIATE,
            ROUTE_OUTPUT,
            p8_clear_spans,
        )
        from b12x.moe._shared.p8.tile_policy import resolve_grid_cap
        from b12x._lib.utils.device import (
            current_cuda_stream,
            effective_cooperative_sms,
            get_visible_sm_count,
        )
    _sync_b12x_fc2_cs_compile_version()
    return (
        cutlass,
        p8_scratch_layout_for,
        select_arm,
        _gptr,
        INTERMEDIATE,
        ROUTE_OUTPUT,
        p8_clear_spans,
        resolve_grid_cap,
        current_cuda_stream,
        effective_cooperative_sms,
        get_visible_sm_count,
    )


def _compute_p8_non_route_scratch_nbytes(
    runtime: Any, tokens: int, config: Any | None = None
) -> int:
    """Return byte offset of ``route_output`` in ``P8ScratchLayout`` (non-route bytes)."""
    try:
        (_, p8_scratch_layout_for, _, _, _, ROUTE_OUTPUT, _, _, _, _, _) = (
            _import_b12x_p8_internals()
        )
        spec = runtime.launch_spec(config)
        layout = p8_scratch_layout_for(spec, int(tokens))
        return int(layout.region(ROUTE_OUTPUT).offset)
    except Exception:
        return 0


def _probe_p8_fc2_strip_arm_min_m(
    runtime: Any,
    config: Any | None = None,
    *,
    max_tokens: int = V070_FC2_STRIP_MAX_M,
) -> int:
    """Pre-compile and verify M64 FP16-route FC2_STRIP arm eligibility across all
    prefill shape buckets up front during TP negotiation (P0-1).

    Returns the exact minimum token count ``min_m > 0`` selecting the verified M64
    arm, or ``0`` if compilation/layout validation fails on this rank so TP
    negotiation unanimously disables ``fc2_strip_enabled`` across all ranks.
    """
    try:
        (_, p8_scratch_layout_for, select_arm, _, _, ROUTE_OUTPUT, _, _, _, _, _) = (
            _import_b12x_p8_internals()
        )
        spec = runtime.launch_spec(config)
        hi_m = max(512, int(max_tokens))

        def _check_tokens(tok: int) -> bool:
            materialized, small_m = select_arm(spec, int(tok))
            arm = runtime._compile(
                spec, materialized, small_m=small_m, expected_m=int(tok)
            )
            _, _, is_m64_prefill = runtime._arm_capabilities(
                small_m=small_m, materialized=materialized, tile_m=arm.tile_m
            )
            if not (is_m64_prefill and bool(arm.fp16_route_output)):
                return False
            phase2 = getattr(
                getattr(arm, "kernel", None), "materialized_phase2_kernel", None
            )
            if phase2 is not None and not callable(
                getattr(phase2, "launch_strip", None)
            ):
                return False
            layout = p8_scratch_layout_for(spec, int(tok))
            return int(layout.region(ROUTE_OUTPUT).offset) > 0

        if not _check_tokens(hi_m):
            return 0
        # Binary-search exact M64 transition boundary in 1..min(1024, hi_m)
        lo, hi = 1, min(1024, hi_m)
        while lo < hi:
            mid = (lo + hi) // 2
            if _check_tokens(mid):
                hi = mid
            else:
                lo = mid + 1
        min_m = lo
        # Pre-compile & verify every distinct prefill regime (min_m, 1024, 2560, 2561, 4096, hi_m)
        for probe_m in sorted({min_m, 512, 1024, 2048, 2560, 2561, 4096, hi_m}):
            if probe_m >= min_m and not _check_tokens(probe_m):
                return 0
        return int(min_m)
    except Exception:
        logger.warning(
            "P8 FC2_STRIP pre-negotiation compiled-arm probe failed", exc_info=True
        )
        return 0


def _verify_p8_fc2_strip_arm_or_raise(
    runtime: Any,
    tokens: int,
    config: Any | None = None,
    *,
    layer_idx: int = -1,
    tp_rank: int = -1,
) -> None:
    """Fail-closed post-negotiation M64 arm check (never silently falls back on 1 rank)."""
    try:
        (_, _, select_arm, _, _, _, _, _, _, _, _) = _import_b12x_p8_internals()
        spec = runtime.launch_spec(config)
        materialized, small_m = select_arm(spec, int(tokens))
        arm = runtime._compile(
            spec, materialized, small_m=small_m, expected_m=int(tokens)
        )
        _, _, is_m64_prefill = runtime._arm_capabilities(
            small_m=small_m, materialized=materialized, tile_m=arm.tile_m
        )
        ok = bool(is_m64_prefill and arm.fp16_route_output)
    except Exception as exc:
        raise RuntimeError(
            f"Fatal post-negotiation FC2_STRIP arm compile failure on L{layer_idx} "
            f"rank={tp_rank} tokens={tokens}: {exc}"
        ) from exc
    if not ok:
        raise RuntimeError(
            f"Fatal post-negotiation FC2_STRIP arm capability mismatch on L{layer_idx} "
            f"rank={tp_rank} tokens={tokens}: is_m64_prefill={is_m64_prefill}, "
            f"fp16={getattr(arm, 'fp16_route_output', None)}"
        )


def _build_p8_fc2_strip_views(
    runtime: Any,
    tokens: int,
    non_route_arena: Any,
    strip_raw: Any,
    strip_cols: int,
    config: Any | None = None,
) -> dict[str, Any]:
    """Build ``scratch_views``-compatible dict using ``non_route_arena`` + ``strip_raw``."""
    (
        _,
        p8_scratch_layout_for,
        select_arm,
        _,
        _,
        ROUTE_OUTPUT,
        _,
        _,
        _,
        _,
        _,
    ) = _import_b12x_p8_internals()
    m = int(tokens)
    spec = runtime.launch_spec(config)
    materialized, small_m = select_arm(spec, m)
    arm = runtime._compile(spec, materialized, small_m=small_m, expected_m=m)
    layout = p8_scratch_layout_for(spec, m)
    non_route_b = int(layout.region(ROUTE_OUTPUT).offset)
    if int(non_route_arena.numel()) < non_route_b or (int(non_route_arena.data_ptr()) % 16) != 0:
        raise RuntimeError(
            f"FC2_STRIP non_route_arena too small or misaligned ({non_route_arena.numel()} < {non_route_b})"
        )
    routed = m * int(runtime.topk)
    strip_f32_cols = int(strip_cols) // 2
    need_strip_b = routed * strip_f32_cols * 4
    if int(strip_raw.numel()) < need_strip_b or (int(strip_raw.data_ptr()) % 16) != 0:
        raise RuntimeError(
            f"FC2_STRIP strip_raw too small or misaligned ({strip_raw.numel()} < {need_strip_b})"
        )
    packed_a = layout.view(non_route_arena, "packed_a")
    scale_flat = layout.view(non_route_arena, "scale_flat")
    route_strip = (
        strip_raw.narrow(0, 0, need_strip_b)
        .view(torch.float32)
        .reshape(routed, strip_f32_cols)
    )
    is_rp2, is_m16_1plane, is_m64_prefill = runtime._arm_capabilities(
        small_m=small_m, materialized=materialized, tile_m=arm.tile_m
    )
    gate_up_suh = runtime.scale_component_packed[: runtime.hidden]
    svh_off = runtime.hidden + 3 * runtime.experts * runtime.intermediate
    down_svh = runtime.scale_component_packed[svh_off : svh_off + runtime.hidden]
    return {
        "packed_a": packed_a,
        "scale_flat": scale_flat,
        "route_output": route_strip,
        "fp16_route_output": bool(arm.fp16_route_output),
        "p8_input_mode": "rp2" if is_rp2 else "1plane",
        "rp2_stride": int(spec.rp2_stride) if is_rp2 else 0,
        "supports_prepacked_input": bool(is_rp2 or is_m16_1plane or is_m64_prefill),
        "gate_up_suh": gate_up_suh,
        "down_svh": down_svh,
    }


def _launch_p8_fc1_and_make_strip_launcher(
    runtime: Any,
    topk_weights: Any,
    topk_ids: Any,
    *,
    non_route_arena: Any,
    strip_raw: Any,
    strip_cols: int,
    tiles_per_strip: int,
    x: Any | None,
    config: Any | None,
    prepacked_input: bool,
) -> tuple[Callable[[int], None], Any]:
    """Launch ``M64`` Prologue + FC1 once and return ``(launch_fc2_strip_fn, strip_route_view)``."""
    (
        cutlass,
        p8_scratch_layout_for,
        select_arm,
        _gptr,
        INTERMEDIATE,
        ROUTE_OUTPUT,
        p8_clear_spans,
        resolve_grid_cap,
        current_cuda_stream,
        effective_cooperative_sms,
        get_visible_sm_count,
    ) = _import_b12x_p8_internals()
    m = int(topk_ids.shape[0])
    spec = runtime.launch_spec(config)
    materialized, small_m = select_arm(spec, m)
    arm = runtime._compile(spec, materialized, small_m=small_m, expected_m=m)
    layout = p8_scratch_layout_for(spec, m)
    non_route_b = int(layout.region(ROUTE_OUTPUT).offset)
    if int(non_route_arena.numel()) < non_route_b:
        raise RuntimeError("non_route_arena smaller than P8 non-route layout")
    buffers = {
        name: layout.view(non_route_arena, name)
        for name in layout.names()
        if name != ROUTE_OUTPUT
    }
    routed = m * int(runtime.topk)
    strip_f32_cols = int(strip_cols) // 2
    need_strip_b = routed * strip_f32_cols * 4
    strip_route_view = (
        strip_raw.narrow(0, 0, need_strip_b)
        .view(torch.float32)
        .reshape(routed, strip_f32_cols)
    )
    packed_a = buffers["packed_a"]
    scale_flat = buffers["scale_flat"]
    _, is_m16_1plane, is_m64_prefill = runtime._arm_capabilities(
        small_m=small_m, materialized=materialized, tile_m=arm.tile_m
    )
    if not is_m64_prefill:
        raise RuntimeError("FC2_STRIP requires M64 prefill arm")
    if runtime.debug_capture:
        clear_start = layout.region(INTERMEDIATE).offset if prepacked_input else 0
        for offset, nbytes in p8_clear_spans(
            layout, start=clear_start, skip=(ROUTE_OUTPUT,)
        ):
            if offset + nbytes <= non_route_b:
                non_route_arena.narrow(0, offset, nbytes).zero_()
    effective_sms = effective_cooperative_sms(
        runtime.device,
        0,
        available_sms=get_visible_sm_count(runtime.device),
    )
    config_mac = 0 if config is None else config.mac
    if (is_m16_1plane or is_m64_prefill) and runtime.mac_override is None and not config_mac:
        launch_mac = effective_sms
    else:
        launch_mac = resolve_grid_cap(
            m,
            arm=arm.mac,
            config=config_mac,
            policy=runtime.grid_policy,
            pin=runtime.mac_override,
            max_clusters=effective_sms,
        )
    x_in = packed_a if x is None else x
    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1)

    def _invoke(mode_flags: int, arg_a: int, arg_b: int) -> None:
        arm.compiled(
            _gptr(cutlass.BFloat16, x_in),
            _gptr(cutlass.Int32, flat_ids, 4),
            _gptr(cutlass.Float32, flat_weights, 4),
            _gptr(cutlass.Float4E2M1FN, packed_a),
            _gptr(cutlass.Float8E4M3FN, scale_flat),
            _gptr(cutlass.Uint8, packed_a),
            _gptr(cutlass.Uint8, scale_flat),
            _gptr(cutlass.Uint32, buffers[INTERMEDIATE]),
            buffers["barrier_count"],
            buffers["barrier_epoch"],
            buffers["pair_head"],
            buffers["producers_done"],
            buffers["all_published"],
            buffers["task_head"],
            buffers["task_tail"],
            _gptr(cutlass.Int32, buffers["task_ready"], 4),
            _gptr(cutlass.Int32, buffers["task_expert"], 4),
            _gptr(cutlass.Int32, buffers["task_m_tile"], 4),
            _gptr(cutlass.Int32, buffers["task_slice_begin"], 4),
            _gptr(cutlass.Int32, buffers["task_slice_count"], 4),
            _gptr(cutlass.Int32, buffers["task_valid_rows"], 4),
            _gptr(cutlass.Int32, buffers["tile_write_count"], 4),
            runtime.w13_dummy,
            _gptr(cutlass.Float8E4M3FN, runtime.sentinel),
            runtime.w2_dummy,
            _gptr(cutlass.Float8E4M3FN, runtime.sentinel),
            _gptr(cutlass.Uint8, runtime.w13_scale_mx),
            _gptr(cutlass.Uint8, runtime.w2_scale_mx),
            _gptr(cutlass.Uint8, runtime.sentinel),
            _gptr(cutlass.Uint8, runtime.sentinel),
            _gptr(cutlass.Uint32, runtime.w13_stream),
            _gptr(cutlass.Uint32, runtime.w13_sfb),
            _gptr(cutlass.Uint32, runtime.w2_stream),
            _gptr(cutlass.Uint32, runtime.w2_sfb),
            buffers["row_counts"],
            buffers["expert_write_rows"],
            buffers["expert_tile_base"],
            runtime.ones,
            runtime.ones,
            runtime.ones,
            runtime.ones,
            _gptr(cutlass.Float32, strip_route_view),
            _gptr(cutlass.Int32, buffers["token_map"], 4),
            _gptr(cutlass.Float32, buffers["token_weights"], 4),
            m,
            routed,
            routed,
            layout.region("token_map").shape[0],
            layout.region("task_ready").shape[0],
            layout.region("tile_write_count").shape[0],
            launch_mac,
            0,
            int(mode_flags),
            int(arg_a),
            int(arg_b),
            current_cuda_stream(),
            _gptr(cutlass.Uint8, runtime.zero_lut),
            _gptr(cutlass.Float16, runtime.scale_component_packed),
            expert_rate_ptr=_gptr(cutlass.Int32, runtime.expert_rate, 4),
            w13_expert_base_ptr=_gptr(
                cutlass.Int64, runtime.w13_expert_base_upload, 8
            ),
            w2_expert_base_ptr=_gptr(cutlass.Int64, runtime.w2_expert_base, 8),
            final_output_ptr=_gptr(cutlass.BFloat16, packed_a),
        )

    fc1_flags = (
        P8_MODE_SKIP_REDUCER
        | (P8_MODE_SKIP_INPUT_PREP if prepacked_input else 0)
        | P8_MODE_FC1_ONLY
    )
    _invoke(fc1_flags, 0, 0)

    def _launch_strip(strip_idx: int) -> None:
        _invoke(
            P8_MODE_SKIP_REDUCER | P8_MODE_FC2_STRIP,
            int(strip_idx),
            int(tiles_per_strip),
        )

    return _launch_strip, strip_route_view


def _launch_p8_routed_with_mode_flags(
    runtime: Any,
    topk_weights: Any,
    topk_ids: Any,
    *,
    scratch: Any,
    x: Any | None,
    config: Any | None,
    reserve_sms: int,
    prepacked_input: bool,
    extra_mode_flags: int,
) -> tuple[Any, bool]:
    """Invoke ``P8NativeTPMoE`` routed FC1+FC2 with extra runtime ``mode_flags`` (e.g. ``RP2_HIST``)."""
    if not hasattr(runtime, "_compile") or not hasattr(runtime, "_workspace"):
        return runtime.run_routed_fc1_fc2(
            topk_weights,
            topk_ids,
            scratch=scratch,
            x=x,
            config=config,
            reserve_sms=reserve_sms,
            prepacked_input=prepacked_input,
        )
    (
        cutlass,
        p8_scratch_layout_for,
        select_arm,
        _gptr,
        INTERMEDIATE,
        ROUTE_OUTPUT,
        p8_clear_spans,
        resolve_grid_cap,
        current_cuda_stream,
        effective_cooperative_sms,
        get_visible_sm_count,
    ) = _import_b12x_p8_internals()
    m = int(topk_ids.shape[0])
    spec = runtime.launch_spec(config)
    materialized, small_m = select_arm(spec, m)
    arm = runtime._compile(spec, materialized, small_m=small_m, expected_m=m)
    layout = p8_scratch_layout_for(spec, m)
    arena = runtime._workspace(scratch, layout)
    buffers = {name: layout.view(arena, name) for name in layout.names()}
    packed_a = buffers["packed_a"]
    scale_flat = buffers["scale_flat"]
    kernel_output = buffers[ROUTE_OUTPUT]
    if m == 0:
        return kernel_output, bool(arm.fp16_route_output)
    is_rp2, is_m16_1plane, is_m64_prefill = runtime._arm_capabilities(
        small_m=small_m, materialized=materialized, tile_m=arm.tile_m
    )
    skip_all_clear = bool(
        (runtime.rp2_skip_input_clear and is_rp2)
        or (not runtime.debug_capture and (is_m16_1plane or is_m64_prefill))
    )
    if not skip_all_clear:
        clear_start = layout.region(INTERMEDIATE).offset if prepacked_input else 0
        for offset, nbytes in p8_clear_spans(
            layout, start=clear_start, skip=(ROUTE_OUTPUT,)
        ):
            arena.narrow(0, offset, nbytes).zero_()
    effective_sms = effective_cooperative_sms(
        runtime.device,
        reserve_sms,
        available_sms=get_visible_sm_count(runtime.device),
    )
    config_mac = 0 if config is None else config.mac
    if (is_m16_1plane or is_m64_prefill) and runtime.mac_override is None and not config_mac:
        launch_mac = effective_sms
    else:
        launch_mac = resolve_grid_cap(
            m,
            arm=arm.mac,
            config=config_mac,
            policy=runtime.grid_policy,
            pin=runtime.mac_override,
            max_clusters=effective_sms,
        )
    mode_flags = (
        P8_MODE_SKIP_REDUCER
        | (P8_MODE_SKIP_INPUT_PREP if prepacked_input else 0)
        | (int(extra_mode_flags) if is_rp2 else 0)
    )
    x_in = packed_a if x is None else x
    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1)
    arm.compiled(
        _gptr(cutlass.BFloat16, x_in),
        _gptr(cutlass.Int32, flat_ids, 4),
        _gptr(cutlass.Float32, flat_weights, 4),
        _gptr(cutlass.Float4E2M1FN, packed_a),
        _gptr(cutlass.Float8E4M3FN, scale_flat),
        _gptr(cutlass.Uint8, packed_a),
        _gptr(cutlass.Uint8, scale_flat),
        _gptr(cutlass.Uint32, buffers[INTERMEDIATE]),
        buffers["barrier_count"],
        buffers["barrier_epoch"],
        buffers["pair_head"],
        buffers["producers_done"],
        buffers["all_published"],
        buffers["task_head"],
        buffers["task_tail"],
        _gptr(cutlass.Int32, buffers["task_ready"], 4),
        _gptr(cutlass.Int32, buffers["task_expert"], 4),
        _gptr(cutlass.Int32, buffers["task_m_tile"], 4),
        _gptr(cutlass.Int32, buffers["task_slice_begin"], 4),
        _gptr(cutlass.Int32, buffers["task_slice_count"], 4),
        _gptr(cutlass.Int32, buffers["task_valid_rows"], 4),
        _gptr(cutlass.Int32, buffers["tile_write_count"], 4),
        runtime.w13_dummy,
        _gptr(cutlass.Float8E4M3FN, runtime.sentinel),
        runtime.w2_dummy,
        _gptr(cutlass.Float8E4M3FN, runtime.sentinel),
        _gptr(cutlass.Uint8, runtime.w13_scale_mx),
        _gptr(cutlass.Uint8, runtime.w2_scale_mx),
        _gptr(cutlass.Uint8, runtime.sentinel),
        _gptr(cutlass.Uint8, runtime.sentinel),
        _gptr(cutlass.Uint32, runtime.w13_stream),
        _gptr(cutlass.Uint32, runtime.w13_sfb),
        _gptr(cutlass.Uint32, runtime.w2_stream),
        _gptr(cutlass.Uint32, runtime.w2_sfb),
        buffers["row_counts"],
        buffers["expert_write_rows"],
        buffers["expert_tile_base"],
        runtime.ones,
        runtime.ones,
        runtime.ones,
        runtime.ones,
        _gptr(cutlass.Float32, kernel_output),
        _gptr(cutlass.Int32, buffers["token_map"], 4),
        _gptr(cutlass.Float32, buffers["token_weights"], 4),
        m,
        m * runtime.topk,
        m * runtime.topk,
        layout.region("token_map").shape[0],
        layout.region("task_ready").shape[0],
        layout.region("tile_write_count").shape[0],
        launch_mac,
        0,
        int(mode_flags),
        0,
        0,
        current_cuda_stream(),
        _gptr(cutlass.Uint8, runtime.zero_lut),
        _gptr(cutlass.Float16, runtime.scale_component_packed),
        expert_rate_ptr=_gptr(cutlass.Int32, runtime.expert_rate, 4),
        w13_expert_base_ptr=_gptr(cutlass.Int64, runtime.w13_expert_base_upload, 8),
        w2_expert_base_ptr=_gptr(cutlass.Int64, runtime.w2_expert_base, 8),
        final_output_ptr=_gptr(cutlass.BFloat16, packed_a),
    )
    return kernel_output, bool(arm.fp16_route_output)


def _launch_p8_full_with_mode_flags(
    runtime: Any,
    x: Any,
    topk_weights: Any,
    topk_ids: Any,
    out: Any,
    *,
    scratch: Any,
    config: Any | None,
    reserve_sms: int,
    skip_zero_scatter: bool,
    extra_mode_flags: int,
) -> Any:
    """Invoke ``P8NativeTPMoE`` full path with extra runtime ``mode_flags`` (e.g. ``RP2_HIST``)."""
    (
        cutlass,
        p8_scratch_layout_for,
        select_arm,
        _gptr,
        INTERMEDIATE,
        ROUTE_OUTPUT,
        p8_clear_spans,
        resolve_grid_cap,
        current_cuda_stream,
        effective_cooperative_sms,
        get_visible_sm_count,
    ) = _import_b12x_p8_internals()
    m = int(x.shape[0])
    if m == 0 or (runtime.prefill_chunk_tokens and m > runtime.prefill_chunk_tokens):
        return runtime(
            x,
            topk_weights,
            topk_ids,
            out,
            scratch=scratch,
            config=config,
            reserve_sms=reserve_sms,
            skip_zero_scatter=skip_zero_scatter,
        )
    spec = runtime.launch_spec(config)
    materialized, small_m = select_arm(spec, m)
    arm = runtime._compile(spec, materialized, small_m=small_m, expected_m=m)
    is_rp2, _, _ = runtime._arm_capabilities(
        small_m=small_m, materialized=materialized, tile_m=arm.tile_m
    )
    if not is_rp2:
        return runtime(
            x,
            topk_weights,
            topk_ids,
            out,
            scratch=scratch,
            config=config,
            reserve_sms=reserve_sms,
            skip_zero_scatter=skip_zero_scatter,
        )
    layout = p8_scratch_layout_for(spec, m)
    arena = runtime._workspace(scratch, layout)
    if not runtime.rp2_skip_input_clear:
        clear_start = layout.region(INTERMEDIATE).offset
        for offset, nbytes in p8_clear_spans(
            layout,
            start=clear_start,
            skip=(ROUTE_OUTPUT,) if runtime.deterministic_output else (),
        ):
            arena.narrow(0, offset, nbytes).zero_()
    buffers = {name: layout.view(arena, name) for name in layout.names()}
    kernel_output = buffers[ROUTE_OUTPUT] if runtime.deterministic_output else out
    effective_sms = effective_cooperative_sms(
        runtime.device,
        reserve_sms,
        available_sms=get_visible_sm_count(runtime.device),
    )
    config_mac = 0 if config is None else config.mac
    launch_mac = resolve_grid_cap(
        m,
        arm=arm.mac,
        config=config_mac,
        policy=runtime.grid_policy,
        pin=runtime.mac_override,
        max_clusters=effective_sms,
    )
    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1)
    mode_flags = int(bool(skip_zero_scatter)) | int(extra_mode_flags)
    arm.compiled(
        _gptr(cutlass.BFloat16, x),
        _gptr(cutlass.Int32, flat_ids, 4),
        _gptr(cutlass.Float32, flat_weights, 4),
        _gptr(cutlass.Float4E2M1FN, buffers["packed_a"]),
        _gptr(cutlass.Float8E4M3FN, buffers["scale_flat"]),
        _gptr(cutlass.Uint8, buffers["packed_a"]),
        _gptr(cutlass.Uint8, buffers["scale_flat"]),
        _gptr(cutlass.Uint32, buffers[INTERMEDIATE]),
        buffers["barrier_count"],
        buffers["barrier_epoch"],
        buffers["pair_head"],
        buffers["producers_done"],
        buffers["all_published"],
        buffers["task_head"],
        buffers["task_tail"],
        _gptr(cutlass.Int32, buffers["task_ready"], 4),
        _gptr(cutlass.Int32, buffers["task_expert"], 4),
        _gptr(cutlass.Int32, buffers["task_m_tile"], 4),
        _gptr(cutlass.Int32, buffers["task_slice_begin"], 4),
        _gptr(cutlass.Int32, buffers["task_slice_count"], 4),
        _gptr(cutlass.Int32, buffers["task_valid_rows"], 4),
        _gptr(cutlass.Int32, buffers["tile_write_count"], 4),
        runtime.w13_dummy,
        _gptr(cutlass.Float8E4M3FN, runtime.sentinel),
        runtime.w2_dummy,
        _gptr(cutlass.Float8E4M3FN, runtime.sentinel),
        _gptr(cutlass.Uint8, runtime.w13_scale_mx),
        _gptr(cutlass.Uint8, runtime.w2_scale_mx),
        _gptr(cutlass.Uint8, runtime.sentinel),
        _gptr(cutlass.Uint8, runtime.sentinel),
        _gptr(cutlass.Uint32, runtime.w13_stream),
        _gptr(cutlass.Uint32, runtime.w13_sfb),
        _gptr(cutlass.Uint32, runtime.w2_stream),
        _gptr(cutlass.Uint32, runtime.w2_sfb),
        buffers["row_counts"],
        buffers["expert_write_rows"],
        buffers["expert_tile_base"],
        runtime.ones,
        runtime.ones,
        runtime.ones,
        runtime.ones,
        _gptr(
            cutlass.Float32 if runtime.full_coupled else cutlass.BFloat16,
            kernel_output,
        ),
        _gptr(cutlass.Int32, buffers["token_map"], 4),
        _gptr(cutlass.Float32, buffers["token_weights"], 4),
        m,
        m * runtime.topk,
        m * runtime.topk if runtime.deterministic_output else m,
        layout.region("token_map").shape[0],
        layout.region("task_ready").shape[0],
        layout.region("tile_write_count").shape[0],
        launch_mac,
        0,
        int(mode_flags),
        0,
        0,
        current_cuda_stream(),
        _gptr(cutlass.Uint8, runtime.zero_lut),
        _gptr(cutlass.Float16, runtime.scale_component_packed),
        expert_rate_ptr=_gptr(cutlass.Int32, runtime.expert_rate, 4),
        w13_expert_base_ptr=_gptr(cutlass.Int64, runtime.w13_expert_base_upload, 8),
        w2_expert_base_ptr=_gptr(cutlass.Int64, runtime.w2_expert_base, 8),
        final_output_ptr=_gptr(cutlass.BFloat16, out),
    )
    if runtime.deterministic_output and not arm.fp16_route_output:
        reducer = runtime._compile_full_coupled_reducer(
            accumulate_output=bool(skip_zero_scatter)
        )
        reducer(
            _gptr(cutlass.Float32, kernel_output),
            _gptr(cutlass.Float32, flat_weights, 4),
            _gptr(cutlass.Int32, flat_ids, 4),
            _gptr(cutlass.BFloat16, out),
            m,
            current_cuda_stream(),
        )
    return out
