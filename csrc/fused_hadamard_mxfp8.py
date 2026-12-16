# SPDX-License-Identifier: Apache-2.0
"""Zero-copy Python ctypes / PyTorch CUDA wrapper for libfused_hadamard_mxfp8.so.

Exposes the custom sm_121a CUDA kernels from csrc/fused_hadamard_mxfp8.cu:
  - fused_hadamard128_mxfp8:      BF16 [M, K] -> optional suh -> H128 -> MXFP8
  - fused_hadamard512_mxfp8:      BF16 [M, K] -> optional suh -> H512 -> MXFP8
  - fused_swiglu_hadamard128_mxfp8: BF16 [M, 2*I] -> SwiGLU(±10)*rw -> H128 -> MXFP8
  - fused_p8_swiglu_h128_mxfp8:   BF16 [M, 2*I] -> P8 coupled scales + SwiGLU(±10)*rw -> H128 -> MXFP8

FULL CUDA Graph capture safe:
  - Automatically passes ``torch.cuda.current_stream(device).cuda_stream`` when
    ``stream`` is omitted (zero host synchronization).
  - Use ``FusedHadamardMxfp8Workspace`` (or preallocated ``out_fp8`` / ``out_sf``)
    during graph capture so pointers stay static with zero runtime allocations.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

SF_LAYOUT_ROW_MAJOR = 0  # [M, K // 32] uint8 UE8M0
SF_LAYOUT_SFATOM = 1     # [ceil_div(M, 128), K // 128, 512] uint8 Blackwell 128x4 SfAtom


def sf_buffer_shape(m: int, k: int, sf_layout: int = SF_LAYOUT_ROW_MAJOR) -> tuple[int, ...]:
    """Return exact uint8 scale-factor tensor shape for (M, K) and sf_layout."""
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"K={k} must be a positive multiple of 128")
    if sf_layout == SF_LAYOUT_ROW_MAJOR:
        return (m, k // 32)
    if sf_layout == SF_LAYOUT_SFATOM:
        m_tiles = (m + 127) // 128
        return (m_tiles, k // 128, 512)
    raise ValueError(f"Unsupported sf_layout={sf_layout}; expected 0 (ROW_MAJOR) or 1 (SFATOM)")


def _find_library(lib_path: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_p = os.environ.get("DS41_FUSED_HADAMARD_LIB")
    if env_p:
        candidates.append(Path(env_p))
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "build" / "libfused_hadamard_mxfp8.so",
        here / "libfused_hadamard_mxfp8.so",
        Path("/usr/local/lib/libfused_hadamard_mxfp8.so"),
    ])
    for p in candidates:
        if p.is_file():
            return p
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"libfused_hadamard_mxfp8.so not found (searched: {searched}). "
        "Build on CUDA sm_121a with: make -C csrc libfused_hadamard_mxfp8.so"
    )


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def load_library(lib_path: str | Path | None = None) -> ctypes.CDLL:
    resolved = _find_library(lib_path).resolve()
    if resolved in _LIB_CACHE:
        return _LIB_CACHE[resolved]

    lib = ctypes.CDLL(str(resolved))

    lib.ds41_fused_hadamard128_mxfp8.argtypes = [
        ctypes.c_void_p,  # x_bf16
        ctypes.c_void_p,  # suh_fp32
        ctypes.c_void_p,  # expert_ids
        ctypes.c_void_p,  # row_order
        ctypes.c_void_p,  # out_fp8
        ctypes.c_void_p,  # out_sf_ue8m0
        ctypes.c_uint32,  # M
        ctypes.c_uint32,  # K
        ctypes.c_float,   # clamp_min
        ctypes.c_int,     # sf_layout
        ctypes.c_void_p,  # cuda_stream
    ]
    lib.ds41_fused_hadamard128_mxfp8.restype = ctypes.c_int

    lib.ds41_fused_hadamard512_mxfp8.argtypes = [
        ctypes.c_void_p,  # x_bf16
        ctypes.c_void_p,  # suh_fp32
        ctypes.c_void_p,  # suh_fp16
        ctypes.c_void_p,  # expert_ids
        ctypes.c_void_p,  # row_order
        ctypes.c_void_p,  # out_fp8
        ctypes.c_void_p,  # out_sf_ue8m0
        ctypes.c_uint32,  # M
        ctypes.c_uint32,  # K
        ctypes.c_float,   # clamp_min
        ctypes.c_int,     # sf_layout
        ctypes.c_void_p,  # cuda_stream
    ]
    lib.ds41_fused_hadamard512_mxfp8.restype = ctypes.c_int

    lib.ds41_fused_swiglu_hadamard128_mxfp8.argtypes = [
        ctypes.c_void_p,  # gate_up_bf16
        ctypes.c_void_p,  # route_weights
        ctypes.c_void_p,  # suh_fp32
        ctypes.c_void_p,  # expert_ids
        ctypes.c_void_p,  # row_order
        ctypes.c_void_p,  # out_fp8
        ctypes.c_void_p,  # out_sf_ue8m0
        ctypes.c_uint32,  # M
        ctypes.c_uint32,  # I
        ctypes.c_float,   # swiglu_limit
        ctypes.c_float,   # clamp_min
        ctypes.c_int,     # round_swiglu_bf16
        ctypes.c_int,     # sf_layout
        ctypes.c_void_p,  # cuda_stream
    ]
    lib.ds41_fused_swiglu_hadamard128_mxfp8.restype = ctypes.c_int

    lib.ds41_fused_p8_swiglu_h128_mxfp8.argtypes = [
        ctypes.c_void_p,  # gate_up_bf16
        ctypes.c_void_p,  # route_weights
        ctypes.c_void_p,  # inter_scales_fp16
        ctypes.c_void_p,  # expert_ids
        ctypes.c_void_p,  # row_order
        ctypes.c_void_p,  # out_fp8
        ctypes.c_void_p,  # out_sf_ue8m0
        ctypes.c_uint32,  # M
        ctypes.c_uint32,  # I
        ctypes.c_float,   # swiglu_limit
        ctypes.c_float,   # clamp_min
        ctypes.c_int,     # round_swiglu_bf16
        ctypes.c_int,     # sf_layout
        ctypes.c_void_p,  # cuda_stream
    ]
    lib.ds41_fused_p8_swiglu_h128_mxfp8.restype = ctypes.c_int

    lib.ds41_unfused_mxfp8_cast.argtypes = [
        ctypes.c_void_p,  # x_bf16
        ctypes.c_void_p,  # out_fp8
        ctypes.c_void_p,  # out_sf_ue8m0
        ctypes.c_uint32,  # M
        ctypes.c_uint32,  # K
        ctypes.c_float,   # clamp_min
        ctypes.c_int,     # sf_layout
        ctypes.c_void_p,  # cuda_stream
    ]
    lib.ds41_unfused_mxfp8_cast.restype = ctypes.c_int

    lib.ds41_mxfp8_dequant_bf16.argtypes = [
        ctypes.c_void_p,  # values_fp8
        ctypes.c_void_p,  # scales_ue8m0
        ctypes.c_void_p,  # out_bf16
        ctypes.c_uint32,  # M
        ctypes.c_uint32,  # K
        ctypes.c_uint32,  # values_stride
        ctypes.c_uint32,  # scales_stride
        ctypes.c_void_p,  # cuda_stream
    ]
    lib.ds41_mxfp8_dequant_bf16.restype = ctypes.c_int

    _LIB_CACHE[resolved] = lib
    return lib


def is_available(lib_path: str | Path | None = None) -> bool:
    """Return True if libfused_hadamard_mxfp8.so is built and loadable."""
    try:
        load_library(lib_path)
        return True
    except Exception:
        return False


def _resolve_stream_ptr(device: Any, stream: Any | None) -> int:
    if stream is None:
        import torch

        return int(torch.cuda.current_stream(device).cuda_stream)
    if isinstance(stream, int):
        return stream
    if hasattr(stream, "cuda_stream"):
        return int(stream.cuda_stream)
    raise TypeError(f"Unsupported CUDA stream object: {type(stream)!r}")


def _ptr_opt(t: Any | None, *, expected_dtype: Any | None = None, name: str = "tensor") -> int:
    if t is None:
        return 0
    if not t.is_cuda:
        raise ValueError(f"{name} must be on a CUDA device")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if expected_dtype is not None and t.dtype != expected_dtype:
        raise ValueError(f"{name} must have dtype {expected_dtype}, got {t.dtype}")
    return int(t.data_ptr())


def _ensure_outputs(
    m: int,
    k: int,
    device: Any,
    sf_layout: int,
    out_fp8: Any | None,
    out_sf: Any | None,
) -> tuple[Any, Any]:
    import torch

    fp8_dtype = getattr(torch, "float8_e4m3fn", torch.uint8)
    sf_shape = sf_buffer_shape(m, k, sf_layout)
    if out_fp8 is None:
        out_fp8 = torch.empty((m, k), dtype=fp8_dtype, device=device)
    elif tuple(out_fp8.shape) != (m, k) or not out_fp8.is_contiguous() or not out_fp8.is_cuda:
        raise ValueError(f"out_fp8 must be contiguous CUDA ({m}, {k}), got {tuple(out_fp8.shape)}")

    if out_sf is None:
        out_sf = torch.empty(sf_shape, dtype=torch.uint8, device=device)
    elif tuple(out_sf.shape) != sf_shape or not out_sf.is_contiguous() or not out_sf.is_cuda:
        raise ValueError(f"out_sf must be contiguous CUDA {sf_shape}, got {tuple(out_sf.shape)}")
    return out_fp8, out_sf


class FusedHadamardMxfp8Workspace:
    """Preallocated static CUDA buffers for FULL CUDA Graph capture with zero allocations."""

    def __init__(
        self,
        max_rows: int,
        width: int,
        device: Any,
        *,
        sf_layout: int = SF_LAYOUT_ROW_MAJOR,
    ) -> None:
        import torch

        fp8_dtype = getattr(torch, "float8_e4m3fn", torch.uint8)
        self.max_rows = int(max_rows)
        self.width = int(width)
        self.sf_layout = int(sf_layout)
        self.device = device
        self.fp8 = torch.empty((self.max_rows, self.width), dtype=fp8_dtype, device=device)
        self.sf = torch.empty(sf_buffer_shape(self.max_rows, self.width, self.sf_layout), dtype=torch.uint8, device=device)

    def views(self, m: int) -> tuple[Any, Any]:
        if m > self.max_rows:
            raise ValueError(f"Requested M={m} exceeds workspace max_rows={self.max_rows}")
        if self.sf_layout == SF_LAYOUT_ROW_MAJOR:
            return self.fp8[:m], self.sf[:m]
        m_tiles = (m + 127) // 128
        return self.fp8[:m], self.sf[:m_tiles]


def fused_hadamard128_mxfp8(
    x_bf16: Any,
    *,
    suh_fp32: Any | None = None,
    expert_ids: Any | None = None,
    row_order: Any | None = None,
    out_fp8: Any | None = None,
    out_sf: Any | None = None,
    clamp_min: float = 1e-4,
    sf_layout: int = SF_LAYOUT_ROW_MAJOR,
    stream: Any | None = None,
    lib_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Run sm_121a fused H128 + MXFP8 (E4M3 + UE8M0/32) quantization on CUDA stream."""
    import torch

    if x_bf16.ndim != 2 or x_bf16.dtype != torch.bfloat16 or not x_bf16.is_cuda or not x_bf16.is_contiguous():
        raise ValueError("x_bf16 must be a contiguous 2D CUDA bfloat16 tensor [M, K]")
    m, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    if k % 128 != 0:
        raise ValueError(f"K={k} must be divisible by 128 for H128")
    out_fp8, out_sf = _ensure_outputs(m, k, x_bf16.device, sf_layout, out_fp8, out_sf)
    if m == 0:
        return out_fp8, out_sf

    lib = load_library(lib_path)
    rc = lib.ds41_fused_hadamard128_mxfp8(
        ctypes.c_void_p(int(x_bf16.data_ptr())),
        ctypes.c_void_p(_ptr_opt(suh_fp32, expected_dtype=torch.float32, name="suh_fp32")),
        ctypes.c_void_p(_ptr_opt(expert_ids, expected_dtype=torch.int32, name="expert_ids")),
        ctypes.c_void_p(_ptr_opt(row_order, expected_dtype=torch.int32, name="row_order")),
        ctypes.c_void_p(int(out_fp8.data_ptr())),
        ctypes.c_void_p(int(out_sf.data_ptr())),
        m,
        k,
        float(clamp_min),
        int(sf_layout),
        ctypes.c_void_p(_resolve_stream_ptr(x_bf16.device, stream)),
    )
    if rc != 0:
        raise RuntimeError(f"ds41_fused_hadamard128_mxfp8 failed with CUDA/error code {rc}")
    return out_fp8, out_sf


def fused_hadamard512_mxfp8(
    x_bf16: Any,
    *,
    suh_fp32: Any | None = None,
    suh_fp16: Any | None = None,
    expert_ids: Any | None = None,
    row_order: Any | None = None,
    out_fp8: Any | None = None,
    out_sf: Any | None = None,
    clamp_min: float = 1e-4,
    sf_layout: int = SF_LAYOUT_ROW_MAJOR,
    stream: Any | None = None,
    lib_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Run sm_121a fused H512 + MXFP8 (E4M3 + UE8M0/32) quantization (b12x P8 outer transform)."""
    import torch

    if x_bf16.ndim != 2 or x_bf16.dtype != torch.bfloat16 or not x_bf16.is_cuda or not x_bf16.is_contiguous():
        raise ValueError("x_bf16 must be a contiguous 2D CUDA bfloat16 tensor [M, K]")
    if suh_fp32 is not None and suh_fp16 is not None:
        raise ValueError("Specify at most one of suh_fp32 or suh_fp16")
    m, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    if k % 512 != 0:
        raise ValueError(f"K={k} must be divisible by 512 for H512")
    out_fp8, out_sf = _ensure_outputs(m, k, x_bf16.device, sf_layout, out_fp8, out_sf)
    if m == 0:
        return out_fp8, out_sf

    lib = load_library(lib_path)
    rc = lib.ds41_fused_hadamard512_mxfp8(
        ctypes.c_void_p(int(x_bf16.data_ptr())),
        ctypes.c_void_p(_ptr_opt(suh_fp32, expected_dtype=torch.float32, name="suh_fp32")),
        ctypes.c_void_p(_ptr_opt(suh_fp16, expected_dtype=torch.float16, name="suh_fp16")),
        ctypes.c_void_p(_ptr_opt(expert_ids, expected_dtype=torch.int32, name="expert_ids")),
        ctypes.c_void_p(_ptr_opt(row_order, expected_dtype=torch.int32, name="row_order")),
        ctypes.c_void_p(int(out_fp8.data_ptr())),
        ctypes.c_void_p(int(out_sf.data_ptr())),
        m,
        k,
        float(clamp_min),
        int(sf_layout),
        ctypes.c_void_p(_resolve_stream_ptr(x_bf16.device, stream)),
    )
    if rc != 0:
        raise RuntimeError(f"ds41_fused_hadamard512_mxfp8 failed with CUDA/error code {rc}")
    return out_fp8, out_sf


def fused_swiglu_hadamard128_mxfp8(
    gate_up_bf16: Any,
    *,
    route_weights: Any | None = None,
    suh_fp32: Any | None = None,
    expert_ids: Any | None = None,
    row_order: Any | None = None,
    out_fp8: Any | None = None,
    out_sf: Any | None = None,
    swiglu_limit: float = 10.0,
    clamp_min: float = 1e-4,
    round_swiglu_bf16: bool = True,
    sf_layout: int = SF_LAYOUT_ROW_MAJOR,
    stream: Any | None = None,
    lib_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Run sm_121a fused SwiGLU(±10) * route_weight -> H128 -> MXFP8."""
    import torch

    if (
        gate_up_bf16.ndim != 2
        or gate_up_bf16.dtype != torch.bfloat16
        or not gate_up_bf16.is_cuda
        or not gate_up_bf16.is_contiguous()
    ):
        raise ValueError("gate_up_bf16 must be a contiguous 2D CUDA bfloat16 tensor [M, 2*I]")
    m, two_i = int(gate_up_bf16.shape[0]), int(gate_up_bf16.shape[1])
    if two_i % 256 != 0:
        raise ValueError(f"2*I={two_i} must give I divisible by 128")
    inter = two_i // 2
    out_fp8, out_sf = _ensure_outputs(m, inter, gate_up_bf16.device, sf_layout, out_fp8, out_sf)
    if m == 0:
        return out_fp8, out_sf

    lib = load_library(lib_path)
    rc = lib.ds41_fused_swiglu_hadamard128_mxfp8(
        ctypes.c_void_p(int(gate_up_bf16.data_ptr())),
        ctypes.c_void_p(_ptr_opt(route_weights, expected_dtype=torch.float32, name="route_weights")),
        ctypes.c_void_p(_ptr_opt(suh_fp32, expected_dtype=torch.float32, name="suh_fp32")),
        ctypes.c_void_p(_ptr_opt(expert_ids, expected_dtype=torch.int32, name="expert_ids")),
        ctypes.c_void_p(_ptr_opt(row_order, expected_dtype=torch.int32, name="row_order")),
        ctypes.c_void_p(int(out_fp8.data_ptr())),
        ctypes.c_void_p(int(out_sf.data_ptr())),
        m,
        inter,
        float(swiglu_limit),
        float(clamp_min),
        1 if round_swiglu_bf16 else 0,
        int(sf_layout),
        ctypes.c_void_p(_resolve_stream_ptr(gate_up_bf16.device, stream)),
    )
    if rc != 0:
        raise RuntimeError(f"ds41_fused_swiglu_hadamard128_mxfp8 failed with CUDA/error code {rc}")
    return out_fp8, out_sf


def fused_p8_swiglu_h128_mxfp8(
    gate_up_bf16: Any,
    inter_scales_fp16: Any,
    expert_ids: Any,
    *,
    route_weights: Any | None = None,
    row_order: Any | None = None,
    out_fp8: Any | None = None,
    out_sf: Any | None = None,
    swiglu_limit: float = 10.0,
    clamp_min: float = 1e-4,
    round_swiglu_bf16: bool = True,
    sf_layout: int = SF_LAYOUT_ROW_MAJOR,
    stream: Any | None = None,
    lib_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Run sm_121a fused P8 coupled-sandwich SwiGLU(±10)*rw -> H128 -> MXFP8."""
    import torch

    if (
        gate_up_bf16.ndim != 2
        or gate_up_bf16.dtype != torch.bfloat16
        or not gate_up_bf16.is_cuda
        or not gate_up_bf16.is_contiguous()
    ):
        raise ValueError("gate_up_bf16 must be a contiguous 2D CUDA bfloat16 tensor [M, 2*I]")
    m, two_i = int(gate_up_bf16.shape[0]), int(gate_up_bf16.shape[1])
    if two_i % 256 != 0:
        raise ValueError(f"2*I={two_i} must give I divisible by 128")
    inter = two_i // 2
    out_fp8, out_sf = _ensure_outputs(m, inter, gate_up_bf16.device, sf_layout, out_fp8, out_sf)
    if m == 0:
        return out_fp8, out_sf

    lib = load_library(lib_path)
    rc = lib.ds41_fused_p8_swiglu_h128_mxfp8(
        ctypes.c_void_p(int(gate_up_bf16.data_ptr())),
        ctypes.c_void_p(_ptr_opt(route_weights, expected_dtype=torch.float32, name="route_weights")),
        ctypes.c_void_p(_ptr_opt(inter_scales_fp16, expected_dtype=torch.float16, name="inter_scales_fp16")),
        ctypes.c_void_p(_ptr_opt(expert_ids, expected_dtype=torch.int32, name="expert_ids")),
        ctypes.c_void_p(_ptr_opt(row_order, expected_dtype=torch.int32, name="row_order")),
        ctypes.c_void_p(int(out_fp8.data_ptr())),
        ctypes.c_void_p(int(out_sf.data_ptr())),
        m,
        inter,
        float(swiglu_limit),
        float(clamp_min),
        1 if round_swiglu_bf16 else 0,
        int(sf_layout),
        ctypes.c_void_p(_resolve_stream_ptr(gate_up_bf16.device, stream)),
    )
    if rc != 0:
        raise RuntimeError(f"ds41_fused_p8_swiglu_h128_mxfp8 failed with CUDA/error code {rc}")
    return out_fp8, out_sf


def mxfp8_quant_bf16(
    x_bf16: Any,
    *,
    out_fp8: Any | None = None,
    out_sf: Any | None = None,
    clamp_min: float = 1e-4,
    sf_layout: int = SF_LAYOUT_ROW_MAJOR,
    stream: Any | None = None,
    lib_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Run sm_121a single-pass BF16 [M, K] -> MXFP8 (E4M3 + UE8M0/32) cast."""
    import torch

    if x_bf16.ndim != 2 or x_bf16.dtype != torch.bfloat16 or not x_bf16.is_cuda or not x_bf16.is_contiguous():
        raise ValueError("x_bf16 must be a contiguous 2D CUDA bfloat16 tensor [M, K]")
    m, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    if k % 128 != 0:
        raise ValueError(f"K={k} must be divisible by 128")
    out_fp8, out_sf = _ensure_outputs(m, k, x_bf16.device, sf_layout, out_fp8, out_sf)
    if m == 0:
        return out_fp8, out_sf

    lib = load_library(lib_path)
    rc = lib.ds41_unfused_mxfp8_cast(
        ctypes.c_void_p(int(x_bf16.data_ptr())),
        ctypes.c_void_p(int(out_fp8.data_ptr())),
        ctypes.c_void_p(int(out_sf.data_ptr())),
        m,
        k,
        float(clamp_min),
        int(sf_layout),
        ctypes.c_void_p(_resolve_stream_ptr(x_bf16.device, stream)),
    )
    if rc != 0:
        raise RuntimeError(f"ds41_unfused_mxfp8_cast failed with CUDA/error code {rc}")
    return out_fp8, out_sf


def mxfp8_dequant_bf16(
    values_fp8: Any,
    scales_ue8m0: Any,
    *,
    m: int | None = None,
    k: int | None = None,
    out_bf16: Any | None = None,
    stream: Any | None = None,
    lib_path: str | Path | None = None,
) -> Any:
    """Single-pass sm_121a MXFP8 (E4M3 + UE8M0/32) -> BF16 dequantizer.

    Replaces the 4-launch, 80 MiB-allocating PyTorch eager dequant in SP prefill
    (2.31x less LPDDR5X traffic, zero transient allocations when ``out_bf16`` is
    preallocated, bit-exact to ``vals.to(bf16) * ((scales.to(int16) << 7).view(bf16))``).
    Accepts padded/strided ``MXFP8Rows`` (e.g. ``scales`` padded to 4-byte words).
    """
    import torch

    if values_fp8.ndim != 2 or scales_ue8m0.ndim != 2:
        raise ValueError("values_fp8 and scales_ue8m0 must be 2D CUDA tensors")
    if not values_fp8.is_cuda or not scales_ue8m0.is_cuda:
        raise ValueError("values_fp8 and scales_ue8m0 must be on CUDA")
    if values_fp8.element_size() != 1 or scales_ue8m0.element_size() != 1:
        raise ValueError(
            f"values_fp8 and scales_ue8m0 must be 1-byte dtypes (e4m3/uint8), "
            f"got {values_fp8.dtype} and {scales_ue8m0.dtype}"
        )
    if values_fp8.stride(1) != 1 or scales_ue8m0.stride(1) != 1:
        raise ValueError("values_fp8 and scales_ue8m0 must be row-major (stride(-1) == 1)")
    if (int(values_fp8.data_ptr()) & 15) != 0:
        raise ValueError("values_fp8 base pointer must be 16-byte aligned")

    rows = int(values_fp8.shape[0]) if m is None else int(m)
    cols = int(values_fp8.shape[1]) if k is None else int(k)
    if cols % 32 != 0:
        raise ValueError(f"K={cols} must be divisible by 32 for MXFP8 block-32 dequant")
    if rows > int(values_fp8.shape[0]) or rows > int(scales_ue8m0.shape[0]):
        raise ValueError(f"M={rows} exceeds input tensor rows")
    if cols > int(values_fp8.shape[1]) or (cols // 32) > int(scales_ue8m0.shape[1]):
        raise ValueError(f"K={cols} exceeds input tensor width")

    if out_bf16 is None:
        out_bf16 = torch.empty((rows, cols), dtype=torch.bfloat16, device=values_fp8.device)
    elif (
        tuple(out_bf16.shape) != (rows, cols)
        or out_bf16.dtype != torch.bfloat16
        or not out_bf16.is_contiguous()
        or not out_bf16.is_cuda
        or (int(out_bf16.data_ptr()) & 15) != 0
    ):
        raise ValueError(f"out_bf16 must be 16-byte-aligned contiguous CUDA bf16 ({rows}, {cols})")
    if rows == 0:
        return out_bf16

    v_stride = int(values_fp8.stride(0))
    s_stride = int(scales_ue8m0.stride(0))
    lib = load_library(lib_path)
    rc = lib.ds41_mxfp8_dequant_bf16(
        ctypes.c_void_p(int(values_fp8.data_ptr())),
        ctypes.c_void_p(int(scales_ue8m0.data_ptr())),
        ctypes.c_void_p(int(out_bf16.data_ptr())),
        rows,
        cols,
        v_stride,
        s_stride,
        ctypes.c_void_p(_resolve_stream_ptr(values_fp8.device, stream)),
    )
    if rc != 0:
        raise RuntimeError(f"ds41_mxfp8_dequant_bf16 failed with CUDA/error code {rc}")
    return out_bf16
