#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Production 2-Spark TrellisMX K=3 (procedural-NPK E4M3) quantizer for DeepSeek-V4.1-Flash-1214.

Produces 100% bit-exact `trellismx_tp2/` sidecars compatible with:
  - `local-inference-lab/flashinfer` (`b12x.moe.fused_moe.trellismx_p8`, `prepare_trellismx_experts`,
    `b12x.testing.reference.trellismx_moe.trellismx_moe_reference`)
  - `spark-ds41f` + `b12x TrellisMX P8` Hybrid MoE (`patches/spark_ds41_trellismx/`)
  - `NVIDIA/flare-local-inference` (`Hyperflare` `trellismx_tp2/` resharding & serving)

Key features:
  - Hybrid 3.14 bpw default (`--native-layers 0,1,20,39`: 36L TrellisMX K=3 + 4L lossless Native MXFP4,
    all Dense/Attn/Indexer/Shared/Head/ViT/MTP 100% native -> 109.83 GiB/node, +1.60 dB over 1017!).
  - Uniform 3.04 bpw max-KV option (`--native-layers ""` -> 106.59 GiB/node, ~9.5M KV tokens).
  - Compiled sm_121a `half2` tail-biting 16-bit Viterbi CUDA kernel (`csrc/trellismx_viterbi.cu`,
    ~71K tiles/s/GB10 -> ~3.7-4.5h total on 2x DGX Spark).
  - Exact `coupled-h512-h128-suh-svh-v1` orthogonal boundary transform + block-32 rotated-basis LDLQ
    Hessian quantization (`--hessian-mode ldlq|none`).
  - Zero GB10 page-cache bloat (`os.pread` + `fdatasync` + `POSIX_FADV_DONTNEED`), strict
    `model.safetensors.index.json` shard resolution (`1214` vision-shard-safe), atomic per-layer
    resume, and 2-Spark parallel layer sharding (`--worker-rank 0/1 --num-workers 2` or `--layers`).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

if os.environ.get("DS41_HESSIAN_LAZY_TORCH") == "1":
    torch = None  # type: ignore[assignment]
else:
    try:
        import torch
    except ImportError:  # Allow CPU-only --dry-run / CLI schedule checks without torch
        torch = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Exact b12x TrellisMX constants (pinned to local-inference-lab/flashinfer)
# ---------------------------------------------------------------------------
_P8_SQRT512_F32 = 22.627416610717773  # 0x41b504f3
_P8_SQRT128_F32 = 11.313708305358887  # 0x413504f3
_NPK_MULTIPLIER = 0xCBAC1FED
_NPK_MASK = 0x8FFF8FFF
_NPK_XOR = 0x3B603B60
_E4M3_MAX = 448.0

# Deterministic fail-closed P8 identity digests (pinned in sidecar metadata & manifest.json)
ENCODER_TRANSFORM_SHA256 = hashlib.sha256(
    b"normalized-h512-outer-h128-inner-sign-draw0-v1:coupled-h512-h128-suh-svh-v1"
).hexdigest()
SOURCE_DESIGN_SHA256 = hashlib.sha256(
    b"deepseek-v4.1-flash-1214:trellismx-k3:procedural-mcg-alpha2:e4m3:ue8m0-k32"
).hexdigest()

DEFAULT_NUM_LAYERS = 40
DEFAULT_NUM_EXPERTS = 384
DEFAULT_HIDDEN_SIZE = 5120
DEFAULT_GLOBAL_INTERMEDIATE = 2304
DEFAULT_TOP_K = 6
DEFAULT_NATIVE_LAYERS = (0, 1, 20, 39)
DEFAULT_NUM_MTP_LAYERS = 3
DEFAULT_MTP_NUM_EXPERTS = 128
DEFAULT_MTP_TOP_K = 3

# OCP E2M1FN nibble lookup table (index 0..15)
_E2M1_VALS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

# Diverse built-in calibration corpus (code + math + English + Chinese + agentic tool calls)
# used when generating realistic layer activations for Hessian calibration.
BUILTIN_CALIB_SAMPLES = (
    "def dijkstra(graph, src):\n    import heapq\n    dist = {src: 0}\n    pq = [(0, src)]\n"
    "    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]: continue\n"
    "        for v, w in graph[u]:\n            nd = d + w\n            if nd < dist.get(v, 1e18):\n"
    "                dist[v] = nd; heapq.heappush(pq, (nd, v))\n    return dist\n",
    "Theorem (Spectral Decomposition): Let A in R^{n x n} be real symmetric. Then there exists an "
    "orthogonal matrix Q such that A = Q Lambda Q^T where Lambda = diag(lambda_1, ..., lambda_n). "
    "Proof by induction on n: pick a unit eigenvector v_1 of A with eigenvalue lambda_1 and restrict to v_1^perp.",
    "请分析双机 NVIDIA DGX Spark (GB10, sm_121a) 在 200GbE RoCEv2 互联下部署 DeepSeek-V4.1-Flash-1214 的显存带宽与计算瓶颈，"
    "给出满足无损密集层与高并发批量解码的混合精度量化与调度方案。",
    "<｜DSML｜ calls><｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\">src/kernel.cu"
    "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>\nVerify tile alignment and SMEM bank conflicts.",
)


# ---------------------------------------------------------------------------
# POSIX page-cache hygiene (critical on GB10 128 GiB UMA!)
# ---------------------------------------------------------------------------
def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _fdatasync_and_drop(fd: int) -> None:
    try:
        if hasattr(os, "fdatasync"):
            os.fdatasync(fd)
        else:
            os.fsync(fd)
    except OSError:
        pass
    _fadvise_dontneed(fd, 0, 0)


# ---------------------------------------------------------------------------
# Exact b12x TrellisMX tile geometry, procedural-NPK codec, & Hadamard ops
# ---------------------------------------------------------------------------
def tile_position_map(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Exact b12x `_tile_position_map`: state index (lane*8 + j) -> (row n, col k) in 16x16 tile."""
    rows = torch.empty(256, dtype=torch.int64)
    cols = torch.empty(256, dtype=torch.int64)
    for lane in range(32):
        r = lane % 4
        n0 = 2 * (lane // 8) + ((lane >> 2) & 1)
        ks = (2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9)
        for j in range(8):
            rows[lane * 8 + j] = n0 + (8 if j >= 4 else 0)
            cols[lane * 8 + j] = ks[j % 4]
    return rows.to(device), cols.to(device)


def npk_states_to_e4m3_bytes(states: torch.Tensor) -> torch.Tensor:
    """Bit-exact b12x procedural-NPK law: uint16 states -> uint8 E4M3FN bytes."""
    s = states.to(torch.int64) & 0xFFFF
    w = (s * _NPK_MULTIPLIER) & 0xFFFFFFFF
    x = (w & _NPK_MASK) ^ _NPK_XOR
    lo = (x & 0xFFFF).to(torch.int32).to(torch.uint16).view(torch.float16)
    hi = ((x >> 16) & 0xFFFF).to(torch.int32).to(torch.uint16).view(torch.float16)
    h = (lo + hi).to(torch.float16)
    h = (h + h).to(torch.float16)
    return h.to(torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)


def build_npk_lut_fp32(device: torch.device | str = "cpu") -> torch.Tensor:
    """65,536-entry procedural-NPK E4M3 float32 value table."""
    states = torch.arange(65536, dtype=torch.int64, device=device)
    e8 = npk_states_to_e4m3_bytes(states)
    return e8.view(torch.float8_e4m3fn).to(torch.float32)


def pack_native_tiles(edges: torch.Tensor, bits: int = 3) -> torch.Tensor:
    """Exact b12x `_pack_native_tiles`: [W, 256] symbols -> [W, 16*bits] int16."""
    values = edges.to(torch.int64) & ((1 << bits) - 1)
    spans = values.reshape(-1, 16, 16)
    symbol_shifts = torch.arange(bits - 1, -1, -1, device=edges.device)
    bitstream = ((spans[..., None] >> symbol_shifts) & 1).reshape(-1, 16, bits * 16)
    word_shifts = torch.arange(15, -1, -1, device=edges.device)
    words = (bitstream.reshape(-1, 16, bits, 16) << word_shifts).sum(dim=-1)
    flat = words.reshape(-1, 16 * bits)
    return (
        flat.reshape(-1, 16 * bits // 2, 2)
        .flip(-1)
        .reshape(-1, 16 * bits)
        .to(torch.int16)
    )


def unpack_native_tiles(packed: torch.Tensor, bits: int = 3) -> torch.Tensor:
    """Exact inverse of `pack_native_tiles`: [W, 16*bits] int16 -> [W, 256] symbols."""
    words = packed.to(torch.int64) & 0xFFFF
    words = words.reshape(-1, 16 * bits // 2, 2).flip(-1).reshape(-1, 16 * bits)
    spans = words.reshape(-1, 16, bits)
    bit_shifts = torch.arange(15, -1, -1, device=packed.device)
    bits_of = (spans[..., None] >> bit_shifts) & 1
    symbols = bits_of.reshape(-1, 16, 16, bits)
    sym_shifts = torch.arange(bits - 1, -1, -1, device=packed.device)
    edges = (symbols << sym_shifts).sum(-1)
    return edges.reshape(-1, 256)


def cyclic_states(edges: torch.Tensor, bits: int = 3) -> torch.Tensor:
    """Exact b12x `_cyclic_states`: [W, 256] edge symbols -> [W, 256] 16-bit states."""
    states = torch.zeros_like(edges, dtype=torch.int64)
    for lag in range((16 + bits - 1) // bits):
        states |= torch.roll(edges.to(torch.int64), shifts=lag, dims=-1) << (lag * bits)
    return states & 0xFFFF


def decode_trellis_tiles_torch(blocks: torch.Tensor, bits: int = 3, lut_fp32: torch.Tensor | None = None) -> torch.Tensor:
    """Decode [N, 16*bits] int16 native tiles -> [N, 16, 16] FP32 in [out(row), in(col)] order."""
    if lut_fp32 is None:
        lut_fp32 = build_npk_lut_fp32(blocks.device)
    edges = unpack_native_tiles(blocks, bits)
    states = cyclic_states(edges, bits)
    vals = lut_fp32[states.reshape(-1)].reshape(-1, 256)
    rows, cols = tile_position_map(blocks.device)
    out = torch.zeros((vals.shape[0], 16, 16), dtype=torch.float32, device=blocks.device)
    out[:, rows, cols] = vals
    return out


def decode_trellis_matrix_torch(
    payload: torch.Tensor,
    scales_ue8m0: torch.Tensor,
    *,
    bits: int = 3,
    out_features: int,
    in_features: int,
    scale_row_offset: int = 0,
    lut_fp32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact match to `b12x.testing.reference.trellismx_moe.decode_trellis_matrix`."""
    k16, n16 = payload.shape[0], payload.shape[1]
    assert k16 * 16 == in_features and n16 * 16 == out_features
    if lut_fp32 is None:
        lut_fp32 = build_npk_lut_fp32(payload.device)
    blocks = payload.reshape(k16 * n16, -1)
    chunks = [decode_trellis_tiles_torch(blocks[i : i + 512], bits, lut_fp32) for i in range(0, blocks.shape[0], 512)]
    tiles = torch.cat(chunks, dim=0).reshape(k16, n16, 16, 16)
    dense = tiles.permute(1, 2, 0, 3).reshape(out_features, in_features).contiguous()
    rows = scale_row_offset + torch.arange(out_features, device=scales_ue8m0.device)
    sc = torch.pow(2.0, scales_ue8m0.index_select(0, rows).to(torch.float32) - 127.0)
    return dense * sc.repeat_interleave(32, dim=1)


_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def get_sylvester_hadamard(size: int, device: torch.device | str) -> torch.Tensor:
    key = (size, str(device))
    if key not in _HADAMARD_CACHE:
        h = torch.ones((1, 1), dtype=torch.float64)
        while h.shape[0] < size:
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        div = _P8_SQRT512_F32 if size == 512 else (_P8_SQRT128_F32 if size == 128 else math.sqrt(size))
        _HADAMARD_CACHE[key] = (h / float(div)).to(dtype=torch.float32, device=device).contiguous()
    return _HADAMARD_CACHE[key]


def hadamard_rows(x: torch.Tensor, size: int) -> torch.Tensor:
    """Apply normalized Sylvester Hadamard along the last axis."""
    H = get_sylvester_hadamard(size, x.device)
    return (x.to(torch.float32).reshape(-1, size) @ H).reshape(x.shape)


def hadamard_cols(x: torch.Tensor, size: int) -> torch.Tensor:
    """Apply normalized Sylvester Hadamard along axis -2 (rows of a 2D/3D matrix)."""
    H = get_sylvester_hadamard(size, x.device)
    orig = x.shape
    # x: [..., N, K] -> [..., N//size, size, K]
    lead = orig[:-2]
    N, K = orig[-2], orig[-1]
    y = x.to(torch.float32).reshape(-1, N // size, size, K)
    # H @ y along size dim
    out = torch.einsum("ab,mnbk->mnak", H, y)
    return out.reshape(orig)


def interleave_atom32_last(slot0: torch.Tensor, slot1: torch.Tensor) -> torch.Tensor:
    width = slot0.shape[-1]
    blocks = width // 32
    stacked = torch.stack((slot0.reshape(*slot0.shape[:-1], blocks, 32), slot1.reshape(*slot1.shape[:-1], blocks, 32)), dim=-2)
    return stacked.reshape(*slot0.shape[:-1], 2 * width)


def deinterleave_atom32_dim0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Deinterleave [2*I, K] (or [B, 2*I, K]) atom32 blocks along axis -2 into (slot0, slot1)."""
    orig = x.shape
    N2, K = orig[-2], orig[-1]
    blocks = N2 // 64
    lead = orig[:-2]
    shaped = x.reshape(*lead, blocks, 2, 32, K)
    s0 = shaped[..., 0, :, :].reshape(*lead, N2 // 2, K).contiguous()
    s1 = shaped[..., 1, :, :].reshape(*lead, N2 // 2, K).contiguous()
    return s0, s1


def rank_local_coupled_signs(
    *,
    intermediate: int,
    rank: int,
    world_size: int = 2,
    draw: int = 1,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact b12x `rank_local_coupled_signs`: returns (pre_signs[2I], post_signs[I]) FP32."""
    global_inter = intermediate * world_size
    first = rank * (intermediate // 32) * 32

    def draw_axis(length: int, axis: int) -> torch.Tensor:
        if draw == 0:
            return torch.ones(length, dtype=torch.float16)
        gen = torch.Generator(device="cpu")
        gen.manual_seed((0x6A09E667F3BCC909 * draw + 0xBB67AE8584CAA73B * axis) & ((1 << 63) - 1))
        return torch.randint(0, 2, (length,), generator=gen).mul_(2).sub_(1).to(torch.float16)

    pre = draw_axis(2 * global_inter, 1)[2 * first : 2 * (first + intermediate)].to(torch.float32).to(device)
    post = draw_axis(global_inter, 2)[first : first + intermediate].to(torch.float32).to(device)
    return pre, post


def make_layer_sign_vectors(
    layer: int,
    hidden_size: int,
    num_experts: int,
    global_intermediate: int,
    seed: int = 20261214,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic orthogonal +/-1 FP16 sign vectors for one layer (shared across TP ranks).

    Returns:
      gate_up_suh_fp16: [H]
      down_svh_fp16:    [H]
      inter_global_fp16:[E, 3, I_global]  (gate_svh, up_svh, down_suh)
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed((seed + 1000003 * layer) & ((1 << 63) - 1))

    def rsigns(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randint(0, 2, shape, generator=gen) * 2 - 1).to(torch.float16)

    gate_up_suh = rsigns((hidden_size,))
    down_svh = rsigns((hidden_size,))
    inter_global = rsigns((num_experts, 3, global_intermediate))
    return gate_up_suh, down_svh, inter_global


def rotate_expert_weights_coupled(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    gate_up_suh: torch.Tensor,
    down_svh: torch.Tensor,
    gate_svh: torch.Tensor,
    up_svh: torch.Tensor,
    down_suh: torch.Tensor,
    pre_signs: torch.Tensor,
    post_signs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact algebraic inversion of `b12x` `coupled-h512-h128-suh-svh-v1` boundary.

    Supports single expert `[I, H]`, `[I, H]`, `[H, I]` or batched `[B, I, H]`, `[B, I, H]`, `[B, H, I]`.
    When unquantized, `trellismx_moe_reference` on `(w_gate_rot, w_up_rot, w_down_rot)` reproduces
    exact SwiGLU MoE output `sum_k w_k * (silu_cap10(x @ w_gate^T, x @ w_up^T) @ w_down^T)`.
    """
    single = w_gate.ndim == 2
    if single:
        w_gate = w_gate.unsqueeze(0)
        w_up = w_up.unsqueeze(0)
        w_down = w_down.unsqueeze(0)
        gate_svh = gate_svh.unsqueeze(0)
        up_svh = up_svh.unsqueeze(0)
        down_suh = down_suh.unsqueeze(0)

    B, I, H = w_gate.shape
    suh = gate_up_suh.to(torch.float32).view(1, 1, H)
    d_svh = down_svh.to(torch.float32).view(1, H, 1)
    g_svh = gate_svh.to(torch.float32)
    u_svh = up_svh.to(torch.float32)
    d_suh = down_suh.to(torch.float32).view(B, 1, I)
    pre_s = pre_signs.to(torch.float32).view(1, 2 * I, 1)
    post_s = post_signs.to(torch.float32).view(1, 1, I)

    # 1. Input K-axis rotation: W_K = H128_row(H512_row(W) * gate_up_suh)
    wg_k = hadamard_rows(hadamard_rows(w_gate, 512) * suh, 128)
    wu_k = hadamard_rows(hadamard_rows(w_up, 512) * suh, 128)

    # 2. Intermediate N-axis coupled rotation (exact inverse of trellismx_intermediate_boundary):
    # Forward: pre = H128(H128(interleave_atom32(g, u)) * scale_raw) * pre_signs; gate=pre[0::2], up=pre[1::2]
    w_inter = torch.empty((B, 2 * I, H), dtype=torch.float32, device=w_gate.device)
    w_inter[:, 0::2, :] = wg_k
    w_inter[:, 1::2, :] = wu_k
    scale_raw = interleave_atom32_last(g_svh, u_svh).unsqueeze(-1)  # [B, 2*I, 1]
    w_pre = hadamard_cols(hadamard_cols(w_inter * pre_s, 128) / scale_raw, 128)
    w_gate_rot, w_up_rot = deinterleave_atom32_dim0(w_pre)

    # 3. Down projection K-axis (inverse of post_signs -> H128 -> *down_suh -> H128)
    #    and N-axis (inverse of H128 -> *down_svh -> H512)
    wd_k = hadamard_rows(hadamard_rows(w_down * post_s, 128) / d_suh, 128)
    w_down_rot = hadamard_cols(hadamard_cols(wd_k, 512) / d_svh, 128)

    if single:
        return w_gate_rot[0], w_up_rot[0], w_down_rot[0]
    return w_gate_rot, w_up_rot, w_down_rot


# ---------------------------------------------------------------------------
# Lossless row-base 1-bit CSF scale encoder (exact hyperflare_recipes contract)
# ---------------------------------------------------------------------------
def encode_row_base_csf_plane(
    plane: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact match to `hyperflare_recipes.recipes.deepseek41.trellismx.encode_row_base_csf_plane`."""
    flat = plane.detach().cpu().contiguous().reshape(-1, plane.shape[-1])
    rows, cols = flat.shape
    base = torch.empty((rows,), dtype=torch.uint8)
    chunk_rows = 65536
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        sub = flat[r0:r1]
        hist = torch.zeros((r1 - r0, 256), dtype=torch.int32)
        hist.scatter_add_(1, sub.to(torch.int64), torch.ones_like(sub, dtype=torch.int32))
        pair_counts = hist[:, :-1] + hist[:, 1:]
        base[r0:r1] = pair_counts.argmax(dim=1).to(torch.uint8)

    delta = flat.to(torch.int16) - base[:, None].to(torch.int16)
    in_range = (delta == 0) | (delta == 1)
    bits = (delta == 1).to(torch.uint8)
    pad = (8 - (cols % 8)) % 8
    if pad:
        bits = torch.cat((bits, torch.zeros((rows, pad), dtype=torch.uint8)), dim=1)
    shifts = torch.arange(8, dtype=torch.uint8)
    bitplane = (bits.reshape(rows, -1, 8) << shifts).sum(dim=-1, dtype=torch.int16).to(torch.uint8).contiguous()
    exc_idx = torch.nonzero((~in_range).reshape(-1), as_tuple=False).squeeze(-1).to(torch.int64)
    exceptions = flat.reshape(-1)[exc_idx].to(torch.uint8).contiguous()
    return base.contiguous(), bitplane, exceptions, exc_idx.to(torch.uint32).contiguous()


def decode_row_base_csf_plane(
    row_base: torch.Tensor,
    bitplane: torch.Tensor,
    exceptions: torch.Tensor,
    exc_index: torch.Tensor,
    *,
    shape: tuple[int, ...],
) -> torch.Tensor:
    rows = math.prod(shape[:-1])
    cols = shape[-1]
    shifts = torch.arange(8, dtype=torch.uint8)
    unpacked = ((bitplane[..., None] >> shifts) & 1).reshape(rows, -1)[:, :cols]
    out = (row_base[:, None].to(torch.int16) + unpacked.to(torch.int16)).to(torch.uint8).contiguous()
    if exceptions.numel():
        out.reshape(-1)[exc_index.to(torch.int64)] = exceptions
    return out.reshape(shape).contiguous()


# ---------------------------------------------------------------------------
# CUDA sm_121a half2 Viterbi backend (ctypes + auto-compile + PyTorch fallback)
# ---------------------------------------------------------------------------
class TrellisViterbiBackend:
    """Wraps compiled `libtrellismx_viterbi.so` (sm_121a) with pure-PyTorch fallback for CPU/Mac."""

    def __init__(self, device: torch.device, lib_path: Path | None = None, warmup_steps: int = 16):
        self.device = device
        self.warmup_steps = warmup_steps
        self.lib = None
        self.grid_blocks = 48
        self.lut_fp16_gpu: torch.Tensor | None = None
        self.lut_e4m3_gpu: torch.Tensor | None = None
        self.scratch_gpu: torch.Tensor | None = None
        self.lut_fp32 = build_npk_lut_fp32(device)
        self.npk_std = float(self.lut_fp32.std().item())
        self.tile_rows, self.tile_cols = tile_position_map(device)

        if device.type == "cuda":
            so_path = self._resolve_or_compile_so(lib_path)
            if so_path is not None:
                self._load_so(so_path)

    def _resolve_or_compile_so(self, explicit_path: Path | None) -> Path | None:
        repo_root = Path(__file__).resolve().parent.parent
        csrc_dir = repo_root / "csrc"
        candidates = []
        if explicit_path is not None:
            candidates.append(explicit_path)
        env_lib = os.environ.get("TRELLISMX_VITERBI_LIB", "").strip()
        if env_lib:
            candidates.append(Path(env_lib))
        candidates.extend([
            csrc_dir / "build" / "libtrellismx_viterbi.so",
            csrc_dir / "libtrellismx_viterbi.so",
        ])
        for p in candidates:
            if p.is_file():
                return p
        cu_src = csrc_dir / "trellismx_viterbi.cu"
        nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
        if cu_src.is_file() and nvcc:
            out_dir = csrc_dir / "build"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_so = out_dir / "libtrellismx_viterbi.so"
            major, minor = torch.cuda.get_device_capability(self.device)
            arch = f"sm_{major}{minor}a" if major >= 12 else f"sm_{major}{minor}"
            cmd = [
                nvcc, "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
                "-I", str(csrc_dir), str(cu_src), "-o", str(out_so),
            ]
            print(f"[trellismx] Compiling sm_121a Viterbi kernel: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)
            return out_so
        return None

    def _load_so(self, so_path: Path) -> None:
        lib = ctypes.CDLL(str(so_path))
        lib.trellismx_device_sm_count.argtypes = []
        lib.trellismx_device_sm_count.restype = ctypes.c_int
        lib.trellismx_viterbi_k3_scratch_bytes.argtypes = [ctypes.c_int]
        lib.trellismx_viterbi_k3_scratch_bytes.restype = ctypes.c_size_t
        lib.trellismx_init_npk_lut.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.trellismx_init_npk_lut.restype = ctypes.c_int
        lib.trellismx_viterbi_k3_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.trellismx_viterbi_k3_encode.restype = ctypes.c_int
        lib.trellismx_viterbi_k3_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.trellismx_viterbi_k3_decode.restype = ctypes.c_int

        self.lib = lib
        self.grid_blocks = lib.trellismx_device_sm_count()
        self.grid_blocks_k4 = self.grid_blocks * 2
        self._has_k4_cuda = hasattr(lib, "trellismx_viterbi_k4_encode") and hasattr(
            lib, "trellismx_viterbi_k4_decode"
        )
        if self._has_k4_cuda:
            lib.trellismx_viterbi_k4_scratch_bytes.argtypes = [ctypes.c_int]
            lib.trellismx_viterbi_k4_scratch_bytes.restype = ctypes.c_size_t
            lib.trellismx_viterbi_k4_encode.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.trellismx_viterbi_k4_encode.restype = ctypes.c_int
            lib.trellismx_viterbi_k4_decode.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.trellismx_viterbi_k4_decode.restype = ctypes.c_int

        self.lut_fp16_gpu = torch.empty((65536,), dtype=torch.int16, device=self.device)
        self.lut_e4m3_gpu = torch.empty((65536,), dtype=torch.uint8, device=self.device)
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        rc = lib.trellismx_init_npk_lut(
            ctypes.c_void_p(self.lut_fp16_gpu.data_ptr()),
            ctypes.c_void_p(self.lut_e4m3_gpu.data_ptr()),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"trellismx_init_npk_lut failed: cudaError={rc}")
        scratch_bytes = lib.trellismx_viterbi_k3_scratch_bytes(self.grid_blocks)
        if self._has_k4_cuda:
            scratch_bytes = max(scratch_bytes, lib.trellismx_viterbi_k4_scratch_bytes(self.grid_blocks_k4))
        self.scratch_gpu = torch.empty((scratch_bytes,), dtype=torch.uint8, device=self.device)

    @property
    def has_cuda_kernel(self) -> bool:
        return self.lib is not None

    @property
    def has_k4_cuda_kernel(self) -> bool:
        return bool(self.lib is not None and getattr(self, "_has_k4_cuda", False))

    def encode_tiles(
        self,
        tiles_pos_order: torch.Tensor,
        *,
        bits: int = 3,
        return_recon: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if bits == 3:
            return self.encode_tiles_k3(tiles_pos_order, return_recon=return_recon)
        if bits == 4:
            return self.encode_tiles_k4(tiles_pos_order, return_recon=return_recon)
        raise ValueError(f"Unsupported TrellisMX Viterbi bits={bits} (supported: 3, 4)")

    def decode_tiles(self, packed: torch.Tensor, *, bits: int = 3) -> torch.Tensor:
        if bits == 3:
            return self.decode_tiles_k3(packed)
        if bits == 4:
            return self.decode_tiles_k4(packed)
        raise ValueError(f"Unsupported TrellisMX decode bits={bits} (supported: 3, 4)")

    def encode_tiles_k3(
        self,
        tiles_pos_order: torch.Tensor,
        *,
        return_recon: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode [N_tiles, 256] float32 targets (already in `_tile_position_map` order).

        Returns:
          packed: [N_tiles, 48] int16 in exact b12x `_pack_native_tiles` format
          recon:  [N_tiles, 256] float32 (if return_recon=True) else None
        """
        n_tiles = tiles_pos_order.shape[0]
        if self.lib is not None and tiles_pos_order.is_cuda:
            inp = tiles_pos_order.to(torch.float32).contiguous()
            packed = torch.empty((n_tiles, 48), dtype=torch.int16, device=self.device)
            recon = torch.empty((n_tiles, 256), dtype=torch.float32, device=self.device) if return_recon else None
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            rc = self.lib.trellismx_viterbi_k3_encode(
                ctypes.c_void_p(inp.data_ptr()),
                ctypes.c_void_p(self.lut_fp16_gpu.data_ptr()),
                ctypes.c_void_p(self.scratch_gpu.data_ptr()),
                ctypes.c_void_p(packed.data_ptr()),
                ctypes.c_void_p(recon.data_ptr() if recon is not None else 0),
                ctypes.c_int(n_tiles),
                ctypes.c_int(self.grid_blocks),
                ctypes.c_int(self.warmup_steps),
                ctypes.c_void_p(stream_ptr),
            )
            if rc != 0:
                raise RuntimeError(f"trellismx_viterbi_k3_encode failed: cudaError={rc}")
            return packed, recon

        # Pure PyTorch tail-biting exact Viterbi fallback (CPU / Mac offline verification!)
        return self._encode_tiles_k3_torch_fallback(tiles_pos_order, return_recon=return_recon)

    def decode_tiles_k3(self, packed: torch.Tensor) -> torch.Tensor:
        """Decode [N_tiles, 48] int16 -> [N_tiles, 256] float32 (in `_tile_position_map` order)."""
        n_tiles = packed.shape[0]
        if self.lib is not None and packed.is_cuda:
            inp = packed.to(torch.int16).contiguous()
            out = torch.empty((n_tiles, 256), dtype=torch.float32, device=self.device)
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            rc = self.lib.trellismx_viterbi_k3_decode(
                ctypes.c_void_p(inp.data_ptr()),
                ctypes.c_void_p(self.lut_fp16_gpu.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(n_tiles),
                ctypes.c_void_p(stream_ptr),
            )
            if rc != 0:
                raise RuntimeError(f"trellismx_viterbi_k3_decode failed: cudaError={rc}")
            return out
        edges = unpack_native_tiles(packed, 3)
        states = cyclic_states(edges, 3)
        return self.lut_fp32[states.reshape(-1)].reshape(n_tiles, 256)

    def _encode_tiles_k3_torch_fallback(
        self,
        tiles_pos_order: torch.Tensor,
        *,
        return_recon: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exact tail-biting 16-bit K=3 Viterbi in PyTorch (for CPU/unit tests when nvcc absent)."""
        B = tiles_pos_order.shape[0]
        dev = tiles_pos_order.device
        lut = self.lut_fp32.to(dev).view(8, 8192)  # [p, e] -> state = (p << 13) | e
        edges_out = torch.empty((B, 256), dtype=torch.int64, device=dev)
        recon_out = torch.empty((B, 256), dtype=torch.float32, device=dev) if return_recon else None

        # Process 1..4 tiles at a time to keep CPU memory modest
        bsz = 4 if dev.type == "cuda" else 1
        for b0 in range(0, B, bsz):
            b1 = min(b0 + bsz, B)
            cb = b1 - b0
            tgt = tiles_pos_order[b0:b1].to(torch.float32).clamp(-16.0, 16.0)
            # Phase 1: warmup
            cost = torch.zeros((cb, 8192), dtype=torch.float32, device=dev)
            for t in range(256 - self.warmup_steps, 256):
                # pred cost for (p, mid) -> expanded over u=0..7 -> [cb, 8, 8192]
                pc = cost.view(cb, 8, 1024).unsqueeze(-1).expand(cb, 8, 1024, 8).reshape(cb, 8, 8192)
                d = tgt[:, t].view(cb, 1, 1) - lut.unsqueeze(0)
                cost, _ = (pc + d * d).min(dim=1)
            e_pin = cost.argmin(dim=1)  # [cb]

            # Phase 2: pinned exact cyclic pass
            cost = torch.full((cb, 8192), 20000.0, dtype=torch.float32, device=dev)
            cost[torch.arange(cb, device=dev), e_pin] = 0.0
            hist = torch.empty((256, cb, 8192), dtype=torch.uint8, device=dev)
            for t in range(256):
                pc = cost.view(cb, 8, 1024).unsqueeze(-1).expand(cb, 8, 1024, 8).reshape(cb, 8, 8192)
                d = tgt[:, t].view(cb, 1, 1) - lut.unsqueeze(0)
                cost, bp = (pc + d * d).min(dim=1)
                hist[t] = bp.to(torch.uint8)
                if (t & 31) == 31:
                    cost = cost - cost.amin(dim=1, keepdim=True)

            # Phase 3: backtrack from e_pin
            e = e_pin.clone()
            bidx = torch.arange(cb, device=dev)
            for t in range(255, -1, -1):
                p = hist[t, bidx, e].to(torch.int64)
                edges_out[b0:b1, t] = e & 7
                if recon_out is not None:
                    recon_out[b0:b1, t] = lut[p, e]
                e = (p << 10) | (e >> 3)

        packed = pack_native_tiles(edges_out, 3)
        return packed, recon_out

    def encode_tiles_k4(
        self,
        tiles_pos_order: torch.Tensor,
        *,
        return_recon: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode [N_tiles, 256] float32 targets -> [N_tiles, 64] int16 in exact b12x K=4 format."""
        n_tiles = tiles_pos_order.shape[0]
        if self.has_k4_cuda_kernel and tiles_pos_order.is_cuda:
            inp = tiles_pos_order.to(torch.float32).contiguous()
            packed = torch.empty((n_tiles, 64), dtype=torch.int16, device=self.device)
            recon = torch.empty((n_tiles, 256), dtype=torch.float32, device=self.device) if return_recon else None
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            rc = self.lib.trellismx_viterbi_k4_encode(
                ctypes.c_void_p(inp.data_ptr()),
                ctypes.c_void_p(self.lut_fp16_gpu.data_ptr()),
                ctypes.c_void_p(self.scratch_gpu.data_ptr()),
                ctypes.c_void_p(packed.data_ptr()),
                ctypes.c_void_p(recon.data_ptr() if recon is not None else 0),
                ctypes.c_int(n_tiles),
                ctypes.c_int(self.grid_blocks_k4),
                ctypes.c_int(self.warmup_steps),
                ctypes.c_void_p(stream_ptr),
            )
            if rc != 0:
                raise RuntimeError(f"trellismx_viterbi_k4_encode failed: cudaError={rc}")
            return packed, recon
        return self._encode_tiles_k4_torch_fallback(tiles_pos_order, return_recon=return_recon)

    def decode_tiles_k4(self, packed: torch.Tensor) -> torch.Tensor:
        """Decode [N_tiles, 64] int16 -> [N_tiles, 256] float32 (in `_tile_position_map` order)."""
        n_tiles = packed.shape[0]
        if self.has_k4_cuda_kernel and packed.is_cuda:
            inp = packed.to(torch.int16).contiguous()
            out = torch.empty((n_tiles, 256), dtype=torch.float32, device=self.device)
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            rc = self.lib.trellismx_viterbi_k4_decode(
                ctypes.c_void_p(inp.data_ptr()),
                ctypes.c_void_p(self.lut_fp16_gpu.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(n_tiles),
                ctypes.c_void_p(stream_ptr),
            )
            if rc != 0:
                raise RuntimeError(f"trellismx_viterbi_k4_decode failed: cudaError={rc}")
            return out
        edges = unpack_native_tiles(packed, 4)
        states = cyclic_states(edges, 4)
        return self.lut_fp32[states.reshape(-1)].reshape(n_tiles, 256)

    def _encode_tiles_k4_torch_fallback(
        self,
        tiles_pos_order: torch.Tensor,
        *,
        return_recon: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exact tail-biting 16-bit K=4 Viterbi in PyTorch (4096 states x 16 predecessors)."""
        B = tiles_pos_order.shape[0]
        dev = tiles_pos_order.device
        lut = self.lut_fp32.to(dev).view(16, 4096)  # [p, e] -> state = (p << 12) | e
        edges_out = torch.empty((B, 256), dtype=torch.int64, device=dev)
        recon_out = torch.empty((B, 256), dtype=torch.float32, device=dev) if return_recon else None

        bsz = 4 if dev.type == "cuda" else 1
        for b0 in range(0, B, bsz):
            b1 = min(b0 + bsz, B)
            cb = b1 - b0
            tgt = tiles_pos_order[b0:b1].to(torch.float32).clamp(-16.0, 16.0)
            cost = torch.zeros((cb, 4096), dtype=torch.float32, device=dev)
            for t in range(256 - self.warmup_steps, 256):
                pc = cost.view(cb, 16, 256).unsqueeze(-1).expand(cb, 16, 256, 16).reshape(cb, 16, 4096)
                d = tgt[:, t].view(cb, 1, 1) - lut.unsqueeze(0)
                cost, _ = (pc + d * d).min(dim=1)
            e_pin = cost.argmin(dim=1)

            cost = torch.full((cb, 4096), 20000.0, dtype=torch.float32, device=dev)
            cost[torch.arange(cb, device=dev), e_pin] = 0.0
            hist = torch.empty((256, cb, 4096), dtype=torch.uint8, device=dev)
            for t in range(256):
                pc = cost.view(cb, 16, 256).unsqueeze(-1).expand(cb, 16, 256, 16).reshape(cb, 16, 4096)
                d = tgt[:, t].view(cb, 1, 1) - lut.unsqueeze(0)
                cost, bp = (pc + d * d).min(dim=1)
                hist[t] = bp.to(torch.uint8)
                if (t & 31) == 31:
                    cost = cost - cost.amin(dim=1, keepdim=True)

            e = e_pin.clone()
            bidx = torch.arange(cb, device=dev)
            for t in range(255, -1, -1):
                p = hist[t, bidx, e].to(torch.int64)
                edges_out[b0:b1, t] = e & 15
                if recon_out is not None:
                    recon_out[b0:b1, t] = lut[p, e]
                e = (p << 8) | (e >> 4)

        packed = pack_native_tiles(edges_out, 4)
        return packed, recon_out


# ---------------------------------------------------------------------------
# Matrix quantization (Hessian-free AND Rotated-Basis Block-32 LDLQ!)
# ---------------------------------------------------------------------------
def compute_coupled_ue8m0_alignment_gains(
    w1_r: torch.Tensor,
    w3_r: torch.Tensor,
    w2_r: torch.Tensor,
    *,
    npk_std: float,
    scale_alpha: float = 0.94,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-expert FP16 gain factors `(c13, cd)` in `[sqrt(0.5), sqrt(2)]`.

    Because H512/H128 are orthogonal, dividing rotated weights by `c13` (for gate/up via
    `gate_svh`/`up_svh`) and `cd` (for down via `down_suh`) snaps every expert's RMS directly
    onto an exact power-of-2 UE8M0 grid point `2^k * npk_std * scale_alpha` — recovering
    `+0.45–0.50 dB` W_SQNR and driving row-base CSF exceptions to `~0.000%` at ZERO extra bits
    and ZERO runtime overhead (exact algebraic cancellation in `P8NativeTPMoE`!).
    """
    target = npk_std * scale_alpha
    rms13 = torch.sqrt(0.5 * ((w1_r * w1_r).mean(dim=(1, 2)) + (w3_r * w3_r).mean(dim=(1, 2)))).clamp(min=2.0 ** -126)
    rmsd = torch.sqrt((w2_r * w2_r).mean(dim=(1, 2))).clamp(min=2.0 ** -126)
    r13 = rms13 / target
    rd = rmsd / target
    c13 = (r13 / torch.exp2(torch.round(torch.log2(r13)))).clamp(0.5, 2.0).to(torch.float16)
    cd = (rd / torch.exp2(torch.round(torch.log2(rd)))).clamp(0.5, 2.0).to(torch.float16)
    return c13, cd


def _choose_ue8m0_block32_scales(
    w_blk32: torch.Tensor,
    npk_std: float,
    scale_alpha: float = 0.94,
    exp_row_anchor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose optimal uint8 UE8M0 exponents for `[..., 32]` blocks -> `(exp_u8, scale_f32)`.

    When `exp_row_anchor` (computed from full-row RMS after orthogonal Hadamard rotation) is
    provided, prevents random 32-sample variance noise from oscillating exponents by ±1 bit,
    bumping a block only when its true peak (`amax > 11.5 * scale`) or heavy LDLQ error
    feedback (`rms_blk > 1.42 * scale * npk_std * scale_alpha`) requires +1 exponent.
    """
    amax = w_blk32.abs().amax(dim=-1)
    if exp_row_anchor is not None:
        exp = exp_row_anchor
        sc_anchor = torch.exp2(exp)
        rms_blk = torch.sqrt(torch.mean(w_blk32 * w_blk32, dim=-1)).clamp(min=2.0 ** -126)
        need_guard = torch.maximum(amax / 11.5, rms_blk / (npk_std * scale_alpha * 1.42))
        exp_guard = torch.ceil(torch.log2(need_guard.clamp(min=2.0 ** -126)))
        exp = torch.maximum(exp, exp_guard).clamp(-127.0, 127.0)
    else:
        rms = torch.sqrt(torch.mean(w_blk32 * w_blk32, dim=-1)).clamp(min=2.0 ** -126)
        sc_std = rms / (npk_std * scale_alpha)
        sc_guard = amax / 11.5
        sc_target = torch.maximum(sc_std, sc_guard).clamp(min=2.0 ** -126)
        exp = torch.round(torch.log2(sc_target)).clamp(-127.0, 127.0)
    exp_u8 = (exp + 127.0).to(torch.uint8)
    scale_f32 = torch.exp2(exp)
    is_zero = amax == 0
    exp_u8 = torch.where(is_zero, torch.full_like(exp_u8, 127), exp_u8)
    scale_f32 = torch.where(is_zero, torch.ones_like(scale_f32), scale_f32)
    return exp_u8, scale_f32


def quantize_matrices_trellismx(
    W_batch: torch.Tensor,
    backend: TrellisViterbiBackend,
    *,
    bits: int = 3,
    H_rot: torch.Tensor | None = None,
    hessian_reg: float = 0.025,
    scale_alpha: float = 0.94,
    return_recon: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize a batch of rotated expert matrices `W_batch` [B, N, K] to TrellisMX K=3 or K=4.

    Args:
      W_batch: [B, N, K] float32 in the exact stored TrellisMX basis (N % 16 == 0, K % 32 == 0).
      backend: TrellisViterbiBackend (compiled sm_121a CUDA or CPU fallback).
      bits:    Trellis bitrate (`3` -> 48 int16/tile, `4` -> 64 int16/tile).
      H_rot:   Optional Hessian in the rotated K-basis: [K, K] (shared) or [B, K, K] (per-expert).
               When provided, runs exact block-32 right-to-left LDLQ minimizing tr((W-Q) H (W-Q)^T).
      hessian_reg: Relative diagonal damping for Cholesky(H_rot + reg * mean(diag(H)) * I).

    Returns:
      packed_trellis: [B, K//16, N//16, 16*bits] int16 (exact b12x layout!)
      scale_ue8m0:    [B, N, K//32] uint8
      W_recon:        [B, N, K] float32 (if return_recon=True) else None
    """
    B, N, K = W_batch.shape
    assert N % 16 == 0 and K % 32 == 0, f"Shape ({N}, {K}) must be N%16==0, K%32==0"
    assert bits in (3, 4), f"Unsupported TrellisMX bits={bits} (expected 3 or 4)"
    packed_words = 16 * bits
    k16_cnt = K // 16
    n16_cnt = N // 16
    k32_cnt = K // 32
    dev = W_batch.device
    t_rows = backend.tile_rows.to(dev)
    t_cols = backend.tile_cols.to(dev)

    # Row-stabilized UE8M0 anchor (after H512/H128, all K/32 blocks in a row share the same true variance)
    rms_row = torch.sqrt(torch.mean(W_batch * W_batch, dim=-1, keepdim=True)).clamp(min=2.0 ** -126)  # [B, N, 1]
    exp_row_anchor = torch.round(torch.log2(rms_row / (backend.npk_std * scale_alpha))).clamp(-127.0, 127.0)  # [B, N, 1]

    # Fast path: Hessian-free (H = I) quantizes all tiles in ONE batched GPU launch!
    if H_rot is None:
        wb32 = W_batch.reshape(B, N, k32_cnt, 32)
        exp_u8, sc32 = _choose_ue8m0_block32_scales(
            wb32, backend.npk_std, scale_alpha, exp_row_anchor=exp_row_anchor.expand(B, N, k32_cnt)
        )
        W_norm = (wb32 / sc32.unsqueeze(-1)).reshape(B, N, K)
        # Reshape into [B, k16, n16, 16(row), 16(col)] -> gather `_tile_position_map` -> [B*k16*n16, 256]
        tiles_4d = W_norm.reshape(B, n16_cnt, 16, k16_cnt, 16).permute(0, 3, 1, 2, 4).contiguous()
        tiles_pos = tiles_4d[:, :, :, t_rows, t_cols].reshape(-1, 256).contiguous()
        packed_flat, recon_flat = backend.encode_tiles(tiles_pos, bits=bits, return_recon=return_recon)
        packed = packed_flat.reshape(B, k16_cnt, n16_cnt, packed_words).contiguous()
        recon = None
        if return_recon and recon_flat is not None:
            rt = torch.zeros((B * k16_cnt * n16_cnt, 16, 16), dtype=torch.float32, device=dev)
            rt[:, t_rows, t_cols] = recon_flat
            recon_norm = rt.reshape(B, k16_cnt, n16_cnt, 16, 16).permute(0, 2, 3, 1, 4).reshape(B, N, K)
            recon = (recon_norm.reshape(B, N, k32_cnt, 32) * sc32.unsqueeze(-1)).reshape(B, N, K)
        return packed, exp_u8.contiguous(), recon

    # LDLQ path: Factor H_rot = L D L^T (unit lower-triangular L), quantize K32 blocks right-to-left!
    shared_h = H_rot.ndim == 2
    if shared_h:
        H = H_rot.to(torch.float32).to(dev)
        damp = max(hessian_reg * float(torch.diag(H).mean().item()), 1e-6)
        H_d = H + damp * torch.eye(K, dtype=torch.float32, device=dev)
        try:
            C = torch.linalg.cholesky(H_d)
        except RuntimeError:
            C = torch.linalg.cholesky(H_d + (10.0 * damp) * torch.eye(K, dtype=torch.float32, device=dev))
        L = C / torch.diag(C).unsqueeze(0).clamp(min=1e-12)  # [K, K] unit lower-triangular
    else:
        H = H_rot.to(torch.float32).to(dev)  # [B, K, K]
        eye = torch.eye(K, dtype=torch.float32, device=dev).unsqueeze(0)
        mean_d = torch.diagonal(H, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
        damp = (hessian_reg * mean_d).clamp(min=1e-6)
        try:
            C = torch.linalg.cholesky(H + damp * eye)
        except RuntimeError:
            C = torch.linalg.cholesky(H + (10.0 * damp) * eye)
        diag_c = torch.diagonal(C, dim1=-2, dim2=-1).unsqueeze(-2).clamp(min=1e-12)
        L = C / diag_c  # [B, K, K]

    packed = torch.empty((B, k16_cnt, n16_cnt, packed_words), dtype=torch.int16, device=dev)
    scales_u8 = torch.empty((B, N, k32_cnt), dtype=torch.uint8, device=dev)
    Q_full = torch.zeros((B, N, K), dtype=torch.float32, device=dev)
    E_full = torch.zeros((B, N, K), dtype=torch.float32, device=dev)

    def _quant_k16_slice(W_slice16: torch.Tensor, sc_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # W_slice16: [B, N, 16], sc_vec: [B, N, 1]
        wn = (W_slice16 / sc_vec).reshape(B, n16_cnt, 16, 16)
        tiles_pos = wn[:, :, t_rows, t_cols].reshape(B * n16_cnt, 256).contiguous()
        p_flat, r_flat = backend.encode_tiles(tiles_pos, bits=bits, return_recon=True)
        rt = torch.zeros((B * n16_cnt, 16, 16), dtype=torch.float32, device=dev)
        rt[:, t_rows, t_cols] = r_flat
        q_slice = rt.reshape(B, N, 16) * sc_vec
        return p_flat.reshape(B, n16_cnt, packed_words), q_slice

    for g in range(k32_cnt - 1, -1, -1):
        k0 = g * 32
        k1 = k0 + 16
        k2 = k0 + 32
        # Propagate exact accumulated errors from columns [k2 : K] into block [k0 : k2]
        if k2 < K:
            if shared_h:
                corr = torch.matmul(E_full[:, :, k2:], L[k2:, k0:k2])  # [B, N, 32]
            else:
                corr = torch.bmm(E_full[:, :, k2:], L[:, k2:, k0:k2])
            W_eff32 = W_batch[:, :, k0:k2] + corr
        else:
            W_eff32 = W_batch[:, :, k0:k2]

        exp_u8, sc_blk = _choose_ue8m0_block32_scales(
            W_eff32, backend.npk_std, scale_alpha, exp_row_anchor=exp_row_anchor.squeeze(-1)
        )
        scales_u8[:, :, g] = exp_u8
        sc_col = sc_blk.unsqueeze(-1)  # [B, N, 1]

        # Right half [k1 : k2]
        p_hi, q_hi = _quant_k16_slice(W_eff32[:, :, 16:32], sc_col)
        packed[:, 2 * g + 1] = p_hi
        Q_full[:, :, k1:k2] = q_hi
        e_hi = W_batch[:, :, k1:k2] - q_hi
        E_full[:, :, k1:k2] = e_hi

        # Intra-block LDLQ feedback from right half [k1:k2] to left half [k0:k1]:
        # Use exact weight quantization error `e_hi = W_batch - q_hi` (NOT `W_eff32 - q_hi`,
        # which already contains `E[:, :, k2:] @ L[k2:, k1:k2]` and would double-count k2: feedback).
        if shared_h:
            intra = torch.matmul(e_hi, L[k1:k2, k0:k1])
        else:
            intra = torch.bmm(e_hi, L[:, k1:k2, k0:k1])
        W_eff_lo = W_eff32[:, :, 0:16] + intra

        # Left half [k0 : k1] using the SAME UE8M0 scale byte!
        p_lo, q_lo = _quant_k16_slice(W_eff_lo, sc_col)
        packed[:, 2 * g] = p_lo
        Q_full[:, :, k0:k1] = q_lo
        E_full[:, :, k0:k1] = W_batch[:, :, k0:k1] - q_lo

    return packed, scales_u8, (Q_full if return_recon else None)


# ---------------------------------------------------------------------------
# Direct index.json + os.pread OCP MXFP4 checkpoint loader (zero page-cache bloat)
# ---------------------------------------------------------------------------
class DirectCheckpointReader:
    """Reads DeepSeek-V4.1-Flash-1214 tensors strictly via `model.safetensors.index.json`."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing {idx_path}")
        self.weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def shard_for_tensor(self, name: str) -> Path:
        return self.model_dir / self.weight_map[name]

    def has_layer_shard(self, layer: int, *, prefix: str = "layers") -> bool:
        probe = f"{prefix}.{layer}.ffn.experts.0.w1.weight"
        return probe in self.weight_map and self.shard_for_tensor(probe).is_file()

    def _get_header(self, shard_name: str) -> tuple[int, dict[str, Any]]:
        if shard_name not in self._headers:
            p = self.model_dir / shard_name
            fd = os.open(str(p), os.O_RDONLY)
            try:
                hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                hdr = json.loads(os.pread(fd, hlen, 8).decode("utf-8"))
                self._headers[shard_name] = (8 + hlen, hdr)
            finally:
                os.close(fd)
        return self._headers[shard_name]

    def load_layer_experts_mxfp4(
        self,
        layer: int,
        expert_ids: list[int],
        device: torch.device,
        *,
        prefix: str = "layers",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load & dequantize MXFP4 routed experts `(w1, w3, w2)` for `expert_ids` on `device`.

        Returns FP32 tensors: `w1 [B, I, H]`, `w3 [B, I, H]`, `w2 [B, H, I]`.
        Drops OS page cache via `POSIX_FADV_DONTNEED` after reading.
        """
        e2m1 = torch.tensor(_E2M1_VALS, dtype=torch.float32, device=device)
        by_shard: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        for idx, eid in enumerate(expert_ids):
            for proj in ("w1", "w3", "w2"):
                wk = f"{prefix}.{layer}.ffn.experts.{eid}.{proj}.weight"
                sk = f"{prefix}.{layer}.ffn.experts.{eid}.{proj}.scale"
                by_shard[self.weight_map[wk]].append((idx, proj, wk))
                by_shard[self.weight_map[sk]].append((idx, f"{proj}_s", sk))

        B = len(expert_ids)
        raw_store: dict[tuple[int, str], tuple[list[int], bytes]] = {}
        for shard_name, items in by_shard.items():
            base_off, hdr = self._get_header(shard_name)
            p = self.model_dir / shard_name
            fd = os.open(str(p), os.O_RDONLY)
            try:
                for idx, tag, key in items:
                    meta = hdr[key]
                    s, e = meta["data_offsets"]
                    raw_store[(idx, tag)] = (meta["shape"], os.pread(fd, e - s, base_off + s))
            finally:
                _fadvise_dontneed(fd, 0, 0)
                os.close(fd)

        def decode_proj(proj: str) -> torch.Tensor:
            w_shape = raw_store[(0, proj)][0]
            s_shape = raw_store[(0, f"{proj}_s")][0]
            N, halfK = w_shape
            w_u8 = np.empty((B, N, halfK), dtype=np.uint8)
            s_u8 = np.empty((B, s_shape[0], s_shape[1]), dtype=np.uint8)
            for idx in range(B):
                w_u8[idx] = np.frombuffer(raw_store[(idx, proj)][1], dtype=np.uint8).reshape(N, halfK)
                s_u8[idx] = np.frombuffer(raw_store[(idx, f"{proj}_s")][1], dtype=np.uint8).reshape(s_shape)
            wt = torch.from_numpy(w_u8).to(device=device)
            st = torch.from_numpy(s_u8).to(device=device)
            out = torch.empty((B, N, halfK * 2), dtype=torch.float32, device=device)
            out[:, :, 0::2] = e2m1[(wt & 0xF).to(torch.long)]
            out[:, :, 1::2] = e2m1[((wt >> 4) & 0xF).to(torch.long)]
            sc = torch.ldexp(torch.ones_like(st, dtype=torch.float32), st.to(torch.int32) - 127)
            return (out.reshape(B, N, -1, 32) * sc.unsqueeze(-1)).reshape(B, N, halfK * 2)

        return decode_proj("w1"), decode_proj("w3"), decode_proj("w2")


# ---------------------------------------------------------------------------
# Layer-wise Hessian builder (real activations or calibration file / heavy-tail probe)
# ---------------------------------------------------------------------------
def _find_layer_hessian_path(hessian_dir: Path | None, layer: int) -> Path | None:
    if hessian_dir is None:
        return None
    names = [f"layer_{layer:02d}.pt", f"layer-{layer:03d}.pt", f"layer_{layer:03d}.pt"]
    if layer >= DEFAULT_NUM_LAYERS:
        m_idx = layer - DEFAULT_NUM_LAYERS
        names.extend([f"mtp_{m_idx:02d}.pt", f"mtp-{m_idx:03d}.pt"])
    for name in names:
        cand = hessian_dir / name
        if cand.is_file():
            return cand
    return None


def build_h2_mid_from_orig(
    H2_orig: torch.Tensor,
    *,
    local_intermediate: int,
    rank: int,
    post_signs: torch.Tensor,
) -> torch.Tensor:
    """Pre-rotate rank-local `H_w2` through `diag(post_signs)` and inner `H128`.

    Produces `H2_mid = H128 @ diag(post_signs) @ H2_r @ diag(post_signs) @ H128` of shape
    `[I_local, I_local]`, shared across all experts on `rank`. Each expert `e` then applies its
    own exact `down_suh[e]` sign vector and outer `H128` via `rotate_h2_for_experts`.
    """
    H2_r = H2_orig.to(torch.float32)
    if H2_r.shape[-1] > local_intermediate:
        c0, c1 = rank * local_intermediate, (rank + 1) * local_intermediate
        H2_r = H2_r[c0:c1, c0:c1].contiguous()
    if H2_r.shape[-1] != local_intermediate:
        return torch.eye(local_intermediate, dtype=torch.float32, device=H2_r.device)
    ps = post_signs.to(torch.float32).to(H2_r.device)
    H2_ps = H2_r * ps[:, None] * ps[None, :]
    return hadamard_cols(hadamard_rows(H2_ps, 128), 128)


def rotate_h2_for_experts(
    H2_mid: torch.Tensor,
    down_suh_batch: torch.Tensor,
) -> torch.Tensor:
    """Apply exact per-expert `down_suh` signs + outer `H128` to `H2_mid`.

    Because every expert `e` has its own coupled `down_suh[e]` sign vector, computing exact
    per-expert `H2_rot[e] = H128 @ diag(sign(d_suh[e])) @ H2_mid @ diag(sign(d_suh[e])) @ H128`
    eliminates cross-expert sign mismatch in `W_down` LDLQ. Positive per-expert scalar gains
    `cd[e]` cancel identically out of Cholesky unit `L`.
    """
    single = down_suh_batch.ndim == 1
    if single:
        down_suh_batch = down_suh_batch.unsqueeze(0)
    sign_d = torch.where(down_suh_batch >= 0, 1.0, -1.0).to(dtype=torch.float32, device=H2_mid.device)
    H2_signed = H2_mid.unsqueeze(0) * sign_d.unsqueeze(2) * sign_d.unsqueeze(1)
    H2_rot = hadamard_cols(hadamard_rows(H2_signed, 128), 128)
    return H2_rot[0] if single else H2_rot


def load_layer_hessian_components(
    layer: int,
    *,
    local_intermediate: int,
    rank: int,
    gate_up_suh: torch.Tensor,
    post_signs: torch.Tensor,
    hessian_dir: Path | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Load pre-captured `(H13_rot [H, H], H2_mid [I_local, I_local] | None)` from `hessian_dir`."""
    hpath = _find_layer_hessian_path(hessian_dir, layer)
    if hpath is None:
        return None
    blob = torch.load(str(hpath), map_location=device, weights_only=True)
    suh = gate_up_suh.to(torch.float32).to(device)
    H13_orig = blob["H_w13"].to(torch.float32)
    H13_rot = hadamard_rows(hadamard_rows(H13_orig, 512) * suh[None, :], 128)
    H13_rot = hadamard_cols(hadamard_cols(H13_rot, 512) * suh[:, None], 128)
    H2_raw = blob.get("H_w2")
    H2_mid: torch.Tensor | None = None
    if H2_raw is not None:
        H2_mid = build_h2_mid_from_orig(
            H2_raw,
            local_intermediate=local_intermediate,
            rank=rank,
            post_signs=post_signs,
        )
    return H13_rot, H2_mid


def build_layer_hessians(
    layer: int,
    *,
    hidden_size: int,
    local_intermediate: int,
    rank: int,
    num_experts: int,
    gate_up_suh: torch.Tensor,
    down_suh_rank: torch.Tensor,
    post_signs: torch.Tensor,
    hessian_dir: Path | None,
    device: torch.device,
    calib_samples: int = 512,
    w1_sample: torch.Tensor | None = None,
    w3_sample: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build or load full-rank rotated-basis Hessians `(H_w13_rot [H, H], H_w2_rot [I_local, I_local])`.

    Priority:
      1. Pre-captured real model-forward Hessians in `hessian_dir/layer_{L:02d}.pt` (or `layer-{L:03d}.pt`),
         containing `H_w13` `[H, H]` and `H_w2` `[I_global, I_global]` or `[I_local, I_local]`.
      2. Full-rank analytic population covariance (never rank-deficient!) + full-rank SwiGLU H_w2.
    """
    suh = gate_up_suh.to(torch.float32).to(device)
    ps = post_signs.to(torch.float32).to(device)
    d_suh_0 = (
        down_suh_rank[0].to(torch.float32).to(device)
        if down_suh_rank.ndim == 2
        else down_suh_rank.to(torch.float32).to(device)
    )

    hpath = _find_layer_hessian_path(hessian_dir, layer)
    if hpath is not None:
        blob = torch.load(str(hpath), map_location=device, weights_only=True)
        H13_orig = blob["H_w13"].to(torch.float32)
        H13_rot = hadamard_rows(hadamard_rows(H13_orig, 512) * suh[None, :], 128)
        H13_rot = hadamard_cols(hadamard_cols(H13_rot, 512) * suh[:, None], 128)
        H2_raw = blob.get("H_w2")
        if H2_raw is not None:
            H2_orig = H2_raw.to(torch.float32)
            if H2_orig.shape[-1] > local_intermediate:
                c0, c1 = rank * local_intermediate, (rank + 1) * local_intermediate
                H2_orig = H2_orig[c0:c1, c0:c1].contiguous()
            if H2_orig.shape[-1] == local_intermediate:
                H2_rot = hadamard_rows(hadamard_rows(H2_orig * ps[None, :], 128) * d_suh_0[None, :], 128)
                H2_rot = hadamard_cols(hadamard_cols(H2_rot * ps[:, None], 128) * d_suh_0[:, None], 128)
                return H13_rot, H2_rot
        return H13_rot, torch.eye(local_intermediate, dtype=torch.float32, device=device)

    # Full-rank analytic population covariance (avoids rank-N overfitting when calib_samples < H!)
    gen = torch.Generator(device=device).manual_seed(9001 + layer)
    ch_scale = torch.ones(hidden_size, device=device)
    ch_scale[(layer * 17) % 100 :: 100] = 4.0
    ch_scale[(layer * 31) % 500 :: 500] = 8.0
    U_low = torch.randn((hidden_size, 32), generator=gen, device=device) / math.sqrt(32.0)
    U_sc = U_low * ch_scale.unsqueeze(1)
    H13_orig = torch.diag(ch_scale * ch_scale) + 0.25 * (U_sc @ U_sc.T)
    H13_rot = hadamard_rows(hadamard_rows(H13_orig, 512) * suh[None, :], 128)
    H13_rot = hadamard_cols(hadamard_cols(H13_rot, 512) * suh[:, None], 128)

    # Full-rank SwiGLU intermediate covariance (sample >= 2*I_local tokens so H2 is full-rank)
    if w1_sample is not None and w3_sample is not None:
        n_tok = max(int(calib_samples), 2 * local_intermediate)
        X = (
            torch.randn((n_tok, hidden_size), generator=gen, device=device, dtype=torch.float32)
            + 0.5 * (torch.randn((n_tok, 32), generator=gen, device=device) @ U_low.T)
        ) * ch_scale.unsqueeze(0)
        B_s = min(w1_sample.shape[0], 8)
        H2_acc = torch.zeros((local_intermediate, local_intermediate), dtype=torch.float32, device=device)
        for bi in range(B_s):
            g = (X @ w1_sample[bi].T).clamp(max=10.0)
            u = (X @ w3_sample[bi].T).clamp(-10.0, 10.0)
            act = g * torch.sigmoid(g) * u
            d_suh = down_suh_rank[bi].to(torch.float32).to(device).unsqueeze(0)
            a_rot = hadamard_rows(hadamard_rows(act * ps.unsqueeze(0), 128) * d_suh, 128)
            H2_acc += (a_rot.T @ a_rot) / float(n_tok)
        H2_rot = H2_acc / float(B_s)
    else:
        H2_rot = torch.eye(local_intermediate, dtype=torch.float32, device=device)
    return H13_rot, H2_rot


# ---------------------------------------------------------------------------
# Atomic safetensors writer with SHA-256 tensor digests & POSIX_FADV_DONTNEED
# ---------------------------------------------------------------------------
_TORCH_TO_ST_DTYPE = (
    {
        torch.int16: "I16",
        torch.uint8: "U8",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.uint32: "U32",
        torch.int32: "I32",
        torch.int64: "I64",
    }
    if torch is not None
    else {}
)


def save_safetensors_atomic(
    path: Path,
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, str],
    *,
    include_sha256: bool = True,
) -> str:
    """Write a safetensors file atomically with per-tensor `sha256_*` metadata and zero page-cache bloat.

    Returns hex SHA-256 of the written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")

    meta_out = {str(k): str(v) for k, v in metadata.items()}
    ordered_names = sorted(tensors.keys())
    raw_bytes: list[bytes] = []
    header: dict[str, Any] = {}
    offset = 0

    for name in ordered_names:
        t = tensors[name].detach().cpu().contiguous()
        st_dtype = _TORCH_TO_ST_DTYPE[t.dtype]
        # Convert to exact byte buffer cleanly via numpy (handles uint32/int16/float16/uint8)
        if t.dtype == torch.bfloat16:
            buf = t.view(torch.uint16).numpy().tobytes()
        elif t.dtype == torch.uint32:
            buf = t.view(torch.int32).numpy().tobytes()
        else:
            buf = t.numpy().tobytes()
        if include_sha256:
            meta_out[f"sha256_{name}"] = hashlib.sha256(buf).hexdigest()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(buf)],
        }
        raw_bytes.append(buf)
        offset += len(buf)

    header["__metadata__"] = meta_out
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    file_hasher = hashlib.sha256()
    len_prefix = struct.pack("<Q", len(header_bytes))
    file_hasher.update(len_prefix)
    file_hasher.update(header_bytes)

    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, len_prefix)
        os.write(fd, header_bytes)
        for buf in raw_bytes:
            file_hasher.update(buf)
            mv = memoryview(buf)
            written = 0
            while written < len(buf):
                written += os.write(fd, mv[written:])
        _fdatasync_and_drop(fd)
    finally:
        os.close(fd)

    os.replace(tmp_path, path)
    return file_hasher.hexdigest()


def tensor_sha256_bytes(tensor: torch.Tensor) -> str:
    """Exact byte-identical SHA-256 matching `b12x.moe._shared.p8.p8_coupled_scales.tensor_sha256`."""
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def build_p8_sidecar_metadata(
    *,
    layer: int,
    rank: int,
    tp_size: int,
    num_experts: int,
    hidden_size: int,
    local_inter: int,
    global_intermediate: int,
    top_k: int,
    sign_draw: int,
    scale_storage: str,
    hessian_mode: str,
    hessian_reg: float,
    pre_signs: torch.Tensor,
    post_signs: torch.Tensor,
    w13_scale_ue8m0: torch.Tensor | None = None,
    w2_scale_ue8m0: torch.Tensor | None = None,
    expert_rate_u8: torch.Tensor | None = None,
) -> dict[str, str]:
    """Assemble fail-closed metadata passing ALL official b12x P8 & TrellisMX validators.

    When `expert_rate_u8` is provided (mixed K=3/K=4 per-expert rates), emits exact
    `trellismx-p8-coupled-per-expert-rank.v2` metadata (`rate_set`, `experts_k*`,
    `pair_mix_*`, `rate_assignment_sha256`).
    """
    coupled_signs_fp16 = torch.cat(
        (pre_signs.detach().cpu().to(torch.float16), post_signs.detach().cpu().to(torch.float16))
    ).contiguous()
    local_atoms = local_inter // 32
    meta: dict[str, str] = {
        "schema": f"glm53-p8-coupled-h512-h128-tp{tp_size}-rank.v1",
        "component": "p8-coupled-h512-h128-sign-v1",
        "composition_target": "coupled-h512-h128-suh-svh-v1",
        "boundary": "coupled-h512-h128-suh-svh-v1",
        "cast_order": "luke-qsrt-coupled-reference-v1",
        "full_coupled": "true",
        "h512": "normalized-sylvester-512-v1",
        "h128": "normalized-sylvester-128-v1",
        "transform_id": "normalized-h512-outer-h128-inner-sign-draw0-v1",
        "fc1_interleave": "slot0-atom32-slot1-atom32-v1",
        "sign_generator": "qsrt-coupled-signs-v1",
        "sign_draw": str(sign_draw),
        "sign_pre_axis": "1",
        "sign_post_axis": "2",
        "activation": "silu-cap10",
        "law": "procedural-mcg-alpha2",
        "ldlq": "false",
        "compander_scale": "2.0",
        "alphabet": "e4m3",
        "scale": "ue8m0-k32",
        "bits": "3",
        "fc1_scale_plane_order": "up-gate",
        "fc1_trellis_slot_order": "gate-up",
        "hidden": str(hidden_size),
        "hidden_size": str(hidden_size),
        "intermediate_per_rank": str(local_inter),
        "intermediate_size": str(local_inter),
        "local_intermediate_size": str(local_inter),
        "global_intermediate": str(global_intermediate),
        "local_atom_begin": str(rank * local_atoms),
        "tp_slice": "contiguous-atom32-v1",
        "slice_begin": str(rank * local_inter),
        "slice_end": str((rank + 1) * local_inter),
        "experts_start": "0",
        "experts_end": str(num_experts),
        "num_experts": str(num_experts),
        "topk": str(top_k),
        "top_k": str(top_k),
        "world_size": str(tp_size),
        "tp_size": str(tp_size),
        "rank": str(rank),
        "layer": str(layer),
        "gate_up_suh_shared": "true",
        "down_svh_shared": "true",
        "coupled_signs_shared": "true",
        "signed_scales": "true",
        "encoder_transform_sha256": ENCODER_TRANSFORM_SHA256,
        "source_design_sha256": SOURCE_DESIGN_SHA256,
        "sha256_coupled_signs_fp16": tensor_sha256_bytes(coupled_signs_fp16),
        "scale_storage": scale_storage,
        "quantizer_hessian_mode": hessian_mode,
        "quantizer_hessian_reg": str(hessian_reg),
    }
    if expert_rate_u8 is not None:
        rates_cpu = expert_rate_u8.detach().cpu().to(torch.uint8).contiguous()
        rate_codes = (("k2", 0), ("p25", 1), ("k3", 2), ("k4", 3))
        counts = {name: int((rates_cpu == code).sum().item()) for name, code in rate_codes}
        active = [name for name, _ in rate_codes if counts[name] > 0]
        if len(active) < 2:
            raise ValueError(f"Per-expert mixed-rate schema requires >=2 active rates, got {counts}")
        rate_set_str = ",".join(active)
        assign_sha = hashlib.sha256(
            f"layer={layer}:rate_set={rate_set_str}:".encode("utf-8") + rates_cpu.numpy().tobytes()
        ).hexdigest()
        meta["schema"] = "trellismx-p8-coupled-per-expert-rank.v2"
        meta["rate_set"] = rate_set_str
        meta["bits"] = "4" if counts["k4"] > 0 else "3"
        meta["pair_mix_multiplier"] = "1664525"
        meta["pair_mix_increment"] = "1013904223"
        meta["rate_assignment_sha256"] = assign_sha
        for name, _ in rate_codes:
            meta[f"experts_{name}"] = str(counts[name])
    if scale_storage == "csf":
        meta["csf_encoding"] = "ue8m0-row-base-offset1-u32-exceptions.v1"
        if w13_scale_ue8m0 is not None:
            meta["sha256_w13_scale_ue8m0"] = tensor_sha256_bytes(w13_scale_ue8m0)
        if w2_scale_ue8m0 is not None:
            meta["sha256_w2_scale_ue8m0"] = tensor_sha256_bytes(w2_scale_ue8m0)
    return meta


def resolve_hot_k4_experts(
    layer: int,
    num_experts: int,
    *,
    heatmap_path: Path | None = None,
    hot_k4_frac: float = 0.0,
    explicit_experts: list[int] | None = None,
) -> set[int]:
    """Select hot expert IDs promoted to K=4 for opt-in Mixed-K (`trellismx-p8-coupled-per-expert-rank.v2`)."""
    if explicit_experts:
        chosen = {int(e) for e in explicit_experts if 0 <= int(e) < num_experts}
        if 0 < len(chosen) < num_experts:
            return chosen
        return set()
    if hot_k4_frac <= 0.0 or heatmap_path is None or not heatmap_path.is_file():
        return set()
    data = json.loads(heatmap_path.read_text(encoding="utf-8"))
    linfo = data.get("layers", {}).get(str(layer))
    if not isinstance(linfo, dict):
        return set()
    k4_cnt = max(1, min(num_experts - 1, int(round(num_experts * float(hot_k4_frac)))))
    counts = linfo.get("counts")
    if isinstance(counts, list) and len(counts) == num_experts:
        ranked = sorted(range(num_experts), key=lambda eid: (-int(counts[eid]), eid))
        return set(ranked[:k4_cnt])
    top5 = linfo.get("top_5pct_experts")
    if isinstance(top5, list) and top5:
        return {int(e) for e in top5[:k4_cnt] if 0 <= int(e) < num_experts}
    return set()


# ---------------------------------------------------------------------------
# Single-layer quantization driver (emits Rank 0 + Rank 1 `trellismx_tp2` sidecars)
# ---------------------------------------------------------------------------
def quantize_single_layer(
    *,
    layer: int,
    reader: DirectCheckpointReader,
    out_dir: Path,
    backend: TrellisViterbiBackend,
    tp_size: int = 2,
    num_experts: int = DEFAULT_NUM_EXPERTS,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    global_intermediate: int = DEFAULT_GLOBAL_INTERMEDIATE,
    top_k: int = DEFAULT_TOP_K,
    sign_draw: int = 0,
    hessian_mode: str = "auto",
    hessian_reg: float = 0.10,
    hessian_dir: Path | None = None,
    ldlq_w2_mode: str = "auto",
    calib_samples: int = 512,
    scale_storage: str = "csf",
    batch_experts: int = 16,
    expert_limit: int | None = None,
    resume: bool = True,
    measure_quality: bool = True,
    mtp_index: int | None = None,
    hot_k4_experts: set[int] | None = None,
) -> dict[str, Any]:
    """Quantize one backbone (`384` experts) or DSpark MTP (`128` experts) layer into TP=2 sidecars."""
    assert global_intermediate % tp_size == 0
    local_inter = global_intermediate // tp_size
    is_mtp = mtp_index is not None
    source_prefix = "mtp" if is_mtp else "layers"
    source_idx = int(mtp_index) if is_mtp else int(layer)
    meta_layer = (DEFAULT_NUM_LAYERS + int(mtp_index)) if is_mtp else int(layer)
    default_e = DEFAULT_MTP_NUM_EXPERTS if is_mtp else num_experts
    eff_top_k = DEFAULT_MTP_TOP_K if (is_mtp and top_k == DEFAULT_TOP_K) else top_k
    n_exp = expert_limit if expert_limit is not None else default_e
    dev = backend.device

    k4_set = {e for e in (hot_k4_experts or set()) if 0 <= e < n_exp}
    use_mixed_k = 0 < len(k4_set) < n_exp
    expert_rate_u8: torch.Tensor | None = None
    expert_slot_u16: torch.Tensor | None = None
    n_k3 = n_exp - len(k4_set)
    n_k4 = len(k4_set)
    if use_mixed_k:
        expert_rate_u8 = torch.empty((n_exp,), dtype=torch.uint8)
        expert_slot_u16 = torch.empty((n_exp,), dtype=torch.int16)
        s3 = s4 = 0
        for eid in range(n_exp):
            if eid in k4_set:
                expert_rate_u8[eid] = 3  # RATE_CODE["k4"]
                expert_slot_u16[eid] = s4
                s4 += 1
            else:
                expert_rate_u8[eid] = 2  # RATE_CODE["k3"]
                expert_slot_u16[eid] = s3
                s3 += 1

    file_stem = f"mtp_{source_idx:02d}" if is_mtp else f"layer_{meta_layer:02d}"
    log_tag = f"MTP{source_idx}" if is_mtp else f"L{meta_layer:02d}"

    rank_paths = [out_dir / f"{file_stem}_rank{r}.safetensors" for r in range(tp_size)]
    rank_entries = {f"rank{r}": rank_paths[r].name for r in range(tp_size)}
    if resume and all(p.is_file() for p in rank_paths):
        print(f"[{log_tag}] Skipping (already exists): {[p.name for p in rank_paths]}", flush=True)
        out_skip: dict[str, Any] = {
            "layer": meta_layer,
            "skipped": True,
            **rank_entries,
            "files": {p.name: None for p in rank_paths},
        }
        if is_mtp:
            out_skip["mtp_index"] = source_idx
        return out_skip

    t_start = time.time()
    gate_up_suh_cpu, down_svh_cpu, inter_global_cpu = make_layer_sign_vectors(
        meta_layer, hidden_size, n_exp, global_intermediate
    )
    gate_up_suh = gate_up_suh_cpu.to(dev)
    down_svh = down_svh_cpu.to(dev)

    # Pre-allocate rank buffers on CPU (~1.2 GiB per rank for 384 experts)
    h_tiles = hidden_size // 16
    i_tiles = local_inter // 16
    if use_mixed_k:
        rank_w13_trellis_k3 = [torch.empty((2, n_k3, h_tiles, i_tiles, 48), dtype=torch.int16) for _ in range(tp_size)]
        rank_w2_trellis_k3 = [torch.empty((n_k3, i_tiles, h_tiles, 48), dtype=torch.int16) for _ in range(tp_size)]
        rank_w13_trellis_k4 = [torch.empty((2, n_k4, h_tiles, i_tiles, 64), dtype=torch.int16) for _ in range(tp_size)]
        rank_w2_trellis_k4 = [torch.empty((n_k4, i_tiles, h_tiles, 64), dtype=torch.int16) for _ in range(tp_size)]
        rank_w13_trellis = None
        rank_w2_trellis = None
    else:
        rank_w13_trellis = [torch.empty((2, n_exp, h_tiles, i_tiles, 48), dtype=torch.int16) for _ in range(tp_size)]
        rank_w2_trellis = [torch.empty((n_exp, i_tiles, h_tiles, 48), dtype=torch.int16) for _ in range(tp_size)]
        rank_w13_trellis_k3 = rank_w2_trellis_k3 = rank_w13_trellis_k4 = rank_w2_trellis_k4 = None
    rank_w13_scale = [torch.empty((n_exp, 2 * local_inter, hidden_size // 32), dtype=torch.uint8) for _ in range(tp_size)]
    rank_w2_scale = [torch.empty((n_exp, hidden_size, local_inter // 32), dtype=torch.uint8) for _ in range(tp_size)]
    rank_inter_fp16 = [torch.empty((n_exp, 3 * local_inter), dtype=torch.float16) for _ in range(tp_size)]

    rank_signs = [
        rank_local_coupled_signs(
            intermediate=local_inter, rank=r, world_size=tp_size, draw=sign_draw, device=dev
        )
        for r in range(tp_size)
    ]

    # Resolve effective Hessian mode:
    #   auto -> ldlq when real pre-captured layer Hessian exists in --hessian-dir, else none (isotropic optimal)
    effective_hmode = hessian_mode
    if hessian_mode == "auto":
        effective_hmode = "ldlq" if _find_layer_hessian_path(hessian_dir, meta_layer) is not None else "none"

    # Build/load layer Hessians once per layer (if effective_hmode == "ldlq").
    # W1/W3 share the identical residual-stream input space R^5120 across all experts, so
    # layer-shared H_w13 is exact. For W2, each expert has its own private SwiGLU neuron basis:
    # pooling H_w2 across 384 backbone experts introduces cross-expert basis mismatch (empirically
    # -0.81 dB on L33), whereas well-conditioned 128-expert MTP layers gain +0.52 dB.
    # `ldlq_w2_mode="auto"` enables W2 LDLQ only when n_exp <= 128 and top1_eig/trace < 0.05.
    H13_rot: torch.Tensor | None = None
    H2_mid_per_rank: list[torch.Tensor | None] = [None] * tp_size
    H2_rot_fallback_per_rank: list[torch.Tensor | None] = [None] * tp_size
    use_w2_ldlq = False
    if effective_hmode == "ldlq":
        loaded_from_dir = _find_layer_hessian_path(hessian_dir, meta_layer) is not None
        if loaded_from_dir:
            w2_top1_frac: float | None = None
            for r in range(tp_size):
                loaded = load_layer_hessian_components(
                    meta_layer,
                    local_intermediate=local_inter,
                    rank=r,
                    gate_up_suh=gate_up_suh,
                    post_signs=rank_signs[r][1],
                    hessian_dir=hessian_dir,
                    device=dev,
                )
                assert loaded is not None
                h13, h2_mid = loaded
                if r == 0:
                    H13_rot = h13
                    if ldlq_w2_mode == "ldlq":
                        use_w2_ldlq = True
                    elif ldlq_w2_mode == "auto" and n_exp <= 128:
                        eigs = torch.linalg.eigvalsh(h2_mid.to(torch.float32))
                        tr = float(eigs.clamp(min=0.0).sum().item())
                        w2_top1_frac = float(eigs[-1].item()) / max(tr, 1e-12)
                        use_w2_ldlq = w2_top1_frac < 0.05
                if use_w2_ldlq:
                    H2_mid_per_rank[r] = h2_mid
            if ldlq_w2_mode == "auto" and not use_w2_ldlq and w2_top1_frac is not None:
                print(
                    f"[{log_tag}] W2 auto-gate: top1_eig_frac={w2_top1_frac:.4f} >= 0.05 -> isotropic W2",
                    flush=True,
                )
        else:
            # Load a small sample of experts (first 8) to compute self-consistent SwiGLU H_w2 if needed
            use_w2_ldlq = ldlq_w2_mode != "none" and (ldlq_w2_mode == "ldlq" or n_exp <= 128)
            sample_ids = list(range(min(8, n_exp)))
            sw1, sw3, _ = reader.load_layer_experts_mxfp4(source_idx, sample_ids, dev, prefix=source_prefix)
            for r in range(tp_size):
                c0, c1 = r * local_inter, (r + 1) * local_inter
                down_suh_r = inter_global_cpu[sample_ids, 2, c0:c1].to(dev)
                h13, h2 = build_layer_hessians(
                    meta_layer,
                    hidden_size=hidden_size,
                    local_intermediate=local_inter,
                    rank=r,
                    num_experts=n_exp,
                    gate_up_suh=gate_up_suh,
                    down_suh_rank=down_suh_r,
                    post_signs=rank_signs[r][1],
                    hessian_dir=None,
                    device=dev,
                    calib_samples=calib_samples,
                    w1_sample=sw1[:, c0:c1, :],
                    w3_sample=sw3[:, c0:c1, :],
                )
                if r == 0:
                    H13_rot = h13
                if use_w2_ldlq:
                    H2_rot_fallback_per_rank[r] = h2
            del sw1, sw3

    # Quality accumulators
    ref_e_total = 0.0
    err_e_total = 0.0
    h_ref_e_total = 0.0
    h_err_e_total = 0.0

    for e0 in range(0, n_exp, batch_experts):
        e1 = min(e0 + batch_experts, n_exp)
        eids = list(range(e0, e1))
        w1_all, w3_all, w2_all = reader.load_layer_experts_mxfp4(source_idx, eids, dev, prefix=source_prefix)

        for r in range(tp_size):
            c0, c1 = r * local_inter, (r + 1) * local_inter
            w1_r = w1_all[:, c0:c1, :]  # [B, I_local, H]
            w3_r = w3_all[:, c0:c1, :]
            w2_r = w2_all[:, :, c0:c1]  # [B, H, I_local]

            # Apply exact FP16 coupled-gain UE8M0 alignment (+0.47 dB SQNR, ~0% CSF exceptions, 0 extra bits!)
            c13, cd = compute_coupled_ue8m0_alignment_gains(
                w1_r, w3_r, w2_r, npk_std=backend.npk_std, scale_alpha=0.94
            )
            g_svh = (inter_global_cpu[e0:e1, 0, c0:c1].to(dev) * c13.view(-1, 1)).to(torch.float16)
            u_svh = (inter_global_cpu[e0:e1, 1, c0:c1].to(dev) * c13.view(-1, 1)).to(torch.float16)
            d_suh = (inter_global_cpu[e0:e1, 2, c0:c1].to(dev) * cd.view(-1, 1)).to(torch.float16)
            rank_inter_fp16[r][e0:e1, :local_inter] = g_svh.cpu()
            rank_inter_fp16[r][e0:e1, local_inter : 2 * local_inter] = u_svh.cpu()
            rank_inter_fp16[r][e0:e1, 2 * local_inter :] = d_suh.cpu()

            pre_s, post_s = rank_signs[r]
            wg_rot, wu_rot, wd_rot = rotate_expert_weights_coupled(
                w1_r, w3_r, w2_r,
                gate_up_suh=gate_up_suh,
                down_svh=down_svh,
                gate_svh=g_svh,
                up_svh=u_svh,
                down_suh=d_suh,
                pre_signs=pre_s,
                post_signs=post_s,
            )

            need_rec = measure_quality and (e0 == 0)
            H2_rot_batch: torch.Tensor | None = None
            if H2_mid_per_rank[r] is not None:
                H2_rot_batch = rotate_h2_for_experts(H2_mid_per_rank[r], d_suh)
            elif H2_rot_fallback_per_rank[r] is not None:
                H2_rot_batch = H2_rot_fallback_per_rank[r]

            if not use_mixed_k:
                assert rank_w13_trellis is not None and rank_w2_trellis is not None
                p_g, s_g, q_g = quantize_matrices_trellismx(
                    wg_rot, backend, bits=3, H_rot=H13_rot, hessian_reg=hessian_reg, return_recon=need_rec
                )
                p_u, s_u, q_u = quantize_matrices_trellismx(
                    wu_rot, backend, bits=3, H_rot=H13_rot, hessian_reg=hessian_reg, return_recon=need_rec
                )
                p_d, s_d, q_d = quantize_matrices_trellismx(
                    wd_rot, backend, bits=3, H_rot=H2_rot_batch, hessian_reg=hessian_reg, return_recon=need_rec
                )

                # b12x contract:
                #   w13_trellis dim 0 = [gate, up] ("gate-up")
                #   w13_scale_ue8m0 dim 1 = [up, gate] ("up-gate")!
                rank_w13_trellis[r][0, e0:e1] = p_g.cpu()
                rank_w13_trellis[r][1, e0:e1] = p_u.cpu()
                rank_w13_scale[r][e0:e1, :local_inter] = s_u.cpu()
                rank_w13_scale[r][e0:e1, local_inter:] = s_g.cpu()
                rank_w2_trellis[r][e0:e1] = p_d.cpu()
                rank_w2_scale[r][e0:e1] = s_d.cpu()
            else:
                assert (
                    rank_w13_trellis_k3 is not None
                    and rank_w2_trellis_k3 is not None
                    and rank_w13_trellis_k4 is not None
                    and rank_w2_trellis_k4 is not None
                    and expert_slot_u16 is not None
                )
                q_g = torch.empty_like(wg_rot) if need_rec else None
                q_u = torch.empty_like(wu_rot) if need_rec else None
                q_d = torch.empty_like(wd_rot) if need_rec else None
                for rate_bits, w13_bank, w2_bank in (
                    (3, rank_w13_trellis_k3[r], rank_w2_trellis_k3[r]),
                    (4, rank_w13_trellis_k4[r], rank_w2_trellis_k4[r]),
                ):
                    loc_idx = [i for i, eid in enumerate(eids) if ((eid in k4_set) == (rate_bits == 4))]
                    if not loc_idx:
                        continue
                    idx_t = torch.tensor(loc_idx, dtype=torch.long, device=dev)
                    h2_sub = (
                        H2_rot_batch[idx_t]
                        if (H2_rot_batch is not None and H2_rot_batch.ndim == 3)
                        else H2_rot_batch
                    )
                    p_g_s, s_g_s, q_g_s = quantize_matrices_trellismx(
                        wg_rot[idx_t], backend, bits=rate_bits, H_rot=H13_rot, hessian_reg=hessian_reg, return_recon=need_rec
                    )
                    p_u_s, s_u_s, q_u_s = quantize_matrices_trellismx(
                        wu_rot[idx_t], backend, bits=rate_bits, H_rot=H13_rot, hessian_reg=hessian_reg, return_recon=need_rec
                    )
                    p_d_s, s_d_s, q_d_s = quantize_matrices_trellismx(
                        wd_rot[idx_t], backend, bits=rate_bits, H_rot=h2_sub, hessian_reg=hessian_reg, return_recon=need_rec
                    )
                    p_g_c, p_u_c, p_d_c = p_g_s.cpu(), p_u_s.cpu(), p_d_s.cpu()
                    s_g_c, s_u_c, s_d_c = s_g_s.cpu(), s_u_s.cpu(), s_d_s.cpu()
                    for sub_i, li in enumerate(loc_idx):
                        eid = eids[li]
                        slot = int(expert_slot_u16[eid].item())
                        w13_bank[0, slot] = p_g_c[sub_i]
                        w13_bank[1, slot] = p_u_c[sub_i]
                        w2_bank[slot] = p_d_c[sub_i]
                        rank_w13_scale[r][eid, :local_inter] = s_u_c[sub_i]
                        rank_w13_scale[r][eid, local_inter:] = s_g_c[sub_i]
                        rank_w2_scale[r][eid] = s_d_c[sub_i]
                    if need_rec and q_g is not None and q_u is not None and q_d is not None:
                        assert q_g_s is not None and q_u_s is not None and q_d_s is not None
                        q_g[idx_t] = q_g_s
                        q_u[idx_t] = q_u_s
                        q_d[idx_t] = q_d_s

            if need_rec and q_g is not None and q_u is not None and q_d is not None:
                for ref_m, q_m, hm in ((wg_rot, q_g, H13_rot), (wu_rot, q_u, H13_rot), (wd_rot, q_d, H2_rot_batch)):
                    diff = ref_m - q_m
                    ref_e_total += float((ref_m * ref_m).sum().item())
                    err_e_total += float((diff * diff).sum().item())
                    if hm is not None:
                        # Hessian-weighted energy: tr(diff @ H @ diff^T) vs tr(ref @ H @ ref^T)
                        if hm.ndim == 2:
                            h_err_e_total += float(((diff @ hm) * diff).sum().item())
                            h_ref_e_total += float(((ref_m @ hm) * ref_m).sum().item())
                        else:
                            h_err_e_total += float((torch.bmm(diff, hm) * diff).sum().item())
                            h_ref_e_total += float((torch.bmm(ref_m, hm) * ref_m).sum().item())

        del w1_all, w3_all, w2_all
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if n_exp >= 64 and (e1 % 64 == 0 or e1 == n_exp):
            dt_now = time.time() - t_start
            eta_l = dt_now * (n_exp - e1) / max(e1, 1)
            print(f"[{log_tag}] {e1:3d}/{n_exp} experts ({dt_now:.1f}s elapsed, ~{eta_l:.0f}s left)", flush=True)

    # Emit Rank 0 & Rank 1 safetensors
    coupled_draw = torch.full((n_exp,), sign_draw, dtype=torch.uint8)
    file_hashes: dict[str, str] = {}
    file_sizes: dict[str, int] = {}
    csf_exceptions = 0
    csf_total_scales = 0

    for r in range(tp_size):
        if use_mixed_k:
            assert (
                rank_w13_trellis_k3 is not None
                and rank_w2_trellis_k3 is not None
                and rank_w13_trellis_k4 is not None
                and rank_w2_trellis_k4 is not None
                and expert_rate_u8 is not None
                and expert_slot_u16 is not None
            )
            tensors_out: dict[str, torch.Tensor] = {
                "w13_trellis_k3": rank_w13_trellis_k3[r],
                "w2_trellis_k3": rank_w2_trellis_k3[r],
                "w13_trellis_k4": rank_w13_trellis_k4[r],
                "w2_trellis_k4": rank_w2_trellis_k4[r],
                "expert_rate_u8": expert_rate_u8,
                "expert_slot_u16": expert_slot_u16,
                "intermediate_scales_fp16": rank_inter_fp16[r],
                "coupled_sign_draw_u8": coupled_draw,
                "gate_up_suh_fp16": gate_up_suh_cpu,
                "down_svh_fp16": down_svh_cpu,
            }
        else:
            assert rank_w13_trellis is not None and rank_w2_trellis is not None
            tensors_out = {
                "w13_trellis": rank_w13_trellis[r],
                "w2_trellis": rank_w2_trellis[r],
                "intermediate_scales_fp16": rank_inter_fp16[r],
                "coupled_sign_draw_u8": coupled_draw,
                "gate_up_suh_fp16": gate_up_suh_cpu,
                "down_svh_fp16": down_svh_cpu,
            }
        meta_out = build_p8_sidecar_metadata(
            layer=meta_layer,
            rank=r,
            tp_size=tp_size,
            num_experts=n_exp,
            hidden_size=hidden_size,
            local_inter=local_inter,
            global_intermediate=global_intermediate,
            top_k=eff_top_k,
            sign_draw=sign_draw,
            scale_storage=scale_storage,
            hessian_mode=effective_hmode,
            hessian_reg=hessian_reg,
            pre_signs=rank_signs[r][0],
            post_signs=rank_signs[r][1],
            w13_scale_ue8m0=rank_w13_scale[r] if scale_storage == "csf" else None,
            w2_scale_ue8m0=rank_w2_scale[r] if scale_storage == "csf" else None,
            expert_rate_u8=expert_rate_u8 if use_mixed_k else None,
        )
        if is_mtp:
            meta_out["mtp_index"] = str(source_idx)
        if scale_storage == "csf":
            for prefix, plane in (("w13", rank_w13_scale[r]), ("w2", rank_w2_scale[r])):
                rb, bp, exc, exc_idx = encode_row_base_csf_plane(plane)
                csf_exceptions += int(exc.numel())
                csf_total_scales += int(plane.numel())
                tensors_out[f"{prefix}_scale_csf_base"] = rb
                tensors_out[f"{prefix}_scale_csf_bitplane"] = bp
                tensors_out[f"{prefix}_scale_csf_exceptions"] = exc
                tensors_out[f"{prefix}_scale_csf_exc_index"] = exc_idx
        else:
            tensors_out["w13_scale_ue8m0"] = rank_w13_scale[r]
            tensors_out["w2_scale_ue8m0"] = rank_w2_scale[r]

        sha = save_safetensors_atomic(rank_paths[r], tensors_out, meta_out, include_sha256=True)
        file_hashes[rank_paths[r].name] = sha
        file_sizes[rank_paths[r].name] = rank_paths[r].stat().st_size

    elapsed = time.time() - t_start
    sqnr_db = 10.0 * math.log10(ref_e_total / max(err_e_total, 1e-12)) if ref_e_total > 0 else 0.0
    rel_l2 = math.sqrt(err_e_total / max(ref_e_total, 1e-12)) if ref_e_total > 0 else 0.0
    h_sqnr_db = 10.0 * math.log10(h_ref_e_total / max(h_err_e_total, 1e-12)) if h_ref_e_total > 0 else sqnr_db
    h_rel_l2 = math.sqrt(h_err_e_total / max(h_ref_e_total, 1e-12)) if h_ref_e_total > 0 else rel_l2

    stat = {
        "layer": meta_layer,
        "skipped": False,
        "num_experts": n_exp,
        "top_k": eff_top_k,
        "hessian_mode": effective_hmode,
        "ldlq_w2": bool(use_w2_ldlq),
        "scale_storage": scale_storage,
        "elapsed_s": round(elapsed, 2),
        "sqnr_db": round(sqnr_db, 3),
        "w_rel_l2": round(rel_l2, 5),
        "hessian_sqnr_db": round(h_sqnr_db, 3),
        "hessian_rel_l2": round(h_rel_l2, 5),
        "csf_exceptions": csf_exceptions,
        "csf_total_scales": csf_total_scales,
        "rate_set": "k3,k4" if use_mixed_k else "k3",
        "experts_k3": n_k3 if use_mixed_k else n_exp,
        "experts_k4": n_k4 if use_mixed_k else 0,
        **rank_entries,
        "files": file_hashes,
        "bytes": file_sizes,
    }
    if is_mtp:
        stat["mtp_index"] = source_idx
    csf_pct = (100.0 * csf_exceptions / csf_total_scales) if csf_total_scales > 0 else 0.0
    print(
        f"[{log_tag}] DONE in {elapsed:.1f}s | mode={effective_hmode}(w2_ldlq={use_w2_ldlq}) | "
        f"W_SQNR={sqnr_db:.2f}dB (Rel={rel_l2:.4f}) | H_SQNR={h_sqnr_db:.2f}dB (Rel={h_rel_l2:.4f}) | "
        f"CSF_exc={csf_exceptions}/{csf_total_scales} ({csf_pct:.5f}%) | "
        f"size={sum(file_sizes.values()) / 1024**3:.3f} GiB",
        flush=True,
    )
    return stat


# ---------------------------------------------------------------------------
# CLI & layer schedule helpers
# ---------------------------------------------------------------------------
def parse_layer_spec(spec: str, num_layers: int = DEFAULT_NUM_LAYERS) -> list[int]:
    if not spec or not spec.strip():
        return []
    low = spec.strip().lower()
    if low == "none":
        return []
    if low == "all":
        return list(range(num_layers))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            for i in range(int(lo), int(hi) + 1):
                if 0 <= i < num_layers:
                    out.add(i)
        else:
            i = int(part)
            if 0 <= i < num_layers:
                out.add(i)
    return sorted(out)


def compute_target_layers(
    *,
    num_layers: int,
    native_layers: list[int],
    explicit_layers: list[int] | None,
    worker_rank: int,
    num_workers: int,
) -> list[int]:
    native_set = set(native_layers)
    all_quant = [l for l in range(num_layers) if l not in native_set]
    if explicit_layers:
        selected = [l for l in explicit_layers if l not in native_set]
    else:
        selected = all_quant
    if num_workers > 1:
        selected = [l for idx, l in enumerate(selected) if (idx % num_workers) == worker_rank]
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Quantize DeepSeek-V4.1-Flash-1214 routed experts to 100% b12x-compatible TrellisMX K=3 (TP=2)."
    )
    p.add_argument("--model-dir", type=Path, required=True, help="Source DeepSeek-V4.1-Flash-1214 directory")
    p.add_argument("--output-dir", type=Path, required=True, help="Output trellismx_tp2/ directory")
    p.add_argument("--native-layers", type=str, default="0,1,20,39",
                   help="Comma-separated layers kept at 100%% native MXFP4 (default '0,1,20,39' = Hybrid 3.14 bpw; '' = Uniform 3.04 bpw; 'all' = 0 quantized)")
    p.add_argument("--layers", type=str, default="", help="Optional explicit layer subset/ranges (e.g. '2-19' or '33')")
    p.add_argument("--include-mtp", action="store_true",
                   help="Also quantize DSpark/MTP draft layers mtp.0..2 (E=128, topk=3 -> reclaims +0.96 GiB/node with 0 quality loss)")
    p.add_argument("--mtp-only", action="store_true",
                   help="Skip backbone layers and quantize ONLY DSpark/MTP draft layers (mtp.0..2)")
    p.add_argument("--mtp-layers", type=str, default="0,1,2",
                   help="Comma-separated MTP draft layer indices to quantize with --include-mtp/--mtp-only (default '0,1,2')")
    p.add_argument("--worker-rank", "--rank", dest="worker_rank", type=int, default=0,
                   help="2-Spark parallel worker rank (0 or 1; alias --rank)")
    p.add_argument("--num-workers", "--world-size", dest="num_workers", type=int, default=1,
                   help="Total parallel Spark workers (1 or 2; alias --world-size)")
    p.add_argument("--hessian-mode", choices=("auto", "ldlq", "none"), default="auto",
                   help="auto (default: LDLQ when --hessian-dir has real layer Hessians, else optimal isotropic H=I), ldlq, or none")
    p.add_argument("--hessian-reg", type=float, default=0.10, help="Relative diagonal Cholesky damping (default 0.10)")
    p.add_argument("--hessian-dir", type=Path, default=None, help="Optional pre-captured real Hessian directory")
    p.add_argument("--ldlq-w2-mode", choices=("auto", "ldlq", "none"), default="auto",
                   help="W2 LDLQ policy: auto (LDLQ on W1/W3 always; W2 LDLQ only when E<=128 and top1_eig<0.05), ldlq, or none")
    p.add_argument("--hot-k4-heatmap", type=Path, default=None,
                   help="Optional 43L expert_heatmap.json for opt-in Hot-Expert Mixed-K (Top-k4-frac K=4, rest K=3)")
    p.add_argument("--hot-k4-frac", type=float, default=0.0,
                   help="Fraction of hottest experts per layer promoted to K=4 (default 0.0 = Uniform K=3; e.g. 0.05 = 3.09 bpw)")
    p.add_argument("--hot-k4-experts", type=str, default="",
                   help="Optional explicit comma/range expert IDs promoted to K=4 (for deterministic Mixed-K A/B tests)")
    p.add_argument("--calib-samples", type=int, default=512,
                   help="Activation calibration samples per layer when building self-consistent Hessians (default 512)")
    p.add_argument("--scale-storage", choices=("csf", "ue8m0"), default="csf",
                   help="Lossless 1-bit row-base CSF scales (default: 3.039 bpw) or plain uint8 UE8M0 scales (3.25 bpw)")
    p.add_argument("--sign-draw", type=int, default=0, choices=range(8),
                   help="b12x coupled_sign_draw_u8 (default 0 for P8NativeTPMoE validate_coupled_component parity)")
    p.add_argument("--tp-size", type=int, default=2, help="Target TP world size (default 2)")
    p.add_argument("--batch-experts", type=int, default=16, help="Experts quantized per GPU batch")
    p.add_argument("--expert-limit", type=int, default=None, help="Optional cap on experts per layer (for fast tests)")
    p.add_argument("--warmup-steps", type=int, default=16, help="Tail-biting Viterbi warmup steps (default 16)")
    p.add_argument("--viterbi-lib", type=Path, default=None, help="Optional explicit path to libtrellismx_viterbi.so")
    p.add_argument("--resume", dest="resume", action="store_true", default=True,
                   help="Skip layers whose rank-0/rank-1 sidecars already exist (default)")
    p.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing layer sidecars")
    p.add_argument("--wait-for-shards", action="store_true",
                   help="Poll until each assigned layer's source shard finishes downloading (pipelines with download!)")
    default_dev = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    p.add_argument("--device", type=str, default=default_dev)
    p.add_argument("--dry-run", action="store_true", help="Print plan, memory budget, and layer assignment then exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.num_workers < 1 or not (0 <= args.worker_rank < args.num_workers):
        raise SystemExit(f"Invalid worker rank/world size: rank={args.worker_rank}, world_size={args.num_workers}")
    native_layers = parse_layer_spec(args.native_layers, DEFAULT_NUM_LAYERS)
    explicit_layers = parse_layer_spec(args.layers, DEFAULT_NUM_LAYERS) if args.layers else None
    target_layers = (
        []
        if args.mtp_only
        else compute_target_layers(
            num_layers=DEFAULT_NUM_LAYERS,
            native_layers=native_layers,
            explicit_layers=explicit_layers,
            worker_rank=args.worker_rank,
            num_workers=args.num_workers,
        )
    )
    want_mtp = bool(args.include_mtp or args.mtp_only)
    all_mtp = parse_layer_spec(args.mtp_layers, DEFAULT_NUM_MTP_LAYERS) if want_mtp else []
    target_mtp = (
        [m for idx, m in enumerate(all_mtp) if (idx % args.num_workers) == args.worker_rank]
        if args.num_workers > 1
        else all_mtp
    )

    n_native = len(native_layers)
    n_quant = DEFAULT_NUM_LAYERS - n_native
    base_bpw = 3.039 if args.scale_storage == "csf" else 3.250
    hot_frac = max(0.0, min(1.0, float(args.hot_k4_frac)))
    bpw_quant = base_bpw + hot_frac * 1.0
    avg_bpw = (n_native * 4.0625 + n_quant * bpw_quant) / DEFAULT_NUM_LAYERS
    routed_gib_node = 271.791e9 * avg_bpw / 8.0 / (1024 ** 3)
    mtp_note = f" + {len(all_mtp)}L MTP K=3 (-0.96 GiB/node)" if want_mtp else ""
    rate_note = f"Mixed K=3/K=4 ({hot_frac*100:.1f}% K=4)" if (hot_frac > 0.0 or args.hot_k4_experts) else "K=3"
    print(
        f"[trellismx] Plan: {n_quant}L TrellisMX {rate_note} ({args.scale_storage}) + {n_native}L Native MXFP4 {native_layers}{mtp_note} | "
        f"avg={avg_bpw:.3f} bpw ({routed_gib_node:.2f} GiB/node routed + 10.43 GiB native = {routed_gib_node+10.43:.2f} GiB/node)",
        flush=True,
    )
    print(
        f"[trellismx] Worker {args.worker_rank}/{args.num_workers} assigned {len(target_layers)} backbone layer(s): {target_layers}"
        + (f" + {len(target_mtp)} MTP draft layer(s): {target_mtp}" if want_mtp else ""),
        flush=True,
    )
    if args.dry_run:
        return 0

    if torch is None:
        raise RuntimeError("PyTorch is required to run quantization (only --dry-run works without torch).")

    reader = DirectCheckpointReader(args.model_dir)
    device = torch.device(args.device)
    backend = TrellisViterbiBackend(device, lib_path=args.viterbi_lib, warmup_steps=args.warmup_steps)
    print(
        f"[trellismx] Device={device}, CUDA_Viterbi={backend.has_cuda_kernel}, "
        f"SMs={backend.grid_blocks}, NPK_std={backend.npk_std:.4f}",
        flush=True,
    )

    explicit_k4_bb = parse_layer_spec(args.hot_k4_experts, DEFAULT_NUM_EXPERTS) if args.hot_k4_experts else None
    explicit_k4_mtp = parse_layer_spec(args.hot_k4_experts, DEFAULT_MTP_NUM_EXPERTS) if args.hot_k4_experts else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats: list[dict[str, Any]] = []
    for layer in target_layers:
        while not reader.has_layer_shard(layer):
            if not args.wait_for_shards:
                print(f"[L{layer:02d}] Source shard not present yet; skipping (pass --wait-for-shards to wait)", flush=True)
                break
            print(f"[L{layer:02d}] Waiting 30s for source shard...", flush=True)
            time.sleep(30)
        if not reader.has_layer_shard(layer):
            continue
        k4_ids = resolve_hot_k4_experts(
            layer,
            args.expert_limit or DEFAULT_NUM_EXPERTS,
            heatmap_path=args.hot_k4_heatmap,
            hot_k4_frac=hot_frac,
            explicit_experts=explicit_k4_bb,
        )
        st = quantize_single_layer(
            layer=layer,
            reader=reader,
            out_dir=args.output_dir,
            backend=backend,
            tp_size=args.tp_size,
            sign_draw=args.sign_draw,
            hessian_mode=args.hessian_mode,
            hessian_reg=args.hessian_reg,
            hessian_dir=args.hessian_dir,
            ldlq_w2_mode=args.ldlq_w2_mode,
            calib_samples=args.calib_samples,
            scale_storage=args.scale_storage,
            batch_experts=args.batch_experts,
            expert_limit=args.expert_limit,
            resume=args.resume,
            hot_k4_experts=k4_ids,
        )
        stats.append(st)

    mtp_stats: list[dict[str, Any]] = []
    for m_idx in target_mtp:
        while not reader.has_layer_shard(m_idx, prefix="mtp"):
            if not args.wait_for_shards:
                print(f"[MTP{m_idx}] Source shard not present yet; skipping (pass --wait-for-shards to wait)", flush=True)
                break
            print(f"[MTP{m_idx}] Waiting 30s for source shard...", flush=True)
            time.sleep(30)
        if not reader.has_layer_shard(m_idx, prefix="mtp"):
            continue
        k4_ids_mtp = resolve_hot_k4_experts(
            DEFAULT_NUM_LAYERS + m_idx,
            args.expert_limit or DEFAULT_MTP_NUM_EXPERTS,
            heatmap_path=args.hot_k4_heatmap,
            hot_k4_frac=hot_frac,
            explicit_experts=explicit_k4_mtp,
        )
        st = quantize_single_layer(
            layer=DEFAULT_NUM_LAYERS + m_idx,
            mtp_index=m_idx,
            reader=reader,
            out_dir=args.output_dir,
            backend=backend,
            tp_size=args.tp_size,
            num_experts=DEFAULT_MTP_NUM_EXPERTS,
            top_k=DEFAULT_MTP_TOP_K,
            sign_draw=args.sign_draw,
            hessian_mode=args.hessian_mode,
            hessian_reg=args.hessian_reg,
            hessian_dir=args.hessian_dir,
            ldlq_w2_mode=args.ldlq_w2_mode,
            calib_samples=args.calib_samples,
            scale_storage=args.scale_storage,
            batch_experts=args.batch_experts,
            expert_limit=args.expert_limit,
            resume=args.resume,
            hot_k4_experts=k4_ids_mtp,
        )
        mtp_stats.append(st)

    # Write per-worker manifest (safe under 2-Spark rsync) and merge into manifest.json
    if args.num_workers > 1:
        w_path = args.output_dir / f"manifest-worker-{args.worker_rank}.json"
        w_payload: dict[str, Any] = {
            "worker_rank": args.worker_rank,
            "num_workers": args.num_workers,
            "layers": {str(st["layer"]): st for st in stats},
        }
        if mtp_stats:
            w_payload["mtp"] = {str(st["mtp_index"]): st for st in mtp_stats}
        tmp_w = w_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp_w.write_text(json.dumps(w_payload, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_w, w_path)

    manifest_path = args.output_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            manifest = {}
    manifest.setdefault("format", "trellismx_tp2")
    manifest["schema"] = f"glm53-p8-coupled-h512-h128-tp{args.tp_size}-rank.v1"
    manifest["sidecar_pattern"] = "layer_{layer:02d}_rank{rank}.safetensors"
    if want_mtp or manifest.get("mtp"):
        manifest["mtp_sidecar_pattern"] = "mtp_{mtp_index:02d}_rank{rank}.safetensors"
    manifest["law"] = "procedural-mcg-alpha2"
    manifest["alphabet"] = "e4m3"
    manifest["boundary"] = "coupled-h512-h128-suh-svh-v1"
    manifest["bits"] = 3
    manifest["tp_size"] = args.tp_size
    manifest["sign_draw"] = args.sign_draw
    manifest["encoder_transform_sha256"] = ENCODER_TRANSFORM_SHA256
    manifest["source_design_sha256"] = SOURCE_DESIGN_SHA256
    if not args.mtp_only:
        manifest["native_layers"] = native_layers
    manifest["scale_storage"] = args.scale_storage
    manifest["hessian_mode"] = args.hessian_mode
    manifest["calib_samples"] = args.calib_samples
    layers_map = manifest.setdefault("layers", {})

    def _merge_layer_entry(target: dict[str, Any], key: str, entry: dict[str, Any]) -> None:
        existing = target.get(key)
        if entry.get("skipped") and isinstance(existing, dict) and not existing.get("skipped"):
            # Preserve full sqnr_db/bytes/sha256 metadata on --resume while backfilling rankN keys
            for rk, rv in entry.items():
                if rk.startswith("rank"):
                    existing.setdefault(rk, rv)
            return
        target[key] = entry

    for wp in sorted(args.output_dir.glob("manifest-worker-*.json")):
        try:
            wd = json.loads(wp.read_text())
            for lk, lval in wd.get("layers", {}).items():
                if isinstance(lval, dict):
                    _merge_layer_entry(layers_map, str(lk), lval)
            if isinstance(wd.get("mtp"), dict) and wd["mtp"]:
                mtp_map = manifest.setdefault("mtp", {})
                for mk, mval in wd["mtp"].items():
                    if isinstance(mval, dict):
                        _merge_layer_entry(mtp_map, str(mk), mval)
        except Exception:
            pass
    for st in stats:
        _merge_layer_entry(layers_map, str(st["layer"]), st)
    if mtp_stats:
        mtp_map = manifest.setdefault("mtp", {})
        for st in mtp_stats:
            _merge_layer_entry(mtp_map, str(st["mtp_index"]), st)
    tmp_m = manifest_path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_m, manifest_path)
    print(f"[trellismx] Updated manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
