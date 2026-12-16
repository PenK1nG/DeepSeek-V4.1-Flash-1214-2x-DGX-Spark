#!/usr/bin/env python3
"""Stage-B GB10 (sm_121a) Non-MoE FP8/MXFP8 LM-Head Silicon Microbenchmark & Accuracy Gate.

DeepSeek-V4.1-Flash-1214 Non-MoE Audit Summary (all 48 safetensors shards, TP=2):
  - Attention (wq_a/wq_b/wkv/wo_a/wo_b/indexer), shared_experts, and MTP dense
    projections are ALREADY native block-32 F8_E4M3 + UE8M0 (6.56 GiB total =
    ~3.28 GiB/node TP=2) and run directly on TileLangFP8LinearMethod (mxfp8_gemm).
  - Remaining BF16/FP32 non-MoE tensors total only 3.834 GiB (~2.08 GiB/node
    under --language-model-only):
      * head.weight (lm_head)  [129280, 5120] BF16 -> 631.3 MiB/node TP=2 (#1 target!)
      * embed.weight           [129280, 5120] BF16 -> 631.3 MiB/node TP=2 (gather only)
      * ffn.gate.weight x40    [384, 5120]    BF16 -> 150.0 MiB/node (router: keep BF16)
      * hc_attn/hc_ffn x40     [24, 20480]    FP32 -> 150.0 MiB/node (mHC: keep FP32)
      * markov_head + compr.                  BF16 -> 161.2 MiB total

This benchmark measures the exact TP=2 lm_head shard ([64640, 5120]) on NVIDIA GB10
across our c <= 10 + DSpark operating envelope (M = 1, 6, 10, 16, 32, 60):
  1. BF16 baseline (torch.nn.functional.linear — current VLLM_DS41_PACKED_BF16_LM_HEAD=0)
  2. MXFP8 block-32 (F8_E4M3 + UE8M0 scales via TileLang mxfp8_gemm if available,
     plus exact FP32 dequant accuracy reference)
  3. FP8 rowwise / per-tensor via torch._scaled_mm (SM121 native FP8 Tensor Cores)
  4. Optional upstream 12-bit packed_bf16 exact head (spark_ds41.tilelang.vocab)

Outputs cold-L2 CUDA-Graph latency (ms), effective memory bandwidth (GB/s), UMA
footprint (MiB/node), and logit fidelity (Top-1 greedy match %, Top-5 overlap %,
cosine similarity, max abs error, mean KL divergence).

Usage (on GB10 with zero running server contention):
  python3 tests/kernels/bench_nonmoe_fp8_gb10.py \\
      --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \\
      --ms 1,6,10,16,32,60 --iters 40 --json-out nonmoe_fp8_gb10.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

VOCAB_FULL = 129_280
HIDDEN_SIZE = 5_120
DEFAULT_TP = 2
FP8_E4M3_MAX = 448.0


def _load_real_head_weight(model_dir: str, tp_size: int, tp_rank: int) -> tuple[torch.Tensor, str]:
    """Load only this rank's shard of head.weight directly from safetensors without mmap bloat."""
    mdir = Path(model_dir)
    idx_path = mdir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path}")
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index.get("weight_map", {})
    key = None
    for cand in ("head.weight", "lm_head.weight"):
        if cand in weight_map:
            key = cand
            break
    if key is None:
        raise KeyError("Neither head.weight nor lm_head.weight found in model.safetensors.index.json")

    shard_path = mdir / weight_map[key]
    with open(shard_path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        info = hdr[key]
        dtype_str = info["dtype"]
        shape = tuple(int(d) for d in info["shape"])
        s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if dtype_str != "BF16":
            raise ValueError(f"Expected BF16 for {key}, got {dtype_str}")
        rows, cols = shape
        shard_rows = rows // tp_size
        r0 = tp_rank * shard_rows
        byte_start = 8 + hdr_len + s0 + r0 * cols * 2
        byte_len = shard_rows * cols * 2
        fh.seek(byte_start)
        raw = bytearray(byte_len)
        mv = memoryview(raw)
        off = 0
        while off < byte_len:
            got = fh.readinto(mv[off:])
            if not got:
                raise EOFError(f"Unexpected EOF reading {key} from {shard_path}")
            off += got
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    t = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shard_rows, cols).clone()
    return t, f"real:{shard_path.name}:{key}[{r0}:{r0 + shard_rows}]"


def _make_synthetic_head_weight(vocab_shard: int, hidden: int, seed: int = 1214) -> tuple[torch.Tensor, str]:
    """Create a realistic heavy-tailed BF16 LM-head weight (sigma ~ 0.02 + rare outliers)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn((vocab_shard, hidden), generator=g, dtype=torch.float32) * 0.022
    # Inject ~0.1% channel/row outliers typical of DeepSeek final RMSNorm + LM head
    col_scale = torch.exp(torch.randn((1, hidden), generator=g, dtype=torch.float32) * 0.25)
    w.mul_(col_scale)
    return w.to(torch.bfloat16), f"synthetic:normal_heavy_tail[{vocab_shard},{hidden}]"


def _make_realistic_hidden(
    m: int,
    hidden: int,
    w_bf16: torch.Tensor,
    device: torch.device,
    seed: int = 42,
) -> torch.Tensor:
    """Build realistic normalized post-RMSNorm hidden states with realistic top-1 margins.

    Mixing small projections of random vocabulary directions ensures realistic peaked
    softmax distributions (entropy ~ 1-4 nats) so Top-1/Top-5/KL fidelity metrics
    reflect real autoregressive decoding rather than uniform white-noise logits.
    """
    g = torch.Generator(device="cpu").manual_seed(seed + m)
    x = torch.randn((m, hidden), generator=g, dtype=torch.float32)
    # Mix a few vocabulary row directions to produce realistic peaked logit gaps
    v = int(w_bf16.shape[0])
    target_ids = torch.randint(0, v, (m, 4), generator=g)
    w_cpu = w_bf16.detach().cpu().float()
    mix_weights = torch.tensor([12.0, 10.5, 9.0, 7.5], dtype=torch.float32)
    for i in range(m):
        for j in range(4):
            x[i].add_(w_cpu[int(target_ids[i, j])], alpha=float(mix_weights[j]))
    # RMSNorm to unit RMS (DeepSeek final norm scale ~ 1.0)
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    x = (x / rms).to(torch.bfloat16).to(device)
    return x


def quantize_weight_block32_mxfp8(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight into MXFP8 block-32 (F8_E4M3 values + UE8M0 scales).

    Each 32-element block along K gets a power-of-two UE8M0 scale:
      exp = ceil(log2(max_abs / 448.0)) + 127, clamped to [1, 254].
    Returns (w_fp8 [N, K] float8_e4m3fn, scales_u8 [N, K // 32] uint8).
    """
    n, k = w_bf16.shape
    assert k % 32 == 0, f"K={k} must be divisible by 32"
    w_f32 = w_bf16.float().view(n, k // 32, 32)
    amax = w_f32.abs().amax(dim=-1).clamp(min=1e-12)
    # Power-of-two ceil so scaled values stay strictly within [-448, 448]
    raw_exp = torch.ceil(torch.log2(amax / FP8_E4M3_MAX)).to(torch.int32) + 127
    exp_u8 = raw_exp.clamp(1, 254).to(torch.uint8)
    scale_f32 = torch.pow(2.0, exp_u8.to(torch.float32) - 127.0)
    w_q = (w_f32 / scale_f32.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    w_fp8 = w_q.to(torch.float8_e4m3fn).reshape(n, k).contiguous()
    return w_fp8, exp_u8.contiguous()


def quantize_weight_rowwise_fp8(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight into rowwise E4M3 FP8 + FP32 scale for torch._scaled_mm."""
    w_f32 = w_bf16.float()
    amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32)
    w_fp8 = (w_f32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return w_fp8.contiguous(), scale.squeeze(-1).contiguous()


def quantize_weight_pertensor_fp8(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight into per-tensor E4M3 FP8 + scalar FP32 scale."""
    w_f32 = w_bf16.float()
    amax = w_f32.abs().amax().clamp(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32).reshape(1)
    w_fp8 = (w_f32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return w_fp8.contiguous(), scale.contiguous()


def compute_logit_fidelity(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict[str, float]:
    """Compare candidate logits against BF16->FP32 reference logits."""
    ref = ref_logits.float()
    cand = cand_logits.float()
    diff = (cand - ref).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cos = float(F.cosine_similarity(ref, cand, dim=-1).mean().item())

    top1_ref = ref.argmax(dim=-1)
    top1_cand = cand.argmax(dim=-1)
    top1_match = float((top1_ref == top1_cand).float().mean().item())

    top5_ref = ref.topk(5, dim=-1).indices
    top5_cand = cand.topk(5, dim=-1).indices
    overlaps = []
    for i in range(ref.shape[0]):
        s_ref = set(top5_ref[i].tolist())
        s_cand = set(top5_cand[i].tolist())
        overlaps.append(len(s_ref & s_cand) / 5.0)
    top5_overlap = sum(overlaps) / max(1, len(overlaps))

    # KL(P_ref || P_cand) in nats
    log_p = F.log_softmax(ref, dim=-1)
    log_q = F.log_softmax(cand, dim=-1)
    p = log_p.exp()
    kl = float((p * (log_p - log_q)).sum(dim=-1).mean().item())

    return {
        "top1_match_pct": round(top1_match * 100.0, 2),
        "top5_overlap_pct": round(top5_overlap * 100.0, 2),
        "cosine": round(cos, 6),
        "max_abs_err": round(max_abs, 5),
        "mean_abs_err": round(mean_abs, 5),
        "mean_kl_nats": round(kl, 6),
    }


def _bench_cuda_fn(
    fn,
    *,
    l2_flush_buf: torch.Tensor,
    warmup: int = 8,
    iters: int = 40,
    use_graph: bool = True,
) -> dict[str, float]:
    """Time a CUDA callable with cold-L2 flushing (and optional CUDA Graph capture)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    if use_graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        run = g.replay
    else:
        run = fn

    times_ms: list[float] = []
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        # Evict GB10 24 MiB L2 cache before every timed iteration
        l2_flush_buf.zero_()
        ev_start.record()
        run()
        ev_end.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev_start.elapsed_time(ev_end)))

    times_ms.sort()
    mid = len(times_ms) // 2
    p50 = times_ms[mid]
    p10 = times_ms[max(0, int(len(times_ms) * 0.1))]
    mean = sum(times_ms) / len(times_ms)
    return {
        "p50_ms": round(p50, 4),
        "p10_ms": round(p10, 4),
        "mean_ms": round(mean, 4),
    }


def _try_build_tilelang_mxfp8(
    w_bf16: torch.Tensor,
) -> tuple[Any, int] | tuple[None, int]:
    """Attempt to construct a spark_ds41 TileLang block-32 MXFP8 linear projection."""
    try:
        from spark_ds41.tilelang.gemm import (
            mxfp8_gemm,
            mxfp8_gemm_decode,
            pack_scale_words,
            scale_words,
        )
        from spark_ds41.tilelang import pdl
    except Exception:
        return None, 0

    n, k = w_bf16.shape
    # TileLang block-32 weight scales are 32x32 block quantized (N // 32, K // 32)
    # Quantize with 32x32 UE8M0 blocks so it matches spark_ds41.tilelang.gemm exact contract
    if n % 32 != 0 or k % 32 != 0:
        return None, 0

    w_blocks = w_bf16.float().view(n // 32, 32, k // 32, 32)
    amax = w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    exp_u8 = (torch.ceil(torch.log2(amax / FP8_E4M3_MAX)).to(torch.int32) + 127).clamp(1, 254).to(torch.uint8)
    scale_f32 = torch.pow(2.0, exp_u8.to(torch.float32) - 127.0)
    w_q = (w_blocks / scale_f32[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    w_fp8 = w_q.to(torch.float8_e4m3fn).reshape(n, k).contiguous()
    w_sf_packed = pack_scale_words(exp_u8.view(torch.float8_e8m0fnu))

    nbytes = int(w_fp8.numel() * w_fp8.element_size() + w_sf_packed.numel() * w_sf_packed.element_size())

    def make_runner(x_bf16: torch.Tensor):
        m = int(x_bf16.shape[0])
        tile_m = 16 if m <= 16 else (32 if m <= 32 else 64)
        xq = torch.empty((tile_m, k), dtype=torch.float8_e4m3fn, device=x_bf16.device)
        sf = torch.empty((tile_m, 4 * scale_words(k)), dtype=torch.uint8, device=x_bf16.device)
        out_pad = torch.empty((tile_m if m <= 64 else m, n), dtype=torch.bfloat16, device=x_bf16.device)
        gemm = mxfp8_gemm_decode(n, k, tile_m) if m <= 64 else mxfp8_gemm(n, k)

        def run():
            pdl.per_token_cast(
                x_bf16,
                "e4m3",
                32,
                round_sf=True,
                use_packed_ue8m0=True,
                out=(xq[:m], sf[:m]),
            )
            gemm(xq, w_fp8, sf.view(torch.uint32), w_sf_packed, out_pad)
            return out_pad[:m]

        return run, out_pad[:m]

    return make_runner, nbytes


def _try_build_packed_bf16(w_bf16: torch.Tensor) -> tuple[Any, int] | tuple[None, int]:
    """Attempt to build upstream 12-bit lossless packed_bf16 LM head."""
    try:
        from spark_ds41.tilelang.vocab import pack_bf16_weight, packed_vocab_projection, tile_config
    except Exception:
        return None, 0

    n, k = w_bf16.shape
    packed = pack_bf16_weight(w_bf16.clone(), in_place=True)
    nbytes = int(
        packed.values.numel() * packed.values.element_size()
        + packed.exception_rows.numel() * packed.exception_rows.element_size()
        + packed.exception_entries.numel() * packed.exception_entries.element_size()
        + packed.row_offsets.numel() * packed.row_offsets.element_size()
    )

    def make_runner(x_bf16: torch.Tensor):
        m = int(x_bf16.shape[0])
        block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_bf16.device)
        import tilelang.language as T

        kernel = packed_vocab_projection(
            n,
            k,
            packed.exponent_base,
            block_M=block_m,
            out_dtype=T.bfloat16,
            **tile_config(block_m, k),
        )

        def run():
            kernel(
                x_bf16,
                packed.values,
                packed.exception_rows,
                packed.exception_entries,
                packed.row_offsets,
                out,
            )
            return out

        return run, out

    return make_runner, nbytes


def main() -> int:
    ap = argparse.ArgumentParser(description="GB10 Non-MoE FP8/MXFP8 LM-Head Silicon Benchmark")
    ap.add_argument("--model-dir", default="", help="Optional DeepSeek-V4.1-Flash-1214 dir for real head.weight")
    ap.add_argument("--tp-size", type=int, default=DEFAULT_TP)
    ap.add_argument("--tp-rank", type=int, default=0)
    ap.add_argument("--ms", default="1,6,10,16,32,60", help="Comma-separated M batch sizes")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--no-graph", action="store_true", help="Disable CUDA Graph capture")
    ap.add_argument("--skip-packed-bf16", action="store_true", help="Skip 12-bit packed_bf16 comparison")
    ap.add_argument("--json-out", default="", help="Write structured JSON benchmark report")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA device not available. Run this benchmark on NVIDIA GB10 (Stage B).", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    l2_bytes = int(getattr(props, "L2_cache_size", 24 * 1024 * 1024))
    sm_count = int(getattr(props, "multi_processor_count", 0))
    print(f"Device: {props.name} (SMs={sm_count}, L2={l2_bytes / (1024**2):.1f} MiB)")

    vocab_shard = VOCAB_FULL // args.tp_size
    if args.model_dir:
        w_cpu, weight_src = _load_real_head_weight(args.model_dir, args.tp_size, args.tp_rank)
    else:
        w_cpu, weight_src = _make_synthetic_head_weight(vocab_shard, HIDDEN_SIZE)

    n, k = w_cpu.shape
    w_bf16 = w_cpu.to(device)
    del w_cpu
    bf16_bytes = int(w_bf16.numel() * w_bf16.element_size())
    print(f"Weight: {weight_src}, shape=({n}, {k}), BF16={bf16_bytes / (1024**2):.2f} MiB")

    # 3x L2 flush buffer (~72 MiB on GB10)
    l2_flush = torch.empty((max(l2_bytes * 3, 64 * 1024 * 1024) // 4,), dtype=torch.int32, device=device)

    # Prepare FP8 variants
    w_fp8_pt, scale_w_pt = quantize_weight_pertensor_fp8(w_bf16)
    w_fp8_pt_t = w_fp8_pt.t()  # column-major [K, N] required by torch._scaled_mm
    fp8_pt_bytes = int(w_fp8_pt.numel() + 4)

    w_fp8_rw, scale_w_rw = quantize_weight_rowwise_fp8(w_bf16)
    w_fp8_rw_t = w_fp8_rw.t()  # [K, N] col-major
    scale_w_rw_col = scale_w_rw.reshape(1, n)
    fp8_rw_bytes = int(w_fp8_rw.numel() + scale_w_rw.numel() * 4)

    # Reference MXFP8 block-32 weight quantization (for accuracy even if TileLang absent)
    w_mx_fp8, w_mx_sf = quantize_weight_block32_mxfp8(w_bf16)
    mxfp8_bytes = int(w_mx_fp8.numel() + w_mx_sf.numel())

    tl_mxfp8_builder, tl_mxfp8_bytes = _try_build_tilelang_mxfp8(w_bf16)
    packed_bf16_builder, packed_bf16_bytes = (
        (None, 0) if args.skip_packed_bf16 else _try_build_packed_bf16(w_bf16)
    )

    print(
        f"Footprint/node (TP={args.tp_size}): "
        f"BF16={bf16_bytes / (1024**2):.2f} MiB | "
        f"MXFP8(blk32)={mxfp8_bytes / (1024**2):.2f} MiB (-{(bf16_bytes - mxfp8_bytes) / (1024**2):.2f} MiB) | "
        f"FP8(rowwise)={fp8_rw_bytes / (1024**2):.2f} MiB"
        + (f" | PackedBF16={packed_bf16_bytes / (1024**2):.2f} MiB" if packed_bf16_builder else "")
    )

    # Check whether torch._scaled_mm supports rowwise + per-tensor on SM121
    def _supports_scaled_mm(mode: str) -> bool:
        try:
            tx = torch.zeros((16, k), dtype=torch.float8_e4m3fn, device=device)
            if mode == "pertensor":
                sx = torch.ones((1,), dtype=torch.float32, device=device)
                _ = torch._scaled_mm(tx, w_fp8_pt_t, scale_a=sx, scale_b=scale_w_pt, out_dtype=torch.bfloat16)
            else:
                sx = torch.ones((16, 1), dtype=torch.float32, device=device)
                _ = torch._scaled_mm(tx, w_fp8_rw_t, scale_a=sx, scale_b=scale_w_rw_col, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            return True
        except Exception as exc:
            print(f"  [note] torch._scaled_mm ({mode}) unsupported on this build: {exc}")
            return False

    has_smm_pt = _supports_scaled_mm("pertensor")
    has_smm_rw = _supports_scaled_mm("rowwise")

    ms = [int(x.strip()) for x in args.ms.split(",") if x.strip()]
    report: dict[str, Any] = {
        "device": props.name,
        "sm_count": sm_count,
        "l2_mib": round(l2_bytes / (1024**2), 2),
        "weight_source": weight_src,
        "shape": [n, k],
        "tp_size": args.tp_size,
        "memory_mib": {
            "bf16": round(bf16_bytes / (1024**2), 2),
            "mxfp8_block32": round(mxfp8_bytes / (1024**2), 2),
            "fp8_rowwise": round(fp8_rw_bytes / (1024**2), 2),
            "fp8_pertensor": round(fp8_pt_bytes / (1024**2), 2),
            "tilelang_mxfp8_32x32": round(tl_mxfp8_bytes / (1024**2), 2) if tl_mxfp8_builder else None,
            "packed_bf16_12bit": round(packed_bf16_bytes / (1024**2), 2) if packed_bf16_builder else None,
        },
        "results": [],
    }

    print("\n" + "=" * 112)
    print(
        f"{'M':>4} | {'BF16 ms':>8} {'GB/s':>6} | {'FP8-RW ms':>9} {'Spd':>5} {'Top1%':>6} | "
        f"{'TL-MX8 ms':>9} {'Spd':>5} {'Top1%':>6} | {'Pk12 ms':>8} {'Spd':>5}"
    )
    print("-" * 112)

    use_graph = not args.no_graph
    for m in ms:
        x_bf16 = _make_realistic_hidden(m, k, w_bf16, device)
        ref_logits = F.linear(x_bf16, w_bf16)
        torch.cuda.synchronize()

        row_res: dict[str, Any] = {"M": m}

        # 1. BF16 baseline
        out_bf16 = torch.empty((m, n), dtype=torch.bfloat16, device=device)

        def run_bf16():
            torch.mm(x_bf16, w_bf16.t(), out=out_bf16)

        t_bf16 = _bench_cuda_fn(run_bf16, l2_flush_buf=l2_flush, warmup=args.warmup, iters=args.iters, use_graph=use_graph)
        bw_bf16 = (bf16_bytes + m * (k + n) * 2) / (t_bf16["p50_ms"] * 1e-3) / 1e9
        row_res["bf16"] = {**t_bf16, "eff_gbs": round(bw_bf16, 1)}

        # 2. MXFP8 block-32 accuracy check (exact E4M3xE4M3 block-32 simulation)
        x_f32 = x_bf16.float().view(m, k // 32, 32)
        x_amax = x_f32.abs().amax(dim=-1).clamp(min=1e-12)
        x_exp = (torch.ceil(torch.log2(x_amax / FP8_E4M3_MAX)).to(torch.int32) + 127).clamp(1, 254).to(torch.uint8)
        x_sf = torch.pow(2.0, x_exp.to(torch.float32) - 127.0)
        x_dq = (x_f32 / x_sf.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float() * x_sf.unsqueeze(-1)
        w_sf_f32 = torch.pow(2.0, w_mx_sf.to(torch.float32) - 127.0)
        w_dq = w_mx_fp8.float().view(n, k // 32, 32) * w_sf_f32.unsqueeze(-1)
        mxfp8_ref_logits = torch.mm(x_dq.reshape(m, k), w_dq.reshape(n, k).t())
        row_res["mxfp8_block32_fidelity"] = compute_logit_fidelity(ref_logits, mxfp8_ref_logits)
        del x_f32, x_dq, w_dq, mxfp8_ref_logits

        # 3. torch._scaled_mm rowwise FP8 (padded M to 16 for Tensor Core alignment)
        fp8_rw_str = "   N/A   "
        fp8_rw_spd = "  -  "
        fp8_rw_top1 = "  -   "
        if has_smm_rw:
            m_pad = max(16, ((m + 15) // 16) * 16)
            x_pad = torch.zeros((m_pad, k), dtype=torch.bfloat16, device=device)
            x_pad[:m].copy_(x_bf16)

            def run_fp8_rw():
                xf = x_pad.float()
                sx = (xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / FP8_E4M3_MAX).to(torch.float32)
                xq = (xf / sx).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                return torch._scaled_mm(xq, w_fp8_rw_t, scale_a=sx, scale_b=scale_w_rw_col, out_dtype=torch.bfloat16)

            cand = run_fp8_rw()[:m]
            fid = compute_logit_fidelity(ref_logits, cand)
            t_rw = _bench_cuda_fn(run_fp8_rw, l2_flush_buf=l2_flush, warmup=args.warmup, iters=args.iters, use_graph=use_graph)
            spd = t_bf16["p50_ms"] / t_rw["p50_ms"]
            bw_rw = (fp8_rw_bytes + m_pad * k + m_pad * n * 2) / (t_rw["p50_ms"] * 1e-3) / 1e9
            row_res["fp8_rowwise_scaled_mm"] = {**t_rw, "speedup": round(spd, 3), "eff_gbs": round(bw_rw, 1), "fidelity": fid}
            fp8_rw_str = f"{t_rw['p50_ms']:9.4f}"
            fp8_rw_spd = f"{spd:4.2f}x"
            fp8_rw_top1 = f"{fid['top1_match_pct']:5.1f}%"

        # 4. torch._scaled_mm per-tensor FP8
        if has_smm_pt:
            m_pad = max(16, ((m + 15) // 16) * 16)
            x_pad = torch.zeros((m_pad, k), dtype=torch.bfloat16, device=device)
            x_pad[:m].copy_(x_bf16)

            def run_fp8_pt():
                xf = x_pad.float()
                sx = (xf.abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX).to(torch.float32).reshape(1)
                xq = (xf / sx).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                return torch._scaled_mm(xq, w_fp8_pt_t, scale_a=sx, scale_b=scale_w_pt, out_dtype=torch.bfloat16)

            cand_pt = run_fp8_pt()[:m]
            fid_pt = compute_logit_fidelity(ref_logits, cand_pt)
            t_pt = _bench_cuda_fn(run_fp8_pt, l2_flush_buf=l2_flush, warmup=args.warmup, iters=args.iters, use_graph=use_graph)
            row_res["fp8_pertensor_scaled_mm"] = {
                **t_pt,
                "speedup": round(t_bf16["p50_ms"] / t_pt["p50_ms"], 3),
                "fidelity": fid_pt,
            }

        # 5. TileLang block-32 MXFP8 (spark_ds41 native)
        tl_str = "   N/A   "
        tl_spd = "  -  "
        tl_top1 = "  -   "
        if tl_mxfp8_builder is not None:
            try:
                run_tl, out_tl = tl_mxfp8_builder(x_bf16)
                run_tl()
                torch.cuda.synchronize()
                fid_tl = compute_logit_fidelity(ref_logits, out_tl)
                t_tl = _bench_cuda_fn(run_tl, l2_flush_buf=l2_flush, warmup=args.warmup, iters=args.iters, use_graph=use_graph)
                spd_tl = t_bf16["p50_ms"] / t_tl["p50_ms"]
                bw_tl = (tl_mxfp8_bytes + m * k + m * n * 2) / (t_tl["p50_ms"] * 1e-3) / 1e9
                row_res["tilelang_mxfp8"] = {**t_tl, "speedup": round(spd_tl, 3), "eff_gbs": round(bw_tl, 1), "fidelity": fid_tl}
                tl_str = f"{t_tl['p50_ms']:9.4f}"
                tl_spd = f"{spd_tl:4.2f}x"
                tl_top1 = f"{fid_tl['top1_match_pct']:5.1f}%"
            except Exception as exc:
                row_res["tilelang_mxfp8_error"] = str(exc)

        # 6. Upstream 12-bit packed_bf16 exact head (optional comparison)
        pk_str = "   N/A  "
        pk_spd = "  -  "
        if packed_bf16_builder is not None:
            try:
                run_pk, out_pk = packed_bf16_builder(x_bf16)
                run_pk()
                torch.cuda.synchronize()
                fid_pk = compute_logit_fidelity(ref_logits, out_pk)
                t_pk = _bench_cuda_fn(run_pk, l2_flush_buf=l2_flush, warmup=args.warmup, iters=args.iters, use_graph=use_graph)
                spd_pk = t_bf16["p50_ms"] / t_pk["p50_ms"]
                row_res["packed_bf16_12bit"] = {**t_pk, "speedup": round(spd_pk, 3), "fidelity": fid_pk}
                pk_str = f"{t_pk['p50_ms']:8.4f}"
                pk_spd = f"{spd_pk:4.2f}x"
            except Exception as exc:
                row_res["packed_bf16_error"] = str(exc)

        report["results"].append(row_res)
        print(
            f"{m:>4} | {t_bf16['p50_ms']:8.4f} {bw_bf16:6.1f} | {fp8_rw_str} {fp8_rw_spd} {fp8_rw_top1} | "
            f"{tl_str} {tl_spd} {tl_top1} | {pk_str} {pk_spd}"
        )

    print("=" * 112)
    print("MXFP8 block-32 simulated logit fidelity across M:")
    for r in report["results"]:
        f = r["mxfp8_block32_fidelity"]
        print(
            f"  M={r['M']:>2}: top1={f['top1_match_pct']:5.1f}% top5={f['top5_overlap_pct']:5.1f}% "
            f"cos={f['cosine']:.6f} max_err={f['max_abs_err']:.4f} KL={f['mean_kl_nats']:.6f}"
        )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {out_p}")

    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
