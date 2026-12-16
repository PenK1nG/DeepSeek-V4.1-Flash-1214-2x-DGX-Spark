#!/usr/bin/env python3
"""Stage-B 3-Minute Real-Silicon Gate: Uniform K=3 Gen-2 vs 95% K=3 + 5% K=4 Mixed-K on GB10.

Compares two production MoE arms on real DeepSeek-V4.1-Flash-1214 Layer 33 (TP=2:
E=384, H=5120, I=1152, top_k=6, swiglu_limit=10.0) inside b12x P8NativeTPMoE:
  Arm A: 100% Uniform K=3 with GB10 Gen-2 defaults (B12X_P8_UNIFORM_GEN2=1,
         fc1_warps=8, grouped_tile_m=0, rp2_direct_max_tokens=16) -> 3.04 bpw.
  Arm B: 95% K=3 + 5% K=4 Mixed-K (365 K=3 + 19 K=4 experts, rate_set=("k3","k4"),
         schema=trellismx-p8-coupled-per-expert-rank.v2) -> ~3.09 bpw.

Supports EITHER:
  - A real Mixed-K safetensors sidecar via --mixed-sidecar <path> (when quantized), OR
  - Constructing an exact schema-valid in-memory trellismx-p8-coupled-per-expert-rank.v2
    P8TensorSource directly from the existing real Uniform K=3 Layer 33 sidecar
    (promoting the hottest 5% = 19/384 experts to exact K=4 trellis banks so the
    real-silicon kernel timing gate can run immediately with zero quantization wait!).

Tests BOTH:
  - Uniform routing (5% of routes hit K=4 experts)
  - Zipfian hot routing (top-5% hottest experts are the K=4 experts — worst-case
    warp divergence / bandwidth load when hot experts run at K=4!)

Sweeps M = 1, 6, 10, 16, 32, 60, 384, 2048, 4096, 8192 with Cold-L2 flushing +
FULL CUDA Graph capture, and emits an automated PASS/FAIL gate verdict
(threshold: <= +3.0% geometric-mean overhead in c <= 10 envelope M=1..60!).

Usage (on GB10 with zero running server contention):
  python3 tests/kernels/bench_mixed_k_gate_gb10.py \\
      --uniform-sidecar /path/to/layer_33_rank_0.safetensors \\
      --json-out mixed_k_gate_gb10.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch


def _import_b12x():
    for root in ("b12x.moe", "flashinfer.experimental.b12x.moe"):
        try:
            rt_mod = __import__(
                f"{root}.fused_moe.trellismx_p8_runtime",
                fromlist=["P8NativeTPMoE", "P8RuntimeOptions", "compile_p8_programs"],
            )
            nk = __import__(f"{root}._shared.p8.p8_native_kernel", fromlist=["P8NativeTPMoE", "P8TensorSource"])
            opt = __import__(f"{root}._shared.p8.options", fromlist=["P8RuntimeOptions"])
            lch = __import__(f"{root}._shared.p8.launch", fromlist=["P8LaunchConfig"])
            rts = __import__(
                f"{root}._shared.p8.rates",
                fromlist=[
                    "PAIR_MIX_INCREMENT",
                    "PAIR_MIX_MULTIPLIER",
                    "PER_EXPERT_SCHEMA_V2",
                    "RATE_CODE",
                    "RATE_TILE_U32",
                ],
            )
            return nk, opt, lch, rts, rt_mod.compile_p8_programs
        except ImportError:
            continue
    raise ImportError("Could not import b12x P8 modules; run inside the vLLM/b12x environment.")


def _load_safetensors_raw(path: str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors, meta


def _build_in_memory_mixed_k_source(
    uniform_path: str,
    *,
    k4_fraction: float,
    layer_idx: int,
    tp_rank: int,
    world_size: int,
    nk_mod: Any,
    rts_mod: Any,
) -> tuple[Any, dict[str, Any]]:
    """Construct a 100% schema-valid trellismx-p8-coupled-per-expert-rank.v2 P8TensorSource
    from an existing real Uniform K=3 sidecar by promoting experts [0..n_k4-1] to K=4 banks."""
    tensors, orig_meta = _load_safetensors_raw(uniform_path)
    w13_k3 = tensors["w13_trellis"]  # [2, E, H//16, I//16, 48]
    w2_k3 = tensors["w2_trellis"]    # [E, I//16, H//16, 48]

    experts = int(w13_k3.shape[1])
    h_tiles = int(w13_k3.shape[2])
    i_tiles = int(w13_k3.shape[3])
    n_k4 = max(1, min(experts - 1, int(round(experts * k4_fraction))))
    n_k3 = experts - n_k4

    k3_code = int(rts_mod.RATE_CODE["k3"])
    k4_code = int(rts_mod.RATE_CODE["k4"])
    k3_words = 2 * int(rts_mod.RATE_TILE_U32["k3"])  # 48
    k4_words = 2 * int(rts_mod.RATE_TILE_U32["k4"])  # 64

    # Experts [0..n_k4-1] get K=4 (so Zipfian hot routing exercises the K=4 hot set!),
    # experts [n_k4..E-1] stay K=3.
    expert_rate_u8 = torch.empty((experts,), dtype=torch.uint8)
    expert_slot_u16 = torch.empty((experts,), dtype=torch.uint16)
    expert_rate_u8[:n_k4] = k4_code
    expert_rate_u8[n_k4:] = k3_code
    expert_slot_u16[:n_k4] = torch.arange(n_k4, dtype=torch.int32).to(torch.uint16)
    expert_slot_u16[n_k4:] = torch.arange(n_k3, dtype=torch.int32).to(torch.uint16)

    # K=3 bank slices real K=3 trellis streams directly
    w13_bank_k3 = w13_k3[:, n_k4:].contiguous()
    w2_bank_k3 = w2_k3[n_k4:].contiguous()

    # K=4 bank widens real K=3 streams from 48 -> 64 uint32 words/tile (realistic entropy)
    w13_bank_k4 = torch.empty((2, n_k4, h_tiles, i_tiles, k4_words), dtype=w13_k3.dtype)
    w13_bank_k4[..., :k3_words].copy_(w13_k3[:, :n_k4])
    w13_bank_k4[..., k3_words:].copy_(w13_k3[:, :n_k4, :, :, : k4_words - k3_words])

    w2_bank_k4 = torch.empty((n_k4, i_tiles, h_tiles, k4_words), dtype=w2_k3.dtype)
    w2_bank_k4[..., :k3_words].copy_(w2_k3[:n_k4])
    w2_bank_k4[..., k3_words:].copy_(w2_k3[:n_k4, :, :, : k4_words - k3_words])

    assign_sha = hashlib.sha256(
        f"mixed-k-gate:layer={layer_idx}:rank={tp_rank}:k4={n_k4}:k3={n_k3}".encode("utf-8")
    ).hexdigest()

    out_tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": expert_rate_u8,
        "expert_slot_u16": expert_slot_u16,
        "w13_trellis_k3": w13_bank_k3,
        "w2_trellis_k3": w2_bank_k3,
        "w13_trellis_k4": w13_bank_k4,
        "w2_trellis_k4": w2_bank_k4,
        "gate_up_suh_fp16": tensors["gate_up_suh_fp16"].contiguous(),
        "intermediate_scales_fp16": tensors["intermediate_scales_fp16"].contiguous(),
        "down_svh_fp16": tensors["down_svh_fp16"].contiguous(),
    }
    if "coupled_sign_draw_u8" in tensors:
        out_tensors["coupled_sign_draw_u8"] = tensors["coupled_sign_draw_u8"].contiguous()

    # Preserve either UE8M0 or row-base CSF scales cleanly
    for key in (
        "w13_scale_ue8m0",
        "w2_scale_ue8m0",
        "w13_scale_csf_base",
        "w13_scale_csf_bitplane",
        "w13_scale_csf_exceptions",
        "w13_scale_csf_exc_index",
        "w2_scale_csf_base",
        "w2_scale_csf_bitplane",
        "w2_scale_csf_exceptions",
        "w2_scale_csf_exc_index",
    ):
        if key in tensors:
            out_tensors[key] = tensors[key].contiguous()

    meta: dict[str, str] = {
        "schema": str(rts_mod.PER_EXPERT_SCHEMA_V2),
        "layer": str(orig_meta.get("layer", layer_idx)),
        "rank": str(orig_meta.get("rank", tp_rank)),
        "world_size": str(orig_meta.get("world_size", world_size)),
        "tp_size": str(orig_meta.get("world_size", world_size)),
        "rate_set": "k3,k4",
        "experts_k2": "0",
        "experts_p25": "0",
        "experts_k3": str(n_k3),
        "experts_k4": str(n_k4),
        "experts_k5": "0",
        "alphabet": "e4m3",
        "compander_scale": "2.0",
        "scale": "ue8m0-k32",
        "law": "procedural-mcg-alpha2",
        "pair_mix_multiplier": str(rts_mod.PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(rts_mod.PAIR_MIX_INCREMENT),
        "rate_assignment_sha256": assign_sha,
    }
    for passthrough in ("csf_encoding", "sha256_w13_scale_ue8m0", "sha256_w2_scale_ue8m0"):
        if passthrough in orig_meta:
            meta[passthrough] = orig_meta[passthrough]

    src = nk_mod.P8TensorSource(out_tensors, meta)
    info = {
        "source": f"in_memory_promoted:{Path(uniform_path).name}",
        "experts_total": experts,
        "experts_k3": n_k3,
        "experts_k4": n_k4,
        "avg_trellis_bits": round((n_k3 * 3.0 + n_k4 * 4.0) / experts, 4),
    }
    return src, info


def _make_routing(
    m: int,
    experts: int,
    top_k: int,
    mode: str,
    device: torch.device,
    hot_experts: list[int] | None = None,
    seed: int = 1214,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic top-k routing (uniform or Zipfian hot on hot_experts)."""
    g = torch.Generator(device="cpu").manual_seed(seed + m * 17 + (0 if mode == "uniform" else 999))
    if mode == "uniform":
        scores = torch.rand((m, experts), generator=g, dtype=torch.float32)
    elif mode == "zipfian":
        # Place the heaviest Zipfian ranks directly onto the K=4 hot experts so the
        # gate tests the real-world skewed-hot-expert regime.
        ranks = torch.arange(1, experts + 1, dtype=torch.float32)
        rank_probs = ranks.pow(-1.05)
        rank_probs = rank_probs / rank_probs.sum()
        if hot_experts:
            hot_set = set(hot_experts)
            order = list(hot_experts) + [e for e in range(experts) if e not in hot_set]
            probs = torch.empty((experts,), dtype=torch.float32)
            for r_idx, eid in enumerate(order):
                probs[eid] = rank_probs[r_idx]
        else:
            probs = rank_probs
        # Gumbel-top-k without replacement
        u = torch.rand((m, experts), generator=g, dtype=torch.float32).clamp(min=1e-7, max=1.0 - 1e-7)
        scores = torch.log(probs).unsqueeze(0) - torch.log(-torch.log(u))
    else:
        raise ValueError(f"Unknown routing mode: {mode}")

    _, ids = torch.topk(scores, top_k, dim=-1)
    weights = torch.softmax(torch.randn((m, top_k), generator=g, dtype=torch.float32), dim=-1)
    return ids.to(torch.int32).to(device).contiguous(), weights.to(torch.float32).to(device).contiguous()


def _bench_runtime_arm(
    arm_name: str,
    runtime: Any,
    launch_cfg: Any,
    compile_p8_programs: Any,
    ms: list[int],
    routing_modes: list[str],
    *,
    experts: int,
    hidden: int,
    top_k: int,
    hot_experts: list[int],
    device: torch.device,
    l2_flush: torch.Tensor,
    warmup: int,
    iters: int,
    use_graph: bool,
) -> dict[str, Any]:
    """Compile once, allocate static arena, and measure cold-L2 CUDA-Graph latency across M."""
    eff_spec = runtime.launch_spec(launch_cfg)
    max_scratch = 0
    for m in ms:
        programs = compile_p8_programs(eff_spec, m, 0)
        runtime.install_compiled_programs(programs, m, config=launch_cfg)
        specs = runtime.scratch_specs(device, m, launch_cfg)
        max_scratch = max(max_scratch, sum(int(s.nbytes) for s in specs))
    arena = torch.empty((max_scratch,), dtype=torch.uint8, device=device)

    hot_mask_cpu = torch.zeros((experts,), dtype=torch.bool)
    for eid in hot_experts:
        if 0 <= eid < experts:
            hot_mask_cpu[eid] = True
    hot_mask = hot_mask_cpu.to(device)

    results: dict[str, dict[int, dict[str, float]]] = {mode: {} for mode in routing_modes}
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    for mode in routing_modes:
        for m in ms:
            g = torch.Generator(device="cpu").manual_seed(777 + m)
            x = (torch.randn((m, hidden), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(device)
            ids, weights = _make_routing(m, experts, top_k, mode, device, hot_experts=hot_experts)
            out = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)

            def call():
                runtime(x, weights, ids, out, scratch=arena, config=launch_cfg)

            for _ in range(warmup):
                call()
            torch.cuda.synchronize()

            if use_graph and m <= 512:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        call()
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                run = cg.replay
            else:
                cg = None
                run = call

            # Fewer iters for huge prefill M to keep total gate runtime <= 3 min
            eff_iters = max(8, iters // 2) if m >= 2048 else iters
            times: list[float] = []
            for _ in range(eff_iters):
                l2_flush.zero_()
                ev0.record()
                run()
                ev1.record()
                torch.cuda.synchronize()
                times.append(float(ev0.elapsed_time(ev1)))
            times.sort()
            p50 = times[len(times) // 2]
            p10 = times[max(0, int(len(times) * 0.1))]
            mean = sum(times) / len(times)
            k4_route_pct = float(hot_mask[ids.long()].float().mean().item() * 100.0)
            results[mode][m] = {
                "p50_ms": round(p50, 4),
                "p10_ms": round(p10, 4),
                "mean_ms": round(mean, 4),
                "k4_route_share_pct": round(k4_route_pct, 1),
            }
            del x, ids, weights, out, cg

    del arena
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm": arm_name,
        "rate_set": list(getattr(runtime, "rate_set", ())),
        "per_expert_rates": bool(getattr(runtime, "per_expert_rates", False)),
        "scratch_mib": round(max_scratch / (1024**2), 2),
        "timings": results,
    }


def _source_has_csf(source: Any) -> bool:
    if isinstance(source, (str, Path)):
        from safetensors import safe_open

        with safe_open(str(source), framework="pt", device="cpu") as f:
            return "w13_scale_csf_base" in set(f.keys())
    if hasattr(source, "keys"):
        return "w13_scale_csf_base" in set(source.keys())
    return False


def _extract_k4_experts(source: Any, k4_code: int, default_count: int) -> list[int]:
    try:
        if isinstance(source, (str, Path)):
            from safetensors import safe_open

            with safe_open(str(source), framework="pt", device="cpu") as f:
                if "expert_rate_u8" in set(f.keys()):
                    rates = f.get_tensor("expert_rate_u8")
                    return [int(i) for i in torch.nonzero(rates == k4_code, as_tuple=False).flatten().tolist()]
        elif hasattr(source, "get_tensor"):
            rates = source.get_tensor("expert_rate_u8")
            return [int(i) for i in torch.nonzero(rates == k4_code, as_tuple=False).flatten().tolist()]
    except Exception:
        pass
    return list(range(default_count))


def _build_runtime(
    source: Any,
    *,
    layer_idx: int,
    tp_rank: int,
    world_size: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    expected_xform: str | None,
    csf_inline_mode: str,
    device: torch.device,
    nk_mod: Any,
    opt_mod: Any,
    lch_mod: Any,
) -> tuple[Any, Any]:
    if csf_inline_mode == "auto":
        use_csf = _source_has_csf(source)
    else:
        use_csf = csf_inline_mode in ("1", "true", "yes", "on")

    opts = opt_mod.P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=use_csf,
        grouped_tile_m=0,
        prefill_chunk_tokens=0,
        rp2_direct_max_tokens=16,
    )
    launch_cfg = lch_mod.P8LaunchConfig(fc1_warps=8, fc1_pipeline_stages=2)
    kwargs: dict[str, Any] = dict(
        layer=layer_idx,
        tp_rank=tp_rank,
        world_size=world_size,
        hidden=hidden,
        intermediate=intermediate,
        topk=top_k,
        swiglu_limit=10.0,
        device=device,
        options=opts,
    )
    if expected_xform:
        kwargs["expected_transform_sha256"] = expected_xform
    rt = nk_mod.P8NativeTPMoE(source, **kwargs)
    return rt, launch_cfg


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-B GB10 Gate: Uniform K=3 Gen-2 vs 95% K=3 + 5% K=4 Mixed-K")
    ap.add_argument("--uniform-sidecar", required=True, help="Path to real Layer 33 Uniform K=3 rank-0 safetensors")
    ap.add_argument("--mixed-sidecar", default="", help="Optional real Mixed-K sidecar; if omitted, builds schema-valid in-memory Mixed-K")
    ap.add_argument("--k4-fraction", type=float, default=0.05, help="Fraction of experts promoted to K=4 (default 0.05 = 19/384)")
    ap.add_argument("--layer", type=int, default=33)
    ap.add_argument("--tp-rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--intermediate", type=int, default=1152)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--ms", default="1,6,10,16,32,60,384,2048,4096,8192")
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--gate-threshold-pct", type=float, default=3.0, help="Max allowed Mixed-K overhead % in c<=10 envelope")
    ap.add_argument("--csf-inline", default="auto", choices=("auto", "0", "1"), help="CSF inline weight scales mode")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    # Enforce GB10 Gen-2 defaults for uniform K=3 apples-to-apples gate
    os.environ.setdefault("B12X_P8_UNIFORM_GEN2", "1")
    os.environ.setdefault("B12X_P8_FC1_PREFILL_CTAS_PER_SM", "1")
    os.environ.setdefault("B12X_P8_SELECT_TILE_M32_MAX", "256")

    if not torch.cuda.is_available():
        print("ERROR: CUDA device not available. Run on GB10 during Stage B.", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    l2_bytes = int(getattr(props, "L2_cache_size", 24 * 1024 * 1024))
    sm_count = int(getattr(props, "multi_processor_count", 0))
    print(f"Device: {props.name} (SMs={sm_count}, L2={l2_bytes / (1024**2):.1f} MiB)")

    nk_mod, opt_mod, lch_mod, rts_mod, compile_p8_programs = _import_b12x()

    # Read transform sha256 from sibling manifest or metadata
    from safetensors import safe_open

    with safe_open(args.uniform_sidecar, framework="pt", device="cpu") as f:
        u_meta = dict(f.metadata() or {})
    expected_xform = u_meta.get("encoder_transform_sha256")
    manifest_p = Path(args.uniform_sidecar).parent / "manifest.json"
    if not expected_xform and manifest_p.is_file():
        expected_xform = json.loads(manifest_p.read_text(encoding="utf-8")).get("encoder_transform_sha256")

    ms = [int(x.strip()) for x in args.ms.split(",") if x.strip()]
    routing_modes = ["uniform", "zipfian"]
    l2_flush = torch.empty((max(l2_bytes * 3, 64 * 1024 * 1024) // 4,), dtype=torch.int32, device=device)

    # Resolve Mixed-K source upfront so both arms test the exact same K=4 hot expert set
    if args.mixed_sidecar:
        mixed_src: Any = args.mixed_sidecar
        mixed_info = {"source": f"real_sidecar:{args.mixed_sidecar}"}
    else:
        mixed_src, mixed_info = _build_in_memory_mixed_k_source(
            args.uniform_sidecar,
            k4_fraction=args.k4_fraction,
            layer_idx=args.layer,
            tp_rank=args.tp_rank,
            world_size=args.world_size,
            nk_mod=nk_mod,
            rts_mod=rts_mod,
        )
    hot_experts = _extract_k4_experts(mixed_src, int(rts_mod.RATE_CODE["k4"]), max(1, round(384 * args.k4_fraction)))
    print(f"K=4 hot expert set ({len(hot_experts)} experts): {hot_experts[:10]}{'...' if len(hot_experts) > 10 else ''}")

    # --- Arm A: 100% Uniform K=3 Gen-2 ---
    print("\n[Arm A] Loading 100% Uniform K=3 Gen-2 (fc1_warps=8)...")
    t0 = time.perf_counter()
    rt_u, cfg_u = _build_runtime(
        args.uniform_sidecar,
        layer_idx=args.layer,
        tp_rank=args.tp_rank,
        world_size=args.world_size,
        hidden=args.hidden,
        intermediate=args.intermediate,
        top_k=args.top_k,
        expected_xform=expected_xform,
        csf_inline_mode=args.csf_inline,
        device=device,
        nk_mod=nk_mod,
        opt_mod=opt_mod,
        lch_mod=lch_mod,
    )
    print(f"  Loaded in {time.perf_counter() - t0:.2f}s (experts={rt_u.experts}, rate_set={rt_u.rate_set})")
    arm_a = _bench_runtime_arm(
        "uniform_k3_gen2",
        rt_u,
        cfg_u,
        compile_p8_programs,
        ms,
        routing_modes,
        experts=int(rt_u.experts),
        hidden=args.hidden,
        top_k=args.top_k,
        hot_experts=hot_experts,
        device=device,
        l2_flush=l2_flush,
        warmup=args.warmup,
        iters=args.iters,
        use_graph=not args.no_graph,
    )
    experts_total = int(rt_u.experts)
    del rt_u
    gc.collect()
    torch.cuda.empty_cache()

    # --- Arm B: 95% K=3 + 5% K=4 Mixed-K ---
    print(f"\n[Arm B] Loading Mixed-K ({len(hot_experts)}/{experts_total} K=4 experts)...")
    t0 = time.perf_counter()
    rt_m, cfg_m = _build_runtime(
        mixed_src,
        layer_idx=args.layer,
        tp_rank=args.tp_rank,
        world_size=args.world_size,
        hidden=args.hidden,
        intermediate=args.intermediate,
        top_k=args.top_k,
        expected_xform=None,  # per-expert v2 validates rate_assignment_sha256
        csf_inline_mode=args.csf_inline,
        device=device,
        nk_mod=nk_mod,
        opt_mod=opt_mod,
        lch_mod=lch_mod,
    )
    print(f"  Loaded in {time.perf_counter() - t0:.2f}s (experts={rt_m.experts}, rate_set={rt_m.rate_set}, info={mixed_info})")
    arm_b = _bench_runtime_arm(
        "mixed_k3_95_k4_5",
        rt_m,
        cfg_m,
        compile_p8_programs,
        ms,
        routing_modes,
        experts=experts_total,
        hidden=args.hidden,
        top_k=args.top_k,
        hot_experts=hot_experts,
        device=device,
        l2_flush=l2_flush,
        warmup=args.warmup,
        iters=args.iters,
        use_graph=not args.no_graph,
    )
    del rt_m
    gc.collect()
    torch.cuda.empty_cache()

    # --- Comparison Table & Gate Verdict ---
    comparisons: dict[str, list[dict[str, Any]]] = {}
    envelope_ratios: list[float] = []
    all_ratios: list[float] = []

    for mode in routing_modes:
        print(f"\n=== Routing: {mode.upper()} (Cold-L2, {'CUDA Graph' if not args.no_graph else 'Eager'}) ===")
        print(f"{'M':>6} | {'Uniform K=3 (ms)':>16} | {'Mixed K3/K4 (ms)':>16} | {'Overhead %':>10} | {'K=4 Share':>10}")
        print("-" * 71)
        rows_out = []
        for m in ms:
            ta = arm_a["timings"][mode][m]["p50_ms"]
            tb = arm_b["timings"][mode][m]["p50_ms"]
            ratio = tb / ta
            overhead_pct = (ratio - 1.0) * 100.0
            share = arm_b["timings"][mode][m]["k4_route_share_pct"]
            print(f"{m:>6} | {ta:16.4f} | {tb:16.4f} | {overhead_pct:+9.2f}% | {share:9.1f}%")
            rows_out.append({
                "M": m,
                "uniform_k3_ms": ta,
                "mixed_k3_k4_ms": tb,
                "overhead_pct": round(overhead_pct, 2),
                "k4_route_share_pct": share,
            })
            all_ratios.append(ratio)
            if m <= 60:
                envelope_ratios.append(ratio)
        comparisons[mode] = rows_out

    geomean_env_pct = (math.exp(sum(math.log(r) for r in envelope_ratios) / len(envelope_ratios)) - 1.0) * 100.0
    geomean_all_pct = (math.exp(sum(math.log(r) for r in all_ratios) / len(all_ratios)) - 1.0) * 100.0
    gate_pass = geomean_env_pct <= args.gate_threshold_pct

    print("\n" + "=" * 72)
    print(f"c <= 10 Envelope (M=1..60) Geomean Overhead: {geomean_env_pct:+.2f}% (gate <= +{args.gate_threshold_pct:.1f}%)")
    print(f"All-M (M=1..8192)          Geomean Overhead: {geomean_all_pct:+.2f}%")
    print(f"MIXED-K SILICON GATE VERDICT: {'PASS (SHIP MIXED-K!)' if gate_pass else 'FAIL (KEEP UNIFORM K=3!)'}")
    print("=" * 72)

    report = {
        "device": props.name,
        "sm_count": sm_count,
        "l2_mib": round(l2_bytes / (1024**2), 2),
        "uniform_sidecar": args.uniform_sidecar,
        "mixed_info": mixed_info,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "comparisons": comparisons,
        "summary": {
            "envelope_m1_60_geomean_overhead_pct": round(geomean_env_pct, 2),
            "all_m_geomean_overhead_pct": round(geomean_all_pct, 2),
            "gate_threshold_pct": args.gate_threshold_pct,
            "gate_pass": gate_pass,
        },
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
