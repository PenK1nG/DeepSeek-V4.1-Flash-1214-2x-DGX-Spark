#!/usr/bin/env python3
"""
Real-silicon NVIDIA GB10 (sm_121a) MoE Roofline Microbenchmark:
  1. `b12x` TrellisMX P8 (K=3 procedural-NPK E4M3 -> sm_121a MXFP8 Tensor Cores)
  2. `spark-ds41f` TileLang native MXFP4 (4.25 bpw E2M1 -> sm_121a MXFP8 x MXFP4)
  3. GB10 48-SM tuning-knob sweep on real Layer 33 sidecar:
       - stock b12x defaults vs compact_scale_storage + csf_inline_scales
       - (csf_inline_scales=True, grouped_tile_m=0 / 64) vs (csf_inline_scales=False, grouped_tile_m=32 / 64)
       - prefill_chunk_tokens=512 vs 0
       - rp2_direct_max_tokens=16 vs 32
       - mac_override=48 vs None
       - small_m_scheduler=True vs False
  4. Optional real-weight Layer 33 parity check: b12x TrellisMX P8 vs TileLang native MXFP4

Geometry: DeepSeek-V4.1-Flash-1214 TP=2 routed experts
  hidden=5120, local_intermediate=1152 (gate_up=2304), experts=384, top_k=6, swiglu_limit=10.0
Token batch sizes M: 1, 6, 16, 32, 48, 96, 192, 384, 768, 2048, 4096
Timing modes: Cold-L2 Eager, Cold-L2 FULL CUDA Graph, and Warm FULL CUDA Graph.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
import traceback
from pathlib import Path

import torch

HIDDEN = 5120
INTER = 1152
EXPERTS = 384
TOPK = 6
SWIGLU_LIMIT = 10.0
DEFAULT_MS = [1, 6, 16, 32, 48, 96, 192, 384, 768, 2048, 4096]

# Exact FLOPs per token for one TP=2 MoE layer (gate+up [5120->2304] + down [1152->5120]) * top_k=6:
#   2 * (5120 * 2304 + 1152 * 5120) * 6 = 2 * 17,694,720 * 6 = 212,336,640 FLOPs/tok (~0.2123 GFLOPs/tok)
FLOPS_PER_TOKEN = 2.0 * (HIDDEN * (2 * INTER) + INTER * HIDDEN) * TOPK


def _import_b12x_p8():
    try:
        from b12x.moe.fused_moe.trellismx_p8_runtime import (
            P8NativeTPMoE,
            P8RuntimeOptions,
            P8TensorSource,
            compile_p8_programs,
        )
        from b12x.moe._shared.p8.launch import P8LaunchConfig
    except ImportError:
        from flashinfer.experimental.b12x.moe.fused_moe.trellismx_p8_runtime import (
            P8NativeTPMoE,
            P8RuntimeOptions,
            P8TensorSource,
            compile_p8_programs,
        )
        from flashinfer.experimental.b12x.moe._shared.p8.launch import P8LaunchConfig
    return P8NativeTPMoE, P8RuntimeOptions, P8TensorSource, compile_p8_programs, P8LaunchConfig


def make_routes(M: int, seed: int = 1214, device: str = "cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed + M)
    # Uniform distinct top-6 routing (worst-case active-expert footprint)
    ids = torch.stack([torch.randperm(EXPERTS, generator=g)[:TOPK] for _ in range(M)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.rand((M, TOPK), generator=g, dtype=torch.float32) + 0.1
    weights = (weights / weights.sum(dim=-1, keepdim=True) * 1.5).to(device=device)
    x = (torch.randn((M, HIDDEN), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.bfloat16)
    return x.contiguous(), ids.contiguous(), weights.contiguous()


def bench_cuda_fn(fn, *, l2_flush: torch.Tensor | None, warmup: int = 6, iters: int = 25) -> float:
    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ts = []
    for k in range(iters):
        if l2_flush is not None:
            l2_flush.fill_(k & 0xFF)
        ev0.record(stream)
        fn()
        ev1.record(stream)
        ev1.synchronize()
        ts.append(ev0.elapsed_time(ev1) * 1000.0)  # us
    ts.sort()
    return ts[len(ts) // 2]


def bench_cudagraph_fn(
    fn,
    out_tensor: torch.Tensor,
    *,
    l2_flush: torch.Tensor,
    warmup: int = 4,
    iters: int = 25,
) -> tuple[float, float, bool]:
    """Capture fn into a FULL CUDA Graph, verify bit-exactness vs eager, and measure cold-L2 & warm replay."""
    # Reference eager output
    out_tensor.zero_()
    fn()
    torch.cuda.synchronize()
    ref_i16 = out_tensor.view(torch.int16).clone()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    # Verify bit-exact replay
    out_tensor.zero_()
    graph.replay()
    torch.cuda.synchronize()
    bit_exact = bool(torch.equal(ref_i16, out_tensor.view(torch.int16)))

    stream = torch.cuda.current_stream()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    # Cold-L2 FULL CUDA Graph (realistic layer-by-layer serving where other 39 layers evict L2)
    ts_cold = []
    for k in range(iters):
        l2_flush.fill_(k & 0xFF)
        ev0.record(stream)
        graph.replay()
        ev1.record(stream)
        ev1.synchronize()
        ts_cold.append(ev0.elapsed_time(ev1) * 1000.0)
    ts_cold.sort()

    # Warm FULL CUDA Graph (isolated replay latency without L2 eviction)
    ts_warm = []
    for _ in range(iters):
        ev0.record(stream)
        graph.replay()
        ev1.record(stream)
        ev1.synchronize()
        ts_warm.append(ev0.elapsed_time(ev1) * 1000.0)
    ts_warm.sort()

    del graph, ref_i16
    return ts_cold[len(ts_cold) // 2], ts_warm[len(ts_warm) // 2], bit_exact


def _read_manifest_sha(sidecar_path: Path) -> tuple[str | None, str | None]:
    manifest_path = sidecar_path.parent / "manifest.json"
    if manifest_path.is_file():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            return m.get("source_design_sha256"), m.get("encoder_transform_sha256")
        except Exception:
            pass
    return None, None


def build_b12x_p8(options_kwargs: dict | None = None, sidecar_path: Path | None = None, device: str = "cuda"):
    P8NativeTPMoE, P8RuntimeOptions, P8TensorSource, _compile, P8LaunchConfig = _import_b12x_p8()

    opts = P8RuntimeOptions(**(options_kwargs or {}))
    launch_config = P8LaunchConfig.serving()
    dev = torch.device(device)

    if sidecar_path is not None and sidecar_path.exists():
        from safetensors import safe_open

        with safe_open(str(sidecar_path), framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
        m_design, m_xform = _read_manifest_sha(sidecar_path)
        layer_id = int(metadata.get("layer", "33"))
        tp_rank = int(metadata.get("rank", "0"))
        design_sha = metadata.get("source_design_sha256") or m_design
        transform_sha = metadata.get("encoder_transform_sha256") or m_xform
        runtime = P8NativeTPMoE(
            sidecar_path,
            device=dev,
            tp_rank=tp_rank,
            world_size=2,
            layer=layer_id,
            hidden=HIDDEN,
            intermediate=INTER,
            topk=TOPK,
            swiglu_limit=SWIGLU_LIMIT,
            options=opts,
            expected_design_sha256=design_sha,
            expected_transform_sha256=transform_sha,
        )
        return runtime, launch_config

    try:
        from b12x.moe._shared.p8.p8_coupled_scales import (
            COMPOSITION_TARGET,
            COUPLED_CAST_ORDER,
            COUPLED_COMPONENT,
            COUPLED_SCHEMA,
            SIGN_DRAW,
            SIGN_GENERATOR,
            TRANSFORM_ID,
            rank_local_coupled_signs,
            tensor_sha256,
        )
    except ImportError:
        from flashinfer.experimental.b12x.moe._shared.p8.p8_coupled_scales import (
            COMPOSITION_TARGET,
            COUPLED_CAST_ORDER,
            COUPLED_COMPONENT,
            COUPLED_SCHEMA,
            SIGN_DRAW,
            SIGN_GENERATOR,
            TRANSFORM_ID,
            rank_local_coupled_signs,
            tensor_sha256,
        )

    g = torch.Generator(device="cpu").manual_seed(1214)
    stream_words = 48
    w13_trellis = torch.randint(
        -32768, 32768, (2, EXPERTS, HIDDEN // 16, INTER // 16, stream_words), generator=g, dtype=torch.int16
    )
    w2_trellis = torch.randint(
        -32768, 32768, (EXPERTS, INTER // 16, HIDDEN // 16, stream_words), generator=g, dtype=torch.int16
    )
    w13_scale = torch.randint(120, 124, (EXPERTS, 2 * INTER, HIDDEN // 32), generator=g, dtype=torch.uint8)
    w2_scale = torch.randint(120, 124, (EXPERTS, HIDDEN, INTER // 32), generator=g, dtype=torch.uint8)

    gate_up_suh = torch.ones((HIDDEN,), dtype=torch.float16)
    inter_scales = torch.ones((EXPERTS, 3 * INTER), dtype=torch.float16)
    down_svh = torch.ones((HIDDEN,), dtype=torch.float16)
    coupled_sign_draw = torch.zeros((EXPERTS,), dtype=torch.uint8)
    signs = rank_local_coupled_signs(intermediate=INTER, rank=0, world_size=2)
    transform_sha = hashlib.sha256(f"{TRANSFORM_ID}:{COMPOSITION_TARGET}".encode()).hexdigest()

    tensors = {
        "w13_trellis": w13_trellis,
        "w2_trellis": w2_trellis,
        "w13_scale_ue8m0": w13_scale,
        "w2_scale_ue8m0": w2_scale,
        "gate_up_suh_fp16": gate_up_suh,
        "intermediate_scales_fp16": inter_scales,
        "down_svh_fp16": down_svh,
        "coupled_sign_draw_u8": coupled_sign_draw,
    }
    metadata = {
        "schema": COUPLED_SCHEMA.replace("tp4", "tp2"),
        "layer": "2",
        "rank": "0",
        "world_size": "2",
        "tp_size": "2",
        "experts": str(EXPERTS),
        "hidden_size": str(HIDDEN),
        "global_intermediate": str(INTER * 2),
        "local_intermediate_size": str(INTER),
        "topk": str(TOPK),
        "bits": "3",
        "law": "procedural-mcg-alpha2",
        "ldlq": "false",
        "component": COUPLED_COMPONENT,
        "composition_target": COMPOSITION_TARGET,
        "boundary": COMPOSITION_TARGET,
        "cast_order": COUPLED_CAST_ORDER,
        "full_coupled": "true",
        "h512": "normalized-sylvester-512-v1",
        "h128": "normalized-sylvester-128-v1",
        "transform_id": TRANSFORM_ID,
        "encoder_transform_sha256": transform_sha,
        "fc1_interleave": "slot0-atom32-slot1-atom32-v1",
        "fc1_scale_plane_order": "up-gate",
        "fc1_trellis_slot_order": "gate-up",
        "sign_generator": SIGN_GENERATOR,
        "sign_draw": str(SIGN_DRAW),
        "sign_pre_axis": "1",
        "sign_post_axis": "2",
        "activation": "silu-cap10",
        "local_atom_begin": "0",
        "tp_slice": "contiguous-atom32-v1",
        "gate_up_suh_shared": "true",
        "down_svh_shared": "true",
        "coupled_signs_shared": "true",
        "signed_scales": "true",
        "sha256_gate_up_suh_fp16": tensor_sha256(gate_up_suh),
        "sha256_intermediate_scales_fp16": tensor_sha256(inter_scales),
        "sha256_down_svh_fp16": tensor_sha256(down_svh),
        "sha256_coupled_signs_fp16": tensor_sha256(signs),
    }

    src = P8TensorSource(tensors, metadata)
    runtime = P8NativeTPMoE(
        src,
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=2,
        hidden=HIDDEN,
        intermediate=INTER,
        topk=TOPK,
        swiglu_limit=SWIGLU_LIMIT,
        options=opts,
        expected_transform_sha256=transform_sha,
    )
    return runtime, launch_config


def run_b12x_bench(
    ms: list[int],
    l2_flush: torch.Tensor,
    options_kwargs: dict | None = None,
    sidecar_path: Path | None = None,
    label: str = "default",
    capture_graphs: bool = True,
    save_outputs_for_ms: dict[int, torch.Tensor] | None = None,
):
    _P8, _Opts, _Src, compile_p8_programs, _Launch = _import_b12x_p8()

    print(f"\n--- b12x TrellisMX P8 ({label}) | opts={options_kwargs or {}} ---")
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    runtime, launch_config = build_b12x_p8(options_kwargs=options_kwargs, sidecar_path=sidecar_path)
    torch.cuda.synchronize()
    weights_mib = (torch.cuda.memory_allocated() - mem_before) / (1024.0 * 1024.0)

    # Pre-compile all relevant P8 arms (direct small-M, grouped M32/M64, chunked prefill)
    max_m = max(ms)
    compile_buckets = sorted({t for t in ({1, 2, 16, 17, 32, 33, 64, 128, 256, 512, max_m} | set(ms)) if t <= max_m})
    max_scratch_bytes = 0
    for tok in compile_buckets:
        programs = compile_p8_programs(runtime.program_spec, tok, 0)
        runtime.install_compiled_programs(programs, tok, config=launch_config)
        specs = runtime.scratch_specs(torch.device("cuda:0"), tok, launch_config)
        max_scratch_bytes = max(max_scratch_bytes, sum(int(s.nbytes) for s in specs))
    t_init = time.perf_counter() - t0
    print(
        f"  Loaded+compiled in {t_init:.2f}s | layer_weights={weights_mib:.1f} MiB | "
        f"max_scratch={max_scratch_bytes / (1024*1024):.2f} MiB | "
        f"csf_inline={getattr(runtime, 'csf_inline_scales', 'n/a')} | "
        f"rp2_max={getattr(runtime, 'rp2_direct_max_tokens', 'n/a')}"
    )

    scratch = torch.empty(max(max_scratch_bytes, 1024), dtype=torch.uint8, device="cuda")

    rows_res = {}
    hdr = (
        f"{'M':>5s} | {'ActExp':>6s} | {'Cold Eager':>10s} | {'Cold Graph':>10s} | "
        f"{'Warm Graph':>10s} | {'Cold TF':>8s} | {'Grph TF':>8s} | {'Exact':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for M in ms:
        x, ids, weights = make_routes(M)
        out = torch.empty_like(x)
        act_exp = int(torch.unique(ids).numel())
        iters = 25 if M <= 384 else (15 if M <= 768 else 10)
        warmup = 6 if M <= 384 else 3

        def call():
            runtime(x, weights, ids, out, scratch=scratch, config=launch_config)

        t_cold = bench_cuda_fn(call, l2_flush=l2_flush, warmup=warmup, iters=iters)
        if save_outputs_for_ms is not None and M in save_outputs_for_ms:
            out.zero_()
            call()
            torch.cuda.synchronize()
            save_outputs_for_ms[M] = out.float().cpu().clone()

        if capture_graphs:
            t_g_cold, t_g_warm, bit_exact = bench_cudagraph_fn(
                call, out, l2_flush=l2_flush, warmup=min(warmup, 4), iters=iters
            )
        else:
            t_g_cold, t_g_warm, bit_exact = float("nan"), float("nan"), True

        flops = FLOPS_PER_TOKEN * M
        tf_cold = (flops / 1e12) / (t_cold * 1e-6)
        tf_g_cold = (flops / 1e12) / (t_g_cold * 1e-6) if capture_graphs else float("nan")
        rows_res[str(M)] = {
            "act_exp": act_exp,
            "cold_eager_us": round(t_cold, 2),
            "cold_graph_us": round(t_g_cold, 2) if capture_graphs else None,
            "warm_graph_us": round(t_g_warm, 2) if capture_graphs else None,
            "cold_tflops": round(tf_cold, 2),
            "graph_cold_tflops": round(tf_g_cold, 2) if capture_graphs else None,
            "graph_bit_exact": bit_exact,
        }
        g_cold_s = f"{t_g_cold:10.1f}" if capture_graphs else f"{'skip':>10s}"
        g_warm_s = f"{t_g_warm:10.1f}" if capture_graphs else f"{'skip':>10s}"
        tf_g_s = f"{tf_g_cold:8.2f}" if capture_graphs else f"{'skip':>8s}"
        print(
            f"{M:5d} | {act_exp:6d} | {t_cold:10.1f} | {g_cold_s} | {g_warm_s} | "
            f"{tf_cold:8.2f} | {tf_g_s} | {'PASS' if bit_exact else 'FAIL':>5s}"
        )
        del x, ids, weights, out

    del scratch, runtime, launch_config
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "options": options_kwargs or {},
        "init_s": round(t_init, 2),
        "weights_mib": round(weights_mib, 2),
        "max_scratch_mib": round(max_scratch_bytes / (1024.0 * 1024.0), 2),
        "rows": rows_res,
    }


def _load_real_native_layer_weights(model_dir: Path, layer_idx: int, tp_rank: int = 0):
    """Load real TP=2 rank shard of `layers.{layer_idx}.ffn.experts.{0..383}.{w1,w2,w3}.{weight,scale}`."""
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    probe_key = f"layers.{layer_idx}.ffn.experts.0.w1.weight"
    if probe_key not in wmap:
        return None
    # Verify all shards needed for this layer are present locally
    shard_to_experts: dict[str, list[int]] = {}
    for e in range(EXPERTS):
        for proj in ("w1", "w2", "w3"):
            for suf in ("weight", "scale"):
                k = f"layers.{layer_idx}.ffn.experts.{e}.{proj}.{suf}"
                sh = wmap.get(k)
                if sh is None or not (model_dir / sh).is_file():
                    return None
                shard_to_experts.setdefault(sh, []).append(e)

    r0 = tp_rank * INTER
    r1 = r0 + INTER
    c0_b = (tp_rank * INTER) // 2
    c1_b = c0_b + INTER // 2
    c0_s = (tp_rank * INTER) // 32
    c1_s = c0_s + INTER // 32

    w13_w = torch.empty((EXPERTS, 2 * INTER, HIDDEN // 2), dtype=torch.uint8)
    w13_s = torch.empty((EXPERTS, 2 * INTER, HIDDEN // 32), dtype=torch.uint8)
    w2_w = torch.empty((EXPERTS, HIDDEN, INTER // 2), dtype=torch.uint8)
    w2_s = torch.empty((EXPERTS, HIDDEN, INTER // 32), dtype=torch.uint8)

    # Open each needed shard once
    needed_shards = sorted({wmap[f"layers.{layer_idx}.ffn.experts.{e}.w1.weight"] for e in range(EXPERTS)}
                           | {wmap[f"layers.{layer_idx}.ffn.experts.{e}.w2.weight"] for e in range(EXPERTS)}
                           | {wmap[f"layers.{layer_idx}.ffn.experts.{e}.w3.weight"] for e in range(EXPERTS)})
    handles = {sh: safe_open(str(model_dir / sh), framework="pt", device="cpu") for sh in needed_shards}
    try:
        for e in range(EXPERTS):
            p = f"layers.{layer_idx}.ffn.experts.{e}"
            w1_w = handles[wmap[f"{p}.w1.weight"]].get_tensor(f"{p}.w1.weight")[r0:r1]
            w1_s = handles[wmap[f"{p}.w1.scale"]].get_tensor(f"{p}.w1.scale")[r0:r1]
            w3_w = handles[wmap[f"{p}.w3.weight"]].get_tensor(f"{p}.w3.weight")[r0:r1]
            w3_s = handles[wmap[f"{p}.w3.scale"]].get_tensor(f"{p}.w3.scale")[r0:r1]
            w2_wt = handles[wmap[f"{p}.w2.weight"]].get_tensor(f"{p}.w2.weight")[:, c0_b:c1_b]
            w2_st = handles[wmap[f"{p}.w2.scale"]].get_tensor(f"{p}.w2.scale")[:, c0_s:c1_s]

            # TileLang DeepSeek-V4.1 expects [gate(w1), up(w3)] along dim 0 of w13
            w13_w[e, :INTER] = w1_w.view(torch.uint8)
            w13_w[e, INTER:] = w3_w.view(torch.uint8)
            w13_s[e, :INTER] = w1_s.view(torch.uint8)
            w13_s[e, INTER:] = w3_s.view(torch.uint8)
            w2_w[e] = w2_wt.view(torch.uint8)
            w2_s[e] = w2_st.view(torch.uint8)
    finally:
        handles.clear()

    return (
        w13_w.to("cuda", non_blocking=False),
        w13_s.to("cuda", non_blocking=False),
        w2_w.to("cuda", non_blocking=False),
        w2_s.to("cuda", non_blocking=False),
    )


def run_tilelang_bench(
    ms: list[int],
    l2_flush: torch.Tensor,
    *,
    native_model_dir: Path | None = None,
    layer_idx: int = 33,
    b12x_ref_outputs: dict[int, torch.Tensor] | None = None,
):
    from spark_ds41.tilelang.linear import cast_mxfp8
    from spark_ds41.tilelang.moe import MoeExpertsV41Plan, workspace_bytes

    print("\n--- spark-ds41f TileLang Native MXFP4 MoE ---")
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    t0 = time.perf_counter()

    real_loaded = False
    if native_model_dir is not None and native_model_dir.exists():
        loaded = _load_real_native_layer_weights(native_model_dir, layer_idx, tp_rank=0)
        if loaded is not None:
            w13_packed, w13_sf, w2_packed, w2_sf = loaded
            del loaded
            real_loaded = True
            print(f"  Loaded REAL Layer {layer_idx} rank-0 MXFP4 weights from {native_model_dir}")

    if not real_loaded:
        g = torch.Generator(device="cuda").manual_seed(1214)
        w13_packed = torch.randint(0, 256, (EXPERTS, 2 * INTER, HIDDEN // 2), generator=g, device="cuda", dtype=torch.uint8)
        w13_sf = torch.randint(120, 124, (EXPERTS, 2 * INTER, HIDDEN // 32), generator=g, device="cuda", dtype=torch.uint8)
        w2_packed = torch.randint(0, 256, (EXPERTS, HIDDEN, INTER // 2), generator=g, device="cuda", dtype=torch.uint8)
        w2_sf = torch.randint(120, 124, (EXPERTS, HIDDEN, INTER // 32), generator=g, device="cuda", dtype=torch.uint8)

    plan = MoeExpertsV41Plan(
        EXPERTS,
        TOPK,
        HIDDEN,
        INTER,
        swiglu_limit=SWIGLU_LIMIT,
        out_dtype=torch.bfloat16,
        idx_dtypes=(torch.int32,),
    )
    plan.declare_kernels()
    weights_prep = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    del w13_packed, w13_sf, w2_packed, w2_sf
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    weights_mib = (torch.cuda.memory_allocated() - mem_before) / (1024.0 * 1024.0)
    t_init = time.perf_counter() - t0
    print(f"  Prepared in {t_init:.2f}s | layer_weights={weights_mib:.1f} MiB | real_weights={real_loaded}")

    rows_res = {}
    parity_res = {}
    hdr = (
        f"{'M':>5s} | {'ActExp':>6s} | {'Cold Eager':>10s} | {'Cold Graph':>10s} | "
        f"{'Warm Graph':>10s} | {'Cold TF':>8s} | {'Grph TF':>8s} | {'Exact':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for M in ms:
        x, ids, route_weights = make_routes(M)
        out = torch.empty_like(x)
        act_exp = int(torch.unique(ids).numel())
        ws_bytes = workspace_bytes(plan.workspace_specs(M, idx_dtype=torch.int32))
        ws = torch.empty((ws_bytes,), dtype=torch.uint8, device="cuda")
        iters = 25 if M <= 384 else (15 if M <= 768 else 10)
        warmup = 6 if M <= 384 else 3

        def call():
            plan.run(cast_mxfp8(x), ids, route_weights, weights_prep, out, ws, None)

        t_cold = bench_cuda_fn(call, l2_flush=l2_flush, warmup=warmup, iters=iters)
        if real_loaded and b12x_ref_outputs is not None and M in b12x_ref_outputs:
            out.zero_()
            call()
            torch.cuda.synchronize()
            tl_f = out.float().cpu()
            p8_f = b12x_ref_outputs[M]
            cos = torch.nn.functional.cosine_similarity(p8_f.flatten(), tl_f.flatten(), dim=0).item()
            err = (p8_f - tl_f).pow(2).sum().item()
            sig = tl_f.pow(2).sum().item()
            sqnr = 10.0 * float(torch.log10(torch.tensor(sig / max(err, 1e-30))).item())
            parity_res[str(M)] = {"cosine": round(cos, 6), "sqnr_db": round(sqnr, 2)}

        t_g_cold, t_g_warm, bit_exact = bench_cudagraph_fn(
            call, out, l2_flush=l2_flush, warmup=min(warmup, 4), iters=iters
        )
        flops = FLOPS_PER_TOKEN * M
        tf_cold = (flops / 1e12) / (t_cold * 1e-6)
        tf_g_cold = (flops / 1e12) / (t_g_cold * 1e-6)
        rows_res[str(M)] = {
            "act_exp": act_exp,
            "cold_eager_us": round(t_cold, 2),
            "cold_graph_us": round(t_g_cold, 2),
            "warm_graph_us": round(t_g_warm, 2),
            "cold_tflops": round(tf_cold, 2),
            "graph_cold_tflops": round(tf_g_cold, 2),
            "graph_bit_exact": bit_exact,
            "workspace_mib": round(ws_bytes / (1024.0 * 1024.0), 2),
        }
        print(
            f"{M:5d} | {act_exp:6d} | {t_cold:10.1f} | {t_g_cold:10.1f} | {t_g_warm:10.1f} | "
            f"{tf_cold:8.2f} | {tf_g_cold:8.2f} | {'PASS' if bit_exact else 'FAIL':>5s}"
        )
        del x, ids, route_weights, out, ws

    if parity_res:
        print(f"\n  Real Layer {layer_idx} numerical parity (b12x TrellisMX P8 3-bit vs TileLang Native MXFP4):")
        for k, v in parity_res.items():
            print(f"    M={k}: cosine={v['cosine']:.6f}, SQNR={v['sqnr_db']:.2f} dB")

    del weights_prep, plan
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "real_weights": real_loaded,
        "init_s": round(t_init, 2),
        "weights_mib": round(weights_mib, 2),
        "rows": rows_res,
        "real_l33_parity_vs_b12x": parity_res,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", type=str, default=",".join(str(m) for m in DEFAULT_MS))
    ap.add_argument("--skip-b12x", action="store_true")
    ap.add_argument("--skip-tilelang", action="store_true")
    ap.add_argument("--tune-sweep", action="store_true", help="Sweep GB10 48-SM P8 tuning knobs")
    ap.add_argument("--sidecar", type=Path, default=None, help="Real layer_XX_rank0.safetensors sidecar")
    ap.add_argument("--native-model-dir", type=Path, default=None, help="Optional checkpoint dir for real L33 MXFP4 weights")
    ap.add_argument("--layer-idx", type=int, default=33)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    prop = torch.cuda.get_device_properties(0)
    sm_count = getattr(prop, "multi_processor_count", getattr(prop, "multiProcessorCount", 0))
    l2_bytes = getattr(prop, "L2_cache_size", getattr(prop, "l2_cache_size", 0))
    print(
        f"Device: {prop.name} (SM {prop.major}.{prop.minor}, {sm_count} SMs, "
        f"L2 {l2_bytes / 1048576:.1f} MiB)"
    )
    print(
        f"Geometry: E={EXPERTS}, H={HIDDEN}, I_local={INTER} (TP=2), topk={TOPK}, "
        f"FLOPs/tok={FLOPS_PER_TOKEN / 1e9:.4f} GFLOPs"
    )

    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    report: dict = {
        "device": prop.name,
        "sm": f"{prop.major}.{prop.minor}",
        "sms": sm_count,
        "l2_mib": round(l2_bytes / 1048576.0, 1),
        "ms": ms,
    }

    b12x_ref_outputs: dict[int, torch.Tensor] = {m: torch.empty(0) for m in (1, 16, 48) if m in ms}

    if not args.skip_b12x:
        # 1. Production GB10 default (compact_scale_storage + compact_input_storage + csf_inline_scales + prefill_chunk_tokens=512)
        prod_opts = {
            "compact_scale_storage": True,
            "compact_input_storage": True,
            "csf_inline_scales": True,
            "grouped_tile_m": 0,
            "prefill_chunk_tokens": 512,
            "rp2_direct_max_tokens": 16,
            "mac_override": None,
        }
        try:
            report["b12x_prod_csf"] = run_b12x_bench(
                ms,
                l2_flush,
                options_kwargs=prod_opts,
                sidecar_path=args.sidecar,
                label="prod_csf (compact+csf+chunk512+tile0)",
                capture_graphs=True,
                save_outputs_for_ms=b12x_ref_outputs,
            )
        except Exception as exc:
            print(f"[WARN] b12x prod_csf failed: {exc}")
            traceback.print_exc()
            report["b12x_prod_csf_error"] = str(exc)

        if args.tune_sweep:
            sweep_ms = [m for m in (1, 16, 32, 48, 192, 384, 768, 2048, 4096) if m in ms]
            sweep_configs = [
                # Stock upstream b12x defaults (no compact storage, no CSF inline, no chunking)
                ("stock_b12x", {}),
                # CSF inline + explicit grouped_tile_m=64
                (
                    "csf_tile_m64",
                    {
                        "compact_scale_storage": True,
                        "compact_input_storage": True,
                        "csf_inline_scales": True,
                        "grouped_tile_m": 64,
                        "prefill_chunk_tokens": 512,
                    },
                ),
                # Non-CSF (UE8M0) + grouped_tile_m=32 (critical M=48..768 comparison!)
                (
                    "nocsf_tile_m32",
                    {
                        "compact_scale_storage": True,
                        "compact_input_storage": True,
                        "csf_inline_scales": False,
                        "grouped_tile_m": 32,
                        "prefill_chunk_tokens": 512,
                    },
                ),
                # Non-CSF (UE8M0) + grouped_tile_m=64
                (
                    "nocsf_tile_m64",
                    {
                        "compact_scale_storage": True,
                        "compact_input_storage": True,
                        "csf_inline_scales": False,
                        "grouped_tile_m": 64,
                        "prefill_chunk_tokens": 512,
                    },
                ),
                # Isolate prefill_chunk_tokens=0 vs 512 at M=768, 2048, 4096
                (
                    "csf_nochunk",
                    {
                        "compact_scale_storage": True,
                        "compact_input_storage": True,
                        "csf_inline_scales": True,
                        "grouped_tile_m": 0,
                        "prefill_chunk_tokens": 0,
                    },
                ),
                # Isolate rp2_direct_max_tokens=32 vs 16 at M=16, 32
                (
                    "csf_rp2_max32",
                    {
                        "compact_scale_storage": True,
                        "compact_input_storage": True,
                        "csf_inline_scales": True,
                        "grouped_tile_m": 0,
                        "prefill_chunk_tokens": 512,
                        "rp2_direct_max_tokens": 32,
                    },
                ),
                # Isolate mac_override=48 vs None
                (
                    "csf_mac48",
                    {
                        "compact_scale_storage": True,
                        "compact_input_storage": True,
                        "csf_inline_scales": True,
                        "grouped_tile_m": 0,
                        "prefill_chunk_tokens": 512,
                        "mac_override": 48,
                    },
                ),
                # Isolate small_m_scheduler=False vs True
                (
                    "csf_no_small_m",
                    {
                        "compact_scale_storage": True,
                        "compact_input_storage": True,
                        "csf_inline_scales": True,
                        "grouped_tile_m": 0,
                        "prefill_chunk_tokens": 512,
                        "small_m_scheduler": False,
                    },
                ),
            ]
            for name, kw in sweep_configs:
                try:
                    # Capture graphs for key decode/verify configs; skip redundant graph captures on pure prefill/ablation sweeps to save time
                    cap_g = name in ("stock_b12x", "nocsf_tile_m32", "csf_rp2_max32", "csf_mac48")
                    report[f"b12x_{name}"] = run_b12x_bench(
                        sweep_ms,
                        l2_flush,
                        options_kwargs=kw,
                        sidecar_path=args.sidecar,
                        label=name,
                        capture_graphs=cap_g,
                    )
                except Exception as exc:
                    print(f"[WARN] b12x sweep {name} failed: {exc}")
                    traceback.print_exc()
                    report[f"b12x_{name}_error"] = str(exc)

    if not args.skip_tilelang:
        try:
            ref_map = {k: v for k, v in b12x_ref_outputs.items() if v.numel() > 0}
            report["tilelang_mxfp4"] = run_tilelang_bench(
                ms,
                l2_flush,
                native_model_dir=args.native_model_dir,
                layer_idx=args.layer_idx,
                b12x_ref_outputs=ref_map if ref_map else None,
            )
        except Exception as exc:
            print(f"[WARN] TileLang bench failed: {exc}")
            traceback.print_exc()
            report["tilelang_mxfp4_error"] = str(exc)

    if args.out_json is not None:
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
