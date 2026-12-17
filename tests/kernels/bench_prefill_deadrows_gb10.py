#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real-silicon GB10 (sm_121a) Prefill Audit + DeadRows Calibration for DeepSeek-V4.1-Flash-1214.

Mode ``--mode prefill-sizes``:
  Measures exact b12x P8 scratch arena + staging bytes, Cold-L2 runtime (us, ms/40L, TFLOPS)
  at M = 2048, 3072, 4096, 6144, 8192 (uniform & Zipfian), sub-kernel profiler breakdown
  at M = 2048 & 4096, and non-MoE helper costs (ds41_mxfp8_dequant_bf16, eager_shared copy,
  simulated shared_experts sequential vs aux_stream overlap).

Mode ``--mode prefill-sweep``:
  Sweeps P8LaunchConfig & P8RuntimeOptions axes at M = 2048, 4096 (each in an isolated
  subprocess so env vars & b12x compile cache stay clean) with cosine parity vs baseline.

Mode ``--mode deadrows``:
  1. Verifies interior -1 topk_ids safety & exactness across ALL b12x P8 arms
     (grouped_rp2 M=2,6,12,16; m16_1plane/m32 M=32,48,60; m64 M=60/512):
       - Interior all--1 rows (w=0 AND stale w!=0)
       - Mixed valid + -1 slots in the same row
       - Combined with libexpert_budget.so (p=0.95, p=0.90)
       - Degenerate all--1 batch (0 live rows)
       - Both skip_zero_scatter=False and skip_zero_scatter=True
  2. Calibrates empirical GB10 Cold-L2 CUDA Graph row_cost slope:
       - Native unpadded M = 1, 2, 3, 4, 5, 6
       - Fixed M = 6 padded graph with live = 1..6 (trailing & interior -1)
       - Fixed M = 16 padded graph with live = 1, 4, 8, 12, 16
       - Fixed M = 32 padded graph with live = 6, 12, 18, 24, 32
       - Fixed M = 60 padded graph with live = 10, 20, 30, 40, 50, 60 (interior per-req tails)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HIDDEN = 5120
INTER = 1152
EXPERTS = 384
TOPK = 6
SWIGLU_LIMIT = 10.0
FLOPS_PER_TOKEN = 2.0 * (HIDDEN * (2 * INTER) + INTER * HIDDEN) * TOPK


def _import_p8():
    try:
        from b12x.moe.fused_moe.trellismx_p8_runtime import (
            P8NativeTPMoE,
            P8RuntimeOptions,
            compile_p8_programs,
        )
        from b12x.moe._shared.p8.launch import P8LaunchConfig
        from b12x.moe._shared.p8.plan import launch_spec
    except ImportError:
        from flashinfer.experimental.b12x.moe.fused_moe.trellismx_p8_runtime import (
            P8NativeTPMoE,
            P8RuntimeOptions,
            compile_p8_programs,
        )
        from flashinfer.experimental.b12x.moe._shared.p8.launch import P8LaunchConfig
        from flashinfer.experimental.b12x.moe._shared.p8.plan import launch_spec
    return P8NativeTPMoE, P8RuntimeOptions, compile_p8_programs, P8LaunchConfig, launch_spec


def _make_routes(M: int, seed: int = 1214, skewed: bool = False):
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed + M * 17)
    if skewed:
        ranks = torch.arange(1, EXPERTS + 1, dtype=torch.float32)
        probs = ranks.pow(-0.7)
        probs = probs / probs.sum()
        ids = torch.multinomial(probs.expand(M, -1), TOPK, replacement=False, generator=g).to(
            device="cuda", dtype=torch.int32
        )
    else:
        ids = torch.stack([torch.randperm(EXPERTS, generator=g)[:TOPK] for _ in range(M)]).to(
            device="cuda", dtype=torch.int32
        )
    weights = torch.rand((M, TOPK), generator=g, dtype=torch.float32) + 0.1
    weights = (weights / weights.sum(dim=-1, keepdim=True) * 2.5).to(device="cuda")
    x = (torch.randn((M, HIDDEN), generator=g, dtype=torch.float32) * 0.5).to(
        device="cuda", dtype=torch.bfloat16
    )
    return x.contiguous(), ids.contiguous(), weights.contiguous()


def _load_runtime(sidecar: Path, options_kw: dict[str, Any], launch_kw: dict[str, Any]):
    import torch
    from safetensors import safe_open

    P8NativeTPMoE, P8RuntimeOptions, compile_p8_programs, P8LaunchConfig, launch_spec = _import_p8()
    with safe_open(str(sidecar), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})

    opts_all = dict(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        prefill_chunk_tokens=0,
    )
    opts_all.update(options_kw)
    opts = P8RuntimeOptions(**opts_all)
    lcfg = P8LaunchConfig(**launch_kw) if launch_kw else P8LaunchConfig.serving()
    dev = torch.device("cuda:0")
    runtime = P8NativeTPMoE(
        sidecar,
        device=dev,
        tp_rank=int(metadata.get("rank", "0")),
        world_size=2,
        layer=int(metadata.get("layer", "33")),
        hidden=HIDDEN,
        intermediate=INTER,
        topk=TOPK,
        swiglu_limit=SWIGLU_LIMIT,
        options=opts,
        expected_design_sha256=metadata.get("source_design_sha256"),
        expected_transform_sha256=metadata.get("encoder_transform_sha256"),
    )
    eff_spec = launch_spec(runtime.program_spec, lcfg)
    return runtime, lcfg, eff_spec, compile_p8_programs


def _compile_and_scratch(runtime, lcfg, eff_spec, compile_p8_programs, buckets: list[int]):
    import torch

    dev = torch.device("cuda:0")
    per_m: dict[int, dict[str, Any]] = {}
    max_scratch = 0
    for tok in sorted(set(buckets)):
        programs = compile_p8_programs(eff_spec, tok, 0)
        runtime.install_compiled_programs(programs, tok, config=lcfg)
        specs = runtime.scratch_specs(dev, tok, lcfg)
        total = sum(int(s.nbytes) for s in specs)
        max_scratch = max(max_scratch, total)
        per_m[tok] = {
            "total_bytes": total,
            "total_mib": round(total / 1048576.0, 2),
            "specs": [
                {
                    "name": getattr(s, "name", str(idx)),
                    "nbytes": int(s.nbytes),
                    "mib": round(int(s.nbytes) / 1048576.0, 2),
                }
                for idx, s in enumerate(specs)
                if int(s.nbytes) >= 1024 * 1024
            ],
        }
    return max_scratch, per_m


def _bench_cold_eager(fn, l2_flush, warmup: int, iters: int) -> dict[str, float]:
    import torch

    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ts: list[float] = []
    for k in range(iters):
        l2_flush.fill_(k & 0xFF)
        ev0.record(stream)
        fn()
        ev1.record(stream)
        ev1.synchronize()
        ts.append(ev0.elapsed_time(ev1) * 1000.0)
    ts.sort()
    return {
        "median_us": round(statistics.median(ts), 2),
        "min_us": round(ts[0], 2),
        "p90_us": round(ts[int(0.9 * (len(ts) - 1))], 2),
    }


def _bench_graph_cold_warm(fn, l2_flush, warmup: int = 5, iters: int = 30) -> tuple[float, float]:
    import torch

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    stream = torch.cuda.current_stream()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ts_cold: list[float] = []
    for k in range(iters):
        l2_flush.fill_(k & 0xFF)
        ev0.record(stream)
        g.replay()
        ev1.record(stream)
        ev1.synchronize()
        ts_cold.append(ev0.elapsed_time(ev1) * 1000.0)
    ts_warm: list[float] = []
    for _ in range(iters):
        ev0.record(stream)
        g.replay()
        ev1.record(stream)
        ev1.synchronize()
        ts_warm.append(ev0.elapsed_time(ev1) * 1000.0)
    del g
    return round(statistics.median(ts_cold), 2), round(statistics.median(ts_warm), 2)


def _run_prefill_sizes(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    dev = torch.device("cuda:0")
    t0 = time.perf_counter()
    runtime, lcfg, eff_spec, compile_p8_programs = _load_runtime(args.sidecar, {}, {})
    # Compile representative buckets + requested ms
    max_scratch, scratch_map = _compile_and_scratch(runtime, lcfg, eff_spec, compile_p8_programs, ms)
    t_init = time.perf_counter() - t0
    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)

    print(
        f"\n== Prefill Sizes & Scratch Audit (init={t_init:.2f}s, "
        f"GEN2={os.environ.get('B12X_P8_UNIFORM_GEN2', '1')}, "
        f"M32_MAX={os.environ.get('B12X_P8_SELECT_TILE_M32_MAX', '256')}) =="
    )
    out: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "cuda": str(torch.version.cuda),
        "weights_allocated_mib": round(torch.cuda.memory_allocated() / 1048576.0, 2),
        "init_s": round(t_init, 2),
        "sizes": {},
        "helpers": {},
        "profiler_m4096": [],
    }
    print(f"Weights + L2 flush allocated: {out['weights_allocated_mib']:.1f} MiB")

    for M in ms:
        s_info = scratch_map[M]
        scratch = torch.empty(max(s_info["total_bytes"], 1024), dtype=torch.uint8, device=dev)
        staging_bytes = M * HIDDEN * 2 * 2 + M * TOPK * (4 + 4)  # x_bf16 + p8_out + ids + w
        row_entry: dict[str, Any] = {
            "scratch_mib": s_info["total_mib"],
            "staging_mib": round(staging_bytes / 1048576.0, 2),
            "scratch_plus_staging_mib": round((s_info["total_bytes"] + staging_bytes) / 1048576.0, 2),
            "large_scratch_specs": s_info["specs"],
        }
        for skewed, tag in ((False, "uniform"), (True, "zipf")):
            x, ids, w = _make_routes(M, skewed=skewed)
            y = torch.empty_like(x)
            act_exp = int(torch.unique(ids).numel())
            iters = 10 if M <= 4096 else 6
            warmup = 3
            stats = _bench_cold_eager(
                lambda: runtime(x, w, ids, y, scratch=scratch, config=lcfg),
                l2_flush,
                warmup=warmup,
                iters=iters,
            )
            tf = round((FLOPS_PER_TOKEN * M / 1e12) / (stats["median_us"] * 1e-6), 2)
            row_entry[tag] = {
                **stats,
                "act_exp": act_exp,
                "ms_40L": round(stats["median_us"] * 40.0 / 1000.0, 2),
                "tflops": tf,
            }
            print(
                f"  M={M:4d} [{tag:7s}] act={act_exp:3d} | scratch={s_info['total_mib']:6.1f} MiB "
                f"stage={row_entry['staging_mib']:5.1f} MiB | med={stats['median_us']:8.1f} us "
                f"({stats['median_us']*40/1000:6.1f} ms/40L) | {tf:5.2f} TFLOPS"
            )
            if M in (2048, 4096) and tag == "zipf":
                print(f"    large scratch specs (>1 MiB): {s_info['specs']}")
            del x, ids, w, y

        # Measure non-MoE helper costs at M=2048 & M=4096
        if M in (2048, 4096):
            h_entry: dict[str, Any] = {}
            x, ids, w = _make_routes(M, skewed=True)
            y = torch.empty_like(x)
            shared_out = torch.randn_like(x)

            # 1. p8_out.copy_(eager_shared)
            st_copy = _bench_cold_eager(lambda: y.copy_(shared_out), l2_flush, warmup=5, iters=20)
            h_entry["copy_shared_us"] = st_copy["median_us"]
            h_entry["copy_shared_ms_40L"] = round(st_copy["median_us"] * 40 / 1000.0, 2)

            # 2. p8_out.add_(shared_out)
            st_add = _bench_cold_eager(lambda: y.add_(shared_out), l2_flush, warmup=5, iters=20)
            h_entry["add_shared_us"] = st_add["median_us"]
            h_entry["add_shared_ms_40L"] = round(st_add["median_us"] * 40 / 1000.0, 2)

            # 3. skip_zero_scatter=True vs False inside P8NativeTPMoE
            st_szs = _bench_cold_eager(
                lambda: runtime(x, w, ids, y, scratch=scratch, config=lcfg, skip_zero_scatter=True),
                l2_flush,
                warmup=3,
                iters=10,
            )
            h_entry["p8_skip_zero_scatter_us"] = st_szs["median_us"]

            # 4. ds41_mxfp8_dequant_bf16
            vals = torch.empty((M, HIDDEN), dtype=torch.uint8, device=dev).random_(0, 255)
            scales = torch.empty((M, HIDDEN // 32), dtype=torch.uint8, device=dev).fill_(127)
            try:
                sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "csrc"))
                import fused_hadamard_mxfp8 as fhm

                if fhm.is_available():
                    st_dq = _bench_cold_eager(
                        lambda: fhm.mxfp8_dequant_bf16(vals, scales, m=M, k=HIDDEN, out_bf16=x),
                        l2_flush,
                        warmup=5,
                        iters=20,
                    )
                    h_entry["mxfp8_dequant_us"] = st_dq["median_us"]
                    h_entry["mxfp8_dequant_ms_40L"] = round(st_dq["median_us"] * 40 / 1000.0, 2)
            except Exception as exc:
                h_entry["mxfp8_dequant_err"] = str(exc)

            # 5. Simulated shared_experts (BF16 GEMM proxy: [M,5120]x[5120,2304] + silu + [M,1152]x[1152,5120])
            #    sequential vs overlapped on aux_stream
            w_gu = torch.randn((2 * INTER, HIDDEN), dtype=torch.bfloat16, device=dev) * 0.02
            w_dn = torch.randn((HIDDEN, INTER), dtype=torch.bfloat16, device=dev) * 0.02
            aux = torch.cuda.Stream()
            ev_s = torch.cuda.Event()
            ev_e = torch.cuda.Event()

            def _run_shared():
                gu = torch.nn.functional.linear(x, w_gu)
                g0, g1 = gu.chunk(2, dim=-1)
                act = torch.nn.functional.silu(g0.clamp(max=10.0)) * g1.clamp(-10.0, 10.0)
                return torch.nn.functional.linear(act, w_dn)

            st_sh_only = _bench_cold_eager(_run_shared, l2_flush, warmup=3, iters=10)
            h_entry["shared_bf16_proxy_us"] = st_sh_only["median_us"]
            h_entry["shared_bf16_proxy_ms_40L"] = round(st_sh_only["median_us"] * 40 / 1000.0, 2)

            def _seq_with_copy():
                so = _run_shared()
                y.copy_(so)
                runtime(x, w, ids, y, scratch=scratch, config=lcfg, skip_zero_scatter=True)

            def _seq_inplace_alias():
                so = _run_shared()
                runtime(x, w, ids, so, scratch=scratch, config=lcfg, skip_zero_scatter=True)

            def _overlap_aux():
                cur = torch.cuda.current_stream()
                ev_s.record(cur)
                with torch.cuda.stream(aux):
                    aux.wait_event(ev_s)
                    so = _run_shared()
                    ev_e.record(aux)
                runtime(x, w, ids, y, scratch=scratch, config=lcfg, skip_zero_scatter=False)
                cur.wait_event(ev_e)
                y.add_(so)

            st_seq_cp = _bench_cold_eager(_seq_with_copy, l2_flush, warmup=3, iters=8)
            st_seq_al = _bench_cold_eager(_seq_inplace_alias, l2_flush, warmup=3, iters=8)
            st_ovl = _bench_cold_eager(_overlap_aux, l2_flush, warmup=3, iters=8)
            h_entry["seq_with_copy_us"] = st_seq_cp["median_us"]
            h_entry["seq_inplace_alias_us"] = st_seq_al["median_us"]
            h_entry["overlap_aux_us"] = st_ovl["median_us"]
            h_entry["alias_save_us"] = round(st_seq_cp["median_us"] - st_seq_al["median_us"], 2)
            h_entry["overlap_save_vs_copy_us"] = round(st_seq_cp["median_us"] - st_ovl["median_us"], 2)
            out["helpers"][str(M)] = h_entry
            print(
                f"    helpers M={M}: copy={h_entry['copy_shared_us']}us "
                f"({h_entry['copy_shared_ms_40L']}ms/40L), add={h_entry['add_shared_us']}us, "
                f"dequant={h_entry.get('mxfp8_dequant_us')}us, "
                f"shared_proxy={h_entry['shared_bf16_proxy_us']}us | "
                f"seq+copy={st_seq_cp['median_us']}us vs alias={st_seq_al['median_us']}us "
                f"(save {h_entry['alias_save_us']}us = {h_entry['alias_save_us']*40/1000:.2f}ms/40L) | "
                f"overlap={st_ovl['median_us']}us (save {h_entry['overlap_save_vs_copy_us']}us)"
            )

            # 6. Sub-kernel profiler breakdown at M=4096
            if M == 4096:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    runtime(x, w, ids, y, scratch=scratch, config=lcfg, skip_zero_scatter=False)
                    torch.cuda.synchronize()
                print("    == torch.profiler CUDA breakdown (M=4096 Zipf, 1 layer) ==")
                for evt in sorted(prof.key_averages(), key=lambda e: e.device_time_total, reverse=True)[:15]:
                    if evt.device_time_total > 10:
                        name_short = evt.key[:96]
                        out["profiler_m4096"].append({
                            "name": name_short,
                            "count": evt.count,
                            "cuda_us": round(evt.device_time_total, 2),
                        })
                        print(f"      {evt.device_time_total:8.1f} us  x{evt.count:2d}  {name_short}")

            del x, ids, w, y, shared_out, vals, scales, w_gu, w_dn

        out["sizes"][str(M)] = row_entry
        del scratch
        torch.cuda.empty_cache()

    return out


def _run_prefill_sweep_worker(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    cfg = json.loads(args.config_json)
    label = cfg["label"]
    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    dev = torch.device("cuda:0")
    t0 = time.perf_counter()
    runtime, lcfg, eff_spec, compile_p8_programs = _load_runtime(
        args.sidecar, cfg.get("options", {}), cfg.get("launch", {})
    )
    chunk = int(cfg.get("options", {}).get("prefill_chunk_tokens", 0) or 0)
    buckets = list(ms)
    if chunk > 0:
        buckets.append(chunk)
    max_scratch, scratch_map = _compile_and_scratch(runtime, lcfg, eff_spec, compile_p8_programs, buckets)
    t_init = time.perf_counter() - t0
    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)

    res: dict[str, Any] = {
        "label": label,
        "env": cfg.get("env", {}),
        "options": cfg.get("options", {}),
        "launch": cfg.get("launch", {}),
        "init_s": round(t_init, 2),
        "max_scratch_mib": round(max_scratch / 1048576.0, 2),
        "ms": {},
    }
    ref_map = (
        torch.load(str(args.compare_ref), map_location="cpu", weights_only=True)
        if args.compare_ref and Path(args.compare_ref).is_file()
        else {}
    )
    dump_map: dict[str, Any] = {}

    for M in ms:
        req_m = min(M, chunk) if chunk > 0 else M
        s_bytes = scratch_map[req_m]["total_bytes"] if req_m in scratch_map else max_scratch
        scratch = torch.empty(max(s_bytes, 1024), dtype=torch.uint8, device=dev)
        entry: dict[str, Any] = {"scratch_mib": round(s_bytes / 1048576.0, 2)}
        for skewed, tag in ((True, "zipf"), (False, "uniform")):
            x, ids, w = _make_routes(M, skewed=skewed)
            y = torch.empty_like(x)
            iters = 10 if M <= 4096 else 6
            st = _bench_cold_eager(
                lambda: runtime(x, w, ids, y, scratch=scratch, config=lcfg),
                l2_flush,
                warmup=3,
                iters=iters,
            )
            tf = round((FLOPS_PER_TOKEN * M / 1e12) / (st["median_us"] * 1e-6), 2)
            entry[tag] = {**st, "tflops": tf, "ms_40L": round(st["median_us"] * 40 / 1000.0, 2)}
            if tag == "zipf" and M == 2048:
                y.zero_()
                runtime(x, w, ids, y, scratch=scratch, config=lcfg)
                torch.cuda.synchronize()
                y_cpu = y.float().cpu()
                if args.dump_ref:
                    dump_map[str(M)] = y_cpu
                if str(M) in ref_map:
                    a64 = y_cpu.double().flatten()
                    b64 = ref_map[str(M)].double().flatten()
                    cos = torch.nn.functional.cosine_similarity(a64, b64, dim=0).item()
                    md = (y_cpu - ref_map[str(M)]).abs().max().item()
                    entry["cos_vs_base"] = round(cos, 7)
                    entry["max_diff_vs_base"] = round(md, 6)
            del x, ids, w, y
        res["ms"][str(M)] = entry
        del scratch
        torch.cuda.empty_cache()

    if args.dump_ref and dump_map:
        torch.save(dump_map, str(args.dump_ref))
    return res


def _run_prefill_sweep(args: argparse.Namespace) -> dict[str, Any]:
    configs = [
        {"label": "baseline_gen2", "env": {"B12X_P8_UNIFORM_GEN2": "1", "B12X_P8_SELECT_TILE_M32_MAX": "256"}, "options": {}, "launch": {}},
        {"label": "stock_gen2_off", "env": {"B12X_P8_UNIFORM_GEN2": "0", "B12X_P8_SELECT_TILE_M32_MAX": "256"}, "options": {}, "launch": {}},
        {"label": "grouped_m32", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {"grouped_tile_m": 32}, "launch": {"grouped_tile_m": 32}},
        {"label": "grouped_m64", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {"grouped_tile_m": 64}, "launch": {"grouped_tile_m": 64}},
        {"label": "m32_max_4096", "env": {"B12X_P8_UNIFORM_GEN2": "1", "B12X_P8_SELECT_TILE_M32_MAX": "4096"}, "options": {}, "launch": {}},
        {"label": "mac_48", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {}, "launch": {"mac": 48}},
        {"label": "mac_36", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {}, "launch": {"mac": 36}},
        {"label": "mac_24", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {}, "launch": {"mac": 24}},
        {"label": "chunk_2048", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {"prefill_chunk_tokens": 2048}, "launch": {}},
        {"label": "chunk_1024", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {"prefill_chunk_tokens": 1024}, "launch": {}},
        {"label": "chunk_512", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {"prefill_chunk_tokens": 512}, "launch": {}},
        {"label": "stages3_w8", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {}, "launch": {"fc1_pipeline_stages": 3, "fc1_warps": 8}},
        {"label": "rp2_stride_256", "env": {"B12X_P8_UNIFORM_GEN2": "1"}, "options": {}, "launch": {"rp2_stride": 256}},
    ]
    ref_pt = Path("/tmp/p8_prefill_base_ref.pt")
    results: list[dict[str, Any]] = []
    print(f"\n== Prefill P8LaunchConfig Sweep (M={args.ms}) ==")
    for idx, cfg in enumerate(configs):
        env = dict(os.environ)
        env.update(cfg.get("env", {}))
        out_tmp = Path(f"/tmp/p8_sweep_{idx}.json")
        if out_tmp.exists():
            out_tmp.unlink()
        cmd = [
            sys.executable,
            __file__,
            "--mode",
            "prefill-sweep-worker",
            "--sidecar",
            str(args.sidecar),
            "--ms",
            args.ms,
            "--config-json",
            json.dumps(cfg),
            "--json-out",
            str(out_tmp),
        ]
        if idx == 0:
            cmd += ["--dump-ref", str(ref_pt)]
        else:
            cmd += ["--compare-ref", str(ref_pt)]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if proc.returncode != 0 or not out_tmp.is_file():
            err_tail = (proc.stderr or proc.stdout or "").splitlines()[-6:]
            print(f"  [FAIL] {cfg['label']:16s} ({dt:.1f}s): {' | '.join(err_tail)}")
            results.append({"label": cfg["label"], "error": "\n".join(err_tail)})
            continue
        rec = json.loads(out_tmp.read_text(encoding="utf-8"))
        out_tmp.unlink(missing_ok=True)
        results.append(rec)
        m2 = rec["ms"].get("2048", {})
        m4 = rec["ms"].get("4096", {})
        z2 = m2.get("zipf", {}).get("median_us", float("nan"))
        z4 = m4.get("zipf", {}).get("median_us", float("nan"))
        u4 = m4.get("uniform", {}).get("median_us", float("nan"))
        sc = m4.get("scratch_mib", m2.get("scratch_mib", 0.0))
        cos = m2.get("cos_vs_base", 1.0)
        print(
            f"  [OK  ] {cfg['label']:16s} | scratch={sc:5.1f}MiB | "
            f"M2048z={z2:7.1f}us | M4096z={z4:7.1f}us ({z4*40/1000:5.1f}ms/40L) | "
            f"M4096u={u4:7.1f}us | cos={cos:.7f} ({dt:.1f}s)"
        )
    ref_pt.unlink(missing_ok=True)
    return {"sweep": results}


def _run_deadrows(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    dev = torch.device("cuda:0")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "csrc"))
    import expert_budget_kernel as ebk

    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)
    report: dict[str, Any] = {"safety": [], "calibration": {}}

    # 1. Safety across all 4 arms:
    #    - default runtime (GEN2=1, rp2<=16, m16_1plane 17..256, m64 >256)
    #    - forced grouped_tile_m=64 runtime (tests m64 arm at M=60)
    #    - GEN2=0? (default serving is GEN2=1; we also test M=512 m64 on default)
    safety_arms = [
        ("default_gen2", {}, {}, [2, 6, 12, 16, 32, 48, 60, 512]),
        ("grouped_m64_arm", {"grouped_tile_m": 64}, {"grouped_tile_m": 64}, [32, 60]),
    ]

    print("\n== DeadRows Interior -1 Safety & Exactness Audit ==")
    for arm_name, opts_kw, launch_kw, ms in safety_arms:
        runtime, lcfg, eff_spec, compile_p8_programs = _load_runtime(args.sidecar, opts_kw, launch_kw)
        max_scratch, _ = _compile_and_scratch(runtime, lcfg, eff_spec, compile_p8_programs, ms + [1, 3, 4, 5, 10, 30])
        scratch = torch.empty(max(max_scratch, 1024), dtype=torch.uint8, device=dev)

        for M in ms:
            x, ids_full, w_full = _make_routes(M, seed=3300 + M, skewed=True)
            # Pick live vs dead rows (interior dead rows!)
            if M == 2:
                live_idx = [1]  # row 0 dead, row 1 live!
            elif M == 6:
                live_idx = [0, 2, 4]  # interior dead rows 1, 3, 5
            else:
                live_idx = [i for i in range(M) if (i % 3) != 1]  # every 3k+1 row dead (interior!)
            dead_idx = [i for i in range(M) if i not in set(live_idx)]
            live_t = torch.tensor(live_idx, dtype=torch.long, device=dev)
            dead_t = torch.tensor(dead_idx, dtype=torch.long, device=dev)

            # Reference: run ONLY compacted live rows! (must also ensure len(live_idx) is compiled)
            n_live = len(live_idx)
            if n_live not in (ms + [1, 3, 4, 5, 10, 30]):
                progs = compile_p8_programs(eff_spec, n_live, 0)
                runtime.install_compiled_programs(progs, n_live, config=lcfg)
            x_live = x[live_t].contiguous()
            ids_live = ids_full[live_t].contiguous()
            w_live = w_full[live_t].contiguous()

            for szs in (False, True):
                sentinel_full = (torch.randn_like(x) * 0.25) if szs else torch.zeros_like(x)
                y_ref = sentinel_full[live_t].clone()
                runtime(x_live, w_live, ids_live, y_ref, scratch=scratch, config=lcfg, skip_zero_scatter=szs)

                # Test A1: interior all--1 with w=0.0
                # Test A2: interior all--1 with stale non-zero w
                for stale_w in (False, True):
                    ids_pad = ids_full.clone()
                    w_pad = w_full.clone()
                    ids_pad[dead_t] = -1
                    if not stale_w:
                        w_pad[dead_t] = 0.0
                    y_pad = sentinel_full.clone()
                    runtime(x, w_pad, ids_pad, y_pad, scratch=scratch, config=lcfg, skip_zero_scatter=szs)
                    torch.cuda.synchronize()

                    has_nan = bool(torch.isnan(y_pad).any() or torch.isinf(y_pad).any())
                    live_out = y_pad[live_t]
                    dead_out = y_pad[dead_t]
                    bit_exact_live = bool(torch.equal(live_out.view(torch.int16), y_ref.view(torch.int16)))
                    bit_exact_dead = bool(
                        torch.equal(dead_out.view(torch.int16), sentinel_full[dead_t].view(torch.int16))
                    )
                    cos_live = torch.nn.functional.cosine_similarity(
                        live_out.float().flatten(), y_ref.float().flatten(), dim=0
                    ).item()
                    md_live = (live_out.float() - y_ref.float()).abs().max().item()
                    md_dead = (dead_out.float() - sentinel_full[dead_t].float()).abs().max().item()
                    ok = (not has_nan) and bit_exact_dead and (cos_live >= 0.99999)
                    rec = {
                        "arm": arm_name,
                        "M": M,
                        "n_live": n_live,
                        "szs": szs,
                        "stale_w": stale_w,
                        "pattern": "interior_all_neg1",
                        "nan_or_inf": has_nan,
                        "bit_exact_live": bit_exact_live,
                        "bit_exact_dead": bit_exact_dead,
                        "cos_live": round(cos_live, 8),
                        "max_diff_live": round(md_live, 6),
                        "max_diff_dead": round(md_dead, 6),
                        "ok": ok,
                    }
                    report["safety"].append(rec)
                    if not ok or (not bit_exact_live) or M in (2, 6, 16, 32, 60, 512) and not stale_w and not szs:
                        status = "PASS" if ok else "FAIL"
                        print(
                            f"  [{status}] {arm_name:15s} M={M:3d} live={n_live:3d} szs={int(szs)} "
                            f"stale_w={int(stale_w)} | bit_live={int(bit_exact_live)} "
                            f"bit_dead={int(bit_exact_dead)} cos={cos_live:.7f} "
                            f"md_live={md_live:.5f} md_dead={md_dead:.5f}"
                        )

            # Test B: mixed valid + -1 slots within the same row (vs valid-only with remaining duplicated w=0)
            if M in (6, 16, 60):
                ids_mix = ids_full.clone()
                w_mix = w_full.clone()
                ids_ref_m = ids_full.clone()
                w_ref_m = w_full.clone()
                ids_mix[:, 1::2] = -1
                w_mix[:, 1::2] = 0.0
                # Reference: replace odd slots with slot 0 id and weight 0.0
                ids_ref_m[:, 1::2] = ids_ref_m[:, 0:1]
                w_ref_m[:, 1::2] = 0.0
                y_mix = torch.empty_like(x)
                y_ref_m = torch.empty_like(x)
                runtime(x, w_mix, ids_mix, y_mix, scratch=scratch, config=lcfg)
                runtime(x, w_ref_m, ids_ref_m, y_ref_m, scratch=scratch, config=lcfg)
                torch.cuda.synchronize()
                has_nan = bool(torch.isnan(y_mix).any() or torch.isinf(y_mix).any())
                be = bool(torch.equal(y_mix.view(torch.int16), y_ref_m.view(torch.int16)))
                cos_m = torch.nn.functional.cosine_similarity(
                    y_mix.float().flatten(), y_ref_m.float().flatten(), dim=0
                ).item()
                md_m = (y_mix.float() - y_ref_m.float()).abs().max().item()
                ok = (not has_nan) and cos_m >= 0.99999
                report["safety"].append({
                    "arm": arm_name, "M": M, "pattern": "mixed_valid_neg1",
                    "nan_or_inf": has_nan, "bit_exact": be, "cos": round(cos_m, 8),
                    "max_diff": round(md_m, 6), "ok": ok,
                })
                print(
                    f"  [{'PASS' if ok else 'FAIL'}] {arm_name:15s} M={M:3d} mixed_valid_neg1 | "
                    f"bit_exact={int(be)} cos={cos_m:.7f} md={md_m:.5f}"
                )

                # Test C: combined interior -1 + libexpert_budget.so (p=0.95 & p=0.90)
                if ebk.is_available():
                    for p_val in (0.95, 0.90):
                        eb_st = ebk.ExpertBudgetState(device="cuda", armed=True, p=p_val, kcap=0)
                        ids_eb = ids_full.clone()
                        w_eb = w_full.clone()
                        ids_eb[dead_t] = -1
                        w_eb[dead_t] = 0.0
                        eb_st.apply(ids_eb, w_eb, num_experts=EXPERTS)
                        # Verify dead rows stayed -1 and 0.0
                        dead_untouched = bool((ids_eb[dead_t] == -1).all() and (w_eb[dead_t] == 0.0).all())
                        y_eb = torch.empty_like(x)
                        runtime(x, w_eb, ids_eb, y_eb, scratch=scratch, config=lcfg)
                        # CPU ref on live-only rows
                        eb_cpu = ebk.ExpertBudgetState(device="cpu", armed=True, p=p_val, kcap=0)
                        ic = ids_full[live_t].cpu().clone()
                        wc = w_full[live_t].cpu().clone()
                        eb_cpu.apply(ic, wc, num_experts=EXPERTS)
                        y_eb_ref = torch.empty_like(x_live)
                        runtime(x_live, wc.to(dev), ic.to(dev), y_eb_ref, scratch=scratch, config=lcfg)
                        torch.cuda.synchronize()
                        has_nan = bool(torch.isnan(y_eb).any() or torch.isinf(y_eb).any())
                        be_eb = bool(torch.equal(y_eb[live_t].view(torch.int16), y_eb_ref.view(torch.int16)))
                        dz_eb = bool((y_eb[dead_t] == 0).all())
                        cos_eb = torch.nn.functional.cosine_similarity(
                            y_eb[live_t].float().flatten(), y_eb_ref.float().flatten(), dim=0
                        ).item()
                        ok = dead_untouched and (not has_nan) and dz_eb and cos_eb >= 0.99999
                        report["safety"].append({
                            "arm": arm_name, "M": M, "pattern": f"deadrows_plus_eb_p{p_val}",
                            "dead_untouched": dead_untouched, "dead_zero": dz_eb,
                            "bit_exact_live": be_eb, "cos_live": round(cos_eb, 8), "ok": ok,
                        })
                        print(
                            f"  [{'PASS' if ok else 'FAIL'}] {arm_name:15s} M={M:3d} +eb(p={p_val}) | "
                            f"dead_untouched={int(dead_untouched)} dead_zero={int(dz_eb)} "
                            f"bit_live={int(be_eb)} cos={cos_eb:.7f}"
                        )

                # Test D: degenerate ALL -1 batch (0 live rows!)
                for szs in (False, True):
                    ids_all_dead = torch.full_like(ids_full, -1)
                    w_all_dead = torch.zeros_like(w_full)
                    sent = (torch.randn_like(x) * 0.25) if szs else torch.zeros_like(x)
                    y_ad = sent.clone()
                    runtime(x, w_all_dead, ids_all_dead, y_ad, scratch=scratch, config=lcfg, skip_zero_scatter=szs)
                    torch.cuda.synchronize()
                    be_ad = bool(torch.equal(y_ad.view(torch.int16), sent.view(torch.int16)))
                    has_nan = bool(torch.isnan(y_ad).any() or torch.isinf(y_ad).any())
                    ok = be_ad and (not has_nan)
                    report["safety"].append({
                        "arm": arm_name, "M": M, "szs": szs, "pattern": "all_neg1_zero_live",
                        "bit_exact": be_ad, "nan_or_inf": has_nan, "ok": ok,
                    })
                    print(
                        f"  [{'PASS' if ok else 'FAIL'}] {arm_name:15s} M={M:3d} all_neg1 szs={int(szs)} | "
                        f"bit_exact={int(be_ad)}"
                    )

        # 2. Calibration (only on default_gen2 arm)
        if arm_name == "default_gen2":
            print("\n== GB10 Cold-L2 CUDA Graph row_cost Calibration ==")
            # Native unpadded M=1..6
            nat_rows = []
            for m_nat in (1, 2, 3, 4, 5, 6):
                x, ids, w = _make_routes(m_nat, seed=5000 + m_nat, skewed=True)
                y = torch.empty_like(x)
                act = int(torch.unique(ids).numel())
                tc, tw = _bench_graph_cold_warm(
                    lambda: runtime(x, w, ids, y, scratch=scratch, config=lcfg),
                    l2_flush,
                    warmup=5,
                    iters=35,
                )
                nat_rows.append({"M": m_nat, "act_exp": act, "cold_us": tc, "warm_us": tw, "ms_40L": round(tc * 40 / 1000, 2)})
                print(f"  [native  ] M={m_nat:2d} act={act:3d} | cold={tc:6.1f} us ({tc*40/1000:5.2f} ms/40L) | warm={tw:6.1f} us")
            report["calibration"]["native_m1_6"] = nat_rows

            # Padded fixed graphs
            sweeps = [
                ("pad_m6_zipf", 6, [0, 1, 2, 3, 4, 5, 6], True, "trailing"),
                ("pad_m6_zipf_interior", 6, [1, 2, 3, 4, 5, 6], True, "interior"),
                ("pad_m6_unif", 6, [1, 2, 3, 4, 5, 6], False, "trailing"),
                ("pad_m16_zipf", 16, [1, 4, 8, 12, 16], True, "trailing"),
                ("pad_m32_zipf", 32, [6, 12, 18, 24, 32], True, "trailing"),
                ("pad_m60_zipf_reqtail", 60, [10, 20, 30, 40, 50, 60], True, "reqtail"),
                ("pad_m60_unif_reqtail", 60, [10, 20, 30, 40, 50, 60], False, "reqtail"),
            ]
            for sname, m_pad, live_list, skewed, mode in sweeps:
                x, ids_base, w_base = _make_routes(m_pad, seed=7000 + m_pad, skewed=skewed)
                y = torch.empty_like(x)
                rows = []
                for n_live in live_list:
                    ids = ids_base.clone()
                    w = w_base.clone()
                    if n_live == 0:
                        ids.fill_(-1)
                        w.zero_()
                    elif mode == "trailing":
                        ids[n_live:] = -1
                        w[n_live:] = 0.0
                    elif mode == "interior":
                        # Keep evenly spaced rows so dead rows sit inside the batch
                        keep_set = set(round(i * (m_pad - 1) / max(1, n_live - 1)) for i in range(n_live)) if n_live > 1 else {0}
                        while len(keep_set) < n_live:
                            for j in range(m_pad):
                                if j not in keep_set:
                                    keep_set.add(j)
                                    break
                        for j in range(m_pad):
                            if j not in keep_set:
                                ids[j] = -1
                                w[j] = 0.0
                    elif mode == "reqtail":
                        # 10 requests x 6 rows each; keep k = n_live // 10 live per request
                        per_req = n_live // 10
                        for rq in range(10):
                            for slot in range(per_req, 6):
                                ids[rq * 6 + slot] = -1
                                w[rq * 6 + slot] = 0.0
                    valid_ids = ids[ids >= 0]
                    act = int(torch.unique(valid_ids).numel()) if valid_ids.numel() > 0 else 0
                    tc, tw = _bench_graph_cold_warm(
                        lambda: runtime(x, w, ids, y, scratch=scratch, config=lcfg),
                        l2_flush,
                        warmup=5,
                        iters=35,
                    )
                    rows.append({
                        "m_pad": m_pad, "live": n_live, "act_exp": act,
                        "cold_us": tc, "warm_us": tw, "ms_40L": round(tc * 40 / 1000, 2),
                    })
                    print(
                        f"  [{sname:20s}] M={m_pad:2d} live={n_live:2d} act={act:3d} | "
                        f"cold={tc:7.1f} us ({tc*40/1000:5.2f} ms/40L) | warm={tw:6.1f} us"
                    )
                report["calibration"][sname] = rows

        del scratch, runtime
        gc.collect()
        torch.cuda.empty_cache()

    n_fail = sum(1 for r in report["safety"] if not r["ok"])
    report["safety_summary"] = {"total": len(report["safety"]), "failed": n_fail}
    print(f"\nSafety summary: {len(report['safety']) - n_fail}/{len(report['safety'])} PASS (failed={n_fail})")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=("prefill-sizes", "prefill-sweep", "prefill-sweep-worker", "deadrows"),
    )
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--ms", type=str, default="2048,3072,4096,6144,8192")
    parser.add_argument("--config-json", type=str, default="{}")
    parser.add_argument("--dump-ref", type=str, default="")
    parser.add_argument("--compare-ref", type=str, default="")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    if args.mode == "prefill-sizes":
        res = _run_prefill_sizes(args)
    elif args.mode == "prefill-sweep":
        res = _run_prefill_sweep(args)
    elif args.mode == "prefill-sweep-worker":
        res = _run_prefill_sweep_worker(args)
    else:
        res = _run_deadrows(args)

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
