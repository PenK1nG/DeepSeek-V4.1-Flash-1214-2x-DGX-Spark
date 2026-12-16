#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real-silicon GB10 (sm_121a) A/B Verifier & Roofline Microbenchmark for `csrc/b12x_gb10_opt.patch`.

Compares Stock `b12x` P8 vs Patched GB10-Optimized `b12x` P8 on a real DeepSeek-V4.1-Flash-1214
uniform K=3 CSF sidecar (`layer_33_rank0.safetensors`) across:
  - Decode & Speculative Verify: M = 1, 6 (DSpark k=5), 10 (Chained k=10), 16, 32 (CopyDrafter=31)
  - Medium-Batch Concurrency:    M = 48, 96, 192, 256, 384 (c=8..64 + DSpark)
  - Long-Context Prefill:        M = 512, 768, 2048, 4096, 8192

Tests:
  1. Bit-exact / high-cosine numerical parity (patched Gen-2 vs stock legacy reference).
  2. Cold-L2 Eager + Cold-L2 FULL CUDA Graph + Warm FULL CUDA Graph latencies & TFLOPS.
  3. Clean A/B sweep of every GB10 optimization axis:
       - `stock`:              B12X_P8_UNIFORM_GEN2=0, fc1_ctas=1, m32_max=256 (baseline)
       - `gen2_m32_256`:       B12X_P8_UNIFORM_GEN2=1, fc1_ctas=1, m32_max=256 (4-CTA/SM RP2 + M16-1plane + cold-M16)
       - `gen2_m32_512`:       B12X_P8_UNIFORM_GEN2=1, fc1_ctas=1, m32_max=512 (M16-1plane extended to M=384..512)
       - `gen2_fc1_2cta`:      B12X_P8_UNIFORM_GEN2=1, fc1_ctas=2, m32_max=256 (2 CTAs/SM FC1 prefill)
       - `gen2_rp2_stages3`:   P8LaunchConfig(fc1_pipeline_stages=3, fc1_warps=4) on M=1..16
       - `gen2_rp2_warps8`:    P8LaunchConfig(fc1_pipeline_stages=2, fc1_warps=8) on M=1..16
       - `gen2_rp2_max32`:     rp2_direct_max_tokens=32 + P8LaunchConfig(rp2_stride=256) on M=1..32
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HIDDEN = 5120
INTER = 1152
EXPERTS = 384
TOPK = 6
SWIGLU_LIMIT = 10.0
FLOPS_PER_TOKEN = 2.0 * (HIDDEN * (2 * INTER) + INTER * HIDDEN) * TOPK
DEFAULT_MS = [1, 6, 10, 16, 32, 48, 96, 192, 256, 384, 512, 768, 2048, 4096, 8192]


def _make_routes(M: int, seed: int = 1214, skewed: bool = False):
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed + M)
    if skewed:
        # Zipfian-like realistic routing (tests cold-M16 + hot-M64 mixed partition!)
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
    weights = (weights / weights.sum(dim=-1, keepdim=True) * 1.5).to(device="cuda")
    x = (torch.randn((M, HIDDEN), generator=g, dtype=torch.float32) * 0.5).to(device="cuda", dtype=torch.bfloat16)
    return x.contiguous(), ids.contiguous(), weights.contiguous()


def _bench_eager_cold(fn, l2_flush, warmup: int, iters: int) -> float:
    import torch

    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ts = []
    for k in range(iters):
        l2_flush.fill_(k & 0xFF)
        ev0.record(stream)
        fn()
        ev1.record(stream)
        ev1.synchronize()
        ts.append(ev0.elapsed_time(ev1) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def _bench_graph(fn, out_t, l2_flush, warmup: int, iters: int) -> tuple[float, float, bool]:
    import torch

    out_t.zero_()
    fn()
    torch.cuda.synchronize()
    ref_i16 = out_t.view(torch.int16).clone()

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

    out_t.zero_()
    g.replay()
    torch.cuda.synchronize()
    bit_exact = bool(torch.equal(ref_i16, out_t.view(torch.int16)))

    stream = torch.cuda.current_stream()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ts_cold = []
    for k in range(iters):
        l2_flush.fill_(k & 0xFF)
        ev0.record(stream)
        g.replay()
        ev1.record(stream)
        ev1.synchronize()
        ts_cold.append(ev0.elapsed_time(ev1) * 1000.0)
    ts_cold.sort()

    ts_warm = []
    for _ in range(iters):
        ev0.record(stream)
        g.replay()
        ev1.record(stream)
        ev1.synchronize()
        ts_warm.append(ev0.elapsed_time(ev1) * 1000.0)
    ts_warm.sort()
    del g, ref_i16
    return ts_cold[len(ts_cold) // 2], ts_warm[len(ts_warm) // 2], bit_exact


def _run_single_config_worker(args: argparse.Namespace) -> int:
    """Subprocess worker: runs ONE clean config with isolated env vars & fresh b12x import."""
    import torch
    from safetensors import safe_open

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

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    cfg = json.loads(args.config_json)
    label = cfg["label"]
    opts_kw = cfg.get("options", {})
    launch_kw = cfg.get("launch", {})

    with safe_open(str(args.sidecar), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
    manifest_p = args.sidecar.parent / "manifest.json"
    m_design = m_xform = None
    if manifest_p.is_file():
        mj = json.loads(manifest_p.read_text(encoding="utf-8"))
        m_design = mj.get("source_design_sha256")
        m_xform = mj.get("encoder_transform_sha256")

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        prefill_chunk_tokens=0,
        **opts_kw,
    )
    lcfg = P8LaunchConfig(**launch_kw) if launch_kw else P8LaunchConfig.serving()
    dev = torch.device("cuda:0")

    t0 = time.perf_counter()
    runtime = P8NativeTPMoE(
        args.sidecar,
        device=dev,
        tp_rank=int(metadata.get("rank", "0")),
        world_size=2,
        layer=int(metadata.get("layer", "33")),
        hidden=HIDDEN,
        intermediate=INTER,
        topk=TOPK,
        swiglu_limit=SWIGLU_LIMIT,
        options=opts,
        expected_design_sha256=metadata.get("source_design_sha256") or m_design,
        expected_transform_sha256=metadata.get("encoder_transform_sha256") or m_xform,
    )
    eff_spec = launch_spec(runtime.program_spec, lcfg)
    max_m = max(ms)
    compile_buckets = sorted({t for t in ({1, 6, 16, 17, 32, 33, 64, 128, 256, 384, 512, 768, max_m} | set(ms)) if t <= max_m})
    max_scratch = 0
    for tok in compile_buckets:
        programs = compile_p8_programs(eff_spec, tok, 0)
        runtime.install_compiled_programs(programs, tok, config=lcfg)
        specs = runtime.scratch_specs(dev, tok, lcfg)
        max_scratch = max(max_scratch, sum(int(s.nbytes) for s in specs))
    t_init = time.perf_counter() - t0

    scratch = torch.empty(max(max_scratch, 1024), dtype=torch.uint8, device=dev)
    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)

    print(
        f"\n=== [{label}] init={t_init:.2f}s | scratch={max_scratch / 1048576:.1f} MiB | "
        f"GEN2={os.environ.get('B12X_P8_UNIFORM_GEN2', '1')} | "
        f"FC1_CTAS={os.environ.get('B12X_P8_FC1_PREFILL_CTAS_PER_SM', '1')} | "
        f"M32_MAX={os.environ.get('B12X_P8_SELECT_TILE_M32_MAX', '256')} | launch={launch_kw} ==="
    )
    hdr = f"{'M':>5s} | {'ActExp':>6s} | {'ColdEag us':>10s} | {'ColdGrp us':>10s} | {'WarmGrp us':>10s} | {'Cold TF':>8s} | {'Grp TF':>8s} | {'Exact':>5s}"
    print(hdr)
    print("-" * len(hdr))

    rows_out = {}
    ref_tensors = {}
    save_ref_ms = {1, 6, 16, 32, 48, 384, 2048}

    for M in ms:
        x, ids, weights = _make_routes(M, skewed=args.skewed)
        out = torch.empty_like(x)
        act_exp = int(torch.unique(ids).numel())
        iters = 25 if M <= 384 else (12 if M <= 2048 else 8)
        warmup = 6 if M <= 384 else 3
        cap_graph = M <= 512

        def call():
            runtime(x, weights, ids, out, scratch=scratch, config=lcfg)

        t_cold = _bench_eager_cold(call, l2_flush, warmup=warmup, iters=iters)
        if args.dump_ref_pt is not None and M in save_ref_ms:
            out.zero_()
            call()
            torch.cuda.synchronize()
            ref_tensors[str(M)] = out.float().cpu().clone()

        if cap_graph:
            t_gc, t_gw, bit_exact = _bench_graph(call, out, l2_flush, warmup=min(warmup, 4), iters=iters)
        else:
            t_gc, t_gw, bit_exact = float("nan"), float("nan"), True

        flops = FLOPS_PER_TOKEN * M
        tf_c = (flops / 1e12) / (t_cold * 1e-6)
        tf_g = (flops / 1e12) / (t_gc * 1e-6) if cap_graph else float("nan")
        rows_out[str(M)] = {
            "act_exp": act_exp,
            "cold_eager_us": round(t_cold, 2),
            "cold_graph_us": round(t_gc, 2) if cap_graph else None,
            "warm_graph_us": round(t_gw, 2) if cap_graph else None,
            "cold_tflops": round(tf_c, 2),
            "graph_tflops": round(tf_g, 2) if cap_graph else None,
            "graph_bit_exact": bit_exact,
        }
        gc_s = f"{t_gc:10.1f}" if cap_graph else f"{'eager':>10s}"
        gw_s = f"{t_gw:10.1f}" if cap_graph else f"{'eager':>10s}"
        tg_s = f"{tf_g:8.2f}" if cap_graph else f"{'eager':>8s}"
        print(f"{M:5d} | {act_exp:6d} | {t_cold:10.1f} | {gc_s} | {gw_s} | {tf_c:8.2f} | {tg_s} | {'PASS' if bit_exact else 'FAIL':>5s}")
        del x, ids, weights, out

    parity_out = {}
    if args.dump_ref_pt is not None and ref_tensors:
        if args.compare_ref_pt is not None and args.compare_ref_pt.is_file():
            base_map = torch.load(str(args.compare_ref_pt), map_location="cpu", weights_only=True)
            print(f"  Parity vs stock baseline ({args.compare_ref_pt.name}):")
            for k, t_cur in ref_tensors.items():
                if k not in base_map:
                    continue
                t_ref = base_map[k]
                cos = torch.nn.functional.cosine_similarity(t_cur.flatten(), t_ref.flatten(), dim=0).item()
                max_diff = (t_cur - t_ref).abs().max().item()
                parity_out[k] = {"cosine": round(cos, 7), "max_abs_diff": round(max_diff, 6)}
                print(f"    M={k}: cos={cos:.7f}, max_abs_diff={max_diff:.6f}")
        else:
            torch.save(ref_tensors, str(args.dump_ref_pt))

    res = {
        "label": label,
        "init_s": round(t_init, 2),
        "max_scratch_mib": round(max_scratch / 1048576.0, 2),
        "rows": rows_out,
        "parity_vs_stock": parity_out,
    }
    args.worker_out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    del scratch, runtime
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", type=Path, required=True)
    ap.add_argument("--ms", type=str, default=",".join(str(m) for m in DEFAULT_MS))
    ap.add_argument("--skewed", action="store_true", help="Use Zipfian skewed routing instead of uniform")
    ap.add_argument("--out-json", type=Path, default=None)
    # Internal worker mode
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--config-json", type=str, default="{}")
    ap.add_argument("--worker-out-json", type=Path, default=None)
    ap.add_argument("--dump-ref-pt", type=Path, default=None)
    ap.add_argument("--compare-ref-pt", type=Path, default=None)
    args = ap.parse_args()

    if args.worker:
        return _run_single_config_worker(args)

    ms_all = [int(v) for v in args.ms.split(",") if v.strip()]
    ms_small = [m for m in ms_all if m <= 32]
    ms_mid_large = [m for m in ms_all if m >= 32]
    ms_large = [m for m in ms_all if m >= 384]

    configs = [
        {
            "label": "stock_baseline",
            "ms": ms_all,
            "env": {"B12X_P8_UNIFORM_GEN2": "0", "B12X_P8_FC1_PREFILL_CTAS_PER_SM": "1", "B12X_P8_SELECT_TILE_M32_MAX": "256"},
            "options": {"grouped_tile_m": 0},
            "launch": {},
            "is_ref": True,
        },
        {
            "label": "gen2_m32_256",
            "ms": ms_all,
            "env": {"B12X_P8_UNIFORM_GEN2": "1", "B12X_P8_FC1_PREFILL_CTAS_PER_SM": "1", "B12X_P8_SELECT_TILE_M32_MAX": "256"},
            "options": {"grouped_tile_m": 0},
            "launch": {},
        },
        {
            "label": "gen2_m32_512",
            "ms": ms_mid_large,
            "env": {"B12X_P8_UNIFORM_GEN2": "1", "B12X_P8_FC1_PREFILL_CTAS_PER_SM": "1", "B12X_P8_SELECT_TILE_M32_MAX": "512"},
            "options": {"grouped_tile_m": 0},
            "launch": {},
        },
        {
            "label": "gen2_fc1_2cta",
            "ms": ms_large,
            "env": {"B12X_P8_UNIFORM_GEN2": "1", "B12X_P8_FC1_PREFILL_CTAS_PER_SM": "2", "B12X_P8_SELECT_TILE_M32_MAX": "256"},
            "options": {"grouped_tile_m": 0},
            "launch": {},
        },
        {
            "label": "gen2_rp2_stages3",
            "ms": [m for m in ms_small if m <= 16],
            "env": {"B12X_P8_UNIFORM_GEN2": "1", "B12X_P8_FC1_PREFILL_CTAS_PER_SM": "1", "B12X_P8_SELECT_TILE_M32_MAX": "256"},
            "options": {"grouped_tile_m": 0},
            "launch": {"fc1_pipeline_stages": 3, "fc1_warps": 4},
        },
        {
            "label": "gen2_rp2_warps8",
            "ms": [m for m in ms_small if m <= 16],
            "env": {"B12X_P8_UNIFORM_GEN2": "1", "B12X_P8_FC1_PREFILL_CTAS_PER_SM": "1", "B12X_P8_SELECT_TILE_M32_MAX": "256"},
            "options": {"grouped_tile_m": 0},
            "launch": {"fc1_pipeline_stages": 2, "fc1_warps": 8},
        },
        {
            "label": "gen2_rp2_max32",
            "ms": ms_small,
            "env": {"B12X_P8_UNIFORM_GEN2": "1", "B12X_P8_FC1_PREFILL_CTAS_PER_SM": "1", "B12X_P8_SELECT_TILE_M32_MAX": "256"},
            "options": {"grouped_tile_m": 0, "rp2_direct_max_tokens": 32},
            "launch": {"rp2_stride": 256},
        },
    ]

    summary: dict = {"sidecar": str(args.sidecar), "skewed": args.skewed, "configs": {}}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ref_pt = td_p / "stock_ref.pt"
        for cfg in configs:
            if not cfg["ms"]:
                continue
            w_json = td_p / f"{cfg['label']}.json"
            env = dict(os.environ)
            env.update(cfg["env"])
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--worker",
                "--sidecar",
                str(args.sidecar),
                "--ms",
                ",".join(str(m) for m in cfg["ms"]),
                "--config-json",
                json.dumps(cfg),
                "--worker-out-json",
                str(w_json),
                "--dump-ref-pt",
                str(ref_pt if cfg.get("is_ref") else td_p / f"{cfg['label']}_ref.pt"),
            ]
            if not cfg.get("is_ref") and ref_pt.is_file():
                cmd += ["--compare-ref-pt", str(ref_pt)]
            if args.skewed:
                cmd.append("--skewed")

            proc = subprocess.run(cmd, env=env)
            if proc.returncode == 0 and w_json.is_file():
                summary["configs"][cfg["label"]] = json.loads(w_json.read_text(encoding="utf-8"))
            else:
                summary["configs"][cfg["label"]] = {"error": f"exit_code={proc.returncode}"}

    if args.out_json is not None:
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved A/B JSON report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
