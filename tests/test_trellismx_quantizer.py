#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit & bit-exact b12x parity tests for `tools/quantize_trellismx.py` & `csrc/trellismx_viterbi.cu`.

Runs cleanly BOTH offline on CPU (macOS / Linux CI) and full-speed on NVIDIA GB10 (`sm_121a`)
with compiled `libtrellismx_viterbi.so` + real `local-inference-lab/flashinfer` (`b12x`) when available.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools import collect_hessians as ch
from tools import quantize_trellismx as qtm


def _load_safetensors_full(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    dtype_map = {
        "I16": (np.int16, torch.int16),
        "U8": (np.uint8, torch.uint8),
        "F16": (np.float16, torch.float16),
        "F32": (np.float32, torch.float32),
        "U32": (np.uint32, torch.uint32),
        "I32": (np.int32, torch.int32),
        "I64": (np.int64, torch.int64),
    }
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        meta = dict(hdr.pop("__metadata__", {}))
        tensors: dict[str, torch.Tensor] = {}
        for name, info in hdr.items():
            s, e = info["data_offsets"]
            f.seek(base + s)
            raw = f.read(e - s)
            np_dt, th_dt = dtype_map[info["dtype"]]
            if th_dt == torch.uint32:
                arr = np.frombuffer(raw, dtype=np.int32).copy().reshape(info["shape"])
                tensors[name] = torch.from_numpy(arr).view(torch.uint32)
            else:
                arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(info["shape"])
                tensors[name] = torch.from_numpy(arr).to(th_dt)
            # Verify sha256_<name> if recorded
            if f"sha256_{name}" in meta:
                got_sha = hashlib.sha256(raw).hexdigest()
                assert got_sha == meta[f"sha256_{name}"], f"SHA mismatch on {name}"
    return tensors, meta


def _silu_cap10(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g = gate.to(torch.float32).clamp(max=10.0)
    u = up.to(torch.float32).clamp(-10.0, 10.0)
    return g * torch.sigmoid(g) * u


def _standalone_trellismx_rank_forward(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    meta: dict[str, str],
    *,
    quantize_activations: bool = False,
    emulate_fp16_stores: bool = False,
) -> torch.Tensor:
    """Exact mirror of `b12x.testing.reference.trellismx_moe.trellismx_moe_reference`."""
    hidden = int(meta["hidden_size"])
    inter = int(meta["local_intermediate_size"])
    num_exp = int(meta["num_experts"])
    rank = int(meta["rank"])
    world_size = int(meta["tp_size"])
    draw = int(meta["sign_draw"])
    dev = x_bf16.device

    if "w13_scale_ue8m0" in tensors:
        s13 = tensors["w13_scale_ue8m0"].to(dev)
        s2 = tensors["w2_scale_ue8m0"].to(dev)
    else:
        s13 = qtm.decode_row_base_csf_plane(
            tensors["w13_scale_csf_base"],
            tensors["w13_scale_csf_bitplane"],
            tensors["w13_scale_csf_exceptions"],
            tensors["w13_scale_csf_exc_index"],
            shape=(num_exp, 2 * inter, hidden // 32),
        ).to(dev)
        s2 = qtm.decode_row_base_csf_plane(
            tensors["w2_scale_csf_base"],
            tensors["w2_scale_csf_bitplane"],
            tensors["w2_scale_csf_exceptions"],
            tensors["w2_scale_csf_exc_index"],
            shape=(num_exp, hidden, inter // 32),
        ).to(dev)

    suh = tensors["gate_up_suh_fp16"].to(torch.float32).to(dev)
    down_svh = tensors["down_svh_fp16"].to(torch.float32).to(dev)
    inter_sc = tensors["intermediate_scales_fp16"].to(torch.float32).to(dev)
    pre_s, post_s = qtm.rank_local_coupled_signs(
        intermediate=inter, rank=rank, world_size=world_size, draw=draw, device=dev
    )
    lut = qtm.build_npk_lut_fp32(dev)

    # Input boundary: bf16 -> fp16 -> H512 -> *suh -> H128
    src = x_bf16.to(torch.float16).to(torch.float32) if emulate_fp16_stores else x_bf16.to(torch.float32)
    src = qtm.hadamard_rows(qtm.hadamard_rows(src, 512) * suh, 128)
    if quantize_activations:
        blk = src.reshape(*src.shape[:-1], -1, 32)
        amax = blk.abs().amax(dim=-1, keepdim=True)
        exp = torch.ceil(torch.log2((amax / 448.0).clamp(min=2.0 ** -126))).clamp(-127.0, 127.0)
        sc = torch.where(amax > 0, torch.exp2(exp), torch.ones_like(amax))
        src = ((blk / sc).to(torch.float8_e4m3fn).to(torch.float32) * sc).reshape_as(src)

    T, topk = topk_ids.shape
    routes = torch.zeros((T, topk, hidden), dtype=torch.float32, device=dev)
    w13_t = tensors["w13_trellis"].to(dev)
    w2_t = tensors["w2_trellis"].to(dev)

    for tok in range(T):
        for r_i in range(topk):
            e = int(topk_ids[tok, r_i])
            gw = qtm.decode_trellis_matrix_torch(
                w13_t[0, e], s13[e], bits=3, out_features=inter, in_features=hidden, scale_row_offset=inter, lut_fp32=lut
            )
            uw = qtm.decode_trellis_matrix_torch(
                w13_t[1, e], s13[e], bits=3, out_features=inter, in_features=hidden, scale_row_offset=0, lut_fp32=lut
            )
            dw = qtm.decode_trellis_matrix_torch(
                w2_t[e], s2[e], bits=3, out_features=hidden, in_features=inter, scale_row_offset=0, lut_fp32=lut
            )
            g = src[tok : tok + 1] @ gw.T
            u = src[tok : tok + 1] @ uw.T
            if emulate_fp16_stores:
                g = g.to(torch.float16).to(torch.float32)
                u = u.to(torch.float16).to(torch.float32)
            raw = qtm.interleave_atom32_last(g, u)
            g_svh = inter_sc[e, :inter]
            u_svh = inter_sc[e, inter : 2 * inter]
            d_suh = inter_sc[e, 2 * inter :]
            sc_raw = qtm.interleave_atom32_last(g_svh, u_svh)
            pre = qtm.hadamard_rows(qtm.hadamard_rows(raw, 128) * sc_raw, 128) * pre_s
            act = _silu_cap10(pre[..., 0::2], pre[..., 1::2])
            down_in = qtm.hadamard_rows(qtm.hadamard_rows(act * post_s, 128) * d_suh, 128)
            if quantize_activations:
                blk = down_in.reshape(*down_in.shape[:-1], -1, 32)
                amax = blk.abs().amax(dim=-1, keepdim=True)
                exp = torch.ceil(torch.log2((amax / 448.0).clamp(min=2.0 ** -126))).clamp(-127.0, 127.0)
                sc = torch.where(amax > 0, torch.exp2(exp), torch.ones_like(amax))
                down_in = ((blk / sc).to(torch.float8_e4m3fn).to(torch.float32) * sc).reshape_as(down_in)
            y = down_in @ dw.T
            if emulate_fp16_stores:
                y = y.to(torch.float16).to(torch.float32)
            routes[tok, r_i] = (qtm.hadamard_rows(y, 128) * down_svh)[0]

    total = (routes * topk_weights.to(torch.float32).unsqueeze(-1)).sum(dim=1)
    return qtm.hadamard_rows(total, 512).to(torch.bfloat16)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in CPU-only environment")
class TestTrellisMXQuantizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.backend = qtm.TrellisViterbiBackend(cls.device, warmup_steps=16)

    def test_01_npk_lut_bit_exact_all_65536(self) -> None:
        states = torch.arange(65536, dtype=torch.int64, device="cpu")
        cpu_bytes = qtm.npk_states_to_e4m3_bytes(states)
        self.assertEqual(cpu_bytes.shape, (65536,))
        # Verify std & range match b12x procedural-npk
        vals = cpu_bytes.view(torch.float8_e4m3fn).to(torch.float32)
        self.assertAlmostEqual(float(vals.mean().item()), 0.0, places=2)
        self.assertAlmostEqual(float(vals.std().item()), 2.4878, places=2)

        # If CUDA kernel is active, check 100% bit-exact agreement on all 65,536 states!
        if self.backend.has_cuda_kernel:
            gpu_bytes = self.backend.lut_e4m3_gpu.cpu()
            self.assertTrue(
                torch.equal(cpu_bytes, gpu_bytes),
                f"CUDA NPK LUT diverged at {(cpu_bytes != gpu_bytes).sum().item()} states!",
            )
            gpu_vals = self.backend.lut_fp16_gpu.cpu().view(torch.float16).to(torch.float32)
            self.assertTrue(torch.equal(vals, gpu_vals))

        # If b12x is importable, cross-check against official b12x reference!
        try:
            from b12x.testing.reference.trellismx_moe import _npk_states_to_e4m3_bytes

            ref_bytes = _npk_states_to_e4m3_bytes(states)
            self.assertTrue(torch.equal(cpu_bytes, ref_bytes))
        except ImportError:
            if os.environ.get("REQUIRE_B12X") == "1":
                raise

    def test_02_tail_biting_cyclic_encode_decode_bit_exact(self) -> None:
        g = torch.Generator(device="cpu").manual_seed(42)
        n_tiles = 16 if self.backend.has_cuda_kernel else 8
        targets = (torch.randn((n_tiles, 256), generator=g) * self.backend.npk_std).to(self.device)
        packed, recon = self.backend.encode_tiles_k3(targets, return_recon=True)
        self.assertEqual(tuple(packed.shape), (n_tiles, 48))
        self.assertEqual(packed.dtype, torch.int16)

        # Decode via pure-torch b12x unpack + cyclic_states + NPK LUT
        edges = qtm.unpack_native_tiles(packed.cpu(), 3)
        states = qtm.cyclic_states(edges, 3)
        lut_cpu = qtm.build_npk_lut_fp32("cpu")
        decoded_torch = lut_cpu[states.reshape(-1)].reshape(n_tiles, 256)

        # Must match encoder's `recon` BIT-FOR-BIT across all 256 positions (incl. cyclic wrap 0..5!)
        max_diff = float((decoded_torch - recon.cpu()).abs().max().item())
        self.assertEqual(max_diff, 0.0, f"Cyclic tail-biting mismatch: max_diff={max_diff}")

        # Decode via CUDA decoder too
        decoded_backend = self.backend.decode_tiles_k3(packed).cpu()
        self.assertEqual(float((decoded_torch - decoded_backend).abs().max().item()), 0.0)

        # Quality gate: 16-bit TrellisMX K=3 on Gaussian must achieve >= 17.2 dB SQNR!
        err = targets.cpu() - decoded_torch
        sqnr = 10.0 * math.log10(float((targets.cpu() ** 2).sum()) / float((err ** 2).sum()))
        self.assertGreater(sqnr, 17.2, f"Expected SQNR > 17.2 dB, got {sqnr:.2f} dB")

    def test_03_coupled_boundary_algebraic_exactness(self) -> None:
        """Verify unquantized coupled rotation reproduces native SwiGLU MoE to < 1e-4 rel err."""
        H, I_glob, tp, E, T, topk = 512, 256, 2, 4, 5, 2
        I_loc = I_glob // tp
        gen = torch.Generator(device="cpu").manual_seed(7)
        x = torch.randn((T, H), generator=gen, dtype=torch.float32)
        w1 = torch.randn((E, I_glob, H), generator=gen) * 0.05
        w3 = torch.randn((E, I_glob, H), generator=gen) * 0.05
        w2 = torch.randn((E, H, I_glob), generator=gen) * 0.05
        topk_ids = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 0]], dtype=torch.int64)
        topk_w = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2], [0.55, 0.45]])

        # Native reference output
        y_native = torch.zeros((T, H), dtype=torch.float32)
        for tok in range(T):
            for k in range(topk):
                e = int(topk_ids[tok, k])
                act = _silu_cap10(x[tok : tok + 1] @ w1[e].T, x[tok : tok + 1] @ w3[e].T)
                y_native[tok] += topk_w[tok, k] * (act @ w2[e].T)[0]

        suh, down_svh, inter_glob = qtm.make_layer_sign_vectors(0, H, E, I_glob)
        y_rot_sum = torch.zeros((T, H), dtype=torch.float32)
        for r in range(tp):
            c0, c1 = r * I_loc, (r + 1) * I_loc
            pre_s, post_s = qtm.rank_local_coupled_signs(intermediate=I_loc, rank=r, world_size=tp, draw=1)
            wg_r, wu_r, wd_r = qtm.rotate_expert_weights_coupled(
                w1[:, c0:c1, :], w3[:, c0:c1, :], w2[:, :, c0:c1],
                gate_up_suh=suh, down_svh=down_svh,
                gate_svh=inter_glob[:, 0, c0:c1], up_svh=inter_glob[:, 1, c0:c1], down_suh=inter_glob[:, 2, c0:c1],
                pre_signs=pre_s, post_signs=post_s,
            )
            # Forward through exact coupled boundaries (unquantized)
            src = qtm.hadamard_rows(qtm.hadamard_rows(x, 512) * suh.float(), 128)
            routes = torch.zeros((T, topk, H), dtype=torch.float32)
            for tok in range(T):
                for k in range(topk):
                    e = int(topk_ids[tok, k])
                    g = src[tok : tok + 1] @ wg_r[e].T
                    u = src[tok : tok + 1] @ wu_r[e].T
                    raw = qtm.interleave_atom32_last(g, u)
                    sc_raw = qtm.interleave_atom32_last(inter_glob[e, 0, c0:c1].float(), inter_glob[e, 1, c0:c1].float())
                    pre = qtm.hadamard_rows(qtm.hadamard_rows(raw, 128) * sc_raw, 128) * pre_s
                    act = _silu_cap10(pre[..., 0::2], pre[..., 1::2])
                    din = qtm.hadamard_rows(qtm.hadamard_rows(act * post_s, 128) * inter_glob[e, 2, c0:c1].float(), 128)
                    y = din @ wd_r[e].T
                    routes[tok, k] = (qtm.hadamard_rows(y, 128) * down_svh.float())[0]
            y_rot_sum += qtm.hadamard_rows((routes * topk_w.unsqueeze(-1)).sum(dim=1), 512)

        rel_err = float(torch.norm(y_native - y_rot_sum) / torch.norm(y_native))
        self.assertLess(rel_err, 1e-4, f"Coupled rotation mismatch: rel_err={rel_err}")

    def test_04_csf_roundtrip_and_sidecar_b12x_parity(self) -> None:
        """Quantize a mini TP=2 MoE layer, save both UE8M0 & CSF sidecars, verify exact decode & MoE parity."""
        if not self.backend.has_cuda_kernel and os.environ.get("RUN_SLOW_CPU_TRELLIS") != "1":
            # Fast CSF lossless roundtrip + metadata SHA check on CPU CI (full GPU test runs on Spark GB10)
            gen = torch.Generator(device="cpu").manual_seed(99)
            plane = torch.randint(120, 126, (4, 64, 16), generator=gen, dtype=torch.uint8)
            rb, bp, exc, exc_i = qtm.encode_row_base_csf_plane(plane)
            dec = qtm.decode_row_base_csf_plane(rb, bp, exc, exc_i, shape=tuple(plane.shape))
            self.assertTrue(torch.equal(plane, dec))
            return
        H, I_glob, tp, E, T, topk = 512, 256, 2, 2, 4, 2
        I_loc = I_glob // tp
        gen = torch.Generator(device="cpu").manual_seed(99)
        x = torch.randn((T, H), generator=gen, dtype=torch.bfloat16)
        w1 = (torch.randn((E, I_glob, H), generator=gen) * 0.04).to(self.device)
        w3 = (torch.randn((E, I_glob, H), generator=gen) * 0.04).to(self.device)
        w2 = (torch.randn((E, H, I_glob), generator=gen) * 0.04).to(self.device)
        topk_ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int64)
        topk_w = torch.tensor([[0.65, 0.35], [0.55, 0.45], [0.8, 0.2], [0.5, 0.5]])

        y_native = torch.zeros((T, H), dtype=torch.float32)
        for tok in range(T):
            for k in range(topk):
                e = int(topk_ids[tok, k])
                xf = x[tok : tok + 1].float()
                act = _silu_cap10(xf @ w1[e].cpu().T, xf @ w3[e].cpu().T)
                y_native[tok] += topk_w[tok, k] * (act @ w2[e].cpu().T)[0]

        suh, down_svh, inter_glob = qtm.make_layer_sign_vectors(3, H, E, I_glob)

        for storage in ("ue8m0", "csf"):
            with tempfile.TemporaryDirectory() as td:
                y_total = torch.zeros((T, H), dtype=torch.float32)
                for r in range(tp):
                    c0, c1 = r * I_loc, (r + 1) * I_loc
                    pre_s, post_s = qtm.rank_local_coupled_signs(
                        intermediate=I_loc, rank=r, world_size=tp, draw=0, device=self.device
                    )
                    wg_r, wu_r, wd_r = qtm.rotate_expert_weights_coupled(
                        w1[:, c0:c1, :], w3[:, c0:c1, :], w2[:, :, c0:c1],
                        gate_up_suh=suh.to(self.device), down_svh=down_svh.to(self.device),
                        gate_svh=inter_glob[:, 0, c0:c1].to(self.device),
                        up_svh=inter_glob[:, 1, c0:c1].to(self.device),
                        down_suh=inter_glob[:, 2, c0:c1].to(self.device),
                        pre_signs=pre_s, post_signs=post_s,
                    )
                    p_g, s_g, _ = qtm.quantize_matrices_trellismx(wg_r, self.backend)
                    p_u, s_u, _ = qtm.quantize_matrices_trellismx(wu_r, self.backend)
                    p_d, s_d, _ = qtm.quantize_matrices_trellismx(wd_r, self.backend)

                    w13_t = torch.stack((p_g.cpu(), p_u.cpu()), dim=0)
                    w13_s = torch.cat((s_u.cpu(), s_g.cpu()), dim=1)  # up-gate!
                    inter_r = torch.cat(
                        (inter_glob[:, 0, c0:c1], inter_glob[:, 1, c0:c1], inter_glob[:, 2, c0:c1]), dim=1
                    )
                    tensors = {
                        "w13_trellis": w13_t,
                        "w2_trellis": p_d.cpu(),
                        "intermediate_scales_fp16": inter_r,
                        "coupled_sign_draw_u8": torch.full((E,), 0, dtype=torch.uint8),
                        "gate_up_suh_fp16": suh,
                        "down_svh_fp16": down_svh,
                    }
                    meta = qtm.build_p8_sidecar_metadata(
                        layer=3,
                        rank=r,
                        tp_size=tp,
                        num_experts=E,
                        hidden_size=H,
                        local_inter=I_loc,
                        global_intermediate=I_glob,
                        top_k=topk,
                        sign_draw=0,
                        scale_storage=storage,
                        hessian_mode="none",
                        hessian_reg=0.025,
                        pre_signs=pre_s,
                        post_signs=post_s,
                        w13_scale_ue8m0=w13_s if storage == "csf" else None,
                        w2_scale_ue8m0=s_d.cpu() if storage == "csf" else None,
                    )
                    if storage == "csf":
                        for pref, pl in (("w13", w13_s), ("w2", s_d.cpu())):
                            rb, bp, exc, exc_i = qtm.encode_row_base_csf_plane(pl)
                            # Lossless CSF roundtrip check!
                            dec = qtm.decode_row_base_csf_plane(rb, bp, exc, exc_i, shape=tuple(pl.shape))
                            self.assertTrue(torch.equal(pl, dec))
                            tensors[f"{pref}_scale_csf_base"] = rb
                            tensors[f"{pref}_scale_csf_bitplane"] = bp
                            tensors[f"{pref}_scale_csf_exceptions"] = exc
                            tensors[f"{pref}_scale_csf_exc_index"] = exc_i
                    else:
                        tensors["w13_scale_ue8m0"] = w13_s
                        tensors["w2_scale_ue8m0"] = s_d.cpu()

                    fpath = Path(td) / f"layer_03_rank{r}.safetensors"
                    qtm.save_safetensors_atomic(fpath, tensors, meta)
                    loaded_t, loaded_m = _load_safetensors_full(fpath)
                    y_r = _standalone_trellismx_rank_forward(
                        x, topk_ids, topk_w, loaded_t, loaded_m,
                        quantize_activations=True, emulate_fp16_stores=True,
                    )
                    # Cross-check against ALL THREE official b12x validators if installed!
                    try:
                        from b12x.moe._shared.p8.p8_coupled_scales import validate_coupled_component
                        from b12x.moe.fused_moe.trellismx import (
                            TrellisMxMetadata,
                            build_trellismx_weights,
                        )
                        from b12x.testing.reference.trellismx_moe import (
                            decode_trellis_matrix as b12x_decode_matrix,
                            trellismx_moe_reference,
                            validate_sidecar_tensors,
                        )

                        # 1) Fail-closed P8 coupled boundary validator (exact P8NativeTPMoE contract!)
                        scale_subset = {
                            k: loaded_t[k]
                            for k in ("gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16", "coupled_sign_draw_u8")
                        }
                        sc_obj = validate_coupled_component(
                            loaded_m,
                            scale_subset,
                            layer=3,
                            rank=r,
                            experts=E,
                            hidden=H,
                            intermediate=I_loc,
                            world_size=tp,
                            expected_transform_sha256=qtm.ENCODER_TRANSFORM_SHA256,
                        )
                        self.assertTrue(sc_obj.full_coupled)

                        # 2) Official TrellisMxMetadata + build_trellismx_weights (BOTH ue8m0 AND csf + SHA-256!)
                        tmeta = TrellisMxMetadata.from_sidecar(
                            loaded_m,
                            num_experts=E,
                            hidden_size=H,
                            intermediate_size=I_loc,
                            top_k=topk,
                            global_intermediate_size=I_glob,
                        )
                        built_w = build_trellismx_weights(
                            loaded_t, tmeta, verify_sha256=True, metadata=loaded_m
                        )
                        self.assertIsNotNone(built_w)
                        self.assertEqual(tmeta.bits, 3)

                        # 3) Reference tensor schema + bit-exact weight decode + forward parity
                        if storage == "ue8m0":
                            b12x_meta = {
                                "hidden_size": H, "intermediate_size": I_loc, "num_experts": E,
                                "top_k": topk, "bits": 3, "rank": r, "world_size": tp, "sign_draw": 0,
                            }
                            validate_sidecar_tensors(
                                loaded_t, b12x_meta, hidden_size=H, intermediate_size=I_loc, num_experts=E, bits=3
                            )
                            our_g = qtm.decode_trellis_matrix_torch(
                                loaded_t["w13_trellis"][0, 0], loaded_t["w13_scale_ue8m0"][0],
                                bits=3, out_features=I_loc, in_features=H, scale_row_offset=I_loc,
                            )
                            b12x_g = b12x_decode_matrix(
                                loaded_t["w13_trellis"][0, 0], loaded_t["w13_scale_ue8m0"][0],
                                bits=3, out_features=I_loc, in_features=H, scale_row_offset=I_loc,
                            )
                            self.assertEqual(float((our_g - b12x_g).abs().max().item()), 0.0)

                            y_b12x = trellismx_moe_reference(x, topk_ids, topk_w, loaded_t, b12x_meta)
                            self.assertTrue(
                                torch.allclose(y_r.float(), y_b12x.float(), atol=1e-3, rtol=1e-3),
                                f"Disagreed with official b12x trellismx_moe_reference! max_diff={(y_r.float()-y_b12x.float()).abs().max()}",
                            )
                    except ImportError:
                        if os.environ.get("REQUIRE_B12X") == "1":
                            raise
                    y_total += y_r.float()

                cos = float(torch.nn.functional.cosine_similarity(y_native.flatten(), y_total.flatten(), dim=0))
                # 3 sequential 3-bit projections (SwiGLU product g*u then w2) + FP8 activation quant
                # has theoretical cosine sqrt(1 - ~3.5*0.133^2 - 0.006) ~= 0.965 (per-matrix W_Cos >= 0.991).
                self.assertGreater(cos, 0.960, f"End-to-end 3-matrix SwiGLU MoE cosine too low ({storage}): {cos:.5f}")

    def test_05_ldlq_reduces_hessian_weighted_error(self) -> None:
        """Verify block-32 LDLQ reduces Hessian-weighted output MSE tr((W-Q) H (W-Q)^T)."""
        B, N, K = (1, 64, 128) if self.backend.has_cuda_kernel else (1, 16, 64)
        gen = torch.Generator(device="cpu").manual_seed(2026)
        W = (torch.randn((B, N, K), generator=gen) * 0.1).to(self.device)
        # Strongly correlated activation matrix X -> non-diagonal H
        A = torch.randn((256, 24), generator=gen)
        U = torch.randn((24, K), generator=gen)
        X = (A @ U + 0.15 * torch.randn((256, K), generator=gen)).to(self.device)
        H = (X.T @ X) / 256.0

        _, _, Q_none = qtm.quantize_matrices_trellismx(W, self.backend, H_rot=None, return_recon=True)
        _, _, Q_ldlq = qtm.quantize_matrices_trellismx(W, self.backend, H_rot=H, hessian_reg=0.025, return_recon=True)
        err_none = float(((X @ (W[0] - Q_none[0]).T) ** 2).sum())
        err_ldlq = float(((X @ (W[0] - Q_ldlq[0]).T) ** 2).sum())
        self.assertLess(err_ldlq, err_none, f"LDLQ should beat H=I: {err_ldlq:.6f} vs {err_none:.6f}")

    def test_07_collect_hessians_streaming_and_ldlq_integration(self) -> None:
        """Verify LayerHessianAccumulator exactness, hook capture, atomic save, and quantizer --hessian-dir load."""
        H, I_glob, tp = 512, 256, 2
        I_loc = I_glob // tp
        N = 1024
        gen = torch.Generator(device="cpu").manual_seed(31415)
        X = torch.randn((N, H), generator=gen, dtype=torch.float32)
        A = torch.randn((N, I_glob), generator=gen, dtype=torch.float32)
        rw = torch.rand((N,), generator=gen, dtype=torch.float32) + 0.1

        # 1) Streamed accumulation in 4 chunks matches exact single-shot Gram matrix (< 1e-5 rel err)
        acc = ch.LayerHessianAccumulator(5, hidden_size=H, global_intermediate=I_glob, device="cpu")
        for s in range(0, N, 256):
            acc.add_w13_inputs(X[s : s + 256])
            acc.add_w2_inputs(A[s : s + 256], route_weights=rw[s : s + 256])
        payload = acc.finalize(shrinkage=0.0)
        self.assertEqual(payload["num_tokens_w13"], N)
        self.assertTrue(payload["full_rank_w13"])
        self.assertTrue(payload["full_rank_w2"])
        H13_ref = (X.T @ X) / float(N)
        H2_ref = ((A * torch.sqrt(rw).unsqueeze(-1)).T @ (A * torch.sqrt(rw).unsqueeze(-1))) / float(rw.sum())
        self.assertLess(float(torch.norm(payload["H_w13"] - H13_ref) / torch.norm(H13_ref)), 1e-5)
        self.assertLess(float(torch.norm(payload["H_w2"] - H2_ref) / torch.norm(H2_ref)), 1e-5)

        # 2) Atomic save -> loaded cleanly by tools/quantize_trellismx.py --hessian-dir (auto LDLQ!)
        with tempfile.TemporaryDirectory() as td:
            hdir = Path(td)
            hfile = hdir / "layer_05.pt"
            file_sha = ch.save_layer_hessian_atomic(hfile, payload)
            self.assertEqual(len(file_sha), 64)
            self.assertEqual(qtm._find_layer_hessian_path(hdir, 5), hfile)

            suh, _, inter_g = qtm.make_layer_sign_vectors(5, H, 2, I_glob)
            for r in range(tp):
                _, post_s = qtm.rank_local_coupled_signs(intermediate=I_loc, rank=r, world_size=tp, draw=0, device="cpu")
                c0, c1 = r * I_loc, (r + 1) * I_loc
                h13_rot, h2_rot = qtm.build_layer_hessians(
                    5,
                    hidden_size=H,
                    local_intermediate=I_loc,
                    rank=r,
                    num_experts=2,
                    gate_up_suh=suh,
                    down_suh_rank=inter_g[:, 2, c0:c1],
                    post_signs=post_s,
                    hessian_dir=hdir,
                    device=torch.device("cpu"),
                )
                self.assertEqual(tuple(h13_rot.shape), (H, H))
                self.assertEqual(tuple(h2_rot.shape), (I_loc, I_loc))
                # Orthogonal rotation preserves trace!
                self.assertAlmostEqual(float(torch.trace(h13_rot)), float(torch.trace(H13_ref)), delta=1e-2 * H)

            # 3) PyTorchHookHessianCollector captures forward inputs cleanly
            mod = torch.nn.Linear(H, I_glob, bias=False)
            collector = ch.PyTorchHookHessianCollector(hdir / "hooks", hidden_size=H, global_intermediate=I_glob)
            collector.attach_w13_input_hook(7, mod)
            with torch.no_grad():
                _ = mod(X[:128])
            written = collector.save_all()
            collector.remove_hooks()
            self.assertIn(7, written)
            self.assertTrue(written[7].is_file())

    def test_09_per_expert_h2_rotation_and_unrotate_exact(self) -> None:
        """Verify per-expert H2_rot matches E[a_rot^T a_rot] and unrotate inverts rotate_expert_weights_coupled."""
        H, I_glob, tp, E = 512, 256, 2, 4
        I_loc = I_glob // tp
        gen = torch.Generator(device="cpu").manual_seed(202612)
        A = torch.randn((512, I_glob), generator=gen, dtype=torch.float32)
        H2_orig = (A.T @ A) / 512.0
        suh, down_svh, inter_g = qtm.make_layer_sign_vectors(11, H, E, I_glob)

        for r in range(tp):
            c0, c1 = r * I_loc, (r + 1) * I_loc
            pre_s, post_s = qtm.rank_local_coupled_signs(intermediate=I_loc, rank=r, world_size=tp, draw=0, device="cpu")
            # Apply distinct positive coupled gains cd[e] to verify sign-only invariance
            gains = torch.tensor([0.75, 1.05, 1.32, 0.88], dtype=torch.float32)
            d_suh_batch = (inter_g[:, 2, c0:c1].float() * gains.unsqueeze(-1)).to(torch.float16)

            h2_mid = qtm.build_h2_mid_from_orig(H2_orig, local_intermediate=I_loc, rank=r, post_signs=post_s)
            h2_rot_batch = qtm.rotate_h2_for_experts(h2_mid, d_suh_batch)
            self.assertEqual(tuple(h2_rot_batch.shape), (E, I_loc, I_loc))

            # Compare every expert e=0..E-1 against direct empirical covariance E[a_rot[e]^T a_rot[e]]
            A_r = A[:, c0:c1]
            for e in range(E):
                sign_d = torch.where(d_suh_batch[e] >= 0, 1.0, -1.0)
                a_rot = qtm.hadamard_rows(qtm.hadamard_rows(A_r * post_s.unsqueeze(0), 128) * sign_d.unsqueeze(0), 128)
                h2_direct = (a_rot.T @ a_rot) / 512.0
                rel = float(torch.norm(h2_rot_batch[e] - h2_direct) / torch.norm(h2_direct))
                self.assertLess(rel, 1e-5, f"Expert {e} H2_rot mismatch: rel={rel}")

            # Verify unrotate_expert_weights_coupled is exact inverse of rotate_expert_weights_coupled
            w1 = torch.randn((E, I_loc, H), generator=gen) * 0.05
            w3 = torch.randn((E, I_loc, H), generator=gen) * 0.05
            w2 = torch.randn((E, H, I_loc), generator=gen) * 0.05
            g_svh = (inter_g[:, 0, c0:c1].float() * gains.unsqueeze(-1)).to(torch.float16)
            u_svh = (inter_g[:, 1, c0:c1].float() * gains.unsqueeze(-1)).to(torch.float16)
            wg_r, wu_r, wd_r = qtm.rotate_expert_weights_coupled(
                w1, w3, w2,
                gate_up_suh=suh, down_svh=down_svh,
                gate_svh=g_svh, up_svh=u_svh, down_suh=d_suh_batch,
                pre_signs=pre_s, post_signs=post_s,
            )
            w1_back, w3_back, w2_back = ch.unrotate_expert_weights_coupled(
                wg_r, wu_r, wd_r,
                gate_up_suh=suh, down_svh=down_svh,
                gate_svh=g_svh, up_svh=u_svh, down_suh=d_suh_batch,
                pre_signs=pre_s, post_signs=post_s,
            )
            for orig_t, back_t in ((w1, w1_back), (w3, w3_back), (w2, w2_back)):
                rel = float(torch.norm(orig_t - back_t) / torch.norm(orig_t))
                self.assertLess(rel, 1e-5, f"Unrotate mismatch: rel={rel}")

    def test_10_engine_capture_hook_state_gating(self) -> None:
        """Verify state-file gating, masked padding filter, and backbone/mtp/heldout phase routing."""
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            ctrl = ch._EngineCaptureController(cdir, capture_rank=0)
            x = torch.randn((6, 64), dtype=torch.bfloat16)
            ids = torch.tensor([[0, 1], [2, 3], [-1, -1], [4, 5], [1, 2], [3, 4]], dtype=torch.int32)
            wts = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.0, 0.0], [0.5, 0.5], [0.8, 0.2], [0.5, 0.5]])

            # 1) No state file -> ZERO capture (protects vLLM warmup / profile_run)
            self.assertEqual(ctrl.maybe_capture(layer_idx=5, tp_rank=0, hidden_states=x, topk_ids=ids, topk_weights=wts), 0)
            self.assertFalse(ch.trace_file_path(cdir, 5).is_file())

            # 2) Backbone phase -> captures layer 5 (skipping masked row 2 & rank 1), ignores MTP layer 40
            ch._write_capture_state(cdir, {"phase": "backbone", "max_tokens": 4})
            ctrl._last_stat_t = 0.0
            self.assertEqual(ctrl.maybe_capture(layer_idx=5, tp_rank=1, hidden_states=x, topk_ids=ids, topk_weights=wts), 0)
            self.assertEqual(ctrl.maybe_capture(layer_idx=40, tp_rank=0, hidden_states=x, topk_ids=ids, topk_weights=wts), 0)
            got = ctrl.maybe_capture(layer_idx=5, tp_rank=0, hidden_states=x, topk_ids=ids, topk_weights=wts)
            self.assertEqual(got, 4)  # 5 valid rows capped to max_tokens=4!
            self.assertEqual(ctrl.maybe_capture(layer_idx=5, tp_rank=0, hidden_states=x, topk_ids=ids, topk_weights=wts), 0)

            meta, x_u16, ids_i16, w_f32 = ch.read_activation_trace(ch.trace_file_path(cdir, 5))
            self.assertEqual(meta["num_tokens"], 4)
            self.assertTrue((ids_i16[:, 0] >= 0).all())
            self.assertEqual(ids_i16.tolist(), [[0, 1], [2, 3], [4, 5], [1, 2]])

            # 3) MTP phase -> captures layer 40, ignores backbone layer 5
            ch._write_capture_state(cdir, {"phase": "mtp", "max_tokens": 3})
            ctrl._last_stat_t = 0.0
            self.assertEqual(ctrl.maybe_capture(layer_idx=40, tp_rank=0, hidden_states=x, topk_ids=ids, topk_weights=wts), 3)
            meta_m, _, _, _ = ch.read_activation_trace(ch.trace_file_path(cdir, 40))
            self.assertEqual(meta_m["num_tokens"], 3)

    def test_12_k4_viterbi_and_mixed_rate_v2_sidecar(self) -> None:
        """Verify K=4 tail-biting Viterbi bit-exactness (>22 dB SQNR) & b12x PER_EXPERT_SCHEMA_V2 parity."""
        g = torch.Generator(device="cpu").manual_seed(1234)
        n_tiles = 8 if self.backend.has_k4_cuda_kernel else 4
        targets = (torch.randn((n_tiles, 256), generator=g) * self.backend.npk_std).to(self.device)
        packed, recon = self.backend.encode_tiles(targets, bits=4, return_recon=True)
        self.assertEqual(tuple(packed.shape), (n_tiles, 64))
        self.assertEqual(packed.dtype, torch.int16)

        edges = qtm.unpack_native_tiles(packed.cpu(), 4)
        states = qtm.cyclic_states(edges, 4)
        lut_cpu = qtm.build_npk_lut_fp32("cpu")
        decoded = lut_cpu[states.reshape(-1)].reshape(n_tiles, 256)
        self.assertEqual(float((decoded - recon.cpu()).abs().max().item()), 0.0)
        self.assertEqual(float((decoded - self.backend.decode_tiles(packed, bits=4).cpu()).abs().max().item()), 0.0)

        err = targets.cpu() - decoded
        sqnr = 10.0 * math.log10(float((targets.cpu() ** 2).sum()) / float((err ** 2).sum()))
        self.assertGreater(sqnr, 22.0, f"Expected K=4 SQNR > 22.0 dB, got {sqnr:.2f} dB")

        # Validate exact PER_EXPERT_SCHEMA_V2 sidecar tensors & metadata (3 k3 + 1 k4 expert)
        H, I_loc, I_glob, E, topk = 512, 128, 256, 4, 2
        rates = torch.tensor([2, 3, 2, 2], dtype=torch.uint8)
        slots = torch.tensor([0, 0, 1, 2], dtype=torch.int16)
        pre_s, post_s = qtm.rank_local_coupled_signs(intermediate=I_loc, rank=0, world_size=2, draw=0, device="cpu")
        suh, d_svh, inter_g = qtm.make_layer_sign_vectors(33, H, E, I_glob)
        inter_r = torch.cat((inter_g[:, 0, :I_loc], inter_g[:, 1, :I_loc], inter_g[:, 2, :I_loc]), dim=1)
        w13_s = torch.full((E, 2 * I_loc, H // 32), 124, dtype=torch.uint8)
        w2_s = torch.full((E, H, I_loc // 32), 124, dtype=torch.uint8)
        meta = qtm.build_p8_sidecar_metadata(
            layer=33, rank=0, tp_size=2, num_experts=E, hidden_size=H, local_inter=I_loc,
            global_intermediate=I_glob, top_k=topk, sign_draw=0, scale_storage="csf",
            hessian_mode="ldlq", hessian_reg=0.10, pre_signs=pre_s, post_signs=post_s,
            w13_scale_ue8m0=w13_s, w2_scale_ue8m0=w2_s, expert_rate_u8=rates,
        )
        self.assertEqual(meta["schema"], "trellismx-p8-coupled-per-expert-rank.v2")
        self.assertEqual(meta["rate_set"], "k3,k4")
        self.assertEqual(meta["experts_k3"], "3")
        self.assertEqual(meta["experts_k4"], "1")
        self.assertEqual(len(meta["rate_assignment_sha256"]), 64)

        tensors = {
            "expert_rate_u8": rates,
            "expert_slot_u16": slots,
            "w13_trellis_k3": torch.zeros((2, 3, H // 16, I_loc // 16, 48), dtype=torch.int16),
            "w2_trellis_k3": torch.zeros((3, I_loc // 16, H // 16, 48), dtype=torch.int16),
            "w13_trellis_k4": torch.zeros((2, 1, H // 16, I_loc // 16, 64), dtype=torch.int16),
            "w2_trellis_k4": torch.zeros((1, I_loc // 16, H // 16, 64), dtype=torch.int16),
            "intermediate_scales_fp16": inter_r,
            "coupled_sign_draw_u8": torch.zeros((E,), dtype=torch.uint8),
            "gate_up_suh_fp16": suh,
            "down_svh_fp16": d_svh,
        }
        for pref, pl in (("w13", w13_s), ("w2", w2_s)):
            rb, bp, exc, exc_i = qtm.encode_row_base_csf_plane(pl)
            tensors[f"{pref}_scale_csf_base"] = rb
            tensors[f"{pref}_scale_csf_bitplane"] = bp
            tensors[f"{pref}_scale_csf_exceptions"] = exc
            tensors[f"{pref}_scale_csf_exc_index"] = exc_i

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "layer_33_rank0.safetensors"
            qtm.save_safetensors_atomic(fp, tensors, meta)
            lt, lm = _load_safetensors_full(fp)
            try:
                from b12x.moe._shared.p8.p8_coupled_scales import validate_coupled_per_expert_v2_component
                from b12x.moe.fused_moe.trellismx import TrellisMxMetadata, build_trellismx_weights

                sc_sub = {k: lt[k] for k in ("gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16", "coupled_sign_draw_u8")}
                sc_obj = validate_coupled_per_expert_v2_component(
                    lm, sc_sub, layer=33, rank=0, experts=E, hidden=H, intermediate=I_loc, world_size=2,
                )
                self.assertTrue(sc_obj.full_coupled)
                tmeta = TrellisMxMetadata.from_sidecar(
                    lm, num_experts=E, hidden_size=H, intermediate_size=I_loc, top_k=topk, global_intermediate_size=I_glob
                )
                self.assertTrue(tmeta.per_expert_rates)
                bw = build_trellismx_weights(lt, tmeta, verify_sha256=True, metadata=lm)
                self.assertIsNotNone(bw)
            except ImportError:
                if os.environ.get("REQUIRE_B12X") == "1":
                    raise

class TestTrellisMXScheduleCLI(unittest.TestCase):
    """Pure-Python CLI & 2-Spark layer sharding tests (runs on macOS/Linux CI without torch)."""

    def test_06_schedule_and_dry_run_cli(self) -> None:
        # Hybrid 3.14 bpw: 36 quant layers split 18/18 across 2 Sparks
        nat = qtm.parse_layer_spec("0,1,20,39", 40)
        self.assertEqual(nat, [0, 1, 20, 39])
        self.assertEqual(qtm.parse_layer_spec("all", 40), list(range(40)))
        self.assertEqual(qtm.parse_layer_spec("none", 40), [])
        w0 = qtm.compute_target_layers(num_layers=40, native_layers=nat, explicit_layers=None, worker_rank=0, num_workers=2)
        w1 = qtm.compute_target_layers(num_layers=40, native_layers=nat, explicit_layers=None, worker_rank=1, num_workers=2)
        self.assertEqual(len(w0), 18)
        self.assertEqual(len(w1), 18)
        self.assertEqual(set(w0) & set(w1), set())
        self.assertEqual(set(w0) | set(w1) | set(nat), set(range(40)))
        # Uniform 3.04 bpw: 40 quant layers split 20/20
        u0 = qtm.compute_target_layers(num_layers=40, native_layers=[], explicit_layers=None, worker_rank=0, num_workers=2)
        u1 = qtm.compute_target_layers(num_layers=40, native_layers=[], explicit_layers=None, worker_rank=1, num_workers=2)
        self.assertEqual(len(u0), 20)
        self.assertEqual(len(u1), 20)
        # Dry-run CLI succeeds with BOTH native flags AND ./start.sh quantize alias flags!
        rc1 = qtm.main([
            "--model-dir", "/tmp/none", "--output-dir", "/tmp/out",
            "--dry-run", "--worker-rank", "0", "--num-workers", "2",
        ])
        self.assertEqual(rc1, 0)
        rc2 = qtm.main([
            "--model-dir", "/tmp/none", "--output-dir", "/tmp/out",
            "--native-layers", "0,1,20,39", "--calib-samples", "128",
            "--resume", "--world-size", "2", "--rank", "1", "--dry-run",
        ])
        self.assertEqual(rc2, 0)
        rc3 = qtm.main([
            "--model-dir", "/tmp/none", "--output-dir", "/tmp/out",
            "--native-layers", "all", "--dry-run",
        ])
        self.assertEqual(rc3, 0)
        rc4 = qtm.main([
            "--model-dir", "/tmp/none", "--output-dir", "/tmp/out",
            "--native-layers", "", "--include-mtp", "--world-size", "2", "--rank", "0", "--dry-run",
        ])
        self.assertEqual(rc4, 0)
        rc5 = qtm.main([
            "--model-dir", "/tmp/none", "--output-dir", "/tmp/out",
            "--mtp-only", "--mtp-layers", "0,1,2", "--dry-run",
        ])
        self.assertEqual(rc5, 0)

    def test_08_collect_hessians_cli_and_corpus_offline(self) -> None:
        # Built-in multi-domain corpus + deterministic fallback tokenization works without torch
        texts = ch.build_calibration_texts(num_tokens=2048)
        self.assertGreater(len(texts), 0)
        with tempfile.TemporaryDirectory() as td:
            ids = ch.tokenize_calibration_ids(Path(td), texts, num_tokens=2048)
            self.assertEqual(ids.shape, (2048,))
            self.assertEqual(ids.dtype, np.int64)
            # Custom JSONL calibration input
            jpath = Path(td) / "calib.jsonl"
            jpath.write_text('{"text": "def fib(n): return n if n < 2 else fib(n-1)+fib(n-2)"}\n', encoding="utf-8")
            jtexts = ch.build_calibration_texts(num_tokens=512, dataset_jsonl=jpath)
            self.assertGreater(len(jtexts), 0)
        rc = ch.main([
            "--model-dir", "/tmp/none", "--output-dir", "/tmp/h_out",
            "--layers", "0-39", "--num-tokens", "16384", "--dry-run",
        ])
        self.assertEqual(rc, 0)

    def test_11_binary_trace_bucketing_and_v2_cli_offline(self) -> None:
        """Verify DS41TRC1 binary trace roundtrip, crash truncation resilience, bucketing, and all 5 CLI modes."""
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            tpath = ch.trace_file_path(tdir, 40, heldout=False)
            x1 = np.arange(3 * 16, dtype=np.uint16).reshape(3, 16)
            i1 = np.array([[0, 2, 5], [1, 2, 3], [-1, -1, -1]], dtype=np.int16)
            w1 = np.array([[0.5, 0.5, 0.5], [0.6, 0.5, 0.4], [0.0, 0.0, 0.0]], dtype=np.float32)
            x2 = (np.arange(2 * 16, dtype=np.uint16) + 100).reshape(2, 16)
            i2 = np.array([[2, 4, 7], [0, 3, 6]], dtype=np.int16)
            w2 = np.array([[0.7, 0.5, 0.3], [0.9, 0.3, 0.3]], dtype=np.float32)

            self.assertEqual(ch.append_activation_trace_chunk(tpath, layer_idx=40, x_bf16_u16=x1, topk_ids_i16=i1, topk_weights_f32=w1), 3)
            self.assertEqual(ch.append_activation_trace_chunk(tpath, layer_idx=40, x_bf16_u16=x2, topk_ids_i16=i2, topk_weights_f32=w2), 2)
            # Append simulated truncated trailing bytes (power-loss resilience)
            with tpath.open("ab") as fh:
                fh.write(struct.pack("<I", 99) + b"\x00" * 17)

            meta, xr, ir, wr = ch.read_activation_trace(tpath)
            self.assertEqual(meta["layer"], 40)
            self.assertEqual(meta["hidden_size"], 16)
            self.assertEqual(meta["topk"], 3)
            self.assertEqual(meta["num_tokens"], 5)
            np.testing.assert_array_equal(xr, np.concatenate([x1, x2], axis=0))
            np.testing.assert_array_equal(ir, np.concatenate([i1, i2], axis=0))
            np.testing.assert_allclose(wr, np.concatenate([w1, w2], axis=0))

            # Expert bucketing ignores masked -1/0 row and sorts cleanly
            st, sw, off = ch._bucket_routed_tokens(ir, wr, num_experts=8)
            self.assertEqual(int(off[2 + 1] - off[2]), 3)  # expert 2 routed on tokens 0, 1, 3
            self.assertEqual(st[off[2] : off[3]].tolist(), [0, 1, 3])
            self.assertEqual(int(off[-1]), 12)  # 4 valid tokens * topk=3

            # MTP Hessian lookup supports both layer_40.pt and mtp_00.pt
            mtp_h = tdir / "mtp_00.pt"
            mtp_h.write_bytes(b"stub")
            self.assertEqual(qtm._find_layer_hessian_path(tdir, 40), mtp_h)

            # Fix-F safety: installing engine capture hook must NOT import torch
            ctrl = ch.install_engine_capture_hooks(tdir, capture_rank=0)
            self.assertIsNotNone(ctrl)
            if not HAS_TORCH:
                self.assertNotIn("torch", sys.modules)

            # All 5 CLI modes pass --dry-run offline
            self.assertEqual(ch.main(["--mode", "capture-serve", "--capture-dir", str(tdir), "--dry-run", "--", "vllm", "serve", "/tmp/m"]), 0)
            self.assertEqual(ch.main(["--mode", "drive-client", "--capture-dir", str(tdir), "--dry-run"]), 0)
            self.assertEqual(
                ch.main([
                    "--mode", "reduce-traces", "--model-dir", "/tmp/m", "--trace-dir", str(tdir),
                    "--output-dir", str(tdir / "h"), "--layers", "0-39", "--include-mtp",
                    "--worker-rank", "0", "--num-workers", "2", "--dry-run",
                ]),
                0,
            )
            self.assertEqual(
                ch.main([
                    "--mode", "eval-sidecars", "--model-dir", "/tmp/m", "--trace-dir", str(tdir),
                    "--sidecar-a", str(tdir / "a"), "--sidecar-b", str(tdir / "b"),
                    "--eval-layer", "33", "--dry-run",
                ]),
                0,
            )

    def test_13_expert_heatmap_and_hot_k4_selection_offline(self) -> None:
        """Verify 43L expert heatmap summary, 2-worker atomic merge, and opt-in Mixed-K selection."""
        counts_bb = [1000 if i < 19 else 10 for i in range(384)]
        counts_mtp = [500 if i in (2, 7, 11, 19, 42, 99) else 5 for i in range(128)]
        e_bb = ch.summarize_expert_heatmap_entry(33, counts_bb, hot_frac=0.05)
        e_mtp = ch.summarize_expert_heatmap_entry(40, counts_mtp, hot_frac=0.05, mtp_index=0)
        self.assertEqual(len(e_bb["top_5pct_experts"]), 19)
        self.assertEqual(set(e_bb["top_5pct_experts"]), set(range(19)))
        self.assertGreater(e_bb["top_5pct_share"], 0.80)
        self.assertGreater(e_bb["gini"], 0.70)
        self.assertEqual(set(e_mtp["top_5pct_experts"]), {2, 7, 11, 19, 42, 99})

        with tempfile.TemporaryDirectory() as td:
            hdir = Path(td)
            ch._update_expert_heatmap(output_dir=hdir, heatmap_entries={33: e_bb}, worker_rank=0, num_workers=2)
            hm_path = ch._update_expert_heatmap(output_dir=hdir, heatmap_entries={40: e_mtp}, worker_rank=1, num_workers=2)
            merged = json.loads(hm_path.read_text(encoding="utf-8"))
            self.assertEqual(merged["num_layers_present"], 2)
            self.assertEqual(qtm.resolve_hot_k4_experts(33, 384, heatmap_path=hm_path, hot_k4_frac=0.05), set(range(19)))
            self.assertEqual(qtm.resolve_hot_k4_experts(40, 128, heatmap_path=hm_path, hot_k4_frac=0.05), {2, 7, 11, 19, 42, 99})
            self.assertEqual(qtm.resolve_hot_k4_experts(33, 384, heatmap_path=hm_path, hot_k4_frac=0.0), set())
            self.assertEqual(qtm.resolve_hot_k4_experts(33, 384, explicit_experts=[0, 5, 9]), {0, 5, 9})
            rc = qtm.main([
                "--model-dir", "/tmp/none", "--output-dir", str(hdir / "out"),
                "--native-layers", "", "--include-mtp", "--hot-k4-heatmap", str(hm_path),
                "--hot-k4-frac", "0.05", "--dry-run",
            ])
            self.assertEqual(rc, 0)

    def test_14_ldlq_w2_mode_cli_offline(self) -> None:
        """Verify --ldlq-w2-mode choices (auto/ldlq/none) and default parse cleanly."""
        parser = qtm.build_arg_parser()
        default_ns = parser.parse_args(["--model-dir", "/tmp/m", "--output-dir", "/tmp/o"])
        self.assertEqual(default_ns.ldlq_w2_mode, "auto")
        for mode in ("auto", "ldlq", "none"):
            rc = qtm.main([
                "--model-dir", "/tmp/none", "--output-dir", "/tmp/out_w2",
                "--native-layers", "", "--include-mtp", "--hessian-mode", "ldlq",
                "--ldlq-w2-mode", mode, "--dry-run",
            ])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
