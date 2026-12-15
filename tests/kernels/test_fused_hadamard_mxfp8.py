"""
PyTorch GPU parity & CUDA-Graph unit tests for `csrc/fused_hadamard_mxfp8.{h,cu,cpp}`.

Verifies:
  1. `fused_hadamard128_mxfp8` (w13 prologue, K=5120) against pure PyTorch FP32 H128 + MXFP8 + `to_blocked`.
  2. `fused_swiglu_hadamard128_mxfp8` (w2 prologue, I=1152 TP=2 & I=2304 full) against pure PyTorch
     FP32 DeepSeek SwiGLU(gate <= 10, up in [-10, 10]) * route_weight -> suh -> H128 -> MXFP8 + `to_blocked`.
  3. Per-expert `suh[E, K]`, shared `suh[K]`, `row_order` padding row skip, `round_swiglu_bf16=True/False`,
     and both Row-Major & Blackwell `128x4 SfAtom` scale layouts.
  4. `torch.cuda.CUDAGraph` capture & replay bit-exactness.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "csrc"))


def make_hadamard_matrix(n: int, device):
    import torch

    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64, device=device)
    stages = int(math.log2(n)) - 1
    for _ in range(stages):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64, device=device))
    return h / math.sqrt(float(n))


def make_hadamard_matrix_128(device):
    return make_hadamard_matrix(128, device)


def torch_to_blocked_sf_atom(sf_2d):
    import torch

    rows, cols = sf_2d.shape
    nr = (rows + 127) // 128
    nc = (cols + 3) // 4
    padded = torch.zeros((nr * 128, nc * 4), dtype=torch.uint8, device=sf_2d.device)
    padded[:rows, :cols] = sf_2d
    blocks = padded.view(nr, 128, nc, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).contiguous().view(-1)


def ref_mxfp8_quant(x_f32, clamp_min: float = 1e-4, sf_layout: int = 0):
    import torch

    M, K = x_f32.shape
    xg = x_f32.view(M, K // 32, 32)
    amax = xg.abs().amax(dim=-1).clamp(min=clamp_min)
    sf = amax * (1.0 / 448.0)
    bits = sf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ue8m0 = (((bits - 1) >> 23) + 1).clamp(1, 254).to(torch.uint8)
    inv_bits = ((254 - ue8m0.to(torch.int32)) << 23).to(torch.int32)
    sf_inv = inv_bits.view(torch.float32)
    q_f32 = (xg * sf_inv.unsqueeze(-1)).clamp(-448.0, 448.0)
    q_fp8 = q_f32.to(torch.float8_e4m3fn).view(M, K)
    if sf_layout == 1:
        sf_out = torch_to_blocked_sf_atom(ue8m0)
    else:
        sf_out = ue8m0
    return q_fp8, sf_out


def load_fused_mod():
    try:
        import ds41_fused_hadamard_mxfp8 as mod  # type: ignore

        return mod
    except ImportError:
        pass
    # Fallback to ctypes wrapper around libfused_hadamard_mxfp8.so
    so_path = REPO_ROOT / "csrc" / "build" / "libfused_hadamard_mxfp8.so"
    if not so_path.exists():
        return None
    lib = ctypes.CDLL(str(so_path))
    c_vp = ctypes.c_void_p
    c_u32 = ctypes.c_uint32
    c_f32 = ctypes.c_float
    c_int = ctypes.c_int

    lib.ds41_fused_hadamard128_mxfp8.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_u32, c_u32, c_f32, c_int, c_vp
    ]
    lib.ds41_fused_hadamard128_mxfp8.restype = c_int
    lib.ds41_fused_swiglu_hadamard128_mxfp8.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_u32, c_u32, c_f32, c_f32, c_int, c_int, c_vp
    ]
    lib.ds41_fused_swiglu_hadamard128_mxfp8.restype = c_int

    import torch

    class _CtypesMod:
        @staticmethod
        def fused_hadamard128_mxfp8(x, suh=None, expert_ids=None, row_order=None, clamp_min=1e-4, sf_layout=0, out_fp8=None, out_sf=None):
            M, K = x.shape
            if out_fp8 is None:
                out_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
            if out_sf is None:
                if sf_layout == 1:
                    out_sf = torch.zeros(((M + 127) // 128) * (K // 128) * 512, dtype=torch.uint8, device=x.device)
                else:
                    out_sf = torch.empty((M, K // 32), dtype=torch.uint8, device=x.device)
            stream = torch.cuda.current_stream().cuda_stream
            rc = lib.ds41_fused_hadamard128_mxfp8(
                x.data_ptr(),
                suh.data_ptr() if suh is not None else 0,
                expert_ids.data_ptr() if expert_ids is not None else 0,
                row_order.data_ptr() if row_order is not None else 0,
                out_fp8.data_ptr(),
                out_sf.data_ptr(),
                M,
                K,
                float(clamp_min),
                int(sf_layout),
                stream,
            )
            assert rc == 0, f"CUDA error {rc}"
            return out_fp8, out_sf

        @staticmethod
        def fused_swiglu_hadamard128_mxfp8(
            gate_up,
            route_weights=None,
            suh=None,
            expert_ids=None,
            row_order=None,
            swiglu_limit=10.0,
            clamp_min=1e-4,
            round_swiglu_bf16=False,
            sf_layout=0,
            out_fp8=None,
            out_sf=None,
        ):
            M, two_i = gate_up.shape
            I = two_i // 2
            if out_fp8 is None:
                out_fp8 = torch.empty((M, I), dtype=torch.float8_e4m3fn, device=gate_up.device)
            if out_sf is None:
                if sf_layout == 1:
                    out_sf = torch.zeros(((M + 127) // 128) * (I // 128) * 512, dtype=torch.uint8, device=gate_up.device)
                else:
                    out_sf = torch.empty((M, I // 32), dtype=torch.uint8, device=gate_up.device)
            stream = torch.cuda.current_stream().cuda_stream
            rc = lib.ds41_fused_swiglu_hadamard128_mxfp8(
                gate_up.data_ptr(),
                route_weights.data_ptr() if route_weights is not None else 0,
                suh.data_ptr() if suh is not None else 0,
                expert_ids.data_ptr() if expert_ids is not None else 0,
                row_order.data_ptr() if row_order is not None else 0,
                out_fp8.data_ptr(),
                out_sf.data_ptr(),
                M,
                I,
                float(swiglu_limit),
                float(clamp_min),
                1 if round_swiglu_bf16 else 0,
                int(sf_layout),
                stream,
            )
            assert rc == 0, f"CUDA error {rc}"
            return out_fp8, out_sf

    return _CtypesMod()


class TestFusedHadamardMXFP8(unittest.TestCase):
    def _require_cuda_and_mod(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")
        mod = load_fused_mod()
        if mod is None:
            self.skipTest("Neither ds41_fused_hadamard_mxfp8 nor libfused_hadamard_mxfp8.so built")
        return torch, mod

    def test_w13_hadamard_mxfp8_parity(self) -> None:
        torch, mod = self._require_cuda_and_mod()
        torch.manual_seed(1214)
        H128 = make_hadamard_matrix_128("cuda")

        for M in (6, 37, 256):
            K = 5120
            x = (torch.randn((M, K), device="cuda", dtype=torch.float32) * 3.0).to(torch.bfloat16)
            suh = torch.where(torch.randint(0, 2, (K,), device="cuda") == 1, 1.0, -1.0).to(torch.float32)

            ref_h = ((x.double() * suh.double()).view(M, K // 128, 128) @ H128).float()
            ref_h = ref_h.view(M, K)

            for sf_layout in (0, 1):
                got_fp8, got_sf = mod.fused_hadamard128_mxfp8(x, suh=suh, clamp_min=1e-4, sf_layout=sf_layout)
                ref_fp8, ref_sf = ref_mxfp8_quant(ref_h, clamp_min=1e-4, sf_layout=sf_layout)
                torch.cuda.synchronize()

                self.assertTrue(torch.equal(got_sf, ref_sf), f"w13 SF mismatch M={M} layout={sf_layout}")
                # Allow <= 1e-4 fraction of 0.5-ULP tie-break rounding differences between FP32 FMA vs matmul
                mm = (got_fp8.view(torch.uint8) != ref_fp8.view(torch.uint8)).sum().item()
                self.assertLessEqual(mm, max(2, int(M * K * 1e-4)), f"w13 FP8 mismatch count {mm}")

    def test_w2_swiglu_hadamard_mxfp8_parity_and_cudagraph(self) -> None:
        torch, mod = self._require_cuda_and_mod()
        torch.manual_seed(2026)
        H128 = make_hadamard_matrix_128("cuda")

        for I in (1152, 2304):
            M, E = 48, 8
            gate_up = (torch.randn((M, 2 * I), device="cuda", dtype=torch.float32) * 4.0).to(torch.bfloat16)
            rw = torch.rand((M,), device="cuda", dtype=torch.float32) * 1.5
            suh = torch.where(torch.randint(0, 2, (E, I), device="cuda") == 1, 1.0, -1.0).to(torch.float32)
            exp_ids = torch.arange(M, device="cuda", dtype=torch.int32) % E
            row_order = torch.arange(M, device="cuda", dtype=torch.int32)
            row_order[5] = -1
            row_order[41] = -1

            g = gate_up[:, :I].float().clamp(max=10.0)
            u = gate_up[:, I:].float().clamp(min=-10.0, max=10.0)
            sw = (torch.nn.functional.silu(g) * u * rw.unsqueeze(-1))

            for round_bf16 in (False, True):
                sw_in = sw.to(torch.bfloat16).double() if round_bf16 else sw.double()
                ref_h = (((sw_in * suh[exp_ids.long()].double()).view(M, I // 128, 128) @ H128).float()).view(M, I)

                for sf_layout in (0, 1):
                    out_fp8 = torch.full((M, I), 0x5A, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
                    sf_len = ((M + 127) // 128) * (I // 128) * 512 if sf_layout == 1 else M * (I // 32)
                    out_sf = torch.zeros(sf_len, dtype=torch.uint8, device="cuda")
                    if sf_layout == 0:
                        out_sf = out_sf.view(M, I // 32)

                    mod.fused_swiglu_hadamard128_mxfp8(
                        gate_up,
                        route_weights=rw,
                        suh=suh,
                        expert_ids=exp_ids,
                        row_order=row_order,
                        swiglu_limit=10.0,
                        clamp_min=1e-4,
                        round_swiglu_bf16=round_bf16,
                        sf_layout=sf_layout,
                        out_fp8=out_fp8,
                        out_sf=out_sf,
                    )
                    ref_fp8, ref_sf = ref_mxfp8_quant(ref_h, clamp_min=1e-4, sf_layout=sf_layout)
                    torch.cuda.synchronize()

                    # Check skipped rows untouched
                    for skip_r in (5, 41):
                        self.assertTrue((out_fp8[skip_r].view(torch.uint8) == 0x5A).all().item())

                    valid = row_order >= 0
                    mm = (out_fp8[valid].view(torch.uint8) != ref_fp8[valid].view(torch.uint8)).sum().item()
                    self.assertLessEqual(mm, max(2, int(M * I * 1e-4)), f"w2 FP8 mismatch {mm} I={I}")
                    if sf_layout == 0:
                        self.assertTrue(torch.equal(out_sf[valid], ref_sf[valid]))

        # Verify CUDA Graph capture & replay produces 100% bit-identical results
        M, I = 192, 1152
        gu = (torch.randn((M, 2 * I), device="cuda", dtype=torch.float32) * 3.0).to(torch.bfloat16)
        rw = torch.rand((M,), device="cuda", dtype=torch.float32)
        eager_fp8, eager_sf = mod.fused_swiglu_hadamard128_mxfp8(gu, route_weights=rw, sf_layout=1)
        g_fp8 = torch.empty_like(eager_fp8)
        g_sf = torch.zeros_like(eager_sf)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            # Warmup before capture
            mod.fused_swiglu_hadamard128_mxfp8(gu, route_weights=rw, sf_layout=1, out_fp8=g_fp8, out_sf=g_sf)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                mod.fused_swiglu_hadamard128_mxfp8(gu, route_weights=rw, sf_layout=1, out_fp8=g_fp8, out_sf=g_sf)
        g_fp8.view(torch.uint8).zero_()
        g_sf.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(g_fp8.view(torch.uint8), eager_fp8.view(torch.uint8)))
        self.assertTrue(torch.equal(g_sf, eager_sf))

    def test_p8_h512_outer_and_coupled_sandwich_parity(self) -> None:
        torch, mod = self._require_cuda_and_mod()
        if not hasattr(mod, "fused_hadamard512_mxfp8"):
            self.skipTest("PyTorch extension ds41_fused_hadamard_mxfp8 required for H512/P8 tests")
        torch.manual_seed(42)

        # 1. b12x P8 outer H512 + FP16 gate_up_suh (K=5120)
        H512 = make_hadamard_matrix(512, "cuda")
        M, K = 37, 5120
        x = (torch.randn((M, K), device="cuda", dtype=torch.float32) * 2.5).to(torch.bfloat16)
        suh_fp16 = (torch.where(torch.randint(0, 2, (K,), device="cuda") == 1, 1.0, -1.0) * 0.75).to(torch.float16)
        got_fp8, got_sf = mod.fused_hadamard512_mxfp8(x, suh=suh_fp16, clamp_min=1e-4, sf_layout=1)
        ref_h = ((x.double() * suh_fp16.double()).view(M, K // 512, 512) @ H512).float().view(M, K)
        ref_fp8, ref_sf = ref_mxfp8_quant(ref_h, clamp_min=1e-4, sf_layout=1)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(got_sf, ref_sf), "H512 SfAtom scale mismatch")
        mm = (got_fp8.view(torch.uint8) != ref_fp8.view(torch.uint8)).sum().item()
        self.assertLessEqual(mm, max(2, int(M * K * 1e-4)), f"H512 FP8 mismatch count {mm}")

        # 2. b12x P8 inner coupled sandwich [gate_svh | up_svh | down_suh] FP16 -> SwiGLU(±10)*rw -> H128 -> MXFP8
        H128 = make_hadamard_matrix(128, "cuda")
        I, E = 1152, 8
        gu = (torch.randn((M, 2 * I), device="cuda", dtype=torch.float32) * 3.0).to(torch.bfloat16)
        rw = torch.rand((M,), device="cuda", dtype=torch.float32) * 1.5
        exp_ids = torch.arange(M, device="cuda", dtype=torch.int32) % E
        inter_scales = (torch.randn((E, 3 * I), device="cuda", dtype=torch.float32).clamp(-2.0, 2.0)).to(torch.float16)
        got_fp8, got_sf = mod.fused_p8_swiglu_h128_mxfp8(
            gu, route_weights=rw, inter_scales_fp16=inter_scales, expert_ids=exp_ids,
            swiglu_limit=10.0, clamp_min=1e-4, sf_layout=1,
        )
        sc = inter_scales[exp_ids.long()].float()
        g = (gu[:, :I].float() * sc[:, :I]).clamp(max=10.0)
        u = (gu[:, I:].float() * sc[:, I : 2 * I]).clamp(min=-10.0, max=10.0)
        sw = torch.nn.functional.silu(g) * u * rw.unsqueeze(-1) * sc[:, 2 * I :]
        ref_h = ((sw.double().view(M, I // 128, 128) @ H128).float()).view(M, I)
        ref_fp8, ref_sf = ref_mxfp8_quant(ref_h, clamp_min=1e-4, sf_layout=1)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(got_sf, ref_sf), "P8 coupled sandwich SfAtom scale mismatch")
        mm = (got_fp8.view(torch.uint8) != ref_fp8.view(torch.uint8)).sum().item()
        self.assertLessEqual(mm, max(2, int(M * I * 1e-4)), f"P8 coupled sandwich FP8 mismatch {mm}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
