"""
GPU bit-exactness & side-stream integration test for `csrc/e8m0_lut_unpack.cu` via PyTorch + ctypes.

Verifies our compiled `sm_121a` CUDA kernels against PyTorch's exact `to_blocked` (CUTLASS/FlashInfer
128x4 SfAtom) implementation across:
  - 0-exception experts
  - Realistic DeepSeek-V4.1-Flash-1214 E8M0 scale distributions (inline exceptions)
  - Extreme adversarial 256-value scales (inline + tail overflow exceptions)
  - Separate, fused, vec2, and CUDA-Graph-friendly slot-ID indexed entry points (with -1 padded slots)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "csrc"))

import pack_expert_store as pes  # noqa: E402


def torch_to_blocked_sf_atom(sf_2d):
    import torch

    rows, cols = sf_2d.shape
    nr = (rows + 127) // 128
    nc = (cols + 3) // 4
    blocks = sf_2d.view(nr, 128, nc, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).contiguous().view(-1)


class TestE8M0UnpackGPU(unittest.TestCase):
    def test_gpu_bit_exact_against_pytorch_to_blocked(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from e8m0_lut_unpack import E8M0LutUnpacker

        unpacker = E8M0LutUnpacker()
        rng = np.random.default_rng(1214)

        regimes = 4
        pool_cpu = np.zeros((regimes, pes.RECORD_BYTES), dtype=np.uint8)
        ref_w13_list = []
        ref_w2_list = []
        ovf_chunks = []
        ovf_offsets = []
        ovf_cursor = 0

        for i in range(regimes):
            w1 = np.zeros((pes.FULL_W13_ROWS, pes.FULL_W13_FP4_COLS), dtype=np.uint8)
            w3 = np.zeros((pes.FULL_W13_ROWS, pes.FULL_W13_FP4_COLS), dtype=np.uint8)
            w2 = np.zeros((pes.FULL_W2_ROWS, pes.FULL_W2_FP4_COLS), dtype=np.uint8)

            if i == 0:
                vals = np.array([119, 120, 121, 122], dtype=np.uint8)
                w1_s = rng.choice(vals, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS))
                w3_s = rng.choice(vals, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS))
                w2_s = rng.choice(vals, size=(pes.FULL_W2_ROWS, pes.FULL_W2_SF_COLS))
            elif i == 1:
                vals = np.array([120, 121, 119, 122, 118, 123, 117, 116], dtype=np.uint8)
                probs = [0.65, 0.34, 0.005, 0.003, 0.0008, 0.0006, 0.0004, 0.0002]
                w1_s = rng.choice(vals, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), p=probs)
                w3_s = rng.choice(vals, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), p=probs)
                w2_s = rng.choice(vals, size=(pes.FULL_W2_ROWS, pes.FULL_W2_SF_COLS), p=probs)
            elif i == 2:
                w1_s = rng.choice(np.array([120, 121, 119, 122], dtype=np.uint8), size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS))
                w3_s = rng.choice(np.array([120, 121, 119, 122], dtype=np.uint8), size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS))
                w2_s = rng.choice(np.array([120, 121, 119, 122], dtype=np.uint8), size=(pes.FULL_W2_ROWS, pes.FULL_W2_SF_COLS))
                w1_s.ravel()[:400] = np.arange(400, dtype=np.uint8)
                w2_s.ravel()[:400] = np.arange(400, dtype=np.uint8)
            else:
                w1_s = rng.integers(0, 256, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), dtype=np.uint8)
                w3_s = rng.integers(0, 256, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), dtype=np.uint8)
                w2_s = rng.integers(0, 256, size=(pes.FULL_W2_ROWS, pes.FULL_W2_SF_COLS), dtype=np.uint8)

            res = pes.build_tp2_record(w1, w1_s, w3, w3_s, w2, w2_s, tp_rank=0)
            pool_cpu[i] = np.frombuffer(res.record_bytes, dtype=np.uint8)

            w13_s_tp0 = np.concatenate((w1_s[: pes.TP2_GATE_ROWS], w3_s[: pes.TP2_GATE_ROWS]), axis=0)
            w2_s_tp0 = np.ascontiguousarray(w2_s[:, : pes.TP2_W2_SF_COLS])
            ref_w13_list.append(torch_to_blocked_sf_atom(torch.from_numpy(w13_s_tp0)))
            ref_w2_list.append(torch_to_blocked_sf_atom(torch.from_numpy(w2_s_tp0)))

            ovf_offsets.append(ovf_cursor)
            if res.w13_overflow_exc.size > 0:
                ovf_chunks.append(res.w13_overflow_exc)
                ovf_cursor += int(res.w13_overflow_exc.size)
            if res.w2_overflow_exc.size > 0:
                ovf_chunks.append(res.w2_overflow_exc)
                ovf_cursor += int(res.w2_overflow_exc.size)

        pool_gpu = torch.from_numpy(pool_cpu).cuda()
        base_ptr = pool_gpu.data_ptr()
        rec_ptrs = torch.tensor([base_ptr + i * pes.RECORD_BYTES for i in range(regimes)], dtype=torch.int64, device="cuda")
        ovf_tbl = torch.from_numpy(np.concatenate(ovf_chunks).view(np.int32)).cuda()
        ovf_off = torch.tensor(ovf_offsets, dtype=torch.int32, device="cuda")

        dst_w13 = torch.empty((regimes, pes.TP2_W13_SF_ELEMS), dtype=torch.uint8, device="cuda")
        dst_w2 = torch.empty((regimes, pes.TP2_W2_SF_ELEMS), dtype=torch.uint8, device="cuda")
        ref_w13 = torch.stack(ref_w13_list).cuda()
        ref_w2 = torch.stack(ref_w2_list).cuda()

        side_stream = torch.cuda.Stream()
        with torch.cuda.stream(side_stream):
            # 1. Separate single-matrix
            dst_w13.fill_(0xAA)
            dst_w2.fill_(0xAA)
            unpacker.unpack_single(rec_ptrs, dst_w13, regimes, is_w2=False, overflow_exc_table=ovf_tbl, overflow_exc_offsets=ovf_off, stream=side_stream)
            unpacker.unpack_single(rec_ptrs, dst_w2, regimes, is_w2=True, overflow_exc_table=ovf_tbl, overflow_exc_offsets=ovf_off, stream=side_stream)
        side_stream.synchronize()
        self.assertTrue(torch.equal(dst_w13, ref_w13), "Separate w13 unpack mismatch vs PyTorch to_blocked")
        self.assertTrue(torch.equal(dst_w2, ref_w2), "Separate w2 unpack mismatch vs PyTorch to_blocked")

        # 2. Fused w13 + w2 (both 16B/thr and vec2 32B/thr)
        for vec2 in (False, True):
            with torch.cuda.stream(side_stream):
                dst_w13.fill_(0x55)
                dst_w2.fill_(0x55)
                unpacker.unpack_w13_w2(
                    rec_ptrs, dst_w13, dst_w2, regimes,
                    overflow_exc_table=ovf_tbl, overflow_exc_offsets=ovf_off, stream=side_stream, vec2=vec2
                )
            side_stream.synchronize()
            self.assertTrue(torch.equal(dst_w13, ref_w13), f"Fused(vec2={vec2}) w13 mismatch")
            self.assertTrue(torch.equal(dst_w2, ref_w2), f"Fused(vec2={vec2}) w2 mismatch")

        # 3. CUDA-Graph-friendly slot-ID indexed with -1 padded slot
        slot_ids = torch.tensor([3, -1, 1, 0], dtype=torch.int32, device="cuda")
        slot_ovf = torch.tensor([ovf_offsets[3], 0, ovf_offsets[1], ovf_offsets[0]], dtype=torch.int32, device="cuda")
        with torch.cuda.stream(side_stream):
            dst_w13.fill_(0x77)
            dst_w2.fill_(0x77)
            unpacker.unpack_slots_w13_w2(
                pool_gpu, slot_ids, dst_w13, dst_w2, regimes,
                overflow_exc_table=ovf_tbl, overflow_exc_offsets=slot_ovf, stream=side_stream
            )
        side_stream.synchronize()
        for out_i, src_i in enumerate((3, -1, 1, 0)):
            if src_i < 0:
                self.assertEqual(int(dst_w13[out_i, 0].item()), 0x77)
                self.assertEqual(int(dst_w2[out_i, 0].item()), 0x77)
            else:
                self.assertTrue(torch.equal(dst_w13[out_i], ref_w13[src_i]))
                self.assertTrue(torch.equal(dst_w2[out_i], ref_w2[src_i]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
