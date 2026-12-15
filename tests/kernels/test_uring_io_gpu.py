"""
Integration test for `csrc/uring_expert_io.cpp` + Python ctypes bindings (`csrc/uring_expert_io.py`).

Tests:
  1. `UringExpertReader` O_DIRECT + io_uring batch record reads into `UmaDirectBuffer`.
  2. `LayerStreamRing` double-buffered Layer-(L+1) async streaming with Grace big-core pinning.
  3. `EngramBatchReader` both `preadv2(RWF_NOWAIT)` (cold -> fallback, warm -> hit) and `O_DIRECT` unaligned `io_uring`.
  4. End-to-end integration: `pack_expert_store.py` -> `UringExpertReader` into CUDA-registered UMA ->
     `E8M0LutUnpacker` GPU unpack directly on UMA `device_ptr` (ZERO cudaMemcpy!).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "csrc"))

import pack_expert_store as pes  # noqa: E402


class TestUringExpertIO(unittest.TestCase):
    def test_uring_reader_ring_and_engram(self) -> None:
        from uring_expert_io import EngramBatchReader, LayerStreamRing, UmaDirectBuffer, UringExpertReader

        is_linux = sys.platform.startswith("linux")
        use_direct = is_linux
        has_cuda = False
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except ImportError:
            pass

        rng = np.random.default_rng(777)
        num_recs = 4
        rec_bytes = 65_536  # 64 KiB records for fast unit test
        data_off = 4096

        # Use a temp dir on the repo filesystem (ext4/nvme on Spark, avoiding Docker overlayfs
        # which lacks O_DIRECT / RWF_NOWAIT support in /tmp).
        tmp_parent = REPO_ROOT / "csrc" / "build"
        tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_parent) as td:
            fpath = Path(td) / "test_io.bin"
            payload = rng.integers(0, 256, size=(num_recs, rec_bytes), dtype=np.uint8)
            with open(fpath, "wb") as f:
                f.write(b"\x00" * data_off)
                f.write(payload.tobytes())
                f.flush()
                os.fsync(f.fileno())

            # 1. Batch record read
            with UmaDirectBuffer(num_recs * rec_bytes, register_cuda=has_cuda) as buf:
                dst_ptrs = [buf.host_ptr + i * rec_bytes for i in range(num_recs)]
                order = [3, 1, 0, 2]
                with UringExpertReader(fpath, qd=4, direct=use_direct) as rdr:
                    st = rdr.read_records(data_off, rec_bytes, order, dst_ptrs)
                self.assertEqual(st.bytes_read, num_recs * rec_bytes)
                got = buf.as_numpy(num_recs * rec_bytes).reshape(num_recs, rec_bytes)
                for i, rid in enumerate(order):
                    np.testing.assert_array_equal(got[i], payload[rid])

            # 2. Layer-(L+1) double-buffered streaming ring
            cpuset = "5-9,15-19" if (is_linux and (os.cpu_count() or 0) >= 20) else None
            with LayerStreamRing(
                fpath, max_bytes_per_slot=2 * rec_bytes, qd=4, direct=use_direct, register_cuda=has_cuda, cpuset=cpuset
            ) as ring:
                ring.submit_extent(0, data_off, 2 * rec_bytes, chunk_bytes=rec_bytes)
                ring.submit_extent(1, data_off + 2 * rec_bytes, 2 * rec_bytes, chunk_bytes=rec_bytes)
                st0 = ring.wait(0)
                st1 = ring.wait(1)
                self.assertEqual(st0.bytes_read, 2 * rec_bytes)
                self.assertEqual(st1.bytes_read, 2 * rec_bytes)
                np.testing.assert_array_equal(ring.slot_as_numpy(0, 2 * rec_bytes), payload[:2].reshape(-1))
                np.testing.assert_array_equal(ring.slot_as_numpy(1, 2 * rec_bytes), payload[2:].reshape(-1))

            # 3. Engram unaligned batch lookup (O_DIRECT auto-bounce + preadv2 RWF_NOWAIT)
            offs = [data_off + 123, data_off + rec_bytes + 4099, data_off + 2 * rec_bytes + 77]
            lens = [12_672, 8_192, 5_000]
            out_bufs = [np.empty(l, dtype=np.uint8) for l in lens]
            ptrs = [b.ctypes.data for b in out_bufs]
            raw_flat = payload.reshape(-1)

            with EngramBatchReader(fpath, qd=8, direct=use_direct) as erdr:
                st_dir = erdr.read_uring_batch(offs, ptrs, lens)
            self.assertEqual(st_dir.bytes_read, sum(lens))
            for o, l, b in zip(offs, lens, out_bufs):
                np.testing.assert_array_equal(b, raw_flat[o - data_off : o - data_off + l])

            with EngramBatchReader(fpath, qd=8, direct=False) as erdr:
                erdr.read_nowait_batch(offs, ptrs, lens)
                st_warm = erdr.read_nowait_batch(offs, ptrs, lens)
            if is_linux:
                self.assertEqual(st_warm.nowait_hits, len(offs))
            for o, l, b in zip(offs, lens, out_bufs):
                np.testing.assert_array_equal(b, raw_flat[o - data_off : o - data_off + l])

    def test_end_to_end_pack_to_uma_direct_to_gpu_unpack(self) -> None:
        """Full zero-copy chain: DS41EPK2 file -> O_DIRECT io_uring into GB10 UMA -> GPU E8M0 unpack!"""
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from e8m0_lut_unpack import E8M0LutUnpacker
        from uring_expert_io import UmaDirectBuffer, UringExpertReader

        rng = np.random.default_rng(1214)
        w1 = rng.integers(0, 256, size=(pes.FULL_W13_ROWS, pes.FULL_W13_FP4_COLS), dtype=np.uint8)
        w3 = rng.integers(0, 256, size=(pes.FULL_W13_ROWS, pes.FULL_W13_FP4_COLS), dtype=np.uint8)
        w2 = rng.integers(0, 256, size=(pes.FULL_W2_ROWS, pes.FULL_W2_FP4_COLS), dtype=np.uint8)
        vals = np.array([120, 121, 119, 122, 118, 123], dtype=np.uint8)
        probs = [0.65, 0.34, 0.005, 0.003, 0.001, 0.001]
        w1_s = rng.choice(vals, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), p=probs)
        w3_s = rng.choice(vals, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), p=probs)
        w2_s = rng.choice(vals, size=(pes.FULL_W2_ROWS, pes.FULL_W2_SF_COLS), p=probs)

        rec = pes.build_tp2_record(w1, w1_s, w3, w3_s, w2, w2_s, tp_rank=0)
        ref_w13 = pes.to_blocked_sf_atom(np.concatenate((w1_s[: pes.TP2_GATE_ROWS], w3_s[: pes.TP2_GATE_ROWS]), axis=0))
        ref_w2 = pes.to_blocked_sf_atom(np.ascontiguousarray(w2_s[:, : pes.TP2_W2_SF_COLS]))

        tmp_parent = REPO_ROOT / "csrc" / "build"
        tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_parent) as td:
            pfile = Path(td) / "single_record.bin"
            with open(pfile, "wb") as f:
                f.write(b"\x00" * pes.DATA_OFFSET)
                f.write(rec.record_bytes)
                f.flush()
                os.fsync(f.fileno())

            # Read directly from NVMe with O_DIRECT + io_uring straight into CUDA-registered GB10 UMA!
            with UmaDirectBuffer(pes.RECORD_BYTES, register_cuda=True) as uma:
                with UringExpertReader(pfile, qd=4, direct=True) as rdr:
                    st = rdr.read_records(pes.DATA_OFFSET, pes.RECORD_BYTES, [0], [uma.host_ptr])
                self.assertEqual(st.bytes_read, pes.RECORD_BYTES)
                self.assertTrue(uma.cuda_registered and uma.device_ptr != 0)

                # Launch sm_121a unpack kernel directly on `uma.device_ptr` with ZERO cudaMemcpy!
                rec_ptrs = torch.tensor([uma.device_ptr], dtype=torch.int64, device="cuda")
                dst_w13 = torch.empty((1, pes.TP2_W13_SF_ELEMS), dtype=torch.uint8, device="cuda")
                dst_w2 = torch.empty((1, pes.TP2_W2_SF_ELEMS), dtype=torch.uint8, device="cuda")

                unpacker = E8M0LutUnpacker()
                unpacker.unpack_w13_w2(rec_ptrs, dst_w13, dst_w2, 1)
                torch.cuda.synchronize()

                np.testing.assert_array_equal(dst_w13[0].cpu().numpy(), ref_w13)
                np.testing.assert_array_equal(dst_w2[0].cpu().numpy(), ref_w2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
