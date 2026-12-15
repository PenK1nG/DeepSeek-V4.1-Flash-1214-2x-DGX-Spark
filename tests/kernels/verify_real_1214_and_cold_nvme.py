#!/usr/bin/env python3
"""
End-to-end GB10 verification & microbenchmark script for DeepSeek-V4.1-Flash-1214 kernels:
  1. Packs real downloaded 1214 expert shards (`--single-shard-test --verify-roundtrip`) and
     verifies 100% bit-exact zero-copy `DS41EPK2 -> O_DIRECT io_uring -> GB10 UMA -> sm_121a unpack`.
  2. Verifies optional PyTorch C++/CUDA extension (`ds41_e8m0_kernels`) parity against `to_blocked`.
  3. Benchmarks `O_DIRECT` `io_uring` QD=1..16 (8.57 MiB cold experts) & 16 KiB QD=16 (Engram IOPS)
     into CUDA-registered GB10 UMA on a large cold read-only file (zero SLC write-cache bias!).
  4. Benchmarks `e8m0_lut_unpack.cu` on pure `cudaMalloc` GPU pool (cold-L2 and warm-L2) for E_act=6,48,192,384.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "csrc"))

import pack_expert_store as pes  # noqa: E402
from e8m0_lut_unpack import E8M0LutUnpacker  # noqa: E402
from uring_expert_io import EngramBatchReader, UmaDirectBuffer, UringExpertReader  # noqa: E402


def read_meminfo_mib() -> dict[str, float]:
    out = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if parts[0] in ("MemAvailable:", "Cached:", "Dirty:"):
                out[parts[0][:-1]] = int(parts[1]) / 1024.0
    return out


def verify_real_1214_shards(model_dir: Path, work_dir: Path, max_experts: int | None) -> None:
    print("\n======================================================================")
    print("A. Real DeepSeek-V4.1-Flash-1214 Shard Pack + Zero-Copy GPU Verify")
    print("======================================================================")
    out_dir = work_dir / "tmp_real_1214_pack"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    mem_before = read_meminfo_mib()
    summary = pes.pack_expert_store(
        model_dir=model_dir,
        output_dir=out_dir,
        ranks=(0, 1),
        single_shard_test=True,
        max_experts_per_layer=max_experts,
        verify_roundtrip=True,
        flush_every=32,
        evict_cache=True,
        quiet=False,
    )
    mem_after = read_meminfo_mib()
    print(
        f"Page-cache check (POSIX_FADV_DONTNEED): "
        f"Cached {mem_before.get('Cached', 0):.0f} -> {mem_after.get('Cached', 0):.0f} MiB, "
        f"MemAvailable {mem_before.get('MemAvailable', 0):.0f} -> {mem_after.get('MemAvailable', 0):.0f} MiB"
    )

    try:
        for rank in (0, 1):
            pack_path = out_dir / f"expert_pack_rank{rank}.bin"
            with pes.DS41EPK2Reader(pack_path) as rdr:
                present = [
                    (L, E, rdr.get_entry(L, E)[0])
                    for L in range(pes.NUM_LAYERS)
                    for E in range(pes.experts_in_layer(L))
                    if rdr.get_entry(L, E)[1] & pes.FLAG_IS_PRESENT
                ]
                assert len(present) == summary["records_packed"]
                sample = present[: min(16, len(present))]
                phys_ids = [p for _, _, p in sample]

                # Load overflow exception table onto GPU if any real experts overflowed inline 1,264 cap
                ovf_tbl_gpu = None
                ovf_off_gpu = None
                if rdr.overflow_exc_off > 0 and rdr.overflow_exc_cnt > 0:
                    raw_ovf = os.pread(rdr.fd, rdr.overflow_exc_cnt * 4, rdr.overflow_exc_off)
                    ovf_np = np.frombuffer(raw_ovf, dtype="<u4").view(np.int32).copy()
                    ovf_tbl_gpu = torch.from_numpy(ovf_np).cuda()
                    ovf_off_gpu = torch.tensor(
                        [rdr.get_entry(L, E)[2] for L, E, _ in sample], dtype=torch.int32, device="cuda"
                    )

                with UmaDirectBuffer(len(sample) * pes.RECORD_BYTES, register_cuda=True) as uma:
                    dsts = [uma.host_ptr + i * pes.RECORD_BYTES for i in range(len(sample))]
                    with UringExpertReader(pack_path, qd=4, direct=True) as ur:
                        st = ur.read_records(rdr.data_offset, rdr.record_bytes, phys_ids, dsts)
                    print(
                        f"  Rank {rank}: O_DIRECT read {len(sample)} real 1214 experts "
                        f"({st.bytes_read / 1e6:.1f} MB) -> UMA in {st.elapsed_us / 1000:.2f} ms "
                        f"({st.bandwidth_gibs:.2f} GiB/s, host==dev: {uma.host_ptr == uma.device_ptr})"
                    )
                    rec_ptrs = torch.tensor(
                        [uma.device_ptr + i * pes.RECORD_BYTES for i in range(len(sample))],
                        dtype=torch.int64,
                        device="cuda",
                    )
                    dst_w13 = torch.empty((len(sample), pes.TP2_W13_SF_ELEMS), dtype=torch.uint8, device="cuda")
                    dst_w2 = torch.empty((len(sample), pes.TP2_W2_SF_ELEMS), dtype=torch.uint8, device="cuda")
                    unpacker = E8M0LutUnpacker()
                    unpacker.unpack_w13_w2(
                        rec_ptrs,
                        dst_w13,
                        dst_w2,
                        len(sample),
                        overflow_exc_table=ovf_tbl_gpu,
                        overflow_exc_offsets=ovf_off_gpu,
                    )
                    torch.cuda.synchronize()

                    for i, (L, E, _) in enumerate(sample):
                        ref = rdr.unpack_record_arrays(L, E)
                        assert np.array_equal(dst_w13[i].cpu().numpy(), ref["w13_sf_atom"]), f"r{rank} L{L}.E{E} w13!"
                        assert np.array_equal(dst_w2[i].cpu().numpy(), ref["w2_sf_atom"]), f"r{rank} L{L}.E{E} w2!"
                    print(f"  [PASS] Rank {rank}: 100.000% bit-exact GPU zero-copy unpack on {len(sample)} real 1214 experts!")

        # Quick diagnostic: compare shared w13 LUT vs separate w1/w3 LUTs on first 8 real MTP experts
        s44 = model_dir / "model-00044-of-00048.safetensors"
        if s44.exists():
            sr = pes.SafetensorsShardReader(s44)
            print("  Real mtp.0 w13 vs separate (w1, w3) Mode-2 exception diagnostic (first 8 experts, rank 0):")
            for e in range(8):
                w1 = sr.read_tensor_u8(f"mtp.0.ffn.experts.{e}.w1.scale", ("F8_E8M0",), (2304, 160))[:1152]
                w3 = sr.read_tensor_u8(f"mtp.0.ffn.experts.{e}.w3.scale", ("F8_E8M0",), (2304, 160))[:1152]
                w2 = sr.read_tensor_u8(f"mtp.0.ffn.experts.{e}.w2.scale", ("F8_E8M0",), (5120, 72))[:, :36]
                e13 = pes.pack_e8m0_mode2_sfatom(np.concatenate([w1, w3], axis=0))[2].size
                e1 = pes.pack_e8m0_mode2_sfatom(w1)[2].size
                e3 = pes.pack_e8m0_mode2_sfatom(w3)[2].size
                e2 = pes.pack_e8m0_mode2_sfatom(w2)[2].size
                print(f"    mtp.0.E{e}: shared_w13_exc={e13:6d} | sep_w1={e1:5d} + sep_w3={e3:5d} (sum={e1+e3:6d}) | w2={e2:4d}")
            sr.close()
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def verify_torch_extension(csrc_dir: Path) -> None:
    print("\n======================================================================")
    print("B. PyTorch C++/CUDA Extension (`ds41_e8m0_kernels`) Build & Smoke Test")
    print("======================================================================")
    cmd = [sys.executable, "setup.py", "build_ext", "--inplace"]
    subprocess.run(cmd, cwd=str(csrc_dir), check=True)
    import ds41_e8m0_kernels  # type: ignore

    rng = np.random.default_rng(99)
    w1 = np.zeros((pes.FULL_W13_ROWS, pes.FULL_W13_FP4_COLS), dtype=np.uint8)
    w3 = np.zeros((pes.FULL_W13_ROWS, pes.FULL_W13_FP4_COLS), dtype=np.uint8)
    w2 = np.zeros((pes.FULL_W2_ROWS, pes.FULL_W2_FP4_COLS), dtype=np.uint8)
    vals = np.array([120, 121, 119, 122, 118, 123], dtype=np.uint8)
    probs = [0.65, 0.34, 0.005, 0.003, 0.001, 0.001]
    w1_s = rng.choice(vals, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), p=probs)
    w3_s = rng.choice(vals, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), p=probs)
    w2_s = rng.choice(vals, size=(pes.FULL_W2_ROWS, pes.FULL_W2_SF_COLS), p=probs)

    rec = pes.build_tp2_record(w1, w1_s, w3, w3_s, w2, w2_s, tp_rank=0)
    pool = torch.from_numpy(np.frombuffer(rec.record_bytes, dtype=np.uint8).copy()).unsqueeze(0).cuda()
    ptrs = torch.tensor([pool.data_ptr()], dtype=torch.int64, device="cuda")
    slots = torch.tensor([0], dtype=torch.int32, device="cuda")
    dst_w13 = torch.empty((1, pes.TP2_W13_SF_ELEMS), dtype=torch.uint8, device="cuda")
    dst_w2 = torch.empty((1, pes.TP2_W2_SF_ELEMS), dtype=torch.uint8, device="cuda")

    ds41_e8m0_kernels.unpack_e8m0_mode2_w13_w2(ptrs, dst_w13, dst_w2)
    torch.cuda.synchronize()
    ref13 = pes.to_blocked_sf_atom(np.concatenate((w1_s[: pes.TP2_GATE_ROWS], w3_s[: pes.TP2_GATE_ROWS]), axis=0))
    ref2 = pes.to_blocked_sf_atom(np.ascontiguousarray(w2_s[:, : pes.TP2_W2_SF_COLS]))
    assert np.array_equal(dst_w13[0].cpu().numpy(), ref13)
    assert np.array_equal(dst_w2[0].cpu().numpy(), ref2)

    dst_w13.zero_()
    dst_w2.zero_()
    ds41_e8m0_kernels.unpack_e8m0_mode2_slots_w13_w2(pool, pes.RECORD_BYTES, slots, dst_w13, dst_w2)
    torch.cuda.synchronize()
    assert np.array_equal(dst_w13[0].cpu().numpy(), ref13)
    assert np.array_equal(dst_w2[0].cpu().numpy(), ref2)
    print("  [PASS] PyTorch pybind11 CUDAExtension `ds41_e8m0_kernels` built and verified 100% bit-exact!")


def bench_cold_nand_file(cold_file: Path) -> None:
    print("\n======================================================================")
    print(f"C. Cold-NAND Steady-State O_DIRECT io_uring -> GB10 UMA Benchmark")
    print(f"   Read-only file: {cold_file} ({cold_file.stat().st_size / 1073741824:.2f} GiB)")
    print("======================================================================")
    fsize = cold_file.stat().st_size
    rec_bytes = pes.RECORD_BYTES  # 8,990,720 B
    max_recs = fsize // rec_bytes
    batch_n = min(128, max_recs)
    rng = np.random.default_rng(2026)

    with UmaDirectBuffer(batch_n * rec_bytes, register_cuda=True) as uma:
        dsts = [uma.host_ptr + i * rec_bytes for i in range(batch_n)]
        print(f"Random {batch_n} x 8.57 MiB ({batch_n * rec_bytes / 1048576:.1f} MiB) across {fsize / 1073741824:.1f} GiB cold file:")
        print(f"{'QD':<6s} | {'Time (ms)':>10s} | {'BW (GiB/s)':>10s} | {'BW (GB/s)':>10s}")
        print("-" * 46)
        for qd in (1, 2, 4, 8, 16):
            # Distinct random record positions per QD across the full cold file!
            ids = rng.choice(max_recs, size=batch_n, replace=False).tolist()
            with UringExpertReader(cold_file, qd=qd, direct=True, cpuset="5-9,15-19") as rdr:
                st = rdr.read_records(0, rec_bytes, ids, dsts)
            bw_gbs = (st.bytes_read / 1e9) / (st.elapsed_us * 1e-6)
            print(f"QD={qd:<3d} | {st.elapsed_us / 1000:10.2f} | {st.bandwidth_gibs:10.2f} | {bw_gbs:10.2f}")

    # Cold-NAND random 16 KiB Engram IOPS (QD=16 and QD=32, 1024 ops across full cold file)
    n_ops = 1024
    blk = 16384
    max_blks = fsize // blk
    with UmaDirectBuffer(n_ops * blk, register_cuda=False) as ebuf:
        ptrs = [ebuf.host_ptr + i * blk for i in range(n_ops)]
        lens = [blk] * n_ops
        for qd in (16, 32):
            offs = [int(x) * blk for x in rng.choice(max_blks, size=n_ops, replace=False)]
            with EngramBatchReader(cold_file, qd=qd, direct=True) as erdr:
                st = erdr.read_uring_batch(offs, ptrs, lens)
            iops = n_ops / (st.elapsed_us * 1e-6)
            mbs = (st.bytes_read / 1e6) / (st.elapsed_us * 1e-6)
            print(f"Cold-NAND 16 KiB random O_DIRECT QD={qd:<2d} ({n_ops} ops): {st.elapsed_us/1000:.2f} ms -> {iops:,.0f} IOPS ({mbs:.1f} MB/s)")


def bench_cuda_malloc_pool() -> None:
    print("\n======================================================================")
    print("D. E8M0 Unpack Latency on Native cudaMalloc Pool (Cold-L2 vs Warm-L2)")
    print("======================================================================")
    import ds41_e8m0_kernels  # type: ignore

    max_e = 384
    pool = torch.zeros((max_e, pes.RECORD_BYTES), dtype=torch.uint8, device="cuda")
    # Populate realistic footers
    footers = torch.zeros((max_e, 64), dtype=torch.uint8)
    for i in range(max_e):
        fbytes = pes.FOOTER_STRUCT.pack(0x7A797877, 0x7B7A7978, 16, 8, 2, b"\x00\x00\x00", 0, 0, 0, b"\x00" * 36)
        footers[i] = torch.frombuffer(bytearray(fbytes), dtype=torch.uint8)
    pool[:, pes.OFF_FOOTER : pes.OFF_FOOTER + 64].copy_(footers.cuda())
    slots = torch.arange(max_e, dtype=torch.int32, device="cuda")
    dst_w13 = torch.empty((max_e, pes.TP2_W13_SF_ELEMS), dtype=torch.uint8, device="cuda")
    dst_w2 = torch.empty((max_e, pes.TP2_W2_SF_ELEMS), dtype=torch.uint8, device="cuda")
    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    stream = torch.cuda.Stream()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    print(f"{'E_act':<10s} | {'Cold-L2 (us)':>12s} | {'Cold GB/s':>10s} | {'Warm-L2 (us)':>12s} | {'Warm GB/s':>10s}")
    print("-" * 66)
    for e_act, tag in ((6, "c=1"), (48, "c=8"), (192, "c=32"), (384, "c=64")):
        sl = slots[:e_act]
        traffic = e_act * (pes.TP2_W13_SF_ELEMS + pes.TP2_W2_SF_ELEMS) * 1.25
        with torch.cuda.stream(stream):
            for _ in range(10):
                ds41_e8m0_kernels.unpack_e8m0_mode2_slots_w13_w2(pool, pes.RECORD_BYTES, sl, dst_w13, dst_w2)
        stream.synchronize()

        def measure(flush: bool) -> float:
            ts = []
            with torch.cuda.stream(stream):
                for k in range(50):
                    if flush:
                        l2_flush.fill_(k & 0xFF)
                    ev0.record(stream)
                    ds41_e8m0_kernels.unpack_e8m0_mode2_slots_w13_w2(pool, pes.RECORD_BYTES, sl, dst_w13, dst_w2)
                    ev1.record(stream)
                    ev1.synchronize()
                    ts.append(ev0.elapsed_time(ev1) * 1000.0)
            ts.sort()
            return ts[len(ts) // 2]

        t_cold = measure(True)
        t_warm = measure(False)
        print(
            f"{e_act:3d} ({tag:4s}) | {t_cold:12.1f} | {(traffic/1e9)/(t_cold*1e-6):10.1f} | "
            f"{t_warm:12.1f} | {(traffic/1e9)/(t_warm*1e-6):10.1f}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path("/models/1214"))
    ap.add_argument("--work-dir", type=Path, default=Path("/work"))
    ap.add_argument("--cold-file", type=Path, default=None)
    ap.add_argument("--max-experts", type=int, default=None)
    args = ap.parse_args()

    verify_real_1214_shards(args.model_dir, args.work_dir, args.max_experts)
    verify_torch_extension(args.work_dir / "csrc")
    if args.cold_file is not None and args.cold_file.exists():
        bench_cold_nand_file(args.cold_file)
    bench_cuda_malloc_pool()
    print("\nALL END-TO-END REAL-1214, TORCH-EXT, AND COLD-NAND BENCHMARKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
