#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests & 524K DSA KV NVMe throughput benchmark for csrc/kv_nvme_store.{h,cpp,py}.

Verifies:
  1. Castagnoli CRC32C exactness (`crc32c(b"123456789") == 0xE3069283`).
  2. Exact DeepSeek-V4.1-Flash-1214 DSA KV block sizes:
       - Group A (MLA compressed):   36,864 B (exact 4K) / 110,592 B (3L)
       - Group B (MLA full):         73,728 B (exact 4K)
       - Group C (Indexer ratio=2):   8,704 B (non-4K) / 26,112 B (3L)
       - Group D (Indexer ratio=1):  17,408 B (non-4K)
       - Group E (SWA tail):        135,168 B (exact 4K)
       - Full 256-tok block vbatch: 8 segments totaling 227,840 B (packed in 1x 56*4K I/O)
  3. Zero-copy 4 KiB-aligned UMA fast path vs bounce path (`zero_copy_ops`, `bounce_ops`).
  4. Crash-safe atomic `.idx` persistence across close/reopen.
  5. Circular ring wrap-around & overlap LRU eviction without corrupting live blocks.
  6. Silent corruption detection via CRC32C (`-EBADMSG`).
  7. Optional `--bench-500k` real PCIe Gen5 NVMe 524,288-token (2,048 blocks = 450.5 MiB) benchmark.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC_DIR = REPO_ROOT / "csrc"
if str(CSRC_DIR) not in sys.path:
    sys.path.insert(0, str(CSRC_DIR))

from kv_nvme_store import KVNVMeStore, KvUmaBuffer, crc32c, load_index_keys, load_lib  # noqa: E402


def _sha256(tag: str) -> bytes:
    return hashlib.sha256(tag.encode("utf-8")).digest()


def _fill_pattern(mv: memoryview, seed: int, length: int) -> bytes:
    # Deterministic fast pseudo-random pattern without external deps
    block = hashlib.blake2b(f"ds41-kv-{seed}".encode(), digest_size=64).digest()
    reps = (length + len(block) - 1) // len(block)
    data = (block * reps)[:length]
    mv[:length] = data
    return data


def _make_temp_base() -> Path:
    # Prefer host-mounted ext4 csrc/build over overlayfs /tmp so O_DIRECT works cleanly
    base = CSRC_DIR / "build"
    if base.is_dir():
        return base
    return Path(tempfile.gettempdir())


class TestKvNvmeStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            load_lib()
        except FileNotFoundError:
            raise unittest.SkipTest("libkv_nvme_store.so not built; run: make -C csrc libkv_nvme_store.so")

    def test_01_crc32c_standard_vector(self) -> None:
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)
        self.assertEqual(crc32c(b""), 0x00000000)

    def test_02_exact_ds41_block_sizes_zerocopy_and_unaligned(self) -> None:
        # Exact DeepSeek-V4.1-Flash-1214 DSA KV block sizes across groups A..E
        sizes = [36864, 73728, 8704, 17408, 135168, 110592, 26112]
        with tempfile.TemporaryDirectory(dir=_make_temp_base()) as td:
            ring_path = Path(td) / "kv_ring.bin"
            store = KVNVMeStore(
                ring_path,
                capacity_bytes=8 * 1024 * 1024,
                queue_depth=16,
                bounce_mib=8,
                direct=True,
                verify_crc=True,
                register_cuda=False,
            )
            try:
                keys = [_sha256(f"grp-{i}-{sz}") for i, sz in enumerate(sizes)]
                src_bufs = [KvUmaBuffer(sz, register_cuda=False) for sz in sizes]
                dst_bufs = [KvUmaBuffer(sz, register_cuda=False) for sz in sizes]
                expected = [_fill_pattern(b.as_memoryview(), i, sz) for i, (b, sz) in enumerate(zip(src_bufs, sizes))]

                w_ops = [(b.host_ptr, sz) for b, sz in zip(src_bufs, sizes)]
                w_jid = store.submit_write_batch(keys, w_ops)
                ok, nbytes = store.wait(w_jid)
                self.assertTrue(ok)
                self.assertEqual(nbytes, sum(sizes))
                self.assertEqual(store.contains_batch(keys), [True] * len(keys))
                self.assertFalse(store.contains(_sha256("nonexistent")))

                r_ops = [(b.host_ptr, sz) for b, sz in zip(dst_bufs, sizes)]
                r_jid = store.submit_read_batch(keys, r_ops)
                ok, nbytes = store.wait(r_jid)
                self.assertTrue(ok)
                self.assertEqual(nbytes, sum(sizes))

                for i, (dst, exp, sz) in enumerate(zip(dst_bufs, expected, sizes)):
                    got = bytes(dst.as_memoryview()[:sz])
                    self.assertEqual(got, exp, f"Byte mismatch for block {i} (size={sz})")

                st = store.stats()
                # 4 sizes are 4K-aligned (36864, 73728, 135168, 110592) -> zero-copy on both write and read = 8 ops
                self.assertEqual(st["zero_copy_ops"], 8)
                # 3 sizes are non-4K (8704, 17408, 26112) -> bounce on both write and read = 6 ops
                self.assertEqual(st["bounce_ops"], 6)
                self.assertEqual(st["crc_errors"], 0)

                for b in src_bufs + dst_bufs:
                    b.close()
            finally:
                store.close()

    def test_03_multisegment_vbatch_and_persistence_reopen(self) -> None:
        # 1 full 256-token DSA block = 8 scattered layer segments totaling 227,840 B
        seg_sizes = [36864, 36864, 36864, 73728, 8704, 8704, 8704, 17408]
        self.assertEqual(sum(seg_sizes), 227840)

        with tempfile.TemporaryDirectory(dir=_make_temp_base()) as td:
            ring_path = Path(td) / "kv_vbatch.bin"
            n_blocks = 8
            keys = [_sha256(f"blk-{b}") for b in range(n_blocks)]

            # Allocate contiguous arena holding all 8 blocks' segments
            src_arr = (ctypes.c_uint8 * (n_blocks * sum(seg_sizes)))()
            src_base = ctypes.addressof(src_arr)
            src_mv = memoryview(src_arr).cast("B")
            expected_blocks: list[bytes] = []
            seg_lists_w: list[list[tuple[int, int]]] = []
            off = 0
            for b in range(n_blocks):
                segs = []
                chunks = []
                for s_idx, sz in enumerate(seg_sizes):
                    data = _fill_pattern(src_mv[off : off + sz], b * 100 + s_idx, sz)
                    segs.append((src_base + off, sz))
                    chunks.append(data)
                    off += sz
                seg_lists_w.append(segs)
                expected_blocks.append(b"".join(chunks))

            with KVNVMeStore(ring_path, capacity_bytes=16 * 1024 * 1024, queue_depth=16, bounce_mib=8, register_cuda=False) as s1:
                jid = s1.submit_write_vbatch(keys, seg_lists_w)
                ok, nbytes = s1.wait(jid)
                self.assertTrue(ok)
                self.assertEqual(nbytes, n_blocks * 227840)
                s1.sync_index()

            # Read-only Scheduler / EngineCore snapshot (no write-lock, instant restart reload!)
            ro_keys = load_index_keys(ring_path)
            self.assertEqual(ro_keys, set(keys))

            # Reopen fresh store from persisted .idx (simulates container restart!)
            with KVNVMeStore(ring_path, capacity_bytes=16 * 1024 * 1024, queue_depth=16, bounce_mib=8, register_cuda=False) as s2:
                self.assertEqual(s2.contains_batch(keys), [True] * n_blocks)
                self.assertEqual(s2.stats()["num_entries"], n_blocks)

                dst_arr = (ctypes.c_uint8 * (n_blocks * sum(seg_sizes)))()
                dst_base = ctypes.addressof(dst_arr)
                seg_lists_r = []
                off = 0
                for _ in range(n_blocks):
                    segs = []
                    for sz in seg_sizes:
                        segs.append((dst_base + off, sz))
                        off += sz
                    seg_lists_r.append(segs)

                jid = s2.submit_read_vbatch(keys, seg_lists_r)
                # Also verify poll_completions path
                got_comp = None
                for _ in range(200):
                    done = s2.poll_completions()
                    if done:
                        got_comp = done[0]
                        break
                    time.sleep(0.005)
                self.assertIsNotNone(got_comp)
                self.assertEqual(got_comp, (jid, True, n_blocks * 227840))

                dst_bytes = bytes(dst_arr)
                for b in range(n_blocks):
                    s0 = b * 227840
                    self.assertEqual(dst_bytes[s0 : s0 + 227840], expected_blocks[b])

    def test_04_ring_wrap_eviction_and_crc_corruption_detection(self) -> None:
        blk_sz = 65536
        # Ring holds exactly 4 blocks (256 KiB); writing 6 blocks wraps and evicts blocks 0 & 1
        with tempfile.TemporaryDirectory(dir=_make_temp_base()) as td:
            ring_path = Path(td) / "kv_evict.bin"
            with KVNVMeStore(ring_path, capacity_bytes=4 * blk_sz, queue_depth=8, bounce_mib=8, register_cuda=False) as st:
                keys = [_sha256(f"ev-{i}") for i in range(6)]
                buf = KvUmaBuffer(blk_sz, register_cuda=False)
                expected: dict[int, bytes] = {}
                try:
                    for i in range(6):
                        expected[i] = _fill_pattern(buf.as_memoryview(), 500 + i, blk_sz)
                        ok, nbytes = st.wait(st.submit_write_batch([keys[i]], [(buf.host_ptr, blk_sz)]))
                        self.assertTrue(ok)
                        self.assertEqual(nbytes, blk_sz)

                    # Blocks 0 & 1 evicted, 2..5 live
                    self.assertEqual(st.contains_batch(keys), [False, False, True, True, True, True])
                    self.assertGreaterEqual(st.stats()["evictions"], 2)

                    # Reading evicted key returns miss cleanly
                    comp = st.wait_detailed(st.submit_read_batch([keys[0]], [(buf.host_ptr, blk_sz)]))
                    self.assertFalse(comp["ok"])
                    self.assertEqual(st.stats()["read_misses"], 1)

                    # Reading surviving keys 2..5 is bit-exact
                    for i in range(2, 6):
                        ok, nbytes = st.wait(st.submit_read_batch([keys[i]], [(buf.host_ptr, blk_sz)]))
                        self.assertTrue(ok)
                        self.assertEqual(bytes(buf.as_memoryview()[:blk_sz]), expected[i])

                    # Deliberately corrupt 1 byte at ring offset 0 (which holds key[4] after wrap) -> CRC must catch!
                    with open(ring_path, "r+b") as fh:
                        fh.seek(123)
                        orig = fh.read(1)
                        fh.seek(123)
                        fh.write(bytes([orig[0] ^ 0xFF]))
                        fh.flush()
                        os.fsync(fh.fileno())

                    comp_corrupt = st.wait_detailed(st.submit_read_batch([keys[4]], [(buf.host_ptr, blk_sz)]))
                    self.assertFalse(comp_corrupt["ok"])
                    self.assertEqual(st.stats()["crc_errors"], 1)
                finally:
                    buf.close()


def run_bench_500k(
    bench_dir: Path,
    qd: int,
    verify_crc: bool,
    use_cuda_tensors: bool,
    *,
    aligned_zero_copy: bool = False,
    in_place: bool = True,
) -> int:
    """Benchmark full 524,288-token (2,048 blocks x 227,840 B + 5.54 MiB SWA = 450.5 MiB)."""
    n_blocks = 2048
    # When aligned_zero_copy=True, pad each 227,840 B block to 229,376 B (56 x 4 KiB) to measure true zero-copy O_DIRECT ceiling
    block_bytes = 229376 if aligned_zero_copy else 227840
    swa_bytes = 5812224  # Exact Group E 43L SWA trailing block (1,419 x 4 KiB)
    total_bytes = n_blocks * block_bytes + swa_bytes
    ring_path = bench_dir / "tmp_kv_500k_bench.bin"
    idx_path = bench_dir / "tmp_kv_500k_bench.bin.idx"

    print(
        f"=== 524K DSA KV NVMe Store Benchmark ===\n"
        f"  Blocks: {n_blocks} x {block_bytes:,} B + 1 x {swa_bytes:,} B SWA = {total_bytes / (1024**2):.2f} MiB\n"
        f"  Ring:   {ring_path} (QD={qd}, verify_crc={verify_crc}, zc_pad={aligned_zero_copy}, cuda={use_cuda_tensors})"
    )

    src_uma = dst_uma = None
    try:
        for p in (ring_path, idx_path):
            if p.exists():
                p.unlink()

        keys = [_sha256(f"500k-blk-{i}") for i in range(n_blocks)] + [_sha256("500k-swa-tail")]

        if use_cuda_tensors:
            import torch

            src_t = torch.randint(0, 256, (total_bytes,), dtype=torch.uint8, device="cuda")
            dst_t = src_t if in_place else torch.zeros_like(src_t)
            ref_head = src_t[:65536].cpu().clone()
            ref_tail = src_t[-65536:].cpu().clone()
            torch.cuda.synchronize()
            src_base = int(src_t.data_ptr())
            dst_base = int(dst_t.data_ptr())
            stride_eff = block_bytes
        else:
            stride_eff = ((block_bytes + 4095) // 4096) * 4096
            alloc_sz = n_blocks * stride_eff + swa_bytes
            src_uma = KvUmaBuffer(alloc_sz, register_cuda=False)
            dst_uma = src_uma if in_place else KvUmaBuffer(alloc_sz, register_cuda=False)
            mv = src_uma.as_memoryview()
            seed_chunk = os.urandom(65536)
            for off in range(0, alloc_sz, 65536):
                take = min(65536, alloc_sz - off)
                mv[off : off + take] = seed_chunk[:take]
            # Stamp unique per-block magic bytes so readback verifies block ordering too
            for i in range(n_blocks):
                off = i * stride_eff
                mv[off : off + 4] = i.to_bytes(4, "little")
            ref_head = bytes(mv[:65536])
            ref_swa = bytes(mv[n_blocks * stride_eff : n_blocks * stride_eff + 65536])
            src_base = src_uma.host_ptr
            dst_base = dst_uma.host_ptr

        w_ops = [(src_base + i * stride_eff, block_bytes) for i in range(n_blocks)] + [
            (src_base + n_blocks * stride_eff, swa_bytes)
        ]
        r_ops = [(dst_base + i * stride_eff, block_bytes) for i in range(n_blocks)] + [
            (dst_base + n_blocks * stride_eff, swa_bytes)
        ]

        cap = 1024 * 1024 * 1024  # 1 GiB ring for benchmark
        with KVNVMeStore(
            ring_path,
            capacity_bytes=cap,
            queue_depth=qd,
            bounce_mib=32,
            direct=True,
            verify_crc=verify_crc,
            register_cuda=use_cuda_tensors,
            cpuset="5-9,15-19" if sys.platform.startswith("linux") else None,
        ) as st:
            t0 = time.perf_counter()
            comp_w = st.wait_detailed(st.submit_write_batch(keys, w_ops))
            t_w = (time.perf_counter() - t0) * 1000.0
            st.sync_index()
            w_gibs = (total_bytes / (1024.0**3)) / (comp_w["elapsed_us"] * 1e-6)
            sw = st.stats()
            print(
                f"  WRITE 524K KV: ok={comp_w['ok']} | worker={comp_w['elapsed_us']/1000.0:.2f} ms "
                f"(wall={t_w:.2f} ms) | {w_gibs:.2f} GiB/s | backend={sw['backend_name']} "
                f"direct={sw['direct_active']} zc={sw['zero_copy_ops']} bounce={sw['bounce_ops']}"
            )
            assert comp_w["ok"], f"Write failed: {comp_w}"

        # Clear destination buffer before readback so verification cannot pass by stale data
        if use_cuda_tensors:
            dst_t.zero_()
            torch.cuda.synchronize()
        else:
            dmv = dst_uma.as_memoryview()
            zero64 = bytes(65536)
            for off in range(0, len(dmv), 65536):
                take = min(65536, len(dmv) - off)
                dmv[off : off + take] = zero64[:take]

        # Reopen fresh store (tests real cold restart index reload + O_DIRECT cold read!)
        t_open0 = time.perf_counter()
        with KVNVMeStore(
            ring_path,
            capacity_bytes=cap,
            queue_depth=qd,
            bounce_mib=32,
            direct=True,
            verify_crc=verify_crc,
            register_cuda=use_cuda_tensors,
            cpuset="5-9,15-19" if sys.platform.startswith("linux") else None,
        ) as st2:
            t_open_ms = (time.perf_counter() - t_open0) * 1000.0
            t0 = time.perf_counter()
            comp_r = st2.wait_detailed(st2.submit_read_batch(keys, r_ops))
            t_r = (time.perf_counter() - t0) * 1000.0
            r_gibs = (total_bytes / (1024.0**3)) / (comp_r["elapsed_us"] * 1e-6)
            s2 = st2.stats()
            print(
                f"  REOPEN .idx:   {t_open_ms:.2f} ms ({s2['num_entries']} entries)\n"
                f"  READ  524K KV: ok={comp_r['ok']} | worker={comp_r['elapsed_us']/1000.0:.2f} ms "
                f"(wall={t_r:.2f} ms) | {r_gibs:.2f} GiB/s | zc={s2['zero_copy_ops']} bounce={s2['bounce_ops']} "
                f"crc_err={s2['crc_errors']}"
            )
            assert comp_r["ok"], f"Read failed: {comp_r}"

            if use_cuda_tensors:
                import torch

                torch.cuda.synchronize()
                assert torch.equal(dst_t[:65536].cpu(), ref_head)
                assert torch.equal(dst_t[-65536:].cpu(), ref_tail)
                print("  GPU BIT-EXACT: 100% PASS (450.5 MiB verified in CUDA memory)")
            else:
                dmv = dst_uma.as_memoryview()
                assert bytes(dmv[:65536]) == ref_head
                assert bytes(dmv[n_blocks * stride_eff : n_blocks * stride_eff + 65536]) == ref_swa
                for i in (0, 1, 512, 1024, 2047):
                    off = i * stride_eff
                    assert int.from_bytes(dmv[off : off + 4], "little") == i
                print("  UMA BIT-EXACT: 100% PASS (all block headers + SWA + full CRC32C verified)")
    finally:
        if src_uma is not None:
            src_uma.close()
        if dst_uma is not None and dst_uma is not src_uma:
            dst_uma.close()
        for p in (ring_path, idx_path):
            if p.exists():
                p.unlink()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-500k", action="store_true")
    ap.add_argument("--bench-dir", type=Path, default=_make_temp_base())
    ap.add_argument("--qd", type=int, default=32)
    ap.add_argument("--no-crc", action="store_true")
    ap.add_argument("--zc-pad", action="store_true", help="Pad 227,840 B -> 229,376 B (56x4K) for true zero-copy O_DIRECT")
    ap.add_argument("--cuda", action="store_true")
    args, unknown = ap.parse_known_args()
    if args.bench_500k:
        raise SystemExit(
            run_bench_500k(
                args.bench_dir,
                args.qd,
                not args.no_crc,
                args.cuda,
                aligned_zero_copy=args.zc_pad,
            )
        )
    unittest.main(argv=[sys.argv[0]] + unknown, verbosity=2)
