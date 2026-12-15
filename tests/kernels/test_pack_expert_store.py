"""
Comprehensive offline/CPU unit tests for `tools/pack_expert_store.py` (`DS41EPK2` v2).

Tests:
  1. 128x4 SfAtom closed-form scalar index vs vectorized `to_blocked_sf_atom` (+ PyTorch parity if installed).
  2. Mode-2 2-bit LUT round-trip across 0-exception, realistic 10-exponent inline-exception, and
     adversarial 256-value overflow-exception (>1,264) regimes.
  3. End-to-end synthetic DeepSeek-V4.1-Flash-1214 checkpoint packing:
       - Strict `model.safetensors.index.json` resolution (including Gotcha #1: vision tensors
         interleaved inside layer shards AND an expert whose tensors span two shards!)
       - TP=2 rank 0 & rank 1 exact weight + scale slicing (`w13` gate+up and `w2` row-split)
       - Constant 4 KiB-aligned 8,990,720 B record layout & header/index/footer byte offsets
       - `--hot-order <json>` `(layer, cold_rank)` single-extent physical layout verification
       - `--single-shard-test` partial-checkpoint mode (gracefully ignores missing shards & `.part` files)
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import pack_expert_store as pes  # noqa: E402


def write_synthetic_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a standard safetensors file using raw binary framing (zero external deps)."""
    header = {}
    chunks = []
    offset = 0
    for name, (dtype_str, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def sf_atom_index_scalar(m: int, k_sf: int, k_sf_cols: int) -> int:
    nc = pes.ceil_div(k_sf_cols, 4)
    tile_id = (m // 128) * nc + (k_sf // 4)
    r = m & 127
    atom_off = (r & 31) * 16 + (r >> 5) * 4 + (k_sf & 3)
    return tile_id * 512 + atom_off


class TestPackExpertStore(unittest.TestCase):
    def test_sf_atom_layout_exact(self) -> None:
        rng = np.random.default_rng(1214)
        for rows, cols in ((pes.TP2_W13_ROWS, pes.TP2_W13_SF_COLS), (pes.TP2_W2_ROWS, pes.TP2_W2_SF_COLS)):
            raw = rng.integers(0, 256, size=(rows, cols), dtype=np.uint8)
            swizzled = pes.to_blocked_sf_atom(raw)
            self.assertEqual(swizzled.size, rows * cols)
            ms = rng.integers(0, rows, size=2000)
            ks = rng.integers(0, cols, size=2000)
            for m, k in zip(ms, ks):
                self.assertEqual(int(swizzled[sf_atom_index_scalar(int(m), int(k), cols)]), int(raw[m, k]))

        # Optional PyTorch `to_blocked` cross-check when torch is installed
        try:
            import torch  # type: ignore

            raw = rng.integers(0, 256, size=(pes.TP2_W13_ROWS, pes.TP2_W13_SF_COLS), dtype=np.uint8)
            t = torch.from_numpy(raw)
            nr, nc = pes.TP2_W13_ROWS // 128, pes.TP2_W13_SF_COLS // 4
            pt_blocked = (
                t.view(nr, 128, nc, 4)
                .permute(0, 2, 1, 3)
                .reshape(-1, 4, 32, 4)
                .transpose(1, 2)
                .reshape(-1, 32, 16)
                .contiguous()
                .view(-1)
                .numpy()
            )
            np.testing.assert_array_equal(pes.to_blocked_sf_atom(raw), pt_blocked)
        except ImportError:
            pass

    def test_mode2_lut_regimes(self) -> None:
        rng = np.random.default_rng(2026)

        # Regime 1: <= 4 unique exponents -> 0 exceptions
        sf_4 = rng.choice(np.array([119, 120, 121, 122], dtype=np.uint8), size=(2304, 160))
        p, lut, exc = pes.pack_e8m0_mode2_sfatom(sf_4)
        self.assertEqual(exc.size, 0)
        self.assertEqual(p.nbytes, pes.SIZE_W13_SF2B)
        rec = pes.unpack_e8m0_mode2_sfatom_ref(p, lut, exc)
        np.testing.assert_array_equal(rec, pes.to_blocked_sf_atom(sf_4))

        # Regime 2: Realistic 10-exponent distribution -> small inline exceptions
        exps = np.array([120, 121, 119, 122, 118, 123, 117, 116, 124, 115], dtype=np.uint8)
        probs = [0.65, 0.345, 0.003, 0.001, 0.0005, 0.0003, 0.0001, 0.00005, 0.00003, 0.00002]
        sf_real = rng.choice(exps, size=(5120, 36), p=probs)
        p, lut, exc = pes.pack_e8m0_mode2_sfatom(sf_real)
        self.assertGreater(exc.size, 0)
        self.assertLess(exc.size, pes.INLINE_EXC_CAP)
        rec = pes.unpack_e8m0_mode2_sfatom_ref(p, lut, exc)
        np.testing.assert_array_equal(rec, pes.to_blocked_sf_atom(sf_real))

        # Regime 3: Extreme adversarial all-256 uniform -> triggers overflow > 1,264
        sf_adv = rng.integers(0, 256, size=(2304, 160), dtype=np.uint8)
        p, lut, exc = pes.pack_e8m0_mode2_sfatom(sf_adv)
        self.assertGreater(exc.size, pes.INLINE_EXC_CAP)
        rec = pes.unpack_e8m0_mode2_sfatom_ref(p, lut, exc[: pes.INLINE_EXC_CAP], exc[pes.INLINE_EXC_CAP :])
        np.testing.assert_array_equal(rec, pes.to_blocked_sf_atom(sf_adv))

    def test_end_to_end_pack_index_hot_order_and_partial(self) -> None:
        rng = np.random.default_rng(1214)
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "model"
            out_dir = Path(td) / "packed"
            model_dir.mkdir()

            # Build synthetic shards mimicking DeepSeek-V4.1-Flash-1214:
            #   - Shard A (model-00003): Layer 0 experts 0, 1, 2 + interleaved vision.blocks.0.* (Gotcha #1!)
            #   - Shard B (custom_split_shard.safetensors): Layer 0 expert 3's w2 split across a different shard!
            #   - Shard C (model-00044): MTP 0 expert 0 (with adversarial >1,264 overflow exceptions!)
            #   - Plus a missing shard referenced in index.json (model-00004) and an incomplete `.part` file
            weight_map: dict[str, str] = {}
            ground_truth: dict[tuple[int, int], dict[str, np.ndarray]] = {}

            def make_expert(adversarial: bool = False) -> dict[str, np.ndarray]:
                w1 = rng.integers(0, 256, size=(pes.FULL_W13_ROWS, pes.FULL_W13_FP4_COLS), dtype=np.uint8)
                w3 = rng.integers(0, 256, size=(pes.FULL_W13_ROWS, pes.FULL_W13_FP4_COLS), dtype=np.uint8)
                w2 = rng.integers(0, 256, size=(pes.FULL_W2_ROWS, pes.FULL_W2_FP4_COLS), dtype=np.uint8)
                if adversarial:
                    w1_s = rng.integers(0, 256, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), dtype=np.uint8)
                    w3_s = rng.integers(0, 256, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), dtype=np.uint8)
                    w2_s = rng.integers(0, 256, size=(pes.FULL_W2_ROWS, pes.FULL_W2_SF_COLS), dtype=np.uint8)
                else:
                    exps = np.array([120, 121, 119, 122, 118, 123], dtype=np.uint8)
                    probs = [0.65, 0.34, 0.005, 0.003, 0.001, 0.001]
                    w1_s = rng.choice(exps, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), p=probs)
                    w3_s = rng.choice(exps, size=(pes.FULL_W13_ROWS, pes.FULL_W13_SF_COLS), p=probs)
                    w2_s = rng.choice(exps, size=(pes.FULL_W2_ROWS, pes.FULL_W2_SF_COLS), p=probs)
                return {
                    "w1.weight": w1, "w1.scale": w1_s,
                    "w3.weight": w3, "w3.scale": w3_s,
                    "w2.weight": w2, "w2.scale": w2_s,
                }

            shard_a: dict[str, tuple[str, np.ndarray]] = {
                # Interleaved vision tensor (Gotcha #1)
                "vision.blocks.0.attn.qkv.weight": ("BF16", np.zeros((16, 16), dtype=np.uint16)),
            }
            weight_map["vision.blocks.0.attn.qkv.weight"] = "model-00003-of-00048.safetensors"

            for e in (0, 1, 2):
                exp = make_expert(adversarial=False)
                ground_truth[(0, e)] = exp
                for suffix, arr in exp.items():
                    tname = f"layers.0.ffn.experts.{e}.{suffix}"
                    dtype_s = "I8" if suffix.endswith("weight") else "F8_E8M0"
                    shard_a[tname] = (dtype_s, arr)
                    weight_map[tname] = "model-00003-of-00048.safetensors"

            # Expert (0, 3): w1/w3 in shard A, w2 in custom_split_shard.safetensors (tests strict index resolution!)
            exp3 = make_expert(adversarial=False)
            ground_truth[(0, 3)] = exp3
            shard_b: dict[str, tuple[str, np.ndarray]] = {}
            for suffix, arr in exp3.items():
                tname = f"layers.0.ffn.experts.3.{suffix}"
                dtype_s = "I8" if suffix.endswith("weight") else "F8_E8M0"
                if suffix.startswith("w2"):
                    shard_b[tname] = (dtype_s, arr)
                    weight_map[tname] = "custom_split_shard.safetensors"
                else:
                    shard_a[tname] = (dtype_s, arr)
                    weight_map[tname] = "model-00003-of-00048.safetensors"

            # MTP 0 expert 0 (logical layer 40) with extreme overflow exceptions!
            exp_mtp = make_expert(adversarial=True)
            ground_truth[(40, 0)] = exp_mtp
            shard_c: dict[str, tuple[str, np.ndarray]] = {}
            for suffix, arr in exp_mtp.items():
                tname = f"mtp.0.ffn.experts.0.{suffix}"
                dtype_s = "I8" if suffix.endswith("weight") else "F8_E8M0"
                shard_c[tname] = (dtype_s, arr)
                weight_map[tname] = "model-00044-of-00048.safetensors"

            # Populate remaining index entries pointing to absent shards (simulating partial download)
            for L in range(pes.NUM_LAYERS):
                n_e = pes.experts_in_layer(L)
                for e in range(n_e):
                    if (L, e) in ground_truth:
                        continue
                    prefix = f"mtp.{L - 40}.ffn.experts.{e}" if L >= 40 else f"layers.{L}.ffn.experts.{e}"
                    for suffix in ("w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"):
                        weight_map[f"{prefix}.{suffix}"] = f"model-missing-L{L:02d}.safetensors"

            write_synthetic_safetensors(model_dir / "model-00003-of-00048.safetensors", shard_a)
            write_synthetic_safetensors(model_dir / "custom_split_shard.safetensors", shard_b)
            write_synthetic_safetensors(model_dir / "model-00044-of-00048.safetensors", shard_c)
            # Write a .part file that must be ignored by --single-shard-test
            (model_dir / "model-missing-L01.safetensors.part").write_bytes(b"incomplete")
            with open(model_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
                json.dump({"weight_map": weight_map}, f)

            # Custom --hot-order for layer 0: hottest=[2, 0, 3, 1, 4..383]
            # Under cold_first, physical order among {0,1,2,3} must be reversed: [1, 3, 0, 2]!
            hot_l0 = [2, 0, 3, 1] + list(range(4, pes.BACKBONE_EXPERTS))
            hot_json = Path(td) / "hot_order.json"
            with open(hot_json, "w", encoding="utf-8") as f:
                json.dump({"layers": {"0": hot_l0}}, f)

            summary = pes.pack_expert_store(
                model_dir=model_dir,
                output_dir=out_dir,
                ranks=(0, 1),
                hot_order_path=hot_json,
                layout_order="cold_first",
                single_shard_test=True,
                verify_roundtrip=True,
                compute_full_crc=True,
                flush_every=2,
                quiet=True,
            )

            self.assertEqual(summary["records_packed"], 5)
            self.assertGreater(summary["overflow_exc_count"]["0"], 100_000)
            self.assertGreater(summary["overflow_exc_count"]["1"], 100_000)

            for r in (0, 1):
                pack_file = out_dir / f"expert_pack_rank{r}.bin"
                self.assertEqual(pack_file.stat().st_size % pes.DS41EPK2_PAGE_BYTES, 0)
                with pes.DS41EPK2Reader(pack_file) as rdr:
                    self.assertEqual(rdr.version, pes.DS41EPK2_VERSION)
                    self.assertEqual(rdr.tp_rank, r)
                    self.assertEqual(rdr.record_bytes, pes.RECORD_BYTES)
                    self.assertEqual(rdr.data_offset, pes.DATA_OFFSET)
                    self.assertEqual(rdr.num_phys_records, 5)
                    self.assertGreater(rdr.overflow_exc_off, 0)
                    self.assertEqual(rdr.overflow_exc_off % pes.DS41EPK2_PAGE_BYTES, 0)

                    # Verify cold_first physical ordering: experts [1, 3, 0, 2] -> phys IDs [0, 1, 2, 3], MTP0.E0 -> 4
                    self.assertEqual(rdr.get_entry(0, 1)[0], 0)
                    self.assertEqual(rdr.get_entry(0, 3)[0], 1)
                    self.assertEqual(rdr.get_entry(0, 0)[0], 2)
                    self.assertEqual(rdr.get_entry(0, 2)[0], 3)
                    self.assertEqual(rdr.get_entry(40, 0)[0], 4)
                    self.assertTrue(bool(rdr.get_entry(40, 0)[1] & pes.FLAG_IS_MTP))
                    self.assertTrue(bool(rdr.get_entry(40, 0)[1] & pes.FLAG_HAS_OVERFLOW_EXC))
                    # Absent expert check
                    self.assertEqual(rdr.get_entry(1, 0)[0], pes.PHYS_ABSENT)
                    self.assertEqual(rdr.get_entry(1, 0)[1], 0)

                    # Verify 100% bit-exact unpacked weights + SfAtom scales for ALL 5 experts on BOTH ranks!
                    r0, r1 = r * pes.TP2_GATE_ROWS, (r + 1) * pes.TP2_GATE_ROWS
                    c0_w, c1_w = r * pes.TP2_W2_FP4_COLS, (r + 1) * pes.TP2_W2_FP4_COLS
                    c0_s, c1_s = r * pes.TP2_W2_SF_COLS, (r + 1) * pes.TP2_W2_SF_COLS

                    for (L, E), gt in ground_truth.items():
                        arrs = rdr.unpack_record_arrays(L, E)
                        exp_w13_fp4 = np.concatenate((gt["w1.weight"][r0:r1], gt["w3.weight"][r0:r1]), axis=0)
                        exp_w2_fp4 = gt["w2.weight"][:, c0_w:c1_w]
                        exp_w13_sf = pes.to_blocked_sf_atom(
                            np.concatenate((gt["w1.scale"][r0:r1], gt["w3.scale"][r0:r1]), axis=0)
                        )
                        exp_w2_sf = pes.to_blocked_sf_atom(gt["w2.scale"][:, c0_s:c1_s])

                        np.testing.assert_array_equal(arrs["w13_fp4"], exp_w13_fp4)
                        np.testing.assert_array_equal(arrs["w2_fp4"], exp_w2_fp4)
                        np.testing.assert_array_equal(arrs["w13_sf_atom"], exp_w13_sf)
                        np.testing.assert_array_equal(arrs["w2_sf_atom"], exp_w2_sf)


if __name__ == "__main__":
    unittest.main(verbosity=2)
