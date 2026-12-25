# SPDX-License-Identifier: Apache-2.0
"""Offline stdlib-only CPU CI unit & differential tests for v0.7.0 Speculation & Output Track.

Runs cleanly under BOTH normal Python (exercising numpy/torch differential parity
against the upstream overlays when installed) AND pure-stdlib Python with
``sys.modules["numpy"] = None; sys.modules["torch"] = None``.

Verifies all #416 / #419 v0.7.0 Track-2 contracts:
  1. ``SPARK_V070_ADAPTIVE_TAU=1`` (S2a):
     - ``_c1_dinkelbach_tau`` clamp ``[0.22, 0.38]``, ``RC_SCALE`` (default ``2.75``) sweep,
       wiring into ``get_num_tokens``, and strict retention of ``tp_group.broadcast``
       even when ``tp_invariant_confidence=True`` and ``rank_order_reduce_scatter=True``.
  2. ``SPARK_V070_ROW_PRICE=1`` (S2b):
     - ``c=2..4`` early-knee pricing (``SPARK_V070_ROW_PRICE_BONUS=0.24``, effective knee
       ``2 * num_sampling_requests``, exact ``0.65x`` marginal slope across waves ``2..5``),
       strict bit-exact invariance for ``c >= 6`` (and ``c=1, 5``), and ``tp_group.broadcast``
       retention.
  3. ``SPARK_V070_OUTPUT_SLICE=1`` (S1 trimmed):
     - ``AsyncOutput`` valid-row/column slicing ``sampled_token_ids[:num_reqs, :max_ns]``
       before ``.tolist()``, fast-zero ``bool(sink_events.any())`` guard, event sync
       and ``finally:`` KV cleanup preservation, and ``late_admission`` bypass deferred.
  4. ``SPARK_V070_COPY_524K=1`` (S4 trimmed):
     - 524K 18-bit stride-2 index covering even & explicit odd positions ``<= 524,286``,
       table clear BEFORE 13-bit (``8,191 -> 1``) generation wrap, strict ``-1`` slot
       masking, cross-window n-gram prohibition across ``head_window``, and full
       token-match verification after hash lookup (including ``delta=1`` trailing token
       and hash-collision rejection).
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import types
from typing import Any
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = REPO_ROOT / "patches"
V070_UPSTREAM_DIR = PATCHES_DIR / "v070_upstream"

if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))

from spark_ds41_trellismx.attach_ledger import get_attach_ledger  # noqa: E402
import spark_ds41_trellismx.copy_drafter_dual_window_hook as dw_mod  # noqa: E402
from spark_ds41_trellismx.copy_drafter_dual_window_hook import (  # noqa: E402
    COPY_524K_MAX_ANCHOR,
    COPY_524K_MAX_GEN,
    COPY_524K_POS_BITS,
    COPY_524K_POS_MASK,
    Copy524KStride2Index,
    DualWindowCopyConfig,
    DualWindowHeadIndex,
    _DualWindowGpuTable,
    get_copy_drafter_dual_window_stats,
    hash_6gram_py,
    reset_copy_drafter_dual_window_stats,
    unpack_copy_score,
)
from spark_ds41_trellismx.v070_spec_hooks import (  # noqa: E402
    HOOK_ADAPTIVE_TAU,
    HOOK_COPY_524K,
    HOOK_OUTPUT_SLICE,
    HOOK_ROW_PRICE,
    V070SpecConfig,
    compute_c1_dinkelbach_tau_step,
    compute_v070_calibrated_row_cost,
    compute_v070_step_cost,
    extract_sink_events_fast,
    install_v070_adaptive_tau_hook,
    install_v070_copy_524k_hook,
    install_v070_output_slice_hook,
    install_v070_row_price_hook,
    install_v070_spec_hooks,
    should_broadcast_tp_confidences,
    slice_async_output_tokens,
)


def _get_optional_numpy():
    loaded = sys.modules.get("numpy")
    if loaded is not None:
        return loaded
    if "numpy" in sys.modules:
        return None
    try:
        import numpy as _np

        return _np
    except Exception:
        return None


class _Tracking2DBuffer:
    """Pure-stdlib 2D array double recording exact slice dimensions and .tolist() calls."""

    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = [list(r) for r in rows]
        self.shape = (len(self._rows), len(self._rows[0]) if self._rows else 0)
        self.tolist_calls: list[tuple[int, int]] = []
        self.any_calls: int = 0

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, item):
        if isinstance(item, tuple):
            r_sl, c_sl = item
            sub = [r[c_sl] for r in self._rows[r_sl]]
            child = _Tracking2DBuffer(sub)
            child.tolist_calls = self.tolist_calls
            return child
        if isinstance(item, slice):
            sub = [list(r) for r in self._rows[item]]
            child = _Tracking2DBuffer(sub)
            child.tolist_calls = self.tolist_calls
            return child
        return self._rows[item]

    def any(self) -> bool:
        self.any_calls += 1
        return any(any(v != 0 for v in r) for r in self._rows)

    def tolist(self) -> list[list[int]]:
        self.tolist_calls.append(self.shape)
        return [list(r) for r in self._rows]


class _Tracking1DBuffer:
    """Pure-stdlib 1D array double recording .tolist() calls."""

    def __init__(self, vals: list[float | int]) -> None:
        self._vals = list(vals)
        self.shape = (len(self._vals),)
        self.tolist_calls: int = 0

    def __len__(self) -> int:
        return len(self._vals)

    def __getitem__(self, item):
        if isinstance(item, slice):
            child = _Tracking1DBuffer(self._vals[item])
            child._parent = self
            return child
        return self._vals[item]

    def tolist(self) -> list[float | int]:
        parent = getattr(self, "_parent", None)
        if parent is not None:
            parent.tolist_calls += 1
        else:
            self.tolist_calls += 1
        return list(self._vals)


class TestV070ManifestAndDefaults(unittest.TestCase):
    def setUp(self) -> None:
        get_attach_ledger().reset()
        reset_copy_drafter_dual_window_stats()

    def test_all_v070_flags_default_off_and_record_idle_in_attach_ledger(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SPARK_V070_")
            and k != "SPARK_COPY_DRAFTER_DUAL_WINDOW"
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            cfg = V070SpecConfig.from_env()
            self.assertFalse(cfg.adaptive_tau)
            self.assertFalse(cfg.row_price)
            self.assertFalse(cfg.output_slice)
            self.assertFalse(cfg.copy_524k)
            self.assertAlmostEqual(cfg.c1_dinkelbach_rc_scale, 2.75)
            self.assertAlmostEqual(cfg.c1_dinkelbach_tau_min, 0.22)
            self.assertAlmostEqual(cfg.c1_dinkelbach_tau_max, 0.38)
            self.assertAlmostEqual(cfg.row_price_bonus, 0.24)

            dw_cfg = DualWindowCopyConfig.from_env()
            self.assertFalse(dw_cfg.enabled)
            self.assertFalse(dw_cfg.enable_524k)

            res = install_v070_spec_hooks(config=cfg)
            self.assertEqual(
                res,
                {
                    HOOK_ADAPTIVE_TAU: False,
                    HOOK_ROW_PRICE: False,
                    HOOK_OUTPUT_SLICE: False,
                    HOOK_COPY_524K: False,
                },
            )
            snap = get_attach_ledger().snapshot()["hooks"]
            for h in (
                HOOK_ADAPTIVE_TAU,
                HOOK_ROW_PRICE,
                HOOK_OUTPUT_SLICE,
                HOOK_COPY_524K,
            ):
                self.assertEqual(snap[h]["status"], "idle", snap[h])

    def test_manifest_spec_json_and_upstream_overlays_compile_cleanly(self) -> None:
        manifest_path = V070_UPSTREAM_DIR / "MANIFEST.spec.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], "v0.7.0")
        self.assertEqual(manifest["track"], "spec")
        files = manifest["files"]
        self.assertEqual(len(files), 3)

        expected = {
            "patches/v070_upstream/adaptive_verification.py": (
                "/usr/local/lib/python3.12/dist-packages/spark_ds41/spec_decode/adaptive_verification.py",
                "ef1333c8d0b851c4d02ac9d381a02e9b3dcabd1950ab98b87f077e61d0327e80",
                "_SPARK_V070_ADAPTIVE_VERIFICATION_OVERLAY",
            ),
            "patches/v070_upstream/async_utils.py": (
                "/opt/spark-ds41f/candidate/vllm/vllm/v1/worker/gpu/async_utils.py",
                "6fb282862e387d42b42f4bc3d34ffcd530710e3b98419db64b77a23108a28ebd",
                "_SPARK_V070_ASYNC_UTILS_OVERLAY",
            ),
            "patches/v070_upstream/tilelang_copy.py": (
                "/usr/local/lib/python3.12/dist-packages/spark_ds41/sampling/tilelang_copy.py",
                "5771f3a5b78f1225dd070e60d6cc7f8e9b9f999d550fe7a33e8d295b81879b05",
                "_SPARK_V070_TILELANG_COPY_OVERLAY",
            ),
        }
        for entry in files:
            src_rel = entry["source"]
            self.assertIn(src_rel, expected)
            exp_dest, exp_sha, exp_marker = expected[src_rel]
            self.assertEqual(entry["container_dest"], exp_dest)
            self.assertEqual(entry["base_v062_sha256"], exp_sha)
            src_file = REPO_ROOT / src_rel
            self.assertTrue(src_file.is_file())
            py_compile.compile(str(src_file), doraise=True)
            src_text = src_file.read_text(encoding="utf-8")
            self.assertIn(exp_marker, src_text)
            tree = ast.parse(src_text, filename=str(src_file))
            if src_rel.endswith("tilelang_copy.py"):
                # TileLang requires eager annotation resolution (no future annotations)
                for node in tree.body:
                    if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                        self.fail("tilelang_copy.py must NOT use from __future__ import annotations")
                fn_names = {
                    n.name for n in tree.body if isinstance(n, ast.FunctionDef)
                }
                self.assertIn("copy_index_524k_kernel", fn_names)
                self.assertIn("copy_probe_524k_kernel", fn_names)
                self.assertIn("copy_index_524k", fn_names)
                self.assertIn("copy_probe_524k", fn_names)

    def test_zero_eager_torch_or_numpy_import_at_module_load(self) -> None:
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(PATCHES_DIR)!r})\n"
            "import spark_ds41_trellismx.v070_spec_hooks as s7\n"
            "import spark_ds41_trellismx.copy_drafter_dual_window_hook as dw\n"
            "assert 'torch' not in sys.modules, f'torch eagerly loaded: {sys.modules.get(\"torch\")}'\n"
            "assert 'numpy' not in sys.modules, f'numpy eagerly loaded: {sys.modules.get(\"numpy\")}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


class TestV070AdaptiveTauAndRowPricing(unittest.TestCase):
    def setUp(self) -> None:
        get_attach_ledger().reset()

    def test_c1_dinkelbach_tau_clamp_and_rc_scale_sweep(self) -> None:
        base_tau = 0.1386  # stock effective_dead_rows_tau(1) at rc=0.08, c1_scale=1.09375

        # 1. Default RC_SCALE=2.75 starts inside [0.22, 0.38]:
        # rc_dk = 2.75 * 0.08 = 0.22; rate0 = 2.0 / (1 + 0.66) = 1.204819 -> tau0 = 0.26506
        tau0, rate1 = compute_c1_dinkelbach_tau_step(
            [0.72, 0.60, 0.50, 0.42, 0.35],
            base_tau,
            row_cost=0.08,
            c1_scale=1.09375,
            rc_scale=2.75,
        )
        self.assertAlmostEqual(tau0, 2.0 * 0.22 / (1.0 + 3.0 * 0.22), places=9)
        self.assertGreaterEqual(tau0, 0.22)
        self.assertLessEqual(tau0, 0.38)
        self.assertIsNotNone(rate1)

        # 2. Lower clamp [0.22]: 200 steps of near-zero acceptance never drop below 0.22
        rate_low = None
        last_low_tau = tau0
        for _ in range(200):
            last_low_tau, rate_low = compute_c1_dinkelbach_tau_step(
                [0.02, 0.01, 0.01, 0.01, 0.01],
                base_tau,
                row_cost=0.08,
                c1_scale=1.09375,
                prev_rate=rate_low,
                rc_scale=2.75,
            )
            self.assertGreaterEqual(last_low_tau, 0.22)
            self.assertLessEqual(last_low_tau, 0.38)
        self.assertAlmostEqual(last_low_tau, 0.22, places=9)

        # 3. Upper clamp [0.38]: 200 steps of 0.99 acceptance at high RC_SCALE=3.75 never exceed 0.38
        rate_hi = None
        last_hi_tau = tau0
        for _ in range(200):
            last_hi_tau, rate_hi = compute_c1_dinkelbach_tau_step(
                [0.99, 0.99, 0.99, 0.99, 0.99],
                base_tau,
                row_cost=0.08,
                c1_scale=1.09375,
                prev_rate=rate_hi,
                rc_scale=3.75,
            )
            self.assertGreaterEqual(last_hi_tau, 0.22)
            self.assertLessEqual(last_hi_tau, 0.38)
        self.assertAlmostEqual(last_hi_tau, 0.38, places=9)

        # 4. RC_SCALE sweep monotonically increases steady-state tau on realistic code drafts
        steady_taus: list[float] = []
        for scale in (2.25, 2.75, 3.25):
            r = None
            t = 0.0
            for _ in range(80):
                t, r = compute_c1_dinkelbach_tau_step(
                    [0.82, 0.74, 0.65, 0.55, 0.45],
                    base_tau,
                    row_cost=0.08,
                    c1_scale=1.09375,
                    prev_rate=r,
                    rc_scale=scale,
                )
            self.assertTrue(0.22 <= t <= 0.38)
            steady_taus.append(t)
        self.assertLess(steady_taus[0], steady_taus[1])
        self.assertLess(steady_taus[1], steady_taus[2])

    def test_c2_to_c4_early_knee_pricing_and_c_ge_6_strict_invariance(self) -> None:
        # 1. Calibrated row cost: reduced bonus (0.24 vs 0.76) for c=2..4; 0% change at c=1, 5, >=6
        for c in (1, 5, 6, 7, 8, 10, 16):
            rc_off = compute_v070_calibrated_row_cost(
                0.08, c, row_price_enabled=False, row_price_bonus=0.24
            )
            rc_on = compute_v070_calibrated_row_cost(
                0.08, c, row_price_enabled=True, row_price_bonus=0.24
            )
            self.assertEqual(rc_off, rc_on, f"c={c} calibrated row cost must be invariant")

        for c in (2, 3, 4):
            rc_off = compute_v070_calibrated_row_cost(
                0.08, c, row_price_enabled=False, row_price_bonus=0.24
            )
            rc_on = compute_v070_calibrated_row_cost(
                0.08, c, row_price_enabled=True, row_price_bonus=0.24
            )
            self.assertAlmostEqual(rc_on, 0.08 * (1.0 + 0.24 / c), places=12)
            self.assertLess(rc_on, rc_off)

        # 2. Waves 2..5 slope = exact 0.65x * eff_rc per full wave for c in {2, 3, 4}
        for c in (2, 3, 4):
            wave_rows = [c * w for w in range(1, 7)]  # wave 0 (c) .. wave 5 (6c)
            costs_on = compute_v070_step_cost(
                wave_rows,
                row_cost=0.08,
                num_sampling_requests=c,
                row_price_enabled=True,
                row_price_bonus=0.24,
            )
            eff_rc = 0.08 * (1.0 + 0.24 / c)
            # Wave 1 (c -> 2c) sits below effective knee 2*c -> 1.0x slope
            self.assertAlmostEqual(costs_on[1] - costs_on[0], c * eff_rc * 1.0, places=12)
            # Waves 2..5 (2c -> 3c -> 4c -> 5c -> 6c <= 24 <= 32) all get exact 0.65x slope!
            for w_idx in (2, 3, 4, 5):
                delta_wave = costs_on[w_idx] - costs_on[w_idx - 1]
                self.assertAlmostEqual(
                    delta_wave,
                    c * eff_rc * 0.65,
                    places=12,
                    msg=f"c={c} wave {w_idx} expected 0.65x slope",
                )

        # 3. Strict invariance across ALL row counts 1..60 for c >= 6 (and c=5)
        all_rows = list(range(6, 61))
        for c in (5, 6, 7, 8, 9, 10, 12, 16):
            r_vec = list(range(c, 61))
            c_off = compute_v070_step_cost(
                r_vec, row_cost=0.08, num_sampling_requests=c, row_price_enabled=False
            )
            c_on = compute_v070_step_cost(
                r_vec, row_cost=0.08, num_sampling_requests=c, row_price_enabled=True
            )
            self.assertEqual(c_off, c_on, f"c={c} _step_cost must be 100% invariant")
        self.assertTrue(len(all_rows) > 0)

    def test_tp_confidence_broadcast_strictly_retained_and_upstream_ast_parity(self) -> None:
        # 1. Policy truth table: when ADAPTIVE_TAU=1 or ROW_PRICE=1 on TP=2, NEVER skip broadcast
        self.assertFalse(
            should_broadcast_tp_confidences(
                world_size=2,
                tp_invariant_confidence=True,
                rank_order_reduce_scatter=True,
                adaptive_tau_enabled=False,
                row_price_enabled=False,
            )
        )
        self.assertTrue(
            should_broadcast_tp_confidences(
                world_size=2,
                tp_invariant_confidence=True,
                rank_order_reduce_scatter=True,
                adaptive_tau_enabled=True,
                row_price_enabled=False,
            )
        )
        self.assertTrue(
            should_broadcast_tp_confidences(
                world_size=2,
                tp_invariant_confidence=True,
                rank_order_reduce_scatter=True,
                adaptive_tau_enabled=False,
                row_price_enabled=True,
            )
        )
        self.assertFalse(
            should_broadcast_tp_confidences(
                world_size=1,
                tp_invariant_confidence=True,
                rank_order_reduce_scatter=True,
                adaptive_tau_enabled=True,
                row_price_enabled=True,
            )
        )

        # 2. Runtime hook installer forces tp_group.broadcast on mock AdaptiveVerificationManager
        bcast_calls: list[tuple[Any, int]] = []

        class _MockAV:
            tp_invariant_confidence = True
            row_cost = 0.08
            single_req_calibrated_row_cost_scale = 1.09375
            small_batch_l2_row_cost_bonus = 0.76
            high_row_cost_knee = 16
            _online_cost = None

            def _is_calibrated(self) -> bool:
                return True

            def _calibrated_row_cost(self, *, num_reqs: int = 1) -> float:
                if num_reqs <= 1:
                    return self.row_cost * self.single_req_calibrated_row_cost_scale
                scale = 1.0 + self.small_batch_l2_row_cost_bonus / num_reqs if num_reqs < 8 else 1.0
                return self.row_cost * scale

            def _step_cost(self, rows: list[int], *, num_sampling_requests: int = 1) -> list[float]:
                rc = self._calibrated_row_cost(num_reqs=num_sampling_requests)
                knee = self.high_row_cost_knee
                return [1.0 + rc * (min(r, knee) + 0.65 * max(r - knee, 0)) for r in rows]

            def record_confidences(self, buf: Any) -> None:
                # Simulates stock adaptive_verification.py:589-597
                rank_order_rs = True
                if not (self.tp_invariant_confidence and rank_order_rs):
                    bcast_calls.append((buf, 0))

        cfg = V070SpecConfig(adaptive_tau=True, row_price=True)
        self.assertTrue(install_v070_adaptive_tau_hook(_MockAV, config=cfg))
        self.assertTrue(install_v070_row_price_hook(_MockAV, config=cfg))
        av = _MockAV()
        av.record_confidences("conf_buf")
        self.assertEqual(bcast_calls, [("conf_buf", 0)])
        self.assertTrue(av.tp_invariant_confidence)  # restored cleanly in finally!
        tau_val = av._c1_dinkelbach_tau([0.75, 0.62, 0.50, 0.40, 0.30], 0.1386)
        self.assertTrue(0.22 <= tau_val <= 0.38)
        self.assertAlmostEqual(av._calibrated_row_cost(num_reqs=2), 0.08 * 1.12, places=12)
        self.assertAlmostEqual(av._calibrated_row_cost(num_reqs=6), 0.08 * (1.0 + 0.76 / 6.0), places=12)

        # 3. When numpy is available, compile & execute actual upstream overlay methods directly!
        np_mod = _get_optional_numpy()
        if np_mod is not None:
            av_src = (V070_UPSTREAM_DIR / "adaptive_verification.py").read_text(encoding="utf-8")
            av_tree = ast.parse(av_src)
            ns: dict[str, Any] = {
                "os": os,
                "np": np_mod,
                "Any": Any,
                "Iterable": object,
                "Callable": object,
                "HIGH_ROW_COST_KNEE": 16,
                "HIGH_ROW_COST_SCALE": 0.55,
                "SINGLE_REQ_TILE_SPILL_SCALE": 2.0,
                "SINGLE_REQ_CALIBRATED_ROW_COST_SCALE": 2.5,
                "WIDE_ROW_COST_KNEE": 32,
                "CALIBRATED_HIGH_ROW_COST_SCALE": 0.65,
                "CALIBRATED_WIDE_ROW_COST_SCALE": 0.50,
                "SMALL_BATCH_L2_ROW_COST_BONUS": 0.76,
                "SMALL_BATCH_COALESCE_REQS": 8,
                "CALIBRATED_TILE_COST_SHARE": 0.30,
                "C1_DINKELBACH_ALPHA": 0.05,
                "C1_DINKELBACH_RC_SCALE": 2.5,
                "C1_DINKELBACH_RC_CAP": 0.25,
                "C1_DINKELBACH_TAU_MAX": 0.38,
                "C1_DINKELBACH_TAU_FLOOR": 0.14,
                "V070_C1_DINKELBACH_RC_SCALE_DEFAULT": 2.75,
                "V070_C1_DINKELBACH_TAU_MIN_DEFAULT": 0.22,
                "V070_C1_DINKELBACH_TAU_MAX_DEFAULT": 0.38,
                "V070_C1_DINKELBACH_RC_CAP_DEFAULT": 0.35,
                "V070_ROW_PRICE_BONUS_DEFAULT": 0.24,
                "V070_ROW_PRICE_MIN_REQS": 2,
                "V070_ROW_PRICE_MAX_REQS": 4,
            }
            wanted_top = {"_v070_env_bool", "_v070_env_float", "_wave_padded_rows"}
            wanted_methods = {
                "_v070_adaptive_tau_enabled",
                "_v070_row_price_enabled",
                "_is_calibrated",
                "_calibrated_row_cost",
                "_step_cost",
                "_c1_dinkelbach_tau",
            }
            extracted_nodes: list[ast.stmt] = []
            cls_methods: list[ast.stmt] = []
            for node in av_tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in wanted_top:
                    extracted_nodes.append(node)
                elif isinstance(node, ast.ClassDef) and node.name == "AdaptiveVerificationManager":
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and item.name in wanted_methods:
                            cls_methods.append(item)
            cls_def = ast.ClassDef(
                name="_OverlayAVHarness",
                bases=[],
                keywords=[],
                body=cls_methods,
                decorator_list=[],
            )
            mod_ast = ast.Module(body=extracted_nodes + [cls_def], type_ignores=[])
            ast.fix_missing_locations(mod_ast)
            exec(compile(mod_ast, "<adaptive_verification_overlay>", "exec"), ns)

            harness = ns["_OverlayAVHarness"]()
            harness.row_cost = 0.08
            harness.calibrated_confidence = True
            harness.single_req_calibrated_row_cost_scale = 1.09375

            with mock.patch.dict(
                os.environ,
                {"SPARK_V070_ADAPTIVE_TAU": "1", "SPARK_V070_ROW_PRICE": "1"},
                clear=False,
            ):
                stale_np = np_mod.array([0.78, 0.65, 0.52, 0.41, 0.30], dtype=np_mod.float32)
                tau_ov = harness._c1_dinkelbach_tau(stale_np, 0.1386)
                tau_ref, rate_ref = compute_c1_dinkelbach_tau_step(
                    stale_np.tolist(), 0.1386, row_cost=0.08, c1_scale=1.09375
                )
                self.assertAlmostEqual(tau_ov, tau_ref, places=12)
                self.assertAlmostEqual(harness._c1_dinkelbach_rate, rate_ref, places=12)

                for c in (2, 3, 4, 6, 8, 10):
                    r_arr = np_mod.arange(c, 6 * c + 1, dtype=np_mod.int32)
                    ov_costs = harness._step_cost(r_arr, num_sampling_requests=c).tolist()
                    ref_costs = compute_v070_step_cost(
                        r_arr.tolist(),
                        row_cost=0.08,
                        num_sampling_requests=c,
                        row_price_enabled=True,
                        row_price_bonus=0.24,
                    )
                    for a_val, b_val in zip(ov_costs, ref_costs):
                        self.assertAlmostEqual(a_val, b_val, places=12)


class TestV070AsyncOutputSlice(unittest.TestCase):
    def setUp(self) -> None:
        get_attach_ledger().reset()

    def test_valid_row_col_slicing_and_sink_events_fast_zero_guard(self) -> None:
        # Padded [10, 32] buffer with only 2 active requests sampling [4, 1] tokens
        full_rows = [[1000 * r + c for c in range(32)] for r in range(10)]
        buf_2d = _Tracking2DBuffer(full_rows)
        counts_1d = _Tracking1DBuffer([4, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        req_ids = ["req-0", "req-1"]

        sliced = slice_async_output_tokens(buf_2d, counts_1d, req_ids)
        self.assertEqual(sliced, [[0, 1, 2, 3], [1000]])
        # Converted ONLY (2, 4) = 8 ints instead of (10, 32) = 320 ints!
        self.assertEqual(buf_2d.tolist_calls, [(2, 4)])

        # Mid-chunk prefill with 0 sampled tokens: 0 .tolist() calls on 2D sampled_token_ids!
        buf_pf = _Tracking2DBuffer(full_rows)
        counts_pf = _Tracking1DBuffer([0, 0, 0, 0])
        self.assertEqual(slice_async_output_tokens(buf_pf, counts_pf, ["pf-only"]), [[]])
        self.assertEqual(buf_pf.tolist_calls, [])

        # All-zero sink_events for active rows (even with stale non-zero garbage in inactive row 5!):
        sink_rows = [[0] * 6 for _ in range(10)]
        sink_rows[5] = [2, 0, 1, 0, 99999, 0]  # inactive row >= len(req_ids)
        sink_buf = _Tracking2DBuffer(sink_rows)
        rec_lp = _Tracking1DBuffer([float(i) for i in range(10)])
        rec_rk = _Tracking1DBuffer(list(range(10)))
        ev_calls: list[Any] = []

        def _fake_events_to_dict(ev, rids, lp=None, rk=None):
            ev_calls.append((ev, rids, lp, rk))
            return {rids[0]: "flagged"}

        out_zero = extract_sink_events_fast(
            sink_buf,
            req_ids,
            events_to_dict_fn=_fake_events_to_dict,
            recovered_logprobs=rec_lp,
            recovered_ranks=rec_rk,
        )
        self.assertIsNone(out_zero)
        self.assertEqual(ev_calls, [])
        self.assertEqual(sink_buf.tolist_calls, [])
        self.assertEqual(rec_lp.tolist_calls, 0)
        self.assertEqual(rec_rk.tolist_calls, 0)

        # Active row non-zero sink event triggers events_to_dict with [:num_reqs] slices
        sink_rows[1] = [2, 0, 0, -1, 118000, 0]
        sink_buf_hit = _Tracking2DBuffer(sink_rows)
        out_hit = extract_sink_events_fast(
            sink_buf_hit,
            req_ids,
            events_to_dict_fn=_fake_events_to_dict,
            recovered_logprobs=rec_lp,
            recovered_ranks=rec_rk,
        )
        self.assertEqual(out_hit, {"req-0": "flagged"})
        self.assertEqual(len(ev_calls), 1)
        self.assertEqual(len(ev_calls[0][0]), 2)
        self.assertEqual(ev_calls[0][2], [0.0, 1.0])
        self.assertEqual(ev_calls[0][3], [0, 1])

    def test_runtime_async_output_hook_preserves_sync_and_exceptional_cleanup(self) -> None:
        sync_log: list[str] = []

        class _FakeEvent:
            def __init__(self, fail: bool = False) -> None:
                self.fail = fail

            def synchronize(self) -> None:
                sync_log.append("sync")
                if self.fail:
                    raise RuntimeError("simulated stream error")

        class _FakeAsyncOutput:
            def __init__(self, fail_sync: bool = False) -> None:
                self._copy_deferred = False
                self._copy_draft_alloc_same_stream = False
                self.copy_event = _FakeEvent(fail=fail_sync)
                self.copy_draft_alloc_np = None
                self.copy_draft_alloc_event = None
                self.model_runner_output = types.SimpleNamespace(
                    req_ids=["r0", "r1"],
                    sampled_token_ids=None,
                    sink_events="unset",
                )
                self.sampled_token_ids = _Tracking2DBuffer(
                    [[10 + c for c in range(32)] for _ in range(10)]
                )
                self.num_sampled_tokens_np = _Tracking1DBuffer([3, 2] + [0] * 8)
                self.num_drafted_tokens_per_req_np = None
                self.num_verified_tokens_per_req_np = None
                self.sampling_mask_tensors = None
                self.num_nans = None
                self.sink_events = _Tracking2DBuffer([[0] * 6 for _ in range(10)])
                self.sink_recovered_logprobs = None
                self.sink_recovered_ranks = None
                self.logprobs_tensors = None
                self.take_kv_transfer_results = lambda mro: sync_log.append("kv_cleanup")

            def get_output(self):
                raise AssertionError("unpatched")

        cfg = V070SpecConfig(output_slice=True)
        self.assertTrue(install_v070_output_slice_hook(_FakeAsyncOutput, config=cfg))

        ao = _FakeAsyncOutput(fail_sync=False)
        res = ao.get_output()
        self.assertEqual(res.sampled_token_ids, [[10, 11, 12], [10, 11]])
        self.assertIsNone(res.sink_events)
        self.assertEqual(ao.sampled_token_ids.tolist_calls, [(2, 3)])
        self.assertEqual(sync_log, ["sync", "kv_cleanup"])

        # Exceptional cleanup in finally: must still execute take_kv_transfer_results!
        sync_log.clear()
        ao_fail = _FakeAsyncOutput(fail_sync=True)
        with self.assertRaises(RuntimeError):
            ao_fail.get_output()
        self.assertEqual(sync_log, ["sync", "kv_cleanup"])

    def test_p1_6_fallback_async_output_preserves_fault_prompt_logprobs_aux_and_nan_contracts(
        self,
    ) -> None:
        stream_entered: list[tuple[str, str]] = []
        nan_checked: list[Any] = []

        class _StreamCtx:
            def __init__(self, cs: str, ms: str) -> None:
                self.pair = (cs, ms)

            def __enter__(self):
                stream_entered.append(self.pair)
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        def _fake_stream(cs: str, ms: str) -> _StreamCtx:
            return _StreamCtx(cs, ms)

        def _fake_raise_nan(nans: Any) -> None:
            nan_checked.append(nans)
            if nans and max(nans.values()) > 0:
                raise ValueError("NaN detected in logits")

        def _fake_ep_mgr():
            return types.SimpleNamespace(
                query_active_mask=lambda: _Tracking1DBuffer([1, 0])
            )

        fake_envs = types.SimpleNamespace(VLLM_RAISE_ON_LOGIT_NANS=True)

        class _FaultItem:
            def __init__(self, val: int) -> None:
                self._val = val

            def item(self) -> int:
                return self._val

        # Build unpatched get_output carrying upstream module globals (__globals__)
        fn_ns: dict[str, Any] = {
            "stream": _fake_stream,
            "envs": fake_envs,
            "raise_if_nan_logits": _fake_raise_nan,
            "get_ep_all2all_manager": _fake_ep_mgr,
        }
        exec("def orig_get_output(self):\n    raise AssertionError('unpatched')\n", fn_ns)

        class _FullContractAsyncOutput:
            get_output = fn_ns["orig_get_output"]

            def __init__(self, *, fault: int = 0, nans: int = 0) -> None:
                self._copy_deferred = True
                self._copy_stream = "copy_s"
                self._main_stream = "main_s"
                self._copy_draft_alloc_same_stream = False
                self.copy_event = types.SimpleNamespace(synchronize=lambda: None)
                self.copy_draft_alloc_np = None
                self.copy_draft_alloc_event = None
                self.model_runner_output = types.SimpleNamespace(
                    req_ids=["r0"],
                    sampled_token_ids=None,
                    sink_events=None,
                    num_nans_in_logits=None,
                    prompt_logprobs_dict=None,
                    prompt_token_id_logprobs_dict=None,
                    aux_output_connector_output=None,
                    aux_dropped_objects=None,
                )
                self.sampled_token_ids = _Tracking2DBuffer([[42, 43, 0, 0]])
                self.num_sampled_tokens_np = _Tracking1DBuffer([2])
                self.num_drafted_tokens_per_req_np = None
                self.num_verified_tokens_per_req_np = None
                self.sampling_mask_tensors = None
                self.num_nans = _Tracking1DBuffer([nans])
                self.sink_events = _Tracking2DBuffer([[0, 0, 0, 0, 0, 0]])
                self.sink_recovered_logprobs = None
                self.sink_recovered_ranks = None
                self.logprobs_tensors = None
                self.prompt_logprobs_dict = {"r0": "plp_payload"}
                self.prompt_token_id_logprobs_dict = {"r0": "ptid_payload"}
                self.pending_aux_output = types.SimpleNamespace(
                    process_output=lambda: "aux_out_ok",
                    take_dropped_objects=lambda: ["dropped_0"],
                )
                self._has_fault = _FaultItem(fault)
                self.take_kv_transfer_results = None
                self.enqueued = False

            def _enqueue_d2h_copies(self, *, wait_main: bool, record_copy_event: bool) -> None:
                self.enqueued = bool(wait_main and record_copy_event)
                self._copy_deferred = False

        self.assertTrue(
            install_v070_output_slice_hook(
                _FullContractAsyncOutput, config=V070SpecConfig(output_slice=True)
            )
        )

        # 1. Healthy step preserves deferred stream scope, prompt logprobs, pending aux, and NaN check
        ao_ok = _FullContractAsyncOutput(fault=0, nans=0)
        out_ok = ao_ok.get_output()
        self.assertTrue(ao_ok.enqueued)
        self.assertEqual(stream_entered, [("copy_s", "main_s")])
        self.assertEqual(out_ok.sampled_token_ids, [[42, 43]])
        self.assertEqual(out_ok.prompt_logprobs_dict, {"r0": "plp_payload"})
        self.assertEqual(out_ok.prompt_token_id_logprobs_dict, {"r0": "ptid_payload"})
        self.assertEqual(out_ok.aux_output_connector_output, "aux_out_ok")
        self.assertEqual(out_ok.aux_dropped_objects, ["dropped_0"])
        self.assertEqual(nan_checked, [{"r0": 0}])

        # 2. VLLM_RAISE_ON_LOGIT_NANS still fires even when sink_events is all zeros!
        ao_nan = _FullContractAsyncOutput(fault=0, nans=3)
        with self.assertRaises(ValueError):
            ao_nan.get_output()

        # 3. P1-6 Repro: injected _has_fault=True MUST raise RuntimeError with active mask!
        ao_fault = _FullContractAsyncOutput(fault=1, nans=0)
        with self.assertRaisesRegex(
            RuntimeError, r"Fault detected in EP all2all communication.*Mask: \[1, 0\]"
        ):
            ao_fault.get_output()


class TestV070Copy524KStride2Index(unittest.TestCase):
    def setUp(self) -> None:
        get_attach_ledger().reset()
        reset_copy_drafter_dual_window_stats()

    def test_524k_18bit_geometry_and_odd_even_positions_up_to_524286(self) -> None:
        self.assertEqual(COPY_524K_POS_BITS, 18)
        self.assertEqual(COPY_524K_POS_MASK, 0x3FFFF)
        self.assertEqual(COPY_524K_MAX_ANCHOR, 524286)
        self.assertEqual(COPY_524K_MAX_GEN, 8191)
        # Highest valid packed int32 fits strictly in positive signed int32 (0x7FFFFFFF)
        self.assertEqual((COPY_524K_MAX_GEN << COPY_524K_POS_BITS) | COPY_524K_POS_MASK, 0x7FFFFFFF)

        # Compact custom-window test covering exact boundary addresses 524,285 (odd) and 524,286 (even)!
        idx = Copy524KStride2Index(
            max_reqs=2,
            head_window_tokens=512,
            recent_window_tokens=256,
            dense_scan_limit=1024,
            max_verify_len=64,
        )
        self.assertEqual(idx.table_bytes, 2 * 32768 * 4 * 4)

        total_len = 524600  # non_tail_end = 524,600 - 256 = 524,344 > 524,286 + 31
        tokens = [100 + ((i * 131071 + (i >> 3) * 8191) % 60000) for i in range(total_len)]

        # 1. Odd match end at e = 524,285 (anchor a = 524,284, delta = 1)
        odd_end = 524285
        odd_pat = [700000 + k for k in range(11)]
        tokens[odd_end - 11 : odd_end] = odd_pat
        q_odd = tokens[: total_len - 11] + odd_pat
        score_odd, run_odd, src_odd = idx.match_slot(
            0, q_odd, len(q_odd), min_match=8, lookahead=31
        )
        self.assertGreater(score_odd, 0)
        self.assertEqual((run_odd, src_odd), (11, odd_end))
        self.assertEqual(unpack_copy_score(score_odd, 31), (11, odd_end))

        # 2. Even match end right at 18-bit ceiling e = 524,286 (anchor a = 524,286, delta = 0)
        even_end = 524286
        even_pat = [800000 + k for k in range(12)]
        idx.reset_slot(0)
        tokens[even_end - 12 : even_end] = even_pat
        q_even = tokens[: total_len - 12] + even_pat
        score_even, run_even, src_even = idx.match_slot(
            0, q_even, len(q_even), min_match=8, lookahead=31
        )
        self.assertGreater(score_even, 0)
        self.assertEqual((run_even, src_even), (12, even_end))

        # 3. Anchor beyond 524,286 (e.g. e = 524,300 > 524,286) must NEVER overflow 18 bits into gen!
        over_end = 524300
        over_pat = [900000 + k for k in range(12)]
        idx.reset_slot(0)
        tokens[over_end - 12 : over_end] = over_pat
        q_over = tokens[: total_len - 12] + over_pat
        self.assertEqual(
            idx.match_slot(0, q_over, len(q_over), min_match=8, lookahead=31),
            (-1, 0, -1),
        )

    def test_13bit_generation_wrap_clears_table_before_reuse(self) -> None:
        idx = Copy524KStride2Index(
            max_reqs=2,
            head_window_tokens=1024,
            recent_window_tokens=512,
            dense_scan_limit=2048,
        )
        base_tokens = [500 + (i * 7919) % 40000 for i in range(4096)]
        pat_gen1 = [610000 + k for k in range(10)]
        base_tokens[300:310] = pat_gen1
        q_gen1 = base_tokens + pat_gen1

        # Populate slot 0 at generation 1
        self.assertEqual(idx.slot_generations[0], 1)
        score1, run1, end1 = idx.match_slot(0, q_gen1, len(q_gen1), min_match=8, lookahead=31)
        self.assertEqual((run1, end1), (10, 310))

        # Advance across all remaining generations 2..8191, then wrap 8191 -> 1
        for expected_gen in range(2, COPY_524K_MAX_GEN + 1):
            new_gen = idx.reset_slot(0, force_advance=True)
            self.assertEqual(new_gen, expected_gen)
        self.assertEqual(get_copy_drafter_dual_window_stats().generation_wraps, 0)

        # Next reset wraps 8191 -> 1 and MUST clear the table before gen=1 becomes active again
        wrapped_gen = idx.reset_slot(0, force_advance=True)
        self.assertEqual(wrapped_gen, 1)
        self.assertEqual(get_copy_drafter_dual_window_stats().generation_wraps, 1)

        # Verify every bucket entry in slot 0 was cleared to 0 on wrap
        self.assertTrue(all(w == 0 for bkt in idx._table[0] for w in bkt))

        # A fresh request at post-wrap gen=1 without pat_gen1 in its prefix must NOT match stale gen=1!
        clean_tokens = [900 + (i * 6151) % 30000 for i in range(4096)] + pat_gen1
        self.assertEqual(
            idx.match_slot(0, clean_tokens, len(clean_tokens), min_match=8, lookahead=31),
            (-1, 0, -1),
        )

    def test_negative_slot_mask_cross_window_ngram_prohibition_and_full_match_verify(self) -> None:
        head_win = 1024
        recent_win = 512
        idx = Copy524KStride2Index(
            max_reqs=3,
            head_window_tokens=head_win,
            recent_window_tokens=recent_win,
            dense_scan_limit=2048,
        )
        tokens = [1200 + (i * 104729) % 50000 for i in range(5000)]

        # 1. Invalid -1 and out-of-bounds slots strictly masked
        self.assertEqual(idx.index_slot(-1, tokens, len(tokens)), 0)
        self.assertEqual(idx.match_slot(-1, tokens, len(tokens)), (-1, 0, -1))
        self.assertEqual(idx.match_slot(99, tokens, len(tokens)), (-1, 0, -1))

        # 2. Cross-window n-gram straddling head_window=1024 MUST be prohibited:
        #    (a) pattern ending at 1028 (straddles [1018..1028) across 1024)
        cross_pat = [440000 + k for k in range(10)]
        t_cross = list(tokens)
        t_cross[1018:1028] = cross_pat
        q_cross = t_cross + cross_pat
        self.assertEqual(
            idx.match_slot(0, q_cross, len(q_cross), min_match=8, lookahead=31),
            (-1, 0, -1),
        )

        #    (b) pattern inside W_head whose 31-token lookahead continuation crosses 1024
        idx.reset_slot(0, force_advance=True)
        t_spill = list(tokens)
        spill_pat = [450000 + k for k in range(10)]
        t_spill[1000:1010] = spill_pat  # e=1010 -> e + 31 = 1041 > 1024!
        q_spill = t_spill + spill_pat
        self.assertEqual(
            idx.match_slot(0, q_spill, len(q_spill), min_match=8, lookahead=31),
            (-1, 0, -1),
        )

        #    (c) pattern starting strictly inside W_mid [1024, 4488) at odd end e=1035 succeeds!
        idx.reset_slot(0, force_advance=True)
        t_mid = list(tokens)
        mid_pat = [460000 + k for k in range(10)]
        t_mid[1025:1035] = mid_pat  # strictly >= 1024, odd end 1035 (a=1034, delta=1)
        q_mid = t_mid + mid_pat
        _, run_mid, end_mid = idx.match_slot(0, q_mid, len(q_mid), min_match=8, lookahead=31)
        self.assertEqual((run_mid, end_mid), (10, 1035))

        # 3. Full token-match verification rejects:
        #    (a) 6-gram hit with only 6 matching tokens (< min_match=8)
        idx.reset_slot(1, force_advance=True)
        t_short = list(tokens)
        six_only = [510000 + k for k in range(6)]
        t_short[400:406] = six_only
        q_short = t_short + [999991, 999992] + six_only
        self.assertEqual(
            idx.match_slot(1, q_short, len(q_short), min_match=8, lookahead=31),
            (-1, 0, -1),
        )

        #    (b) delta=1 6-gram hit where the odd trailing token tokens[e-1] != tokens[len-1]!
        idx.reset_slot(1, force_advance=True)
        t_odd_false = list(tokens)
        prefix9 = [520000 + k for k in range(9)]
        # Plant at [401..410) + [777777] so anchor a=410 hashes prefix9[-6:], but token[410]=777777
        t_odd_false[401:410] = prefix9
        t_odd_false[410] = 777777
        q_odd_false = t_odd_false + prefix9 + [888888]  # delta=1 hashes prefix9[-6:], trailing mismatches!
        self.assertEqual(
            idx.match_slot(1, q_odd_false, len(q_odd_false), min_match=8, lookahead=31),
            (-1, 0, -1),
        )

        #    (c) Forced 6-gram hash bucket collision with completely different tokens
        idx.reset_slot(2, force_advance=True)
        target_rev6 = (800006, 800005, 800004, 800003, 800002, 800001)
        target_bkt = hash_6gram_py(target_rev6)
        t_coll = list(tokens)
        idx.index_slot(2, t_coll, len(t_coll), lookahead=31)
        # Inject synthetic current-gen collision entry pointing to a=400 (where tokens != 800001..800006)
        cur_gen = idx.slot_generations[2]
        idx._table[2][target_bkt][0] = (cur_gen << COPY_524K_POS_BITS) | (400 >> 1)
        q_coll = t_coll + [800099, 800098, 800001, 800002, 800003, 800004, 800005, 800006]
        self.assertEqual(
            idx.match_slot(2, q_coll, len(q_coll), min_match=8, lookahead=31),
            (-1, 0, -1),
        )

    def test_torch_524k_gpu_table_differential_parity_and_hook_install(self) -> None:
        # Verify v070_copy_524k_hook attaches cleanly onto mock CopyDrafter & tilelang_copy
        class _DummyCopyDrafter:
            def __init__(self, max_num_reqs: int = 4) -> None:
                self.req_states = types.SimpleNamespace(max_num_reqs=max_num_reqs)
                self._new_rows: list[int] = []
                self.lookahead = 31

            def apply_staged_writes(self) -> None:
                self._new_rows.clear()

            def _prepare(self, *args: Any) -> str:
                return "ok"

        dummy_tl = types.SimpleNamespace(copy_match=lambda *a, **kw: None)
        ok = install_v070_copy_524k_hook(
            copy_drafter_cls=_DummyCopyDrafter,
            tilelang_copy_mod=dummy_tl,
            config=V070SpecConfig(copy_524k=True),
        )
        self.assertTrue(ok)
        snap = get_attach_ledger().snapshot()["hooks"]
        self.assertEqual(snap[HOOK_COPY_524K]["status"], "on")
        self.assertEqual(snap[dw_mod.HOOK_NAME]["detail"]["pos_bits"], 18)

        # Differential check against _DualWindowGpuTable when torch is installed
        torch_mod = dw_mod._get_torch()
        if torch_mod is None:
            return

        cfg = DualWindowCopyConfig(
            enabled=True,
            enable_524k=True,
            head_window_tokens=1024,
            recent_window_tokens=512,
            dense_scan_limit=2048,
            max_verify_len=64,
        )
        py_idx = DualWindowHeadIndex(max_reqs=3, config=cfg)
        gpu_tbl = _DualWindowGpuTable(max_reqs=3, device=torch_mod.device("cpu"), config=cfg)

        # Sequence 0: match in W_mid at odd position e = 3,333
        seq0 = [2000 + (i * 15485863) % 50000 for i in range(4600)]
        pat0 = [710000 + k for k in range(13)]
        seq0[3320:3333] = pat0
        seq0[4587:4600] = pat0

        # Sequence 1: match in W_head at even position e = 640, grown incrementally!
        seq1 = [3000 + (i * 32452843) % 50000 for i in range(4600)]
        pat1 = [720000 + k for k in range(10)]
        seq1[630:640] = pat1
        seq1[4590:4600] = pat1

        hist = torch_mod.zeros((3, 4800), dtype=torch_mod.int32)
        hist[0, :4600] = torch_mod.tensor(seq0, dtype=torch_mod.int32)
        hist[1, :4600] = torch_mod.tensor(seq1, dtype=torch_mod.int32)

        # Step A: index first at shorter length 3800, then grow to 4600 (incremental!)
        len_step1 = torch_mod.tensor([3800, 3800, 0], dtype=torch_mod.int32)
        sources1 = torch_mod.full((3, 32), -1, dtype=torch_mod.int64)
        idx_map = torch_mod.tensor([0, -1, 1], dtype=torch_mod.int64)  # row 1 is -1!
        gpu_tbl.probe_and_merge_gpu(idx_map, hist, len_step1, sources1, min_match=8, lookahead=31)
        py_idx.index_slot(0, seq0, 3800, lookahead=31)
        py_idx.index_slot(1, seq1, 3800, lookahead=31)
        self.assertTrue(bool((sources1[1] == -1).all()))  # -1 row untouched!

        # Step B: advance lengths to 4600 and verify exact score match with Python reference
        len_step2 = torch_mod.tensor([4600, 4600, 0], dtype=torch_mod.int32)
        sources2 = torch_mod.full((3, 32), -1, dtype=torch_mod.int64)
        gpu_tbl.probe_and_merge_gpu(idx_map, hist, len_step2, sources2, min_match=8, lookahead=31)

        py_s0, py_r0, py_e0 = py_idx.match_slot(0, seq0, 4600, min_match=8, lookahead=31)
        py_s1, py_r1, py_e1 = py_idx.match_slot(1, seq1, 4600, min_match=8, lookahead=31)
        self.assertEqual((py_r0, py_e0), (13, 3333))
        self.assertEqual((py_r1, py_e1), (10, 640))
        self.assertEqual(int(sources2[0].max().item()), py_s0)
        self.assertEqual(int(sources2[1].max().item()), -1)  # -1 slot masked!
        self.assertEqual(int(sources2[2].max().item()), py_s1)

        # Verify 13-bit wrap clear on _DualWindowGpuTable
        gpu_tbl.host_slot_gen[0] = COPY_524K_MAX_GEN
        gpu_tbl.on_slots_reset([0])
        self.assertEqual(gpu_tbl.host_slot_gen[0], 1)
        self.assertEqual(int(gpu_tbl.table_2d[0].abs().sum().item()), 0)

    def test_p1_4_dense_131072_table_abi_and_p1_5_graph_replay_reset(self) -> None:
        # 1. Static AST verification that TileLang 524K kernels declare explicit StridedTensor ABI
        tl_src = (V070_UPSTREAM_DIR / "tilelang_copy.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(tl_src.count('table_stride = T.dynamic("table_stride")'), 2)
        self.assertGreaterEqual(
            tl_src.count("(total_rows, HASH_TABLE_WIDTH), (table_stride, 1), T.int32"),
            2,
        )

        # 2. Pure-stdlib ordering & unconditional 524K graph-replay reset verification via mock torch
        op_order: list[str] = []

        class _MockTensor:
            def __init__(self, n: int, shape: tuple[int, ...], base_off: int = 0, buf=None):
                self._buf = [0] * n if buf is None else buf
                self._shape = shape
                self._base = base_off

            @property
            def shape(self) -> tuple[int, ...]:
                return self._shape

            def stride(self) -> tuple[int, ...]:
                if len(self._shape) == 1:
                    return (1,)
                if len(self._shape) == 2:
                    return (self._shape[1], 1)
                return (self._shape[1] * self._shape[2], self._shape[2], 1)

            def is_contiguous(self) -> bool:
                return True

            def __getitem__(self, item):
                if isinstance(item, slice):
                    start = 0 if item.start is None else int(item.start)
                    stop = self._shape[0] if item.stop is None else int(item.stop)
                    return _MockTensor(0, (stop - start,), self._base + start, self._buf)
                raise TypeError(item)

            def view(self, *dims: int):
                return _MockTensor(0, tuple(dims), self._base, self._buf)

            def index_fill_(self, dim: int, idx_t: Any, val: int):
                assert dim == 0
                row_w = 1 if len(self._shape) == 1 else self._shape[1]
                tag = "clear_table" if row_w == 131072 else "clear_state"
                op_order.append(tag)
                for r in idx_t._buf:
                    off = self._base + int(r) * row_w
                    for k in range(row_w):
                        self._buf[off + k] = val
                return self

            def copy_(self, src: Any, non_blocking: bool = False):
                del non_blocking
                op_order.append("publish_gen")
                for i, v in enumerate(src._buf):
                    self._buf[self._base + i] = int(v)
                return self

        class _MockTorch:
            int32 = "int32"
            int64 = "int64"

            @staticmethod
            def zeros(shape, dtype=None, device=None):
                del dtype, device
                n = 1
                for d in shape:
                    n *= int(d)
                return _MockTensor(n, tuple(shape))

            @staticmethod
            def ones(shape, dtype=None, device=None):
                t = _MockTorch.zeros(shape)
                for i in range(len(t._buf)):
                    t._buf[i] = 1
                return t

            @staticmethod
            def arange(*args, **kwargs):
                del kwargs
                vals = list(range(*[int(a) for a in args]))
                t = _MockTensor(len(vals), (len(vals),))
                t._buf = vals
                return t

            @staticmethod
            def tensor(vals, dtype=None, device=None):
                del dtype, device
                lst = [int(x) for x in vals]
                t = _MockTensor(len(lst), (len(lst),))
                t._buf = lst
                return t

        cfg524 = DualWindowCopyConfig(enabled=True, enable_524k=True)
        with mock.patch.object(dw_mod, "_get_torch", return_value=_MockTorch):
            mtbl = _DualWindowGpuTable(max_reqs=10, device="cpu", config=cfg524)
            # P1-4: dense 131,072 row stride
            self.assertEqual(mtbl.table_2d.shape, (10, 131072))
            self.assertEqual(mtbl.table_2d.stride(), (131072, 1))
            self.assertEqual(mtbl.table_2d._base, 0)

            # P1-5 Repro: simulate CUDA Graph replay mutating Slot 9 on device with ZERO Python flags set!
            self.assertFalse(mtbl.host_slot_dirty[9])
            self.assertEqual(mtbl.host_indexed_gen[9], 0)
            mtbl.table_2d._buf[9 * 131072 + 7] = (1 << 18) | 1234
            mtbl.state_524k_gpu._buf[9 * 2] = 16352
            mtbl.state_524k_gpu._buf[9 * 2 + 1] = 48000

            mtbl.on_slots_reset([9])
            self.assertEqual(mtbl.host_slot_gen[9], 2)
            self.assertEqual(mtbl.slot_gen_gpu._buf[9], 2)
            self.assertEqual(mtbl.state_524k_gpu._buf[9 * 2 : 9 * 2 + 2], [0, 0])

            # Wrap ordering check (8191 -> 1): clear_table & clear_state MUST precede publish_gen!
            op_order.clear()
            mtbl.host_slot_gen[9] = COPY_524K_MAX_GEN
            mtbl.on_slots_reset([9])
            self.assertEqual(mtbl.host_slot_gen[9], 1)
            self.assertEqual(mtbl.slot_gen_gpu._buf[9], 1)
            self.assertEqual(mtbl.table_2d._buf[9 * 131072 + 7], 0)
            self.assertEqual(op_order, ["clear_table", "clear_state", "publish_gen"])

        # 3. Also verify on real PyTorch tensor storage when torch is installed
        real_torch = dw_mod._get_torch()
        if real_torch is not None:
            rtbl = _DualWindowGpuTable(
                max_reqs=10, device=real_torch.device("cpu"), config=cfg524
            )
            self.assertEqual(tuple(rtbl.table_2d.shape), (10, 131072))
            self.assertEqual(tuple(rtbl.table_2d.stride()), (131072, 1))
            self.assertTrue(rtbl.table_2d.is_contiguous())
            self.assertEqual(
                rtbl.table_2d[9].storage_offset() - rtbl.table_2d[0].storage_offset(),
                9 * 131072,
            )
            # Simulate pure graph-replay device writes on Slot 9 with clean host flags
            rtbl.table_2d[9, 42] = (1 << 18) | 999
            rtbl.state_524k_gpu[9, 0] = 16352
            rtbl.state_524k_gpu[9, 1] = 65536
            rtbl.on_slots_reset([9])
            self.assertEqual(int(rtbl.slot_gen_gpu[9].item()), 2)
            self.assertEqual(rtbl.state_524k_gpu[9].tolist(), [0, 0])


def _collect_assigned_names(target: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.update(_collect_assigned_names(elt))
    elif isinstance(target, ast.Starred):
        names.update(_collect_assigned_names(target.value))
    return names


def _audit_definite_local_assignment(file_path: Path) -> list[str]:
    """Path-sensitive Python symtable + AST definite-assignment checker for local variables."""
    import symtable

    src = file_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(file_path))
    root_st = symtable.symtable(src, str(file_path), "exec")

    st_by_key: dict[tuple[str, int], list[symtable.SymbolTable]] = {}

    def _index_st(tbl: symtable.SymbolTable) -> None:
        if tbl.get_type() == "function":
            st_by_key.setdefault((tbl.get_name(), tbl.get_lineno()), []).append(tbl)
        for child in tbl.get_children():
            _index_st(child)

    _index_st(root_st)
    issues: list[str] = []

    def _check_fn(
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        parent_defined: set[str],
    ) -> None:
        matches = st_by_key.get((fn_node.name, fn_node.lineno), [])
        local_vars: set[str] = set()
        params: set[str] = set()
        if matches:
            fn_tbl = matches.pop(0)
            for sym in fn_tbl.get_symbols():
                if sym.is_parameter():
                    params.add(sym.get_name())
                elif sym.is_local() and not sym.is_free():
                    local_vars.add(sym.get_name())
        defined: set[str] = set(params)

        def _check_expr(expr: ast.AST | None, cur: set[str], scope_locals: set[str]) -> set[str]:
            if expr is None:
                return cur
            if isinstance(expr, ast.NamedExpr):
                cur = _check_expr(expr.value, cur, scope_locals)
                return cur | _collect_assigned_names(expr.target)
            if isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load):
                if expr.id in scope_locals and expr.id not in cur:
                    issues.append(
                        f"{file_path.name}:{expr.lineno} in {fn_node.name}: "
                        f"local '{expr.id}' potentially unbound before assignment"
                    )
                return cur
            if isinstance(expr, ast.Lambda):
                lam_args = (
                    {a.arg for a in expr.args.posonlyargs}
                    | {a.arg for a in expr.args.args}
                    | {a.arg for a in expr.args.kwonlyargs}
                )
                if expr.args.vararg:
                    lam_args.add(expr.args.vararg.arg)
                if expr.args.kwarg:
                    lam_args.add(expr.args.kwarg.arg)
                _check_expr(expr.body, cur | lam_args, scope_locals - lam_args)
                return cur
            if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                comp_cur = set(cur)
                comp_locals = set(scope_locals)
                for gen in expr.generators:
                    _check_expr(gen.iter, comp_cur, comp_locals)
                    t_names = _collect_assigned_names(gen.target)
                    comp_cur |= t_names
                    comp_locals -= t_names
                    for if_clause in gen.ifs:
                        _check_expr(if_clause, comp_cur, comp_locals)
                if isinstance(expr, ast.DictComp):
                    _check_expr(expr.key, comp_cur, comp_locals)
                    _check_expr(expr.value, comp_cur, comp_locals)
                else:
                    _check_expr(expr.elt, comp_cur, comp_locals)
                return cur
            for child in ast.iter_child_nodes(expr):
                cur = _check_expr(child, cur, scope_locals)
            return cur

        def _is_terminating(stmts: list[ast.stmt]) -> bool:
            if not stmts:
                return False
            last = stmts[-1]
            if isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                return True
            if isinstance(last, ast.If):
                return bool(last.orelse) and _is_terminating(last.body) and _is_terminating(last.orelse)
            return False

        def _check_block(stmts: list[ast.stmt], cur: set[str]) -> set[str]:
            out = set(cur)
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in st.decorator_list:
                        out = _check_expr(dec, out, local_vars)
                    for d in st.args.defaults:
                        out = _check_expr(d, out, local_vars)
                    for d in st.args.kw_defaults:
                        out = _check_expr(d, out, local_vars)
                    out.add(st.name)
                    _check_fn(st, parent_defined | out)
                elif isinstance(st, ast.ClassDef):
                    for dec in st.decorator_list:
                        out = _check_expr(dec, out, local_vars)
                    for base in st.bases:
                        out = _check_expr(base, out, local_vars)
                    out.add(st.name)
                elif isinstance(st, ast.Assign):
                    out = _check_expr(st.value, out, local_vars)
                    for tgt in st.targets:
                        if isinstance(tgt, (ast.Attribute, ast.Subscript)):
                            out = _check_expr(tgt.value, out, local_vars)
                            if isinstance(tgt, ast.Subscript):
                                out = _check_expr(tgt.slice, out, local_vars)
                        else:
                            out |= _collect_assigned_names(tgt)
                elif isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        out = _check_expr(st.value, out, local_vars)
                        if isinstance(st.target, ast.Name):
                            out.add(st.target.id)
                elif isinstance(st, ast.AugAssign):
                    out = _check_expr(st.target, out, local_vars)
                    out = _check_expr(st.value, out, local_vars)
                    if isinstance(st.target, ast.Name):
                        out.add(st.target.id)
                elif isinstance(st, (ast.Import, ast.ImportFrom)):
                    for alias in st.names:
                        if alias.name != "*":
                            out.add((alias.asname or alias.name).split(".")[0])
                elif isinstance(st, ast.For):
                    out = _check_expr(st.iter, out, local_vars)
                    loop_in = out | _collect_assigned_names(st.target)
                    _check_block(st.body, loop_in)
                    _check_block(st.orelse, out)
                elif isinstance(st, ast.While):
                    out = _check_expr(st.test, out, local_vars)
                    is_true = isinstance(st.test, ast.Constant) and st.test.value is True
                    body_out = _check_block(st.body, out)
                    if is_true:
                        out = body_out
                    _check_block(st.orelse, out)
                elif isinstance(st, ast.With):
                    w_cur = set(out)
                    for item in st.items:
                        w_cur = _check_expr(item.context_expr, w_cur, local_vars)
                        if item.optional_vars is not None:
                            w_cur |= _collect_assigned_names(item.optional_vars)
                    out = _check_block(st.body, w_cur)
                elif isinstance(st, ast.If):
                    out = _check_expr(st.test, out, local_vars)
                    b_out = _check_block(st.body, out)
                    e_out = _check_block(st.orelse, out) if st.orelse else set(out)
                    b_term = _is_terminating(st.body)
                    e_term = bool(st.orelse) and _is_terminating(st.orelse)
                    if b_term and not e_term:
                        out = e_out
                    elif e_term and not b_term:
                        out = b_out
                    elif not b_term and not e_term:
                        out = b_out & e_out
                elif isinstance(st, ast.Try):
                    t_out = _check_block(st.body, out)
                    h_outs: list[set[str]] = []
                    for h in st.handlers:
                        h_in = set(out)
                        if h.name:
                            h_in.add(h.name)
                        if not _is_terminating(h.body):
                            h_outs.append(_check_block(h.body, h_in))
                    live_outs = ([] if _is_terminating(st.body) else [t_out]) + h_outs
                    merged = set.intersection(*live_outs) if live_outs else set(out)
                    if st.orelse and not _is_terminating(st.body):
                        merged = _check_block(st.orelse, t_out) & merged
                    if st.finalbody:
                        merged = _check_block(st.finalbody, merged)
                    out = merged
                elif isinstance(st, ast.Delete):
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Name):
                            out.discard(tgt.id)
                        else:
                            out = _check_expr(tgt, out, local_vars)
                elif isinstance(st, ast.Expr):
                    out = _check_expr(st.value, out, local_vars)
                elif isinstance(st, ast.Return):
                    out = _check_expr(st.value, out, local_vars)
                elif isinstance(st, ast.Raise):
                    out = _check_expr(st.exc, out, local_vars)
                    out = _check_expr(st.cause, out, local_vars)
                elif isinstance(st, ast.Assert):
                    out = _check_expr(st.test, out, local_vars)
                    out = _check_expr(st.msg, out, local_vars)
            return out

        _check_block(fn_node.body, defined)

    for top_node in tree.body:
        if isinstance(top_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_fn(top_node, set())
        elif isinstance(top_node, ast.ClassDef):
            for member in top_node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _check_fn(member, set())
    return issues


class TestRPriorityMultimodalEncoderEvictionRegression(unittest.TestCase):
    """[R] Regression tests for #478: PRIORITY multimodal running encoder evictions,
    defer cache-hit unpinning, post-fallback eviction restore, and paused-prefill
    priority-safe preemption victim selection."""

    def test_r_definite_assignment_audit_across_scheduler_mixin_and_priority_hook(
        self,
    ) -> None:
        targets = (
            PATCHES_DIR / "v061_upstream" / "scheduler.py",
            PATCHES_DIR / "v061_upstream" / "mixin.py",
            PATCHES_DIR / "spark_ds41_trellismx" / "scheduler_priority_hook.py",
        )
        for path in targets:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")
            found = _audit_definite_local_assignment(path)
            self.assertEqual(found, [], f"Definite-assignment issues in {path.name}: {found}")

    @staticmethod
    def _compile_real_scheduler_and_victim_harnesses():
        import contextlib

        sched_path = PATCHES_DIR / "v061_upstream" / "scheduler.py"
        mixin_path = PATCHES_DIR / "v061_upstream" / "mixin.py"
        sched_tree = ast.parse(sched_path.read_text(encoding="utf-8"), filename=str(sched_path))
        mixin_tree = ast.parse(mixin_path.read_text(encoding="utf-8"), filename=str(mixin_path))

        # 1. Extract real `_spark_select_preemption_victim` from `SparkSchedulerMixin`
        victim_fn_ast: ast.FunctionDef | None = None
        for node in mixin_tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "SparkSchedulerMixin":
                for m in node.body:
                    if isinstance(m, ast.FunctionDef) and m.name == "_spark_select_preemption_victim":
                        victim_fn_ast = m
                        break

        assert victim_fn_ast is not None, "Missing _spark_select_preemption_victim in mixin.py"
        victim_mod = ast.Module(body=[victim_fn_ast], type_ignores=[])
        ast.fix_missing_locations(victim_mod)

        # 2. Extract real `def _schedule_running_requests` AND post-waiting fallback/restore tail
        #    directly from `Scheduler.schedule` in `patches/v061_upstream/scheduler.py`
        sched_fn_ast: ast.FunctionDef | None = None
        for node in sched_tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "Scheduler":
                for m in node.body:
                    if isinstance(m, ast.FunctionDef) and m.name == "schedule":
                        sched_fn_ast = m
                        break

        assert sched_fn_ast is not None, "Missing Scheduler.schedule in scheduler.py"
        inner_running_fn: ast.FunctionDef | None = None
        tail_start_idx: int | None = None
        tail_end_idx: int | None = None
        for idx, stmt in enumerate(sched_fn_ast.body):
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "_schedule_running_requests":
                inner_running_fn = stmt
            elif (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.UnaryOp)
                and isinstance(stmt.test.op, ast.Not)
                and isinstance(stmt.test.operand, ast.Name)
                and stmt.test.operand.id == "defer_prefills"
            ):
                tail_start_idx = idx + 1
            elif (
                tail_start_idx is not None
                and tail_end_idx is None
                and isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == "total_num_scheduled_tokens"
            ):
                tail_end_idx = idx

        assert inner_running_fn is not None, "Missing _schedule_running_requests"
        assert tail_start_idx is not None and tail_end_idx is not None, "Missing post-waiting tail"
        tail_stmts = sched_fn_ast.body[tail_start_idx:tail_end_idx]

        wrapper_src = """
def _drive_schedule_running_and_tail(self, opts):
    token_budget = opts.get("token_budget", 8320)
    input_budget = opts.get("input_budget", 8320)
    draft_input_budget = opts.get("draft_input_budget", 8320)
    draft_slots = opts.get("draft_slots", 0)
    separate_draft_input_tokens = opts.get("separate_draft_input_tokens", 0)
    encoder_compute_budget = opts.get("encoder_compute_budget", 4096)
    num_scheduled_encoder_inputs = 0
    scheduled_encoder_inputs = {}
    running_encoder_evictions = {}
    scheduled_spec_decode_tokens = {}
    drafts_needed = False
    prefill_scheduled = False
    has_sync_kv_loads = False
    copy_rows_left = 0
    _spark_paused_req_id = opts.get("paused_req_id", None)
    _spark_seg_force_start = opts.get("seg_force_start", False)
    _spark_seg_mode = opts.get("seg_mode", "normal")
    _spark_seg_started = False
    _spark_seg_deferred_long = False
    _spark_prefill_layer_segment = None
    _spark_prefill_segment_final = True
    _spark_yield_now = 100.0
    _spark_interleave_decode_due = False
    _spark_yield_long = False
    _spark_runnable_decodes = 0
    _spark_deferred_long = []
    _spark_admitted_short = False
    _spark_prefill_tokens_scheduled = 0
    _spark_step_prefill_token_cap = None
    long_prefill_token_threshold = 8192
    pp_decode_budget = None
    scheduled_decode_running = 0
    defer_prefills = False
    scheduled_timestamp = 123.0
    iteration_details = None
    scheduled_running_reqs = []
    preempted_reqs = []
    req_to_new_blocks = {}
    num_scheduled_tokens = {}
    __INNER_PLACEHOLDER__()
    _schedule_running_requests(allow_preemption=True)
    hook_between = opts.get("after_initial_running_pass")
    if hook_between is not None:
        hook_between(num_scheduled_tokens)
    __TAIL_PLACEHOLDER__()
    return {
        "running_encoder_evictions": running_encoder_evictions,
        "scheduled_encoder_inputs": scheduled_encoder_inputs,
        "scheduled_running_reqs": scheduled_running_reqs,
        "preempted_reqs": preempted_reqs,
        "num_scheduled_tokens": num_scheduled_tokens,
        "req_to_new_blocks": req_to_new_blocks,
    }
"""
        wrapper_mod = ast.parse(wrapper_src, filename=str(sched_path))
        drv_fn = wrapper_mod.body[0]
        assert isinstance(drv_fn, ast.FunctionDef)
        new_body: list[ast.stmt] = []
        for st in drv_fn.body:
            if (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Name)
                and st.value.func.id == "__INNER_PLACEHOLDER__"
            ):
                new_body.append(inner_running_fn)
            elif (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Name)
                and st.value.func.id == "__TAIL_PLACEHOLDER__"
            ):
                new_body.extend(tail_stmts)
            else:
                new_body.append(st)
        drv_fn.body = new_body
        ast.fix_missing_locations(wrapper_mod)

        class _SchedulingPolicy:
            FCFS = "fcfs"
            PRIORITY = "priority"

        class _RequestStatus:
            WAITING = "waiting"
            RUNNING = "running"
            PREEMPTED = "preempted"

        ns: dict[str, Any] = {
            "SchedulingPolicy": _SchedulingPolicy,
            "RequestStatus": _RequestStatus,
            "record_function_or_nullcontext": contextlib.nullcontext,
        }
        exec(compile(victim_mod, str(mixin_path), "exec"), ns)
        exec(compile(wrapper_mod, str(sched_path), "exec"), ns)
        return (
            ns["_drive_schedule_running_and_tail"],
            ns["_spark_select_preemption_victim"],
            _SchedulingPolicy,
            _RequestStatus,
        )

    def test_r_preemption_victim_never_inverts_priority_or_fcfs_with_paused_prefill(
        self,
    ) -> None:
        _, select_victim, Policy, _ = self._compile_real_scheduler_and_victim_harnesses()

        fake_rq_mod = types.ModuleType("vllm.v1.core.sched.request_queue")
        fake_rq_mod.SchedulingPolicy = Policy  # type: ignore[attr-defined]
        stub_mods = {
            "vllm": types.ModuleType("vllm"),
            "vllm.v1": types.ModuleType("vllm.v1"),
            "vllm.v1.core": types.ModuleType("vllm.v1.core"),
            "vllm.v1.core.sched": types.ModuleType("vllm.v1.core.sched"),
            "vllm.v1.core.sched.request_queue": fake_rq_mod,
        }

        def _req(rid: str, prio: int, arr: float):
            return types.SimpleNamespace(request_id=rid, priority=prio, arrival_time=arr)

        with mock.patch.dict(sys.modules, stub_mods):
            # 1. PRIORITY + active _paused_prefill: low-priority (+10) MUST self-preempt
            #    instead of preempting router (-10) or paused chat (0)!
            r_router = _req("router", -10, 1.0)
            r_paused = _req("chat_paused", 0, 2.0)
            r_compact = _req("compact", 10, 3.0)
            sched_p = types.SimpleNamespace(
                policy=Policy.PRIORITY,
                _paused_prefill=types.SimpleNamespace(req_id="chat_paused"),
                running=[r_router, r_paused, r_compact],
            )
            self.assertIs(select_victim(sched_p, r_compact), r_compact)

            # 2. PRIORITY + active low-prio _paused_prefill (+10, t=1.0) and non-paused bg (+10, t=2.0):
            #    high-prio router (-10) preempts non-paused bg FIRST, then paused prefill SECOND!
            r_paused_low = _req("bg_paused", 10, 1.0)
            r_bg_other = _req("bg_other", 10, 2.0)
            r_hi = _req("router_hi", -10, 3.0)
            sched_p2 = types.SimpleNamespace(
                policy=Policy.PRIORITY,
                _paused_prefill=types.SimpleNamespace(req_id="bg_paused"),
                running=[r_paused_low, r_bg_other, r_hi],
            )
            self.assertIs(select_victim(sched_p2, r_hi), r_bg_other)
            sched_p2.running.remove(r_bg_other)
            self.assertIs(select_victim(sched_p2, r_hi), r_paused_low)

            # 3. FCFS + active _paused_prefill: current_request NEVER preempts older idx < cur_idx!
            r0_old = _req("old", 0, 1.0)
            r1_cur = _req("cur", 0, 2.0)
            r2_pau = _req("pau", 0, 3.0)
            sched_f = types.SimpleNamespace(
                policy=Policy.FCFS,
                _paused_prefill=types.SimpleNamespace(req_id="pau"),
                running=[r0_old, r1_cur, r2_pau],
            )
            self.assertIs(select_victim(sched_f, r1_cur), r2_pau)
            sched_f.running = [r0_old, r2_pau, r1_cur]
            self.assertIs(select_victim(sched_f, r1_cur), r1_cur)

    def test_r_priority_running_multimodal_eviction_req0_stale_key_defer_and_fallback_restore(
        self,
    ) -> None:
        drive_fn, select_victim, Policy, Status = (
            self._compile_real_scheduler_and_victim_harnesses()
        )

        fake_rq_mod = types.ModuleType("vllm.v1.core.sched.request_queue")
        fake_rq_mod.SchedulingPolicy = Policy  # type: ignore[attr-defined]
        stub_mods = {
            "vllm": types.ModuleType("vllm"),
            "vllm.v1": types.ModuleType("vllm.v1"),
            "vllm.v1.core": types.ModuleType("vllm.v1.core"),
            "vllm.v1.core.sched": types.ModuleType("vllm.v1.core.sched"),
            "vllm.v1.core.sched.request_queue": fake_rq_mod,
        }

        class _FakeEncoderCacheManager:
            def __init__(self) -> None:
                self.freed: list[str] = []
                self.restored_calls: list[dict[str, int]] = []
                self.freed_inputs: list[tuple[str, int]] = []
                self.allocated_inputs: list[tuple[str, int]] = []
                self.rolled_back: list[tuple[str, list[int]]] = []

            def commit_evictions(self, evictions: list[tuple[str, int]]) -> None:
                for mm_hash, _ in evictions:
                    self.freed.append(mm_hash)

            def allocate(self, req: Any, input_id: int) -> None:
                self.allocated_inputs.append((req.request_id, input_id))

            def free_encoder_input(self, req: Any, input_id: int) -> None:
                self.freed_inputs.append((req.request_id, input_id))

            def try_rollback_allocations(self, req: Any, input_ids: list[int]) -> bool:
                self.rolled_back.append((req.request_id, list(input_ids)))
                return True

            def restore_unused_evictions(self, evictions: dict[str, int]) -> None:
                self.restored_calls.append(dict(evictions))
                if evictions:
                    self.freed = [h for h in self.freed if h not in evictions]

            def free(self, req: Any) -> None:
                del req

        def _make_req(
            rid: str,
            *,
            prio: int = 0,
            arr: float = 1.0,
            has_mm: bool = False,
            evictions: list[tuple[str, int]] | None = None,
            cache_hits: list[int] | None = None,
            is_prefill: bool = False,
        ) -> Any:
            return types.SimpleNamespace(
                request_id=rid,
                priority=prio,
                arrival_time=arr,
                status=Status.RUNNING,
                is_prefill_chunk=is_prefill,
                next_decode_eligible_step=0,
                num_tokens_with_spec=10,
                num_tokens=10,
                num_output_placeholders=0,
                num_computed_tokens=9 if not is_prefill else 0,
                has_encoder_inputs=has_mm,
                spec_token_ids=[],
                _evictions=list(evictions or ()),
                _cache_hits=list(cache_hits or ()),
                get_num_encoder_embeds=lambda _i: 128,
            )

        def _make_scheduler(
            running: list[Any],
            *,
            kv_free_blocks: int = 10,
            defer_first_pass_ids: set[str] | None = None,
        ) -> Any:
            ecm = _FakeEncoderCacheManager()
            kv_state = {"free": kv_free_blocks}
            deferred_once: set[str] = set()
            defer_targets = set(defer_first_pass_ids or ())

            class _KV:
                @staticmethod
                def allocate_slots(req: Any, num_new_tokens: int, **kwargs: Any):
                    del num_new_tokens, kwargs
                    if kv_state["free"] <= 0:
                        return None
                    kv_state["free"] -= 1
                    return [f"blk_{req.request_id}"]

            sched = types.SimpleNamespace()
            sched.policy = Policy.PRIORITY
            sched.running = running
            sched.current_step = 0
            sched.copy_drafts = False
            sched.max_model_len = 524288
            sched.num_sampled_tokens_per_step = 1
            sched.need_mamba_block_aligned_split = False
            sched.is_mm_encoder_only = False
            sched.is_encoder_decoder = False
            sched.num_prefill_lookahead = 0
            sched.num_lookahead_tokens = 0
            sched.connector = None
            sched.ec_connector = None
            sched.requires_kv_delivery = False
            sched._prefill_segment_defer_steps = 0
            sched._spark_first_decode_due_step = False
            sched.scheduler_config = types.SimpleNamespace(
                align_prefill_chunks=False,
                long_prefill_token_threshold=8192,
            )
            sched.encoder_cache_manager = ecm
            sched.kv_cache_manager = _KV()
            sched._needs_no_more_steps = lambda _r: False
            sched._ec_transfer_pending = lambda _r, _n: False
            sched._spark_context_aware_chunk_threshold = lambda _r, thr, _nd: thr
            sched._max_decode_new_tokens = lambda _r: None
            sched._reserve_prefill_lookahead = lambda _r, _c, n: n
            sched._request_blocks_can_be_freed = lambda _r: True
            sched._drafts_unused = lambda _r, _c, _n: True

            def _plan_seg(req: Any, *_a: Any, **_kw: Any):
                if req.request_id in defer_targets and req.request_id not in deferred_once:
                    deferred_once.add(req.request_id)
                    return ("defer", False, ())
                return ("none", False, ())

            sched._spark_plan_prefill_segment = _plan_seg
            sched._spark_select_preemption_victim = (
                lambda cur_req: select_victim(sched, cur_req)
            )

            def _preempt(req: Any, _ts: float, drop_stale_output: bool = False) -> None:
                del drop_stale_output
                req.status = Status.PREEMPTED
                kv_state["free"] += 1
                ecm.free(req)

            sched._preempt_request = _preempt

            def _plan_enc(
                req: Any,
                _comp: int,
                num_new_tokens: int,
                enc_budget: int,
                shift_computed_tokens: int = 0,
                *,
                publication_inputs: Any = None,
                new_cache_hits: list[int] | None = None,
            ):
                del shift_computed_tokens, publication_inputs
                if new_cache_hits is not None and req._cache_hits:
                    new_cache_hits.extend(req._cache_hits)
                sched_ids = [0] if req._evictions else []
                new_budget = enc_budget - (128 if sched_ids else 0)
                return (sched_ids, num_new_tokens, new_budget, [], [], list(req._evictions))

            def _alloc_enc(
                req: Any,
                local_ids: list[int],
                ext_ids: list[int],
                dup_ids: list[int],
                evictions: list[tuple[str, int]],
            ) -> None:
                del ext_ids, dup_ids
                ecm.commit_evictions(evictions)
                for iid in local_ids:
                    ecm.allocate(req, iid)

            sched._plan_encoder_inputs = _plan_enc
            sched._allocate_encoder_inputs = _alloc_enc
            return sched

        with mock.patch.dict(sys.modules, stub_mods):
            # (a) Direct P0 reproducer: req_index == 0 running multimodal request with evictions
            #     under SchedulingPolicy.PRIORITY (previously crashed with UnboundLocalError!)
            mm0 = _make_req(
                "mm_0",
                prio=0,
                arr=1.0,
                has_mm=True,
                evictions=[("mm_hash_0", 256)],
                is_prefill=True,
            )
            s_a = _make_scheduler([mm0], kv_free_blocks=4)
            out_a = drive_fn(s_a, {})
            self.assertEqual(out_a["num_scheduled_tokens"], {"mm_0": 10})
            self.assertEqual(
                out_a["running_encoder_evictions"],
                {"mm_0": [("mm_hash_0", 256)]},
            )
            self.assertEqual(s_a.encoder_cache_manager.freed, ["mm_hash_0"])

            # (b) Loop-carried stale-key corruption + priority preemption restore:
            #     req0 ("txt_0", prio=-10) runs first; req1 ("mm_1", prio=+10) plans & commits
            #     eviction ("mm_hash_A", 256); req2 ("hi_2", prio=-5) runs out of KV blocks,
            #     preempts req1 ("mm_1"), and restore_unused_evictions MUST restore "mm_hash_A"!
            txt0 = _make_req("txt_0", prio=-10, arr=1.0, has_mm=False)
            mm1 = _make_req(
                "mm_1",
                prio=10,
                arr=2.0,
                has_mm=True,
                evictions=[("mm_hash_A", 256)],
                is_prefill=True,
            )
            hi2 = _make_req("hi_2", prio=-5, arr=3.0, has_mm=False)
            s_b = _make_scheduler([txt0, mm1, hi2], kv_free_blocks=2)
            out_b = drive_fn(s_b, {})
            self.assertEqual(set(out_b["num_scheduled_tokens"].keys()), {"txt_0", "hi_2"})
            self.assertNotIn("txt_0", out_b["running_encoder_evictions"])
            self.assertEqual(
                out_b["running_encoder_evictions"],
                {"mm_1": [("mm_hash_A", 256)]},
            )
            self.assertEqual([r.request_id for r in out_b["preempted_reqs"]], ["mm_1"])
            self.assertEqual(
                s_b.encoder_cache_manager.restored_calls,
                [{"mm_hash_A": 256}],
            )
            self.assertEqual(s_b.encoder_cache_manager.freed, [])

            # (c) `_seg_action == "defer"` unpins `new_cache_hits` + pops uncommitted eviction,
            #     AND post-waiting `_spark_seg_force_start` fallback preemption still runs
            #     `restore_unused_evictions` afterward!
            mm_low = _make_req(
                "mm_low",
                prio=10,
                arr=1.0,
                has_mm=True,
                evictions=[("mm_hash_B", 128)],
                cache_hits=[3],
                is_prefill=True,
            )
            hi_pref = _make_req("hi_pref", prio=-10, arr=2.0, has_mm=False, is_prefill=True)
            s_c = _make_scheduler(
                [mm_low, hi_pref],
                kv_free_blocks=1,
                defer_first_pass_ids={"mm_low", "hi_pref"},
            )
            first_pass_snapshot: dict[str, Any] = {}

            def _after_first_pass(num_sched: dict[str, int]) -> None:
                first_pass_snapshot["scheduled"] = dict(num_sched)
                first_pass_snapshot["freed_inputs"] = list(
                    s_c.encoder_cache_manager.freed_inputs
                )

            out_c = drive_fn(
                s_c,
                {
                    "seg_force_start": True,
                    "after_initial_running_pass": _after_first_pass,
                },
            )
            # During first pass, mm_low hit `_seg_action == "defer"` and unpinned cache hit 3
            self.assertEqual(first_pass_snapshot["scheduled"], {})
            self.assertEqual(first_pass_snapshot["freed_inputs"], [("mm_low", 3)])
            # During fallback `_schedule_running_requests(allow_preemption=True)`, mm_low
            # scheduled (1 KV block), then hi_pref preempted mm_low, and restore_unused_evictions
            # (now AFTER fallback!) restored mm_hash_B!
            self.assertEqual(list(out_c["num_scheduled_tokens"].keys()), ["hi_pref"])
            self.assertEqual([r.request_id for r in out_c["preempted_reqs"]], ["mm_low"])
            self.assertEqual(
                s_c.encoder_cache_manager.restored_calls,
                [{"mm_hash_B": 128}],
            )
            self.assertEqual(s_c.encoder_cache_manager.freed, [])


class TestV070StdlibOnlySubprocessGate(unittest.TestCase):
    def test_entire_v070_spec_suite_passes_with_numpy_and_torch_blocked(self) -> None:
        if os.environ.get("_V070_SPEC_STDLIB_SUBPROC") == "1":
            return
        code = (
            "import os, sys, unittest\n"
            "os.environ['_V070_SPEC_STDLIB_SUBPROC'] = '1'\n"
            "sys.modules['numpy'] = None\n"
            "sys.modules['torch'] = None\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            f"sys.path.insert(0, {str(PATCHES_DIR)!r})\n"
            "suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_v070_spec')\n"
            "res = unittest.TextTestRunner(verbosity=2).run(suite)\n"
            "sys.exit(0 if res.wasSuccessful() else 1)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
