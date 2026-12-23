# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for v0.6.0 hooks (dynamic mixed prefill, CopyFirst, P8 DirectMesh & Prepack sources)."""

from __future__ import annotations

from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = ROOT / "patches"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))

from spark_ds41_trellismx.copy_first_hook import (
    install_copy_first_hook,
    should_skip_dspark_for_copy_first,
)
from spark_ds41_trellismx.dynamic_mixed_prefill_hook import (
    DynamicMixedPrefillConfig,
    compute_dynamic_mixed_chunk_threshold,
    install_dynamic_mixed_prefill_hook,
)
from spark_ds41_trellismx.p8_direct_roce import render_p8_roce_cuda_source
from spark_ds41_trellismx.p8_prepack_input import render_p8_prepack_cuda_source


class TestV06Hooks(unittest.TestCase):
    def test_dynamic_mixed_prefill_idle_vs_mixed(self) -> None:
        cfg = DynamicMixedPrefillConfig(
            enabled=True,
            mixed_chunk_tokens=4096,
            high_concurrency_threshold=6,
            high_concurrency_chunk_tokens=2048,
        )
        # Idle: untouched full 8192 cold prefill
        self.assertEqual(compute_dynamic_mixed_chunk_threshold(8192, 0, cfg), 8192)
        # Mixed 1..5 active decodes: capped to 4096
        self.assertEqual(compute_dynamic_mixed_chunk_threshold(8192, 1, cfg), 4096)
        self.assertEqual(compute_dynamic_mixed_chunk_threshold(8192, 4, cfg), 4096)
        # Respects tighter upstream deep-context cap
        self.assertEqual(compute_dynamic_mixed_chunk_threshold(2048, 4, cfg), 2048)
        # High concurrency >= 6: capped to 2048
        self.assertEqual(compute_dynamic_mixed_chunk_threshold(8192, 6, cfg), 2048)
        # Disabled or zero base threshold
        self.assertEqual(compute_dynamic_mixed_chunk_threshold(0, 4, cfg), 0)
        self.assertEqual(
            compute_dynamic_mixed_chunk_threshold(
                8192, 4, DynamicMixedPrefillConfig(enabled=False)
            ),
            8192,
        )

    def test_dynamic_mixed_prefill_hook_install_idempotent(self) -> None:
        class FakeSched:
            def _spark_context_aware_chunk_threshold(self, req, base_thr, num_dec):
                return base_thr

        cfg = DynamicMixedPrefillConfig(enabled=True, mixed_chunk_tokens=4096)
        self.assertTrue(install_dynamic_mixed_prefill_hook(FakeSched, config=cfg))
        self.assertTrue(install_dynamic_mixed_prefill_hook(FakeSched, config=cfg))
        s = FakeSched()
        self.assertEqual(s._spark_context_aware_chunk_threshold(None, 8192, 0), 8192)
        self.assertEqual(s._spark_context_aware_chunk_threshold(None, 8192, 4), 4096)

    def test_copy_first_predicate_and_hook(self) -> None:
        class FakeBatch:
            def __init__(self, has_prefill, sched):
                self.has_prefill = has_prefill
                self.num_reqs = len(sched)
                self.num_scheduled_tokens = list(sched)

        # Prose DSpark steps (<= 6) never skip
        self.assertFalse(should_skip_dspark_for_copy_first(FakeBatch(False, [6]), 5, 5))
        self.assertFalse(
            should_skip_dspark_for_copy_first(FakeBatch(False, [12, 6]), 5, 5)
        )
        # Prefill steps never skip
        self.assertFalse(
            should_skip_dspark_for_copy_first(FakeBatch(True, [12]), 5, 5)
        )
        # Active copy streak (> 6 for all reqs) skips
        self.assertTrue(should_skip_dspark_for_copy_first(FakeBatch(False, [7]), 5, 5))
        self.assertTrue(
            should_skip_dspark_for_copy_first(FakeBatch(False, [12, 20]), 5, 5)
        )

        class FakeTensor:
            def __init__(self, rows, cols):
                self.data = [[1.0] * cols for _ in range(rows)]
                self._slice = None

            def __getitem__(self, sl):
                sub = FakeTensor(0, 0)
                sub.data = self.data
                sub._slice = sl
                return sub

            def fill_(self, v):
                rows = self.data[self._slice] if self._slice is not None else self.data
                for r in rows:
                    for i in range(len(r)):
                        r[i] = v

            def zero_(self):
                self.fill_(0.0)

        calls = []

        class FakeSpec:
            def __init__(self):
                self.speculative_config = types.SimpleNamespace(copy_drafts=object())
                self.num_speculative_steps = 5
                self.draft_tokens = FakeTensor(4, 5)
                self.draft_token_confidence_probs = FakeTensor(4, 5)

            def propose(self, input_batch, num_speculative_tokens=None):
                calls.append(num_speculative_tokens)
                return self.draft_tokens[: input_batch.num_reqs]

        self.assertTrue(install_copy_first_hook(FakeSpec))
        spec = FakeSpec()
        spec.propose(FakeBatch(False, [6]), num_speculative_tokens=5)
        self.assertEqual(calls[-1], 5)
        spec.propose(FakeBatch(False, [12, 9]), num_speculative_tokens=5)
        self.assertEqual(calls[-1], 0)
        for r in spec.draft_tokens.data[:2]:
            self.assertTrue(all(x == -1 for x in r))
        for r in spec.draft_token_confidence_probs.data[:2]:
            self.assertTrue(all(x == 0.0 for x in r))

    def test_p8_roce_and_prepack_cuda_source_render(self) -> None:
        src_no_roce = render_p8_roce_cuda_source(
            topk=6, hidden=5120, experts=384, intermediate=1152
        )
        self.assertIn("#define P8_TOPK 6", src_no_roce)
        self.assertIn("#define ENABLE_DIRECT_ROCE 0", src_no_roce)
        self.assertIn("p8_banded_fp16_sh1", src_no_roce)

        src_roce = render_p8_roce_cuda_source(
            topk=6,
            hidden=5120,
            experts=384,
            intermediate=1152,
            direct_roce_header="// fake roce header\n",
        )
        self.assertIn("#define ENABLE_DIRECT_ROCE 1", src_roce)
        self.assertIn("p8_roce_fp32_sh2", src_roce)

        src_prepack = render_p8_prepack_cuda_source(hidden=5120)
        self.assertIn("#define P8_HIDDEN 5120", src_prepack)
        self.assertIn("p8_prepack_mxfp8_1plane", src_prepack)


if __name__ == "__main__":
    unittest.main()
