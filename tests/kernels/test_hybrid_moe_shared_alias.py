#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for oversize SP-prefill eager_shared in-place aliasing in hybrid_moe.py."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCHES_DIR = REPO_ROOT / "patches"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


class _RecordingRuntime:
    def __init__(self) -> None:
        self.last_p8_out = None
        self.last_skip_zero_scatter = None

    def scratch_specs(self, device, m, config):
        return (SimpleNamespace(nbytes=1024),)

    def __call__(self, x_bf16, weights_f32, ids_i32, p8_out, **kwargs):
        self.last_p8_out = p8_out
        self.last_skip_zero_scatter = kwargs.get("skip_zero_scatter")
        if self.last_skip_zero_scatter:
            p8_out.add_(x_bf16)
        else:
            p8_out.copy_(x_bf16)


@unittest.skipUnless(_has_torch(), "torch not installed on this host")
class TestHybridMoeSharedAlias(unittest.TestCase):
    def _make_adapter(self, *, prepared_max_tokens: int = 4):
        from spark_ds41_trellismx import hybrid_moe as hm

        rt = _RecordingRuntime()
        adapter = object.__new__(hm.TrellisMXTileLangHybridExperts)
        adapter.layer_idx = 33
        adapter._runtime = rt
        adapter._max_scratch_nbytes = 1024
        adapter._launch_config = None
        adapter._prepared_max_tokens = prepared_max_tokens
        adapter._workspace_pool = hm._SharedP8WorkspacePool()
        adapter._expert_budget_ctrl = None
        adapter._num_experts = 384
        adapter.fold_shared = True
        adapter.defer_combine = True
        adapter.deferred_combine = None
        return adapter, rt

    def test_oversize_defer_combine_aliases_eager_shared_bit_exact(self) -> None:
        import torch

        m, hidden = 7, 32  # odd m > prepared_max_tokens=4 (oversize SP prefill)
        x = torch.randn((m, hidden), dtype=torch.bfloat16)
        shared_orig = torch.randn((m, hidden), dtype=torch.bfloat16)
        ids = torch.zeros((m, 2), dtype=torch.int32)
        w = torch.full((m, 2), 0.5, dtype=torch.float32)

        # Reference: aliasing disabled
        adapter_ref, rt_ref = self._make_adapter(prepared_max_tokens=4)
        shared_ref = shared_orig.clone()
        adapter_ref.combine_addend = shared_ref
        with mock.patch.dict(os.environ, {"SPARK_TRELLISMX_ALIAS_SHARED_OUT": "0"}):
            adapter_ref.apply(None, x, topk_weights=w, topk_ids=ids)
        self.assertIsNot(rt_ref.last_p8_out, shared_ref)
        self.assertTrue(rt_ref.last_skip_zero_scatter)
        self.assertTrue(torch.equal(shared_ref, shared_orig))
        rows_ref = torch.full((4, hidden), 99.0, dtype=torch.bfloat16)
        adapter_ref.deferred_combine(4, 8, rows_ref)

        # Aliased: default ON
        adapter_al, rt_al = self._make_adapter(prepared_max_tokens=4)
        shared_al = shared_orig.clone()
        adapter_al.combine_addend = shared_al
        with mock.patch.dict(os.environ, {"SPARK_TRELLISMX_ALIAS_SHARED_OUT": "1"}):
            adapter_al.apply(None, x, topk_weights=w, topk_ids=ids)
        if (shared_al.data_ptr() % 16) == 0:
            self.assertIs(rt_al.last_p8_out, shared_al)
        self.assertTrue(rt_al.last_skip_zero_scatter)
        rows_al = torch.full((4, hidden), 99.0, dtype=torch.bfloat16)
        adapter_al.deferred_combine(4, 8, rows_al)
        self.assertTrue(torch.equal(rows_al.view(torch.int16), rows_ref.view(torch.int16)))
        # Trailing pad row (index 3, since m=7, slice 4..8) must be zeroed
        self.assertTrue(torch.equal(rows_al[3], torch.zeros(hidden, dtype=torch.bfloat16)))

    def test_no_alias_when_not_oversize_or_storage_overlaps_input(self) -> None:
        import torch

        hidden = 32
        # Case 1: not oversize (m <= prepared_max_tokens) -> never alias
        adapter1, rt1 = self._make_adapter(prepared_max_tokens=16)
        x1 = torch.ones((4, hidden), dtype=torch.bfloat16)
        sh1 = torch.full((4, hidden), 3.0, dtype=torch.bfloat16)
        adapter1.combine_addend = sh1
        with mock.patch.dict(os.environ, {"SPARK_TRELLISMX_ALIAS_SHARED_OUT": "1"}):
            adapter1.apply(
                None,
                x1,
                topk_weights=torch.full((4, 2), 0.5, dtype=torch.float32),
                topk_ids=torch.zeros((4, 2), dtype=torch.int32),
            )
        self.assertIsNot(rt1.last_p8_out, sh1)
        self.assertTrue(torch.equal(sh1, torch.full((4, hidden), 3.0, dtype=torch.bfloat16)))

        # Case 2: oversize, but eager_shared shares storage with x -> must NOT alias
        adapter2, rt2 = self._make_adapter(prepared_max_tokens=4)
        backing = torch.ones((16, hidden), dtype=torch.bfloat16)
        x2 = backing[:8]
        sh2 = backing[8:]  # same underlying storage
        adapter2.combine_addend = sh2
        with mock.patch.dict(os.environ, {"SPARK_TRELLISMX_ALIAS_SHARED_OUT": "1"}):
            adapter2.apply(
                None,
                x2,
                topk_weights=torch.full((8, 2), 0.5, dtype=torch.float32),
                topk_ids=torch.zeros((8, 2), dtype=torch.int32),
            )
        self.assertIsNot(rt2.last_p8_out, sh2)

        # Case 3: oversize, wrong dtype (float32) -> must NOT alias
        adapter3, rt3 = self._make_adapter(prepared_max_tokens=4)
        x3 = torch.ones((8, hidden), dtype=torch.bfloat16)
        sh3 = torch.full((8, hidden), 2.0, dtype=torch.float32)
        adapter3.combine_addend = sh3
        with mock.patch.dict(os.environ, {"SPARK_TRELLISMX_ALIAS_SHARED_OUT": "1"}):
            adapter3.apply(
                None,
                x3,
                topk_weights=torch.full((8, 2), 0.5, dtype=torch.float32),
                topk_ids=torch.zeros((8, 2), dtype=torch.int32),
            )
        self.assertIsNot(rt3.last_p8_out, sh3)
        self.assertTrue(torch.equal(sh3, torch.full((8, hidden), 2.0, dtype=torch.float32)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
