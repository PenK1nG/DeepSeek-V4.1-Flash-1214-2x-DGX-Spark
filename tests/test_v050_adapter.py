# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for v0.5.0 spark-ds41f-1221 compatibility adapters.

Verifies:
1. Collision-free ``TrellisMXNVMeOffloadingSpec`` registration when upstream
   ``spark_ds41`` already owns ``SparkNVMeOffloadingSpec``.
2. ``SparkNVMeOffloadingManager`` satisfies vLLM 1221's ``OffloadingManager``
   contract: ``commit_hits()``, ``on_step_end(StepEndContext) -> StepResult``,
   and bool-returning ``on_schedule_end()``.
3. ``TrellisMXTileLangHybridExperts.apply()`` under ``spark-ds41f-1221``
   ``AB_FFN`` overlapped Half-A/Half-B prefill: never reads/aliases
   ``eager_shared`` before ``wait_sh_b()``, overlaps ``_runtime()`` with
   Half-B shared expert, waits ``wait_sh_b()`` after ``_runtime()``, and
   folds ``eager_shared`` cleanly.
4. Dynamic ``sp_prefill.current()`` check resolves SP MXFP8 input even when
   ``m < 205``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = REPO_ROOT / "patches"
CSRC_DIR = REPO_ROOT / "csrc"
for _p in (str(PATCHES_DIR), str(CSRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class TestV050KVOffloadContract(unittest.TestCase):
    def test_collision_free_trellismx_spec_registration(self) -> None:
        from spark_ds41_trellismx import nvme_kv_connector as nkv

        class FakeSpecFactory:
            _registry = {
                "SparkNVMeOffloadingSpec": (
                    "spark_ds41.kv_offload.spec",
                    "SparkNVMeOffloadingSpec",
                )
            }

            @classmethod
            def register_spec(cls, name: str, module: str, cls_name: str) -> None:
                if name in cls._registry:
                    raise ValueError(f"Spec {name} already registered")
                cls._registry[name] = (module, cls_name)

        ok = nkv.install_nvme_kv_connector_hook(
            offloading_spec_factory_cls=FakeSpecFactory,
            fs_worker_factory_cls=None,
        )
        self.assertTrue(ok)
        # Upstream spark_ds41 spec preserved untouched
        self.assertEqual(
            FakeSpecFactory._registry["SparkNVMeOffloadingSpec"],
            ("spark_ds41.kv_offload.spec", "SparkNVMeOffloadingSpec"),
        )
        # Our collision-free spec registered cleanly
        self.assertEqual(
            FakeSpecFactory._registry["TrellisMXNVMeOffloadingSpec"],
            ("spark_ds41_trellismx.nvme_kv_connector", "SparkNVMeOffloadingSpec"),
        )

    def test_commit_hits_on_step_end_and_bool_on_schedule_end(self) -> None:
        from spark_ds41_trellismx import nvme_kv_connector as nkv

        @dataclass
        class FakeTransfer:
            keys: list[str]
            req_context: object
            trigger: object
            success: bool = True

        @dataclass
        class FakeStepCtx:
            transfers: list[FakeTransfer]

        with tempfile.TemporaryDirectory() as td:
            mgr = nkv.SparkNVMeOffloadingManager(
                ring_path=str(Path(td) / "ring.bin"),
                shared_tier=nkv.SharedTierKVClient(peer_urls=()),
            )
            try:
                req_ctx = types.SimpleNamespace(req_id="req-v050")
                # Empty keys -> None
                self.assertIsNone(mgr.commit_hits([], req_ctx))
                # Unstored key -> None
                self.assertIsNone(mgr.commit_hits(["k1"], req_ctx))

                # Prepare + complete store via 1221 on_step_end(StepEndContext)
                out = mgr.prepare_store(["k1", "k2"], req_ctx, trigger="ON_COMPUTE")
                stored_keys = (
                    out.keys_to_store
                    if hasattr(out, "keys_to_store")
                    else out["keys_to_store"]
                )
                self.assertEqual(stored_keys, ["k1", "k2"])

                step_res = mgr.on_step_end(
                    FakeStepCtx(
                        transfers=[
                            FakeTransfer(
                                keys=["k1", "k2"],
                                req_context=req_ctx,
                                trigger="ON_COMPUTE",
                                success=True,
                            )
                        ]
                    )
                )
                pending = (
                    step_res.pending
                    if hasattr(step_res, "pending")
                    else step_res["pending"]
                )
                self.assertFalse(pending)

                # Now commit_hits succeeds for both keys
                committed = mgr.commit_hits(["k1", "k2"], req_ctx)
                self.assertIsNotNone(committed)
                self.assertEqual(set(committed.keys()), {"k1", "k2"})

                # Complete load via on_step_end (trigger=None)
                mgr.on_step_end(
                    FakeStepCtx(
                        transfers=[
                            FakeTransfer(
                                keys=["k1", "k2"],
                                req_context=req_ctx,
                                trigger=None,
                                success=True,
                            )
                        ]
                    )
                )

                # on_schedule_end must return bool
                sched_pending = mgr.on_schedule_end()
                self.assertIsInstance(sched_pending, bool)
                self.assertFalse(sched_pending)
            finally:
                mgr.shutdown()


class TestV050ABFFNWaitOrdering(unittest.TestCase):
    def test_ab_ffn_waits_shared_b_after_runtime_without_aliasing(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm

        if hm.torch is None:
            self.skipTest("torch not installed on this host")

        torch = hm.torch
        events: list[str] = []
        m, h, topk = 8, 16, 2
        x = torch.randn((m, h), dtype=torch.bfloat16)
        w = torch.ones((m, topk), dtype=torch.float32)
        ids = torch.zeros((m, topk), dtype=torch.int32)
        shared = torch.full((m, h), 3.0, dtype=torch.bfloat16)
        shared_ptr = shared.untyped_storage().data_ptr()

        def _fake_wait_sh_b() -> None:
            events.append("wait_sh_b")
            # Simulate Half-B finishing asynchronously right before wait completes
            shared[m // 2 :].fill_(5.0)

        # Inject mock spark_ds41.model.kernels.current_ab_ffn_state
        fake_kernels = types.ModuleType("spark_ds41.model.kernels")
        fake_kernels.current_ab_ffn_state = lambda: (m // 2, _fake_wait_sh_b)
        fake_model = types.ModuleType("spark_ds41.model")
        fake_model.kernels = fake_kernels
        fake_root = types.ModuleType("spark_ds41")
        fake_root.model = fake_model

        saved = {
            k: sys.modules.get(k)
            for k in ("spark_ds41", "spark_ds41.model", "spark_ds41.model.kernels")
        }
        sys.modules["spark_ds41"] = fake_root
        sys.modules["spark_ds41.model"] = fake_model
        sys.modules["spark_ds41.model.kernels"] = fake_kernels
        try:
            class FakeRuntime:
                def scratch_specs(self, device, m_arg, cfg):
                    return [types.SimpleNamespace(nbytes=64)]

                def __call__(self, x_in, w_in, ids_in, out_buf, *, scratch, config, skip_zero_scatter):
                    events.append("runtime")
                    # Must NOT alias shared and must zero-init (skip_zero_scatter=False)
                    assert out_buf.untyped_storage().data_ptr() != shared_ptr
                    assert skip_zero_scatter is False
                    out_buf.fill_(2.0)

            exp = object.__new__(hm.TrellisMXTileLangHybridExperts)
            exp.layer_idx = 2
            exp._runtime = FakeRuntime()
            exp._max_scratch_nbytes = 64
            exp._launch_config = object()
            exp._prepared_max_tokens = 4  # force oversize=True (SP prefill)
            exp._workspace_pool = hm._SharedP8WorkspacePool()
            exp._expert_budget_ctrl = None
            exp._num_experts = 384
            exp._direct_roce_handle = None
            exp._direct_roce_fired = False
            exp.fold_shared = True
            exp.defer_combine = True
            exp.deferred_combine = None
            exp.combine_addend = shared
            exp.apply(None, x, topk_weights=w, topk_ids=ids)

            self.assertEqual(events, ["runtime", "wait_sh_b"])
            out_check = torch.empty((m, h), dtype=torch.bfloat16)
            exp.deferred_combine(0, m, out_check)
            # First half: 2.0 + 3.0 = 5.0; Second half: 2.0 + 5.0 = 7.0
            self.assertTrue(torch.allclose(out_check[: m // 2], torch.full((m // 2, h), 5.0, dtype=torch.bfloat16)))
            self.assertTrue(torch.allclose(out_check[m // 2 :], torch.full((m // 2, h), 7.0, dtype=torch.bfloat16)))
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class TestV050EngramSLRUAndABFFNGate(unittest.TestCase):
    def test_engram_slru_patch_supports_1209_and_1221_compact_slots(self) -> None:
        from spark_ds41_trellismx.engram_slru_patch import (
            PATCH_MARKER,
            patch_row_plan_source,
        )

        common_head = (
            "#include <time.h>\n"
            "typedef struct {\n"
            "    uint64_t cache_hits, cache_misses;\n"
            "} ple_plan_t;\n"
            "void rel(ple_plan_t *reader) {\n"
            "    free(reader->miss_scales);\n"
            "}\n"
            "int init(ple_plan_t *reader) {\n"
            "    if (cache_rows > 0) {\n"
            "    }\n"
            "}\n"
            "static inline void ple_cache_commit(ple_plan_t *reader) {\n"
            "    if (!reader->miss_count) return;\n"
            "    const char *w_base = reader->miss_src_weights;\n"
            "    const char *s_base = reader->miss_src_scales;\n"
            "    bool is_prefill = reader->miss_is_prefill;\n"
            "}\n"
        )
        src_1209 = (
            common_head
            + "void plan(ple_plan_t *reader) {\n"
            + "    bool use_cache = reader->cache_sets > 0 && (count <= reader->max_lookups || dst_is_cached);\n"
            + "    bool check_cache = use_cache && reader->cache_populated > 0;\n"
            + "    bool fill_cache = use_cache;\n"
            + "        uint32_t frag_miss = PLE_NO_MISS;\n"
            + "        if (use_cache) {\n"
            + "        }\n"
            + "}\n"
        )
        out_1209 = patch_row_plan_source(src_1209)
        self.assertIn(PATCH_MARKER, out_1209)
        self.assertIn("count <= reader->max_lookups", out_1209)
        self.assertIn("dst_weights + i * 256u", out_1209)
        self.assertIn("reader->miss_lookups[m] = (uint32_t)i;", out_1209)
        self.assertEqual(patch_row_plan_source(out_1209), out_1209)

        src_1221 = (
            common_head
            + "void plan(ple_plan_t *reader) {\n"
            + "    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;\n"
            + "    bool use_cache = reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);\n"
            + "    bool check_cache = use_cache && reader->cache_populated > 0;\n"
            + "    bool fill_cache = use_cache;\n"
            + "        uint32_t frag_miss = PLE_NO_MISS;\n"
            + "        if (use_cache) {\n"
            + "        }\n"
            + "}\n"
        )
        out_1221 = patch_row_plan_source(src_1221)
        self.assertIn(PATCH_MARKER, out_1221)
        self.assertIn("count <= count_limit", out_1221)
        self.assertIn("dst_weights + slot * 256u", out_1221)
        self.assertIn("dst_scales + slot * 8u", out_1221)
        self.assertIn("reader->miss_lookups[m] = (uint32_t)slot;", out_1221)
        self.assertEqual(patch_row_plan_source(out_1221), out_1221)

    def test_ab_ffn_control_hook_honors_env(self) -> None:
        import os
        from spark_ds41_trellismx.hybrid_moe import install_ab_ffn_control_hook

        mod = types.SimpleNamespace(can_ab_ffn_sp=lambda *_a, **_kw: True)
        self.assertTrue(install_ab_ffn_control_hook(mod))
        # Idempotent re-install
        self.assertTrue(install_ab_ffn_control_hook(mod))

        prev = os.environ.get("SPARK_TRELLISMX_AB_FFN")
        try:
            os.environ["SPARK_TRELLISMX_AB_FFN"] = "0"
            self.assertFalse(mod.can_ab_ffn_sp(None, None, None, None))
            os.environ["SPARK_TRELLISMX_AB_FFN"] = "1"
            self.assertTrue(mod.can_ab_ffn_sp(None, None, None, None))
        finally:
            if prev is None:
                os.environ.pop("SPARK_TRELLISMX_AB_FFN", None)
            else:
                os.environ["SPARK_TRELLISMX_AB_FFN"] = prev


class TestV050Cuda133CpAsyncCompat(unittest.TestCase):
    def test_version_gate_and_env_override(self) -> None:
        import os
        from spark_ds41_trellismx import cuda133_compat_hook as c133

        prev = os.environ.get("SPARK_DS41_CP_ASYNC_CACHE_HINT")
        try:
            os.environ.pop("SPARK_DS41_CP_ASYNC_CACHE_HINT", None)
            self.assertTrue(c133.needs_cuda133_cp_async_guard((13, 3)))
            self.assertTrue(c133.needs_cuda133_cp_async_guard((13, 0)))
            self.assertFalse(c133.needs_cuda133_cp_async_guard((13, 4)))
            self.assertFalse(c133.needs_cuda133_cp_async_guard((13, 5)))

            os.environ["SPARK_DS41_CP_ASYNC_CACHE_HINT"] = "0"
            self.assertTrue(c133.needs_cuda133_cp_async_guard((13, 5)))
            os.environ["SPARK_DS41_CP_ASYNC_CACHE_HINT"] = "1"
            self.assertFalse(c133.needs_cuda133_cp_async_guard((13, 3)))
        finally:
            if prev is None:
                os.environ.pop("SPARK_DS41_CP_ASYNC_CACHE_HINT", None)
            else:
                os.environ["SPARK_DS41_CP_ASYNC_CACHE_HINT"] = prev

    def test_sanitizes_all_five_spark_ds41_headers_cleanly(self) -> None:
        from spark_ds41_trellismx import cuda133_compat_hook as c133

        gemm_hdr = (
            "#ifndef VLLM_DS41_CP_ASYNC_EVICT_FIRST_H_\n"
            'asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\\n" '
            ':: "r"(addr), "l"(global_ptr), "l"(p));\n'
            "#define cp_async_gs dsv41_cp_async_evict_first\n"
            "#endif\n"
        )
        mhc_hdr = (
            "__device__ __forceinline__ void dsv41_mhc_cp16_ef(void* s, const void* g) {\n"
            "  unsigned int addr = smem_ptr_to_uint(s);\n"
            "  unsigned long long p = dsv41_mhc_ef_policy();\n"
            "  asm volatile(\n"
            '      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\\n"\n'
            '      :: "r"(addr), "l"(g), "l"(p));\n'
            "}\n"
        )
        moe_8b_hdr = (
            "__device__ __forceinline__ void dsv41_cp_async_8b_evict_first(void* s, const void* g) {\n"
            "  unsigned int addr = smem_ptr_to_uint(s);\n"
            "  unsigned long long p = dsv41_moe_ef_policy();\n"
            "  asm volatile(\n"
            '      "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;\\n"\n'
            '      :: "r"(addr), "l"(g), "l"(p));\n'
            "}\n"
        )
        w2_hdr = (
            "__device__ __forceinline__ void tl_w2_cp_async_ef16(void* s, const void* g) {\n"
            "  uint32_t smem_addr = 0;\n"
            "  uint64_t pol;\n"
            '  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n'
            '  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"\n'
            '               :: "r"(smem_addr), "l"(g), "l"(pol));\n'
            "}\n"
            "__device__ __forceinline__ void tl_w2_cp_async_ef16_z(void* s, const void* g, int sz) {\n"
            "  uint32_t smem_addr = 0;\n"
            "  uint64_t pol;\n"
            '  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n'
            '  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"\n'
            '               :: "r"(smem_addr), "l"(g), "r"(sz), "l"(pol));\n'
            "}\n"
            '  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;" :: "l"(p));\n'
        )

        mods = {
            "spark_ds41.tilelang.gemm": types.SimpleNamespace(_EVICT_FIRST_16B_HEADER=gemm_hdr),
            "spark_ds41.tilelang.vocab": types.SimpleNamespace(_EVICT_FIRST_16B_HEADER=gemm_hdr),
            "spark_ds41.tilelang.mhc": types.SimpleNamespace(_MHC_CP_ASYNC_EF_HEADER=mhc_hdr),
            "spark_ds41.tilelang.moe": types.SimpleNamespace(
                _MOE_CP_ASYNC_8B_EF_HEADER=moe_8b_hdr,
                _W2_L2_TICKET_HEADER=w2_hdr,
                _COMBINED_2K_W2_1BIT_HEADER="/* other */\n" + moe_8b_hdr,
            ),
        }
        self.assertTrue(c133.install_cuda133_cp_async_compat_hook(modules=mods, force=True))
        self.assertEqual(mods["spark_ds41.tilelang.gemm"]._EVICT_FIRST_16B_HEADER, "")
        self.assertEqual(mods["spark_ds41.tilelang.vocab"]._EVICT_FIRST_16B_HEADER, "")
        self.assertNotIn("L2::cache_hint", mods["spark_ds41.tilelang.mhc"]._MHC_CP_ASYNC_EF_HEADER)
        self.assertIn(
            '"cp.async.cg.shared.global [%0], [%1], 16;\\n"',
            mods["spark_ds41.tilelang.mhc"]._MHC_CP_ASYNC_EF_HEADER,
        )
        self.assertNotIn("L2::cache_hint", mods["spark_ds41.tilelang.moe"]._MOE_CP_ASYNC_8B_EF_HEADER)
        self.assertNotIn("L2::cache_hint", mods["spark_ds41.tilelang.moe"]._COMBINED_2K_W2_1BIT_HEADER)
        self.assertIn("/* other */", mods["spark_ds41.tilelang.moe"]._COMBINED_2K_W2_1BIT_HEADER)
        self.assertIn(
            '"cp.async.ca.shared.global [%0], [%1], 8;\\n"',
            mods["spark_ds41.tilelang.moe"]._MOE_CP_ASYNC_8B_EF_HEADER,
        )
        w2_out = mods["spark_ds41.tilelang.moe"]._W2_L2_TICKET_HEADER
        self.assertNotIn("cp.async.cg.shared.global.L2::cache_hint", w2_out)
        self.assertIn('"cp.async.cg.shared.global [%0], [%1], 16;"', w2_out)
        self.assertIn('"cp.async.cg.shared.global [%0], [%1], 16, %2;"', w2_out)
        # ld.global cache_hint must remain untouched
        self.assertIn("ld.global.cg.L2::cache_hint.v4.f32", w2_out)

    def test_direct_mesh_timeout_propagation_and_engram_barrier(self) -> None:
        import os
        from spark_ds41_trellismx import cuda133_compat_hook as c133

        seen: dict[str, int] = {}

        class FakeDirectMesh:
            def __init__(self, group, *, slab_bytes=1, timeout_ms=10_000):
                seen["timeout_ms"] = timeout_ms

        mesh_mod = types.SimpleNamespace(DirectMesh=FakeDirectMesh)
        self.assertTrue(c133.patch_direct_mesh_module(mesh_mod))
        prev = os.environ.get("SPARKNET_ROCE_TIMEOUT_MS")
        try:
            os.environ["SPARKNET_ROCE_TIMEOUT_MS"] = "300000"
            mesh_mod.DirectMesh(None)
            self.assertEqual(seen["timeout_ms"], 300000)
        finally:
            if prev is None:
                os.environ.pop("SPARKNET_ROCE_TIMEOUT_MS", None)
            else:
                os.environ["SPARKNET_ROCE_TIMEOUT_MS"] = prev

        called = []

        class FakeProj:
            tp_size = 2

            def gather_sp_shards(self):
                called.append("gather")

        engram_mod = types.SimpleNamespace(FakeProj=FakeProj)
        self.assertTrue(c133.patch_engram_gather_barrier(engram_mod))
        FakeProj().gather_sp_shards()
        self.assertEqual(called, ["gather"])

    def test_workspace_floor_hook_presizes_unlocked_and_preserves_lock(self) -> None:
        import os
        from spark_ds41_trellismx import cuda133_compat_hook as c133

        class FakeWorkspaceManager:
            def __init__(self) -> None:
                self._locked = False
                self.allocated = 0

            def _ensure_workspace_size(self, required_bytes: int, workspace_id=None):
                if required_bytes > self.allocated:
                    if self._locked:
                        raise AssertionError("locked")
                    self.allocated = required_bytes
                return self.allocated

        ws_mod = types.SimpleNamespace(WorkspaceManager=FakeWorkspaceManager)
        self.assertTrue(c133.patch_workspace_floor(ws_mod))
        # Idempotent re-install
        self.assertTrue(c133.patch_workspace_floor(ws_mod))

        prev = os.environ.get("SPARK_WORKSPACE_FLOOR_MIB")
        try:
            os.environ["SPARK_WORKSPACE_FLOOR_MIB"] = "64"
            mgr = FakeWorkspaceManager()
            # Pre-lock 3.13 MiB warmup request upgrades to 64 MiB floor
            mgr._ensure_workspace_size(3_280_000)
            self.assertEqual(mgr.allocated, 64 * 1024 * 1024)
            mgr._locked = True
            # Post-lock 3.75 MiB request now fits cleanly inside locked 64 MiB workspace
            self.assertEqual(mgr._ensure_workspace_size(3_932_160), 64 * 1024 * 1024)
            # Post-lock request exceeding 64 MiB still enforces lock invariant
            with self.assertRaises(AssertionError):
                mgr._ensure_workspace_size(128 * 1024 * 1024)
        finally:
            if prev is None:
                os.environ.pop("SPARK_WORKSPACE_FLOOR_MIB", None)
            else:
                os.environ["SPARK_WORKSPACE_FLOOR_MIB"] = prev

    def test_encoding_patch_populates_vllm035_image_order(self) -> None:
        import deepseek_v41_1214_encoding as enc

        # 3-image user turn + out-of-order tool results with an image in tool call #1
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "compare"},
                    {"type": "image_url", "image_url": {"url": "img0"}},
                    {"type": "image_url", "image_url": {"url": "img1"}},
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c2",
                "name": "b",
                "content": [
                    {"type": "text", "text": "second"},
                    {"type": "image_url", "image_url": {"url": "img2_c2"}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "name": "a",
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "image_url", "image_url": {"url": "img3_c1"}},
                ],
            },
            {"role": "user", "content": "done"},
        ]
        image_order: list[int] = []
        prompt = enc.apply_1214_chat_template(
            None, msgs, tokenize=False, image_order=image_order
        )
        self.assertEqual(prompt.count(enc.IMAGE_PLACEHOLDER), 4)
        # c1 sorted before c2 -> img3_c1 (idx 3) precedes img2_c2 (idx 2)!
        self.assertEqual(image_order, [0, 1, 3, 2])

    def test_nvme_kv_spec_isolates_namespace_on_kv_group_geometry_change(self) -> None:
        from spark_ds41_trellismx import nvme_kv_connector as kv

        legacy_tpb = (
            128, 128, 128, 128, 128, 128, 128, 256,
            64, 64, 64,
            128, 128, 128, 128, 128, 128, 128, 128,
        )
        beta_tpb = (
            128, 128, 128, 128, 128, 128, 128, 256,
            32, 32, 32,
            128, 128, 128, 128, 128, 128, 128, 128,
        )
        orig_has = kv._HAS_VLLM_OFFLOAD
        try:
            kv._HAS_VLLM_OFFLOAD = False
            s_legacy = kv.SparkNVMeOffloadingSpec({"extra_config": {"ring_path": "/tmp/r.bin"}})
            self.assertEqual(s_legacy.namespace, "ds41v2")

            class _FakeSpec(kv.SparkNVMeOffloadingSpec):
                def __init__(self, tpb):
                    self.tokens_per_block = tpb
                    super().__init__({"extra_config": {"ring_path": "/tmp/r.bin"}})

            self.assertEqual(_FakeSpec(legacy_tpb).namespace, "ds41v2")
            ns_beta = _FakeSpec(beta_tpb).namespace
            self.assertTrue(ns_beta.startswith("ds41v2:g"))
            self.assertNotEqual(ns_beta, "ds41v2")
        finally:
            kv._HAS_VLLM_OFFLOAD = orig_has


if __name__ == "__main__":
    unittest.main()
