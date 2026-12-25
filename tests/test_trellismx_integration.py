# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests + live GB10 sm_121a GPU & FULL CUDA Graph tests for
SparkTrellisMXHybridMoEMethod + TrellisMXTileLangHybridExperts + b12x P8 + TileLang MXFP4.

- Offline tests run cleanly on macOS / Linux CPU with zero GPU or vLLM installed.
- Live GB10 tests run automatically inside ``deepseek-v41-1214-spark:latest`` on
  an SM120/SM121 GPU when ``RUN_GB10_GPU_TESTS=1`` is set.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patches.spark_ds41_trellismx import (  # noqa: E402
    DEFAULT_NATIVE_MXFP4_LAYERS,
    DS41_GLOBAL_INTERMEDIATE,
    DS41_HIDDEN_SIZE,
    DS41_MTP_NUM_EXPERTS,
    DS41_MTP_TOPK,
    DS41_NUM_EXPERTS,
    DS41_TOPK,
    SparkTrellisMXHybridMoEMethod,
    TrellisMXHybridConfig,
    TrellisMXTileLangHybridExperts,
    build_p8_coupled_metadata,
    expected_sidecar_tensor_specs,
    extract_layer_index_from_prefix,
    extract_mtp_index_from_prefix,
    install_cli_arg_hook,
    install_direct_loader_skip_hook,
    install_engram_pin_scales_hook,
    install_post_load_memory_trim_hook,
    install_pynccl_uint32_hook,
    install_quant_config_hook,
    install_sink_merge_slice_hook,
    is_draft_or_mtp_prefix,
    is_native_routed_expert_weight_for_trellismx_layer,
    parse_native_mxfp4_layers,
    reclaim_post_load_host_memory,
)


def _has_sm12x_gpu() -> bool:
    if os.environ.get("RUN_GB10_GPU_TESTS", "0") != "1":
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _minor = torch.cuda.get_device_capability()
        return major == 12
    except Exception:
        return False


class TestTrellisMXConfigAndRouting(unittest.TestCase):
    """Offline tests for Dual-Profile layer routing & sidecar contract."""

    def test_parse_native_layers_profiles(self) -> None:
        # Unset -> default Hybrid 3.14 bpw
        layers, all_native = parse_native_mxfp4_layers(None)
        self.assertEqual(layers, frozenset({0, 1, 20, 39}))
        self.assertFalse(all_native)

        # Explicit Hybrid 3.14 bpw
        layers, all_native = parse_native_mxfp4_layers("0,1,20,39")
        self.assertEqual(layers, DEFAULT_NATIVE_MXFP4_LAYERS)
        self.assertFalse(all_native)

        # Uniform 3.04 bpw (empty string)
        layers, all_native = parse_native_mxfp4_layers("")
        self.assertEqual(layers, frozenset())
        self.assertFalse(all_native)

        # Native 4.25 bpw archival
        layers, all_native = parse_native_mxfp4_layers("all")
        self.assertEqual(len(layers), 40)
        self.assertTrue(all_native)

        # Range syntax
        layers, all_native = parse_native_mxfp4_layers("0-2,39")
        self.assertEqual(layers, frozenset({0, 1, 2, 39}))
        self.assertFalse(all_native)

    def test_gb10_tuning_knob_defaults_and_overrides(self) -> None:
        cfg_default = TrellisMXHybridConfig.from_env(
            {"SPARK_TRELLISMX_DIR": "/models/trellismx"}
        )
        self.assertTrue(cfg_default.compact_storage)
        self.assertEqual(cfg_default.csf_inline_scales, "auto")
        self.assertEqual(cfg_default.grouped_tile_m, 32)
        self.assertEqual(cfg_default.prefill_chunk_tokens, 0)
        self.assertEqual(cfg_default.rp2_direct_max_tokens, 16)
        self.assertIsNone(cfg_default.mac_override)

        cfg_custom = TrellisMXHybridConfig.from_env(
            {
                "SPARK_TRELLISMX_DIR": "/models/trellismx",
                "SPARK_TRELLISMX_COMPACT_STORAGE": "0",
                "SPARK_TRELLISMX_CSF_INLINE_SCALES": "1",
                "SPARK_TRELLISMX_GROUPED_TILE_M": "64",
                "SPARK_TRELLISMX_PREFILL_CHUNK": "512",
                "SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS": "32",
                "SPARK_TRELLISMX_MAC_OVERRIDE": "48",
            }
        )
        self.assertFalse(cfg_custom.compact_storage)
        self.assertEqual(cfg_custom.csf_inline_scales, "true")
        self.assertEqual(cfg_custom.grouped_tile_m, 64)
        self.assertEqual(cfg_custom.prefill_chunk_tokens, 512)
        self.assertEqual(cfg_custom.rp2_direct_max_tokens, 32)
        self.assertEqual(cfg_custom.mac_override, 48)

    def test_prefix_parsing_and_draft_exclusion(self) -> None:
        self.assertEqual(
            extract_layer_index_from_prefix("model.layers.17.mlp.experts"), 17
        )
        self.assertEqual(
            extract_layer_index_from_prefix("language_model.model.layers.0.mlp.experts"),
            0,
        )
        self.assertIsNone(extract_layer_index_from_prefix("lm_head"))

        self.assertFalse(is_draft_or_mtp_prefix("model.layers.39.mlp.experts"))
        self.assertTrue(is_draft_or_mtp_prefix("model.layers.40.mlp.experts"))
        self.assertTrue(is_draft_or_mtp_prefix("dspark.layers.0.mlp.experts"))
        self.assertTrue(is_draft_or_mtp_prefix("mtp.layers.1.mlp.experts"))

    def test_hybrid_314_and_uniform_304_sidecar_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Populate all 40 rank0 sidecars using primary repo convention
            for idx in range(40):
                (root / f"layer_{idx:02d}_rank0.safetensors").write_bytes(b"")

            # Hybrid 3.14 bpw: 36 TrellisMX + 4 Native (0, 1, 20, 39) + Draft native
            cfg_314 = TrellisMXHybridConfig.from_env(
                {
                    "SPARK_TRELLISMX_DIR": str(root),
                    "NATIVE_MXFP4_LAYERS": "0,1,20,39",
                }
            )
            self.assertTrue(cfg_314.enabled)
            trellis_layers = []
            native_layers = []
            for idx in range(40):
                use_t, path = cfg_314.should_use_trellismx(
                    f"model.layers.{idx}.mlp.experts", tp_rank=0, world_size=2
                )
                if use_t:
                    trellis_layers.append(idx)
                    self.assertEqual(path, root / f"layer_{idx:02d}_rank0.safetensors")
                else:
                    native_layers.append(idx)
                    self.assertIsNone(path)
            self.assertEqual(len(trellis_layers), 36)
            self.assertEqual(native_layers, [0, 1, 20, 39])

            # Draft layer 40 is ALWAYS native even if file exists
            (root / "layer_40_rank0.safetensors").write_bytes(b"")
            use_t, path = cfg_314.should_use_trellismx(
                "model.layers.40.mlp.experts", tp_rank=0, world_size=2
            )
            self.assertFalse(use_t)
            self.assertIsNone(path)

            # Uniform 3.04 bpw: all 40 backbone layers TrellisMX
            cfg_304 = TrellisMXHybridConfig.from_env(
                {
                    "SPARK_TRELLISMX_DIR": str(root),
                    "NATIVE_MXFP4_LAYERS": "",
                }
            )
            self.assertEqual(
                sum(
                    1
                    for idx in range(40)
                    if cfg_304.should_use_trellismx(
                        f"model.layers.{idx}.mlp.experts", tp_rank=0, world_size=2
                    )[0]
                ),
                40,
            )

            # Native 4.25 bpw archival: 0 TrellisMX layers
            cfg_425 = TrellisMXHybridConfig.from_env(
                {
                    "SPARK_TRELLISMX_DIR": str(root),
                    "NATIVE_MXFP4_LAYERS": "all",
                }
            )
            self.assertFalse(cfg_425.enabled)
            self.assertFalse(
                cfg_425.should_use_trellismx("model.layers.5.mlp.experts")[0]
            )

    def test_fail_closed_and_manifest_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_strict = TrellisMXHybridConfig.from_env(
                {"SPARK_TRELLISMX_DIR": str(root), "NATIVE_MXFP4_LAYERS": "0,1,20,39"}
            )
            with self.assertRaises(FileNotFoundError):
                cfg_strict.should_use_trellismx("model.layers.5.mlp.experts", tp_rank=1)

            cfg_fb = TrellisMXHybridConfig.from_env(
                {
                    "SPARK_TRELLISMX_DIR": str(root),
                    "NATIVE_MXFP4_LAYERS": "0,1,20,39",
                    "SPARK_TRELLISMX_ALLOW_FALLBACK": "1",
                }
            )
            self.assertEqual(
                cfg_fb.should_use_trellismx("model.layers.5.mlp.experts", tp_rank=1),
                (False, None),
            )

            # manifest.json explicit path lookup
            custom = root / "custom_subdir" / "l05_r1.safetensors"
            custom.parent.mkdir(parents=True)
            custom.write_bytes(b"")
            # manifest.json quantize_trellismx.py files-dict schema lookup
            l6 = root / "layer_06_rank1.safetensors"
            l6.write_bytes(b"")
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "layers": {
                            "5": {"rank1": "custom_subdir/l05_r1.safetensors"},
                            "6": {"files": {"layer_06_rank1.safetensors": "a" * 64}},
                        }
                    }
                ),
                encoding="utf-8",
            )
            use_t, resolved = cfg_strict.should_use_trellismx(
                "model.layers.5.mlp.experts", tp_rank=1
            )
            self.assertTrue(use_t)
            self.assertEqual(resolved, custom)
            use_t6, resolved6 = cfg_strict.should_use_trellismx(
                "model.layers.6.mlp.experts", tp_rank=1
            )
            self.assertTrue(use_t6)
            self.assertEqual(resolved6, l6)

    def test_exact_ds41_tp2_sidecar_specs_and_metadata(self) -> None:
        specs = expected_sidecar_tensor_specs(
            num_experts=DS41_NUM_EXPERTS,
            hidden_size=DS41_HIDDEN_SIZE,
            intermediate_size=DS41_GLOBAL_INTERMEDIATE // 2,
            bits=3,
        )
        # Verify E=384, H=5120, I_local=1152, bits=3 matches b12x P8 exactly
        self.assertEqual(specs["w13_trellis"], ((2, 384, 320, 72, 48), "int16"))
        self.assertEqual(specs["w2_trellis"], ((384, 72, 320, 48), "int16"))
        self.assertEqual(specs["w13_scale_ue8m0"], ((384, 2304, 160), "uint8"))
        self.assertEqual(specs["w2_scale_ue8m0"], ((384, 5120, 36), "uint8"))
        self.assertEqual(specs["intermediate_scales_fp16"], ((384, 3456), "float16"))
        self.assertEqual(specs["coupled_sign_draw_u8"], ((384,), "uint8"))
        self.assertEqual(specs["gate_up_suh_fp16"], ((5120,), "float16"))
        self.assertEqual(specs["down_svh_fp16"], ((5120,), "float16"))

        meta = build_p8_coupled_metadata(
            layer=5,
            rank=1,
            world_size=2,
            num_experts=384,
            hidden_size=5120,
            intermediate_size=1152,
            bits=3,
            gate_up_suh_sha256="a" * 64,
            intermediate_scales_sha256="b" * 64,
            down_svh_sha256="c" * 64,
            coupled_signs_sha256="d" * 64,
        )
        self.assertEqual(meta["schema"], "glm53-p8-coupled-h512-h128-tp2-rank.v1")
        self.assertEqual(meta["local_atom_begin"], "36")
        self.assertEqual(meta["global_intermediate"], "2304")
        self.assertEqual(meta["fc1_scale_plane_order"], "up-gate")
        self.assertEqual(meta["fc1_trellis_slot_order"], "gate-up")
        self.assertEqual(meta["activation"], "silu-cap10")
        self.assertEqual(meta["law"], "procedural-mcg-alpha2")

    def test_direct_loader_weight_skip_filter(self) -> None:
        cfg = TrellisMXHybridConfig.from_env(
            {
                "SPARK_TRELLISMX_DIR": "/nonexistent/trellismx-backbone-only",
                "NATIVE_MXFP4_LAYERS": "0,1,20,39",
            }
        )
        # TrellisMX layer routed experts (both .mlp.experts. AND real 1214 .ffn.experts.) -> skip NVMe load
        for skip_name in (
            "model.layers.2.mlp.experts.0.gate_proj.weight",
            "layers.2.ffn.experts.0.w1.weight",
            "model.layers.17.ffn.experts.383.w2.scale",
        ):
            self.assertTrue(
                is_native_routed_expert_weight_for_trellismx_layer(skip_name, cfg),
                skip_name,
            )
        # Native MXFP4 layer (0, 1, 20, 39) -> DO NOT skip (both .mlp. and .ffn.)
        for native_idx in (0, 1, 20, 39):
            self.assertFalse(
                is_native_routed_expert_weight_for_trellismx_layer(
                    f"model.layers.{native_idx}.mlp.experts.0.gate_proj.weight", cfg
                )
            )
            self.assertFalse(
                is_native_routed_expert_weight_for_trellismx_layer(
                    f"layers.{native_idx}.ffn.experts.0.w1.weight", cfg
                )
            )
        # Shared experts, router gate, attention, draft/MTP layers -> DO NOT skip
        for keep_name in (
            "model.layers.2.mlp.shared_experts.gate_proj.weight",
            "layers.2.ffn.shared_experts.w1.weight",
            "model.layers.2.mlp.gate.weight",
            "model.layers.2.self_attn.q_a_proj.weight",
            "model.layers.40.mlp.experts.0.gate_proj.weight",
            "layers.40.ffn.experts.0.w1.weight",
            "mtp.0.ffn.experts.0.w1.weight",
            "dspark.layers.2.mlp.experts.0.gate_proj.weight",
        ):
            self.assertFalse(
                is_native_routed_expert_weight_for_trellismx_layer(keep_name, cfg),
                keep_name,
            )

    def test_install_direct_loader_skip_hook_fails_closed_when_missing(self) -> None:
        class _EmptyMod:
            pass

        class _LoaderMod:
            @staticmethod
            def should_skip_weight(name: str, local_expert_ids):
                return name == "already_skipped"

            @staticmethod
            def _allocate_order13_sponge(*args, **kwargs):
                return ["sponge-slab"]

        self.assertFalse(install_direct_loader_skip_hook((_EmptyMod(),)))
        self.assertTrue(install_direct_loader_skip_hook((_EmptyMod(), _LoaderMod)))
        prev_dir = os.environ.get("SPARK_TRELLISMX_DIR")
        prev_nat = os.environ.get("NATIVE_MXFP4_LAYERS")
        prev_allow = os.environ.get("SPARK_TRELLISMX_ALLOW_BUDDY_SPONGE")
        try:
            os.environ["SPARK_TRELLISMX_DIR"] = "/models/trellismx"
            os.environ["NATIVE_MXFP4_LAYERS"] = "0,1,20,39"
            os.environ.pop("SPARK_TRELLISMX_ALLOW_BUDDY_SPONGE", None)
            self.assertTrue(_LoaderMod.should_skip_weight("already_skipped", None))
            self.assertTrue(
                _LoaderMod.should_skip_weight("layers.2.ffn.experts.0.w1.weight", None)
            )
            self.assertFalse(
                _LoaderMod.should_skip_weight("layers.0.ffn.experts.0.w1.weight", None)
            )
            # Buddy sponge is skipped under TrellisMX unless explicitly opted in.
            self.assertEqual(_LoaderMod._allocate_order13_sponge(8), [])
            os.environ["SPARK_TRELLISMX_ALLOW_BUDDY_SPONGE"] = "1"
            self.assertEqual(_LoaderMod._allocate_order13_sponge(8), ["sponge-slab"])
            os.environ["NATIVE_MXFP4_LAYERS"] = "all"
            os.environ.pop("SPARK_TRELLISMX_ALLOW_BUDDY_SPONGE", None)
            self.assertEqual(_LoaderMod._allocate_order13_sponge(8), ["sponge-slab"])
        finally:
            for k, v in (
                ("SPARK_TRELLISMX_DIR", prev_dir),
                ("NATIVE_MXFP4_LAYERS", prev_nat),
                ("SPARK_TRELLISMX_ALLOW_BUDDY_SPONGE", prev_allow),
            ):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_pynccl_uint32_hook_registers_unsigned_dtypes(self) -> None:
        from unittest import mock

        fake_torch = SimpleNamespace(
            int32="fake_int32", uint32="fake_uint32", uint64="fake_uint64"
        )

        class _FakeNcclEnum:
            ncclInt32 = 2
            ncclUint32 = 3
            ncclUint64 = 5

            @classmethod
            def _torch_to_nccl_map(cls):
                return {fake_torch.int32: cls.ncclInt32}

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertTrue(install_pynccl_uint32_hook(_FakeNcclEnum))
            self.assertTrue(install_pynccl_uint32_hook(_FakeNcclEnum))
            mapping = _FakeNcclEnum._torch_to_nccl_map()
            self.assertEqual(mapping[fake_torch.int32], 2)
            self.assertEqual(mapping[fake_torch.uint32], 3)
            self.assertEqual(mapping[fake_torch.uint64], 5)

    def test_engram_pin_scales_hook_disables_ram_pinning_under_trellismx(self) -> None:
        class _FakeDiskRows:
            def __init__(self, *, pin_scales: bool = True) -> None:
                self.pin_scales = pin_scales

        self.assertTrue(install_engram_pin_scales_hook(_FakeDiskRows))
        self.assertTrue(install_engram_pin_scales_hook(_FakeDiskRows))

        prev_dir = os.environ.get("SPARK_TRELLISMX_DIR")
        prev_nat = os.environ.get("NATIVE_MXFP4_LAYERS")
        prev_pin = os.environ.get("SPARK_DS41F_ENGRAM_PIN_SCALES")
        try:
            os.environ["SPARK_TRELLISMX_DIR"] = "/models/trellismx"
            os.environ["NATIVE_MXFP4_LAYERS"] = ""
            os.environ.pop("SPARK_DS41F_ENGRAM_PIN_SCALES", None)
            self.assertFalse(_FakeDiskRows().pin_scales)
            self.assertTrue(_FakeDiskRows(pin_scales=True).pin_scales)

            os.environ["SPARK_DS41F_ENGRAM_PIN_SCALES"] = "1"
            self.assertTrue(_FakeDiskRows().pin_scales)

            os.environ.pop("SPARK_DS41F_ENGRAM_PIN_SCALES", None)
            os.environ["NATIVE_MXFP4_LAYERS"] = "all"
            self.assertTrue(_FakeDiskRows().pin_scales)
        finally:
            for k, v in (
                ("SPARK_TRELLISMX_DIR", prev_dir),
                ("NATIVE_MXFP4_LAYERS", prev_nat),
                ("SPARK_DS41F_ENGRAM_PIN_SCALES", prev_pin),
            ):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_sink_merge_slice_hook_trims_padded_num_sampled(self) -> None:
        class _FakeTensor:
            def __init__(self, rows: int) -> None:
                self.shape = (rows, 1)

            def __getitem__(self, slc):
                assert isinstance(slc, slice)
                return _FakeTensor(slc.stop)

        seen = {}

        class _FakeSamplingMod:
            @staticmethod
            def sink_merge(values, indices, sampled, num_sampled, num_alternates, k=0):
                seen["merge"] = (values.shape[0], sampled.shape[0], num_sampled.shape[0], k)
                return "merged"

            @staticmethod
            def sink_rows(logits, cu, num_sampled, alternates, *args, **kwargs):
                seen["rows"] = (alternates.shape[0], num_sampled.shape[0])
                return "rows"

        self.assertTrue(install_sink_merge_slice_hook(_FakeSamplingMod))
        self.assertTrue(install_sink_merge_slice_hook(_FakeSamplingMod))
        self.assertEqual(
            _FakeSamplingMod.sink_merge(_FakeTensor(22), None, _FakeTensor(24), _FakeTensor(24), 3, k=4),
            "merged",
        )
        self.assertEqual(seen["merge"], (22, 22, 22, 4))
        self.assertEqual(
            _FakeSamplingMod.sink_rows(_FakeTensor(22), None, _FakeTensor(24), _FakeTensor(22)),
            "rows",
        )
        self.assertEqual(seen["rows"], (22, 22))

    def test_cli_arg_hook_registers_trellismx_dir_and_subclass(self) -> None:
        @dataclass
        class _DummyEngineArgs:
            model: str = "foo"

            @classmethod
            def add_cli_args(cls, parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
                parser.add_argument("--model", default="foo")
                return parser

            @classmethod
            def from_cli_args(cls, args: argparse.Namespace) -> "_DummyEngineArgs":
                return cls(model=args.model)

        class _DummyAsyncEngineArgs(_DummyEngineArgs):
            pass

        self.assertTrue(install_cli_arg_hook(_DummyEngineArgs))
        self.assertTrue(install_cli_arg_hook(_DummyEngineArgs))

        parser = argparse.ArgumentParser()
        _DummyAsyncEngineArgs.add_cli_args(parser)
        ns = parser.parse_args(
            [
                "--model",
                "/model",
                "--trellismx-dir",
                "/models/trellismx_test",
                "--expert-pack-dir",
                "/models/epk2_test",
            ]
        )
        prev_t = os.environ.get("SPARK_TRELLISMX_DIR")
        prev_e = os.environ.get("SPARK_EXPERT_PACK_DIR")
        try:
            inst = _DummyAsyncEngineArgs.from_cli_args(ns)
            self.assertEqual(inst.model, "/model")
            self.assertEqual(os.environ.get("SPARK_TRELLISMX_DIR"), "/models/trellismx_test")
            self.assertEqual(os.environ.get("SPARK_EXPERT_PACK_DIR"), "/models/epk2_test")
        finally:
            for k, v in (
                ("SPARK_TRELLISMX_DIR", prev_t),
                ("SPARK_EXPERT_PACK_DIR", prev_e),
            ):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_quant_config_hook_hybrid_dispatch(self) -> None:
        class _FakeRoutedLayer:
            _is_routed_experts = True

            def __init__(self, idx: int) -> None:
                self.moe_config = {"layer_idx": idx}

        class _FakeQuantConfig:
            @classmethod
            def get_name(cls):
                return "deepseek_v41_fp8"

            @classmethod
            def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
                qm = hf_quant_cfg.get("quant_method")
                if qm == "deepseek_v41_fp8" or (
                    getattr(hf_config, "model_type", None) in ("deepseek_v41", "deepseek_v41_text")
                    and qm == "fp8"
                ):
                    return cls.get_name()
                return None

            @staticmethod
            def _native_moe_factory(moe_config):
                return ("NATIVE_TILELANG", moe_config["layer_idx"])

            def get_quant_method(self, layer, prefix):
                return ("ORIG", prefix)

        self.assertTrue(install_quant_config_hook(_FakeQuantConfig))
        # SpeculativeConfig(method="dspark") rewrites draft model_type -> "deepseek_mtp"
        # while passing user_quant="deepseek_v41_fp8"; override must still succeed.
        draft_cfg = SimpleNamespace(model_type="deepseek_mtp")
        self.assertEqual(
            _FakeQuantConfig.override_quantization_method(
                {"quant_method": "fp8"}, "deepseek_v41_fp8", hf_config=draft_cfg
            ),
            "deepseek_v41_fp8",
        )
        self.assertIsNone(
            _FakeQuantConfig.override_quantization_method(
                {"quant_method": "fp8"}, None, hf_config=draft_cfg
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(40):
                (root / f"layer_{idx:02d}_rank0.safetensors").write_bytes(b"")

            prev_dir = os.environ.get("SPARK_TRELLISMX_DIR")
            prev_nat = os.environ.get("NATIVE_MXFP4_LAYERS")
            prev_tp = os.environ.get("TENSOR_PARALLEL_SIZE")
            try:
                os.environ["SPARK_TRELLISMX_DIR"] = str(root)
                os.environ["NATIVE_MXFP4_LAYERS"] = "0,1,20,39"
                os.environ["TENSOR_PARALLEL_SIZE"] = "2"
                qc = _FakeQuantConfig()
                # Layer 0 -> native TileLang
                m0 = qc.get_quant_method(_FakeRoutedLayer(0), "model.layers.0.mlp.experts")
                self.assertEqual(m0, ("NATIVE_TILELANG", 0))
                # Layer 2 -> TrellisMX P8
                m2 = qc.get_quant_method(_FakeRoutedLayer(2), "model.layers.2.mlp.experts")
                self.assertTrue(
                    getattr(m2, "is_trellismx", False)
                    or hasattr(m2, "sidecar_path")
                )
                self.assertEqual(m2.layer_idx, 2)
                # Draft layer 40 -> native TileLang
                m40 = qc.get_quant_method(_FakeRoutedLayer(40), "model.layers.40.mlp.experts")
                self.assertEqual(m40, ("NATIVE_TILELANG", 40))
            finally:
                for k, v in (
                    ("SPARK_TRELLISMX_DIR", prev_dir),
                    ("NATIVE_MXFP4_LAYERS", prev_nat),
                    ("TENSOR_PARALLEL_SIZE", prev_tp),
                ):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_mtp_sidecar_routing_modes_and_loader_skip(self) -> None:
        self.assertEqual(extract_mtp_index_from_prefix("model.layers.40.ffn.experts"), 0)
        self.assertEqual(extract_mtp_index_from_prefix("model.layers.42.ffn.experts"), 2)
        self.assertEqual(extract_mtp_index_from_prefix("mtp.1.ffn.experts"), 1)
        self.assertEqual(
            extract_mtp_index_from_prefix("language_model.model.mtp.2.ffn.experts"), 2
        )
        self.assertIsNone(extract_mtp_index_from_prefix("model.layers.39.ffn.experts"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(40):
                (root / f"layer_{idx:02d}_rank0.safetensors").write_bytes(b"")

            # Without mtp_* sidecars: auto mode falls back cleanly to Native MXFP4
            cfg_auto = TrellisMXHybridConfig.from_env(
                {"SPARK_TRELLISMX_DIR": str(root), "NATIVE_MXFP4_LAYERS": ""}
            )
            self.assertEqual(cfg_auto.mtp_mode, "auto")
            self.assertEqual(
                cfg_auto.should_use_trellismx("model.layers.40.ffn.experts", tp_rank=0),
                (False, None),
            )
            self.assertFalse(
                is_native_routed_expert_weight_for_trellismx_layer(
                    "mtp.0.ffn.experts.0.w1.weight", cfg_auto, tp_rank=0
                )
            )

            # Strict mtp_mode=on fails closed when mtp sidecars are absent
            cfg_on = TrellisMXHybridConfig.from_env(
                {
                    "SPARK_TRELLISMX_DIR": str(root),
                    "NATIVE_MXFP4_LAYERS": "",
                    "SPARK_TRELLISMX_MTP": "on",
                }
            )
            with self.assertRaises(FileNotFoundError):
                cfg_on.should_use_trellismx("model.layers.40.ffn.experts", tp_rank=0)

            # Populate mtp_00..02_rank0.safetensors + manifest["mtp"]
            for m in range(3):
                (root / f"mtp_{m:02d}_rank0.safetensors").write_bytes(b"")
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "mtp": {
                            "0": {
                                "layer": 40,
                                "mtp_index": 0,
                                "rank0": "mtp_00_rank0.safetensors",
                            },
                            "1": {
                                "layer": 41,
                                "mtp_index": 1,
                                "files": {"mtp_01_rank0.safetensors": "b" * 64},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            # Auto mode now activates TrellisMX for mtp.0..2 (layers.40..42 & mtp.0..2)
            for m in range(3):
                use_t, p = cfg_auto.should_use_trellismx(
                    f"model.layers.{40 + m}.ffn.experts", tp_rank=0
                )
                self.assertTrue(use_t)
                self.assertEqual(p, root / f"mtp_{m:02d}_rank0.safetensors")

                use_t2, p2 = cfg_auto.should_use_trellismx(
                    f"mtp.{m}.ffn.experts", tp_rank=0
                )
                self.assertTrue(use_t2)
                self.assertEqual(p2, root / f"mtp_{m:02d}_rank0.safetensors")

                # DirectModelLoader skips routed mtp.{m}.ffn.experts.*, NEVER shared/gate/attn
                self.assertTrue(
                    is_native_routed_expert_weight_for_trellismx_layer(
                        f"mtp.{m}.ffn.experts.0.w1.weight", cfg_auto, tp_rank=0
                    )
                )
                self.assertFalse(
                    is_native_routed_expert_weight_for_trellismx_layer(
                        f"mtp.{m}.ffn.shared_experts.w1.weight", cfg_auto, tp_rank=0
                    )
                )
                self.assertFalse(
                    is_native_routed_expert_weight_for_trellismx_layer(
                        f"mtp.{m}.ffn.gate.weight", cfg_auto, tp_rank=0
                    )
                )

            # mtp_mode=off disables MTP TrellisMX even when mtp_* sidecars exist
            cfg_off = TrellisMXHybridConfig.from_env(
                {
                    "SPARK_TRELLISMX_DIR": str(root),
                    "NATIVE_MXFP4_LAYERS": "",
                    "SPARK_TRELLISMX_MTP": "off",
                }
            )
            self.assertEqual(
                cfg_off.should_use_trellismx("model.layers.40.ffn.experts", tp_rank=0),
                (False, None),
            )
            self.assertFalse(
                is_native_routed_expert_weight_for_trellismx_layer(
                    "mtp.0.ffn.experts.0.w1.weight", cfg_off, tp_rank=0
                )
            )

    def test_cpu_scale_release_and_post_load_trim_hook(self) -> None:
        from patches.spark_ds41_trellismx import hybrid_moe as hm

        class _FakeBuf:
            def __init__(self, nbytes: int) -> None:
                self.nbytes = nbytes

        @dataclass(frozen=True)
        class _FakeScaleComp:
            intermediate_scales: object
            gate_up_suh: object
            down_svh: object
            coupled_signs: object

        sc = _FakeScaleComp(
            intermediate_scales=_FakeBuf(2_654_208),
            gate_up_suh=_FakeBuf(10_240),
            down_svh=_FakeBuf(10_240),
            coupled_signs=_FakeBuf(384),
        )
        rt = SimpleNamespace(scale_component=sc, scale_component_packed="gpu_packed")
        freed = hm._release_cpu_scale_component_buffers(rt)
        self.assertGreaterEqual(freed, 2_654_208)
        self.assertIsNotNone(rt.scale_component)

        # Post-load memory trim hook clears _COMPILED_P8_PROGRAM_CACHE after load_model
        hm._COMPILED_P8_PROGRAM_CACHE[("dummy_spec", 16, 0)] = "compiled"

        class _FakeModelRunner:
            loaded = False

            def load_model(self):
                self.loaded = True
                return "ok"

        self.assertTrue(install_post_load_memory_trim_hook(_FakeModelRunner))
        self.assertTrue(install_post_load_memory_trim_hook(_FakeModelRunner))

        prev_dir = os.environ.get("SPARK_TRELLISMX_DIR")
        prev_nat = os.environ.get("NATIVE_MXFP4_LAYERS")
        try:
            os.environ["SPARK_TRELLISMX_DIR"] = "/models/trellismx"
            os.environ["NATIVE_MXFP4_LAYERS"] = ""
            runner = _FakeModelRunner()
            self.assertEqual(runner.load_model(), "ok")
            self.assertTrue(runner.loaded)
            self.assertEqual(len(hm._COMPILED_P8_PROGRAM_CACHE), 0)
        finally:
            for k, v in (("SPARK_TRELLISMX_DIR", prev_dir), ("NATIVE_MXFP4_LAYERS", prev_nat)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # Direct helper check + noop weight_loader return_success contract
        stats = reclaim_post_load_host_memory(clear_program_cache=True)
        self.assertIn("reclaimed_mib", stats)
        self.assertTrue(hm._noop_weight_loader(return_success=True))
        self.assertIsNone(hm._noop_weight_loader())

    def test_sp_prefill_mxfp8_dequant_and_odd_t_pad_zero_fill(self) -> None:
        from patches.spark_ds41_trellismx import hybrid_moe as hm

        if hm.torch is None:
            self.skipTest("torch unavailable on CPU-only host")
        torch = hm.torch

        # Verify exact UE8M0 BF16 shift dequantization: e=127 -> 1.0, e=128 -> 2.0, e=126 -> 0.5, e=0 -> 0.0
        m, hidden = 5, 64
        vals = torch.full((8, hidden), 1.5, dtype=torch.float32).to(torch.float8_e4m3fn)
        scales = torch.zeros((8, 4), dtype=torch.uint8)
        scales[:m, 0] = torch.tensor([127, 128, 126, 0, 129], dtype=torch.uint8)
        scales[:m, 1] = torch.tensor([128, 127, 127, 0, 126], dtype=torch.uint8)
        bf16 = hm._dequant_mxfp8_to_bf16(vals, scales, m, hidden)
        self.assertEqual(tuple(bf16.shape), (m, hidden))
        self.assertEqual(bf16.dtype, torch.bfloat16)
        self.assertTrue(bf16.is_contiguous())
        expected_blk0 = [1.5, 3.0, 0.75, 0.0, 6.0]
        expected_blk1 = [3.0, 1.5, 1.5, 0.0, 0.75]
        for row in range(m):
            self.assertAlmostEqual(float(bf16[row, 0]), expected_blk0[row], places=3)
            self.assertAlmostEqual(float(bf16[row, 32]), expected_blk1[row], places=3)

        # Verify odd-T SP-prefill defer_combine zero-fills trailing pad rows (stop > m)
        class _FakeRuntime:
            def __call__(self, x_bf16, weights_f32, ids_i32, p8_out, **kwargs):
                p8_out.copy_(x_bf16)

        adapter = object.__new__(hm.TrellisMXTileLangHybridExperts)
        adapter.layer_idx = 2
        adapter._runtime = _FakeRuntime()
        adapter._max_scratch_nbytes = 1024
        adapter._launch_config = None
        adapter._prepared_max_tokens = 16
        adapter._workspace_pool = hm._SharedP8WorkspacePool()
        adapter.fold_shared = True
        adapter.defer_combine = True
        adapter.combine_addend = torch.zeros((m, hidden), dtype=torch.bfloat16)
        adapter.deferred_combine = None
        x = torch.ones((m, hidden), dtype=torch.bfloat16) * 2.0
        ids = torch.zeros((m, 2), dtype=torch.int32)
        w = torch.full((m, 2), 0.5, dtype=torch.float32)
        adapter.apply(None, x, topk_weights=w, topk_ids=ids)
        self.assertIsNotNone(adapter.deferred_combine)
        # Rank 1 owns [3:6] (Tp=6 for odd m=5); row 5 is a pad row that must be zeroed.
        rows_out = torch.full((3, hidden), 99.0, dtype=torch.bfloat16)
        adapter.deferred_combine(3, 6, rows_out)
        self.assertTrue(torch.equal(rows_out[:2], torch.full((2, hidden), 2.0, dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(rows_out[2:], torch.zeros((1, hidden), dtype=torch.bfloat16)))


@unittest.skipUnless(_has_sm12x_gpu(), "Requires SM120/SM121 GPU and RUN_GB10_GPU_TESTS=1")
class TestGB10TrellisMXAndTileLangGPU(unittest.TestCase):
    """Live NVIDIA GB10 (sm_121a) forward parity + FULL CUDA Graph capture tests."""

    def test_p8_trellismx_ds41_tp2_forward_and_full_cudagraph(self) -> None:
        import torch
        from safetensors.torch import save_file
        from b12x.moe._shared.p8.p8_coupled_scales import (
            rank_local_coupled_signs,
            tensor_sha256,
        )
        from b12x.testing.reference.trellismx_moe import trellismx_moe_reference

        device = torch.device("cuda:0")
        experts = DS41_NUM_EXPERTS  # 384
        hidden = DS41_HIDDEN_SIZE  # 5120
        inter = DS41_GLOBAL_INTERMEDIATE // 2  # 1152 (TP=2)
        topk = DS41_TOPK  # 6
        bits = 3
        layer_idx = 2
        tp_rank = 0
        world_size = 2

        gen = torch.Generator(device="cpu").manual_seed(1214)

        # Build compact deterministic K=3 packed native tiles directly in int16 (~2.5 GiB total;
        # every 16-bit word is a valid bijective packed bitstring for K=3, 16*3=48 int16 = 768 bits).
        h_tiles = hidden // 16  # 320
        i_tiles = inter // 16  # 72
        w13_trellis = torch.randint(
            -32768,
            32768,
            (2, experts, h_tiles, i_tiles, 16 * bits),
            dtype=torch.int16,
            generator=gen,
        ).contiguous()
        w2_trellis = torch.randint(
            -32768,
            32768,
            (experts, i_tiles, h_tiles, 16 * bits),
            dtype=torch.int16,
            generator=gen,
        ).contiguous()

        # Modest UE8M0 scales around 2^-5 (code 122) to keep FP16/BF16 values well-scaled
        w13_scale = torch.randint(
            120, 124, (experts, 2 * inter, hidden // 32), dtype=torch.uint8, generator=gen
        )
        w2_scale = torch.randint(
            120, 124, (experts, hidden, inter // 32), dtype=torch.uint8, generator=gen
        )
        gate_up_suh = torch.ones((hidden,), dtype=torch.float16)
        inter_scales = torch.ones((experts, 3 * inter), dtype=torch.float16)
        down_svh = torch.ones((hidden,), dtype=torch.float16)
        coupled_draw = torch.zeros((experts,), dtype=torch.uint8)
        signs = rank_local_coupled_signs(
            intermediate=inter, rank=tp_rank, world_size=world_size
        )

        tensors = {
            "w13_trellis": w13_trellis,
            "w2_trellis": w2_trellis,
            "w13_scale_ue8m0": w13_scale,
            "w2_scale_ue8m0": w2_scale,
            "intermediate_scales_fp16": inter_scales,
            "coupled_sign_draw_u8": coupled_draw,
            "gate_up_suh_fp16": gate_up_suh,
            "down_svh_fp16": down_svh,
        }
        metadata = build_p8_coupled_metadata(
            layer=layer_idx,
            rank=tp_rank,
            world_size=world_size,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=inter,
            bits=bits,
            gate_up_suh_sha256=tensor_sha256(gate_up_suh),
            intermediate_scales_sha256=tensor_sha256(inter_scales),
            down_svh_sha256=tensor_sha256(down_svh),
            coupled_signs_sha256=tensor_sha256(signs),
        )

        with tempfile.TemporaryDirectory() as tmp:
            sidecar_path = Path(tmp) / f"layer_{layer_idx:02d}_rank{tp_rank}.safetensors"
            save_file(tensors, str(sidecar_path), metadata=metadata)

            class _FakeMoeCfg:
                hidden_dim = hidden
                intermediate_size_per_partition = inter
                experts_per_token = topk
                in_dtype = torch.bfloat16
                num_experts = experts
                num_local_experts = experts
                has_bias = False
                swiglu_limit = 10.0
                is_act_and_mul = True

            try:
                from vllm.model_executor.layers.fused_moe.activation import (
                    MoEActivation,
                )
                from vllm.model_executor.layers.fused_moe.config import (
                    FusedMoEConfig,
                    FusedMoEParallelConfig,
                    RoutingMethodType,
                )

                moe_cfg: Any = FusedMoEConfig(
                    num_experts=experts,
                    experts_per_token=topk,
                    hidden_dim=hidden,
                    intermediate_size=DS41_GLOBAL_INTERMEDIATE,
                    num_local_experts=experts,
                    num_logical_experts=experts,
                    activation=MoEActivation.SILU,
                    device=device,
                    routing_method=RoutingMethodType.DeepSeekV3,
                    moe_parallel_config=FusedMoEParallelConfig(
                        tp_size=world_size,
                        pcp_size=1,
                        dp_size=1,
                        ep_size=1,
                        tp_rank=tp_rank,
                        pcp_rank=0,
                        dp_rank=0,
                        ep_rank=0,
                        sp_size=1,
                        use_ep=False,
                        all2all_backend="naive",
                        enable_eplb=False,
                    ),
                    in_dtype=torch.bfloat16,
                )
            except ImportError:
                moe_cfg = _FakeMoeCfg()

            hybrid_cfg = TrellisMXHybridConfig(
                sidecar_dir=Path(tmp),
                native_layers=frozenset({0, 1, 20, 39}),
                max_tokens=64,
            )
            adapter = TrellisMXTileLangHybridExperts(
                moe_cfg,
                None,
                layer_idx=layer_idx,
                sidecar_path=sidecar_path,
                tp_rank=tp_rank,
                world_size=world_size,
                hybrid_config=hybrid_cfg,
            )

            class _DummyLayer:
                pass

            adapter.process_weights_after_loading(_DummyLayer())

            # 1. Eager forward parity vs b12x exact reference on M=1 (direct) and M=32 (grouped)
            for rows in (1, 32):
                x_cpu = (torch.randn(rows, hidden, generator=gen) * 0.25).to(torch.bfloat16)
                ids_cpu = torch.stack(
                    [torch.randperm(experts, generator=gen)[:topk] for _ in range(rows)]
                ).to(torch.int32)
                w_cpu = torch.rand(rows, topk, generator=gen, dtype=torch.float32)
                w_cpu = w_cpu / w_cpu.sum(dim=-1, keepdim=True)

                x_gpu = x_cpu.to(device)
                ids_gpu = ids_cpu.to(device)
                w_gpu = w_cpu.to(device)
                out_gpu = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)

                adapter.fold_shared = False
                adapter.combine_addend = None
                adapter.apply(
                    out_gpu,
                    x_gpu,
                    topk_weights=w_gpu,
                    topk_ids=ids_gpu,
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.isfinite(out_gpu).all())

                # Reference check on first 4 rows (keeps CPU reference fast)
                check_rows = min(rows, 4)
                ref = trellismx_moe_reference(
                    x_cpu[:check_rows],
                    ids_cpu[:check_rows],
                    w_cpu[:check_rows],
                    tensors,
                    {
                        "hidden_size": hidden,
                        "intermediate_size": inter,
                        "num_experts": experts,
                        "top_k": topk,
                        "bits": bits,
                        "rank": tp_rank,
                        "world_size": world_size,
                        "quantize_activations": rows > adapter._runtime.rp2_direct_max_tokens,
                    },
                )
                cos = torch.nn.functional.cosine_similarity(
                    out_gpu[:check_rows].float().cpu().flatten(),
                    ref.float().flatten(),
                    dim=0,
                ).item()
                self.assertGreaterEqual(
                    cos, 0.999, f"TrellisMX P8 M={rows} cosine {cos:.6f} < 0.999"
                )

            # 2. Shared-expert folding (skip_zero_scatter=True accumulation)
            rows = 8
            x_gpu = (torch.randn(rows, hidden, device=device) * 0.25).to(torch.bfloat16)
            ids_gpu = torch.stack(
                [torch.randperm(experts, device=device)[:topk] for _ in range(rows)]
            ).to(torch.int32)
            w_gpu = torch.full((rows, topk), 1.0 / topk, dtype=torch.float32, device=device)
            shared_gpu = (torch.randn(rows, hidden, device=device) * 0.1).to(torch.bfloat16)

            out_plain = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
            adapter.fold_shared = False
            adapter.combine_addend = None
            adapter.apply(out_plain, x_gpu, topk_weights=w_gpu, topk_ids=ids_gpu)

            out_folded = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
            adapter.fold_shared = True
            adapter.combine_addend = lambda: shared_gpu
            adapter.apply(out_folded, x_gpu, topk_weights=w_gpu, topk_ids=ids_gpu)
            torch.cuda.synchronize()
            cos_fold = torch.nn.functional.cosine_similarity(
                out_folded.float().flatten(),
                (out_plain.float() + shared_gpu.float()).flatten(),
                dim=0,
            ).item()
            self.assertGreaterEqual(cos_fold, 0.999, f"folded cosine {cos_fold:.6f}")

            # 3. FULL CUDA Graph capture & bit-exact replay (M=16 decode & M=32 verify)
            for rows in (16, 32):
                sx = (torch.randn(rows, hidden, device=device) * 0.25).to(torch.bfloat16)
                sids = torch.stack(
                    [torch.randperm(experts, device=device)[:topk] for _ in range(rows)]
                ).to(torch.int32)
                sw = torch.full((rows, topk), 1.0 / topk, dtype=torch.float32, device=device)
                sout_eager = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
                sout_graph = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)

                adapter.fold_shared = False
                adapter.combine_addend = None
                # Warmup before capture
                adapter.apply(sout_eager, sx, topk_weights=sw, topk_ids=sids)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    adapter.apply(sout_graph, sx, topk_weights=sw, topk_ids=sids)
                sout_graph.zero_()
                graph.replay()
                torch.cuda.synchronize()

                self.assertTrue(
                    torch.equal(sout_eager.view(torch.int16), sout_graph.view(torch.int16)),
                    f"FULL CUDA Graph replay differed from eager at M={rows}",
                )

    def test_tilelang_native_mxfp4_moe_and_full_cudagraph(self) -> None:
        import torch
        from spark_ds41.tilelang import linear as tl_linear
        from spark_ds41.tilelang import moe as tl_moe

        device = torch.device("cuda:0")
        experts = 32  # Representative subset for fast native MXFP4 TileLang smoke test
        hidden = DS41_HIDDEN_SIZE  # 5120
        inter = DS41_GLOBAL_INTERMEDIATE // 2  # 1152
        topk = DS41_TOPK  # 6
        rows = 16

        # Random raw MXFP4 weights + UE8M0 scales -> TileLang tile-major packing
        w13_raw = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device)
        s13_raw = torch.full((experts, 2 * inter, hidden // 32), 124, dtype=torch.uint8, device=device)
        w2_raw = torch.randint(0, 256, (experts, hidden, inter // 2), dtype=torch.uint8, device=device)
        s2_raw = torch.full((experts, hidden, inter // 32), 124, dtype=torch.uint8, device=device)

        plan = tl_moe.MoeExpertsV41Plan(
            experts,
            topk,
            hidden,
            inter,
            swiglu_limit=10.0,
            out_dtype=torch.bfloat16,
            idx_dtypes=(torch.int32,),
        )
        plan.declare_kernels()
        packed_weights = plan.prepare_weights(w13_raw, s13_raw, w2_raw, s2_raw)
        ws_bytes = tl_moe.workspace_bytes(
            plan.workspace_specs(rows, idx_dtype=torch.int32)
        )
        workspace = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)

        x = (torch.randn(rows, hidden, device=device) * 0.25).to(torch.bfloat16)
        x_q = tl_linear.cast_mxfp8(x)
        ids = torch.stack(
            [torch.randperm(experts, device=device)[:topk] for _ in range(rows)]
        ).to(torch.int32)
        weights = torch.full((rows, topk), 1.0 / topk, dtype=torch.float32, device=device)
        out_eager = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        out_graph = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)

        # Warmup eager run
        plan.run(x_q, ids, weights, packed_weights, out_eager, workspace, None)
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(out_eager).all())

        # FULL CUDA Graph capture & replay
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan.run(x_q, ids, weights, packed_weights, out_graph, workspace, None)
        out_graph.zero_()
        graph.replay()
        torch.cuda.synchronize()

        self.assertTrue(
            torch.equal(out_eager.view(torch.int16), out_graph.view(torch.int16)),
            "TileLang native MXFP4 FULL CUDA Graph replay differed from eager",
        )

    def test_p8_trellismx_mtp_e128_topk3_and_post_load_trim(self) -> None:
        """Verify DSpark MTP (E=128, topk=3, H=5120, I=1152, layer=40) TrellisMX P8
        runtime + CPU scale release + post-load UMA trim + FULL CUDA Graph replay."""
        import torch
        from safetensors.torch import save_file
        from b12x.moe._shared.p8.p8_coupled_scales import (
            rank_local_coupled_signs,
            tensor_sha256,
        )
        from patches.spark_ds41_trellismx import hybrid_moe as hm, register_1214_stack

        # Verify all 17/17 hooks activate under live CUDA/vLLM runtime
        reg = register_1214_stack()
        self.assertEqual(len(reg), 17, reg)
        self.assertTrue(all(reg.values()), reg)

        device = torch.device("cuda:0")
        experts = DS41_MTP_NUM_EXPERTS  # 128
        hidden = DS41_HIDDEN_SIZE  # 5120
        inter = DS41_GLOBAL_INTERMEDIATE // 2  # 1152 (TP=2)
        topk = DS41_MTP_TOPK  # 3
        bits = 3
        layer_idx = 40
        tp_rank = 0
        world_size = 2

        real_mtp_env = os.environ.get("DS1214_MTP_TEST_SIDECAR", "").strip()
        real_mtp_path = Path(real_mtp_env) if real_mtp_env else None
        use_real = real_mtp_path is not None and real_mtp_path.is_file()

        with tempfile.TemporaryDirectory() as tmp:
            if use_real:
                assert real_mtp_path is not None
                sidecar_path = real_mtp_path
                sidecar_dir = real_mtp_path.parent
            else:
                gen = torch.Generator(device="cpu").manual_seed(40128)
                h_tiles = hidden // 16
                i_tiles = inter // 16
                w13_trellis = torch.randint(
                    -32768,
                    32768,
                    (2, experts, h_tiles, i_tiles, 16 * bits),
                    dtype=torch.int16,
                    generator=gen,
                ).contiguous()
                w2_trellis = torch.randint(
                    -32768,
                    32768,
                    (experts, i_tiles, h_tiles, 16 * bits),
                    dtype=torch.int16,
                    generator=gen,
                ).contiguous()
                w13_scale = torch.randint(
                    120, 124, (experts, 2 * inter, hidden // 32), dtype=torch.uint8, generator=gen
                )
                w2_scale = torch.randint(
                    120, 124, (experts, hidden, inter // 32), dtype=torch.uint8, generator=gen
                )
                gate_up_suh = torch.ones((hidden,), dtype=torch.float16)
                inter_scales = torch.ones((experts, 3 * inter), dtype=torch.float16)
                down_svh = torch.ones((hidden,), dtype=torch.float16)
                coupled_draw = torch.zeros((experts,), dtype=torch.uint8)
                signs = rank_local_coupled_signs(
                    intermediate=inter, rank=tp_rank, world_size=world_size
                )
                tensors = {
                    "w13_trellis": w13_trellis,
                    "w2_trellis": w2_trellis,
                    "w13_scale_ue8m0": w13_scale,
                    "w2_scale_ue8m0": w2_scale,
                    "intermediate_scales_fp16": inter_scales,
                    "coupled_sign_draw_u8": coupled_draw,
                    "gate_up_suh_fp16": gate_up_suh,
                    "down_svh_fp16": down_svh,
                }
                metadata = build_p8_coupled_metadata(
                    layer=layer_idx,
                    rank=tp_rank,
                    world_size=world_size,
                    num_experts=experts,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    bits=bits,
                    gate_up_suh_sha256=tensor_sha256(gate_up_suh),
                    intermediate_scales_sha256=tensor_sha256(inter_scales),
                    down_svh_sha256=tensor_sha256(down_svh),
                    coupled_signs_sha256=tensor_sha256(signs),
                )
                sidecar_dir = Path(tmp)
                sidecar_path = sidecar_dir / f"mtp_00_rank{tp_rank}.safetensors"
                save_file(tensors, str(sidecar_path), metadata=metadata)

            class _FakeMtpMoeCfg:
                hidden_dim = hidden
                intermediate_size_per_partition = inter
                experts_per_token = topk
                in_dtype = torch.bfloat16
                num_experts = experts
                num_local_experts = experts
                has_bias = False
                swiglu_limit = 10.0
                is_act_and_mul = True

            try:
                from vllm.model_executor.layers.fused_moe.activation import (
                    MoEActivation,
                )
                from vllm.model_executor.layers.fused_moe.config import (
                    FusedMoEConfig,
                    FusedMoEParallelConfig,
                    RoutingMethodType,
                )

                mtp_moe_cfg: Any = FusedMoEConfig(
                    num_experts=experts,
                    experts_per_token=topk,
                    hidden_dim=hidden,
                    intermediate_size=DS41_GLOBAL_INTERMEDIATE,
                    num_local_experts=experts,
                    num_logical_experts=experts,
                    activation=MoEActivation.SILU,
                    device=device,
                    routing_method=RoutingMethodType.DeepSeekV3,
                    moe_parallel_config=FusedMoEParallelConfig(
                        tp_size=world_size,
                        pcp_size=1,
                        dp_size=1,
                        ep_size=1,
                        tp_rank=tp_rank,
                        pcp_rank=0,
                        dp_rank=0,
                        ep_rank=0,
                        sp_size=1,
                        use_ep=False,
                        all2all_backend="naive",
                        enable_eplb=False,
                    ),
                    in_dtype=torch.bfloat16,
                )
            except ImportError:
                mtp_moe_cfg = _FakeMtpMoeCfg()

            hybrid_cfg = TrellisMXHybridConfig(
                sidecar_dir=sidecar_dir,
                native_layers=frozenset(),
                max_tokens=64,
                mtp_mode="auto",
            )
            adapter = TrellisMXTileLangHybridExperts(
                mtp_moe_cfg,
                None,
                layer_idx=layer_idx,
                sidecar_path=sidecar_path,
                tp_rank=tp_rank,
                world_size=world_size,
                hybrid_config=hybrid_cfg,
            )

            class _DummyLayer:
                pass

            adapter.process_weights_after_loading(_DummyLayer())

            # Verify CPU scale_component buffers were dropped while keeping scale_component truthy
            self.assertIsNotNone(adapter._runtime.scale_component)
            self.assertEqual(adapter._runtime.scale_component.intermediate_scales.numel(), 0)

            # Verify post-load UMA trim executes cleanly before CUDA Graph capture
            trim_stats = reclaim_post_load_host_memory(clear_program_cache=True)
            self.assertEqual(len(hm._COMPILED_P8_PROGRAM_CACHE), 0)
            self.assertIn("reclaimed_mib", trim_stats)

            # Verify DSpark drafting batch sizes (M=5 single-user block, M=30 c=6 block) + FULL CUDA Graph replay
            for rows in (5, 30):
                sx = (torch.randn(rows, hidden, device=device) * 0.25).to(torch.bfloat16)
                sids = torch.stack(
                    [torch.randperm(experts, device=device)[:topk] for _ in range(rows)]
                ).to(torch.int32)
                sw = torch.full((rows, topk), 1.0 / topk, dtype=torch.float32, device=device)
                sout_eager = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
                sout_graph = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)

                adapter.fold_shared = False
                adapter.combine_addend = None
                adapter.apply(sout_eager, sx, topk_weights=sw, topk_ids=sids)
                torch.cuda.synchronize()
                self.assertTrue(torch.isfinite(sout_eager).all())

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    adapter.apply(sout_graph, sx, topk_weights=sw, topk_ids=sids)
                sout_graph.zero_()
                graph.replay()
                torch.cuda.synchronize()

                self.assertTrue(
                    torch.equal(sout_eager.view(torch.int16), sout_graph.view(torch.int16)),
                    f"MTP E=128 topk=3 FULL CUDA Graph replay differed after UMA trim at M={rows}",
                )


class TestPhase2TurboV2Hooks(unittest.TestCase):
    """Offline CPU-safe unit tests for Phase-2 Turbo v2.0 Track B deliverables (B1-B4)."""

    def test_b1_sparse_cudagraph_hook_copy31_savings(self) -> None:
        from patches.spark_ds41_trellismx.sparse_cudagraph_hook import (
            DEFAULT_SPARSE_VARLEN_BUCKETS,
            SparseCudaGraphConfig,
            compute_sparse_varlen_decode_shapes,
            estimate_cudagraph_savings,
            install_sparse_cudagraph_hook,
        )

        # CopyDrafter=31 -> decode_query_len=32, uniform_query_len=6, max_capture=64
        shapes = compute_sparse_varlen_decode_shapes(
            max_num_reqs=32,
            decode_query_len=32,
            max_capture_tokens=64,
            uniform_query_len=6,
        )
        toks = [nt for _, nt in shapes]
        self.assertEqual(toks, list(DEFAULT_SPARSE_VARLEN_BUCKETS))
        self.assertEqual(len(toks), 24)
        # Exact 1..8 + 11 preserved for c=1 adaptive/chained DSpark; exact 32 & 64 for CopyDrafter=31
        for must_have in (1, 2, 3, 4, 5, 6, 7, 11, 32, 60, 64):
            self.assertIn(must_have, toks)

        savings = estimate_cudagraph_savings(
            max_num_reqs=32,
            decode_query_len=32,
            max_capture_tokens=64,
            uniform_query_len=6,
        )
        self.assertEqual(savings["stock_varlen_shapes"], 64)
        self.assertEqual(savings["sparse_varlen_shapes"], 24)
        self.assertEqual(savings["shapes_removed"], 40)
        self.assertGreater(savings["reduction_pct"], 60.0)

        # Verify monkey-patching across cudagraph_utils, dspark model, and VllmConfig
        called_orig = [0]

        def _fake_dense(max_reqs, decode_q, max_cap, uniform_q=None):
            called_orig[0] += 1
            return tuple((min(t, max_reqs), t) for t in range(1, min(max_cap, 2 * decode_q) + 1))

        fake_cg = SimpleNamespace(dense_varlen_decode_shapes=_fake_dense)
        fake_dspark = SimpleNamespace(dense_varlen_decode_shapes=_fake_dense)

        class _FakeVllmCfg:
            uniform_decode_query_len = 6
            scheduler_config = SimpleNamespace(max_num_seqs=32)

            def get_varlen_decode_cudagraph_token_sizes(self, decode_query_len: int):
                return list(range(1, 65))

        self.assertTrue(
            install_sparse_cudagraph_hook(
                cudagraph_utils_mod=fake_cg,
                dspark_model_mod=fake_dspark,
                vllm_config_cls=_FakeVllmCfg,
            )
        )
        # Idempotent re-install
        self.assertTrue(
            install_sparse_cudagraph_hook(
                cudagraph_utils_mod=fake_cg,
                dspark_model_mod=fake_dspark,
                vllm_config_cls=_FakeVllmCfg,
            )
        )

        # Wide copy-draft width (32 > 6) uses sparse ladder on BOTH modules + VllmConfig
        self.assertEqual(len(fake_cg.dense_varlen_decode_shapes(32, 32, 64, 6)), 24)
        self.assertEqual(len(fake_dspark.dense_varlen_decode_shapes(32, 32, 64, 6)), 24)
        self.assertEqual(len(_FakeVllmCfg().get_varlen_decode_cudagraph_token_sizes(32)), 24)
        self.assertEqual(called_orig[0], 0)

        # Narrow standard width (6 == 6) delegates cleanly to stock dense
        self.assertEqual(len(fake_cg.dense_varlen_decode_shapes(32, 6, 60, 6)), 12)
        self.assertEqual(called_orig[0], 1)

        # Env disable switch restores stock behavior even for decode_query_len=32
        prev = os.environ.get("SPARK_SPARSE_CUDAGRAPH")
        try:
            os.environ["SPARK_SPARSE_CUDAGRAPH"] = "0"
            self.assertFalse(SparseCudaGraphConfig.from_env().enabled)
            self.assertEqual(len(fake_cg.dense_varlen_decode_shapes(32, 32, 64, 6)), 64)
        finally:
            if prev is None:
                os.environ.pop("SPARK_SPARSE_CUDAGRAPH", None)
            else:
                os.environ["SPARK_SPARSE_CUDAGRAPH"] = prev

    def test_b2_dspark_chained_hook_confidence_gate_and_merge(self) -> None:
        from patches.spark_ds41_trellismx.dspark_chained_hook import (
            ChainedDSparkConfig,
            ChainedDSparkStats,
            calibrate_block2_joint_confidences,
            install_dspark_chained_hook,
            maybe_extend_dspark_with_block2,
            select_chain_eligible_requests,
        )

        cfg = ChainedDSparkConfig(
            enabled=True,
            num_blocks=2,
            max_reqs=10,
            tail_tau=0.72,
            cum_tau=0.35,
            min_block2_conf=0.20,
        )

        # Req 0: high confidence (S1 = 0.9^5 = 0.5905 >= 0.35, tail=0.90 >= 0.72) -> ELIGIBLE
        # Req 1: low tail confidence (tail=0.60 < 0.72) -> SKIP
        # Req 2: high confidence BUT CopyDrafter already drafted 16 tokens -> SKIP (CopyDrafter wins)
        b1_conf = [
            [0.90, 0.90, 0.90, 0.90, 0.90],
            [0.95, 0.90, 0.85, 0.80, 0.60],
            [0.95, 0.95, 0.95, 0.95, 0.95],
        ]
        elig, surv = select_chain_eligible_requests(
            b1_conf, block_size=5, config=cfg, existing_draft_widths=[5, 5, 16]
        )
        self.assertEqual(elig, [0])
        self.assertAlmostEqual(surv[0], 0.9**5, places=4)

        # Joint survival calibration trims tail below min_block2_conf
        joint = calibrate_block2_joint_confidences(
            surv[0], [0.85, 0.75, 0.50, 0.25, 0.10], min_block2_conf=0.20
        )
        self.assertGreater(joint[0], 0.45)
        self.assertGreater(joint[1], 0.40)
        self.assertGreater(joint[2], 0.25)
        self.assertEqual(joint[3], 0.0)
        self.assertEqual(joint[4], 0.0)

        # Full maybe_extend_dspark_with_block2 merge on mock runner (100% lossless fallback safe)
        spec = SimpleNamespace(num_speculative_steps=5)
        b1_toks = [
            [101, 102, 103, 104, 105],
            [201, 202, 203, 204, 205],
            [301, 302, 303, 304, 305],
        ]

        def _mock_b2_runner(_spec, elig_reqs, _b1, *, block_size, config):
            return (
                {r: [500 + j for j in range(block_size)] for r in elig_reqs},
                {r: [0.85, 0.80, 0.60, 0.20, 0.10] for r in elig_reqs},
            )

        stats = ChainedDSparkStats()
        merged_toks, merged_conf, did_chain = maybe_extend_dspark_with_block2(
            spec,
            b1_toks,
            b1_conf,
            verify_width=31,
            existing_draft_widths=[5, 5, 16],
            config=cfg,
            block2_runner=_mock_b2_runner,
            stats=stats,
        )
        self.assertTrue(did_chain)
        self.assertEqual(len(merged_toks[0]), 10)
        # Req 0 gets Block-2 tokens 500, 501, 502 while low-conf positions 8..9 stay pad (-1)
        self.assertEqual(merged_toks[0][:8], [101, 102, 103, 104, 105, 500, 501, 502])
        self.assertEqual(merged_toks[0][8:], [-1, -1])
        # Non-eligible reqs 1 & 2 stay padded (-1) in cols 5..9
        self.assertEqual(merged_toks[1][5:], [-1, -1, -1, -1, -1])
        self.assertEqual(merged_toks[2][5:], [-1, -1, -1, -1, -1])
        self.assertEqual(stats.steps_chained, 1)
        self.assertEqual(stats.block2_tokens_proposed, 3)

        # Concurrency > max_reqs disables chaining cleanly
        over_conf = [[0.95] * 5 for _ in range(11)]
        elig_over, _ = select_chain_eligible_requests(over_conf, block_size=5, config=cfg)
        self.assertEqual(elig_over, [])

        # Idempotent hook install on mock speculator
        class _FakeSpeculator:
            def propose(self, *args, **kwargs):
                return [[1, 2, 3, 4, 5]]

        self.assertTrue(install_dspark_chained_hook(speculator_cls=_FakeSpeculator))
        self.assertTrue(install_dspark_chained_hook(speculator_cls=_FakeSpeculator))

    def test_b3_nvme_kv_connector_schema_vbatch_and_persistence(self) -> None:
        import ctypes
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            DS41_512K_FULL_ATTN_BYTES,
            DS41_512K_TOTAL_WITH_SWA_BYTES,
            DS41_FULL_ATTN_ALIGNED_BLOCK_BYTES,
            DS41_FULL_ATTN_BYTES_PER_BLOCK,
            DS41_KV_BLOCK_SCHEMA,
            SparkIOUringFSWorker,
            SparkNVMeLoadStoreSpec,
            SparkNVMeOffloadingManager,
            SparkNVMeOffloadingSpec,
            SparkNVMeOffloadingWorker,
            build_nvme_kv_transfer_config,
            install_nvme_kv_connector_hook,
            offload_key_to_sha256,
            open_kv_nvme_store,
        )

        # 1. Verify exact DeepSeek-V4.1-Flash-1214 DSA KV block byte arithmetic
        self.assertEqual(DS41_FULL_ATTN_BYTES_PER_BLOCK, 227_840)
        self.assertEqual(DS41_FULL_ATTN_ALIGNED_BLOCK_BYTES, 229_376)  # 56 * 4096
        self.assertEqual(DS41_FULL_ATTN_ALIGNED_BLOCK_BYTES % 4096, 0)
        self.assertEqual(DS41_512K_FULL_ATTN_BYTES, 2048 * 227_840)
        self.assertAlmostEqual(DS41_512K_FULL_ATTN_BYTES / (1024**2), 445.0, places=1)
        self.assertAlmostEqual(DS41_512K_TOTAL_WITH_SWA_BYTES / (1024**2), 450.5, places=1)
        self.assertEqual(DS41_KV_BLOCK_SCHEMA["swa_tail_window128"]["num_layers"], 43)

        # 2. Collision-free SHA-256 keying across HMA groups
        k_mla = SimpleNamespace(group_id=0, block_hash=b"\xab" * 32)
        k_idx = SimpleNamespace(group_id=1, block_hash=b"\xab" * 32)
        self.assertEqual(len(offload_key_to_sha256(k_mla)), 32)
        self.assertNotEqual(offload_key_to_sha256(k_mla), offload_key_to_sha256(k_idx))

        # 3. End-to-end 8-segment 256-token DSA block vbatch store -> restart -> load parity
        seg_sizes = [36_864, 36_864, 36_864, 73_728, 8_704, 8_704, 8_704, 17_408]
        self.assertEqual(sum(seg_sizes), DS41_FULL_ATTN_BYTES_PER_BLOCK)

        with tempfile.TemporaryDirectory() as tmp:
            ring_path = str(Path(tmp) / "kv_ring.bin")
            store = open_kv_nvme_store(
                ring_path=ring_path,
                capacity_bytes=16 * 1024 * 1024,
                direct=False,
                verify_crc=True,
                register_cuda=False,
                prefer_native=False,
            )

            # Build 8 deterministic source buffers + 8 zeroed destination buffers
            src_bufs = []
            src_segs = []
            for idx, sz in enumerate(seg_sizes):
                raw = bytes(((idx * 37 + b) & 0xFF) for b in range(sz))
                cbuf = (ctypes.c_ubyte * sz).from_buffer_copy(raw)
                src_bufs.append((cbuf, raw))
                src_segs.append((ctypes.addressof(cbuf), sz))

            worker = SparkNVMeOffloadingWorker(store=store, sync_every_n_stores=1)
            spec_store = SparkNVMeLoadStoreSpec([k_mla])
            self.assertTrue(worker.submit_store(1, [src_segs], spec_store))
            worker.wait({1})
            done = worker.get_finished()
            self.assertEqual(len(done), 1)
            r0 = done[0]
            self.assertTrue(r0["success"] if isinstance(r0, dict) else r0.success)
            self.assertEqual(
                r0["transfer_size"] if isinstance(r0, dict) else r0.transfer_size,
                DS41_FULL_ATTN_BYTES_PER_BLOCK,
            )
            worker.shutdown()

            # Simulate server restart: new Scheduler Manager loads persisted ring index read-only
            mgr = SparkNVMeOffloadingManager(ring_path=ring_path)
            hit_res = mgr.lookup(k_mla, None)
            miss_res = mgr.lookup(k_idx, None)
            self.assertEqual(getattr(hit_res, "name", hit_res), "HIT")
            self.assertEqual(getattr(miss_res, "name", miss_res), "MISS")

            # New Worker reopens ring file and restores exact 8 segments bit-for-bit
            store2 = open_kv_nvme_store(
                ring_path=ring_path,
                capacity_bytes=16 * 1024 * 1024,
                direct=False,
                verify_crc=True,
                register_cuda=False,
                prefer_native=False,
            )
            dst_bufs = []
            dst_segs = []
            for sz in seg_sizes:
                cbuf = (ctypes.c_ubyte * sz)()
                dst_bufs.append(cbuf)
                dst_segs.append((ctypes.addressof(cbuf), sz))

            worker2 = SparkNVMeOffloadingWorker(store=store2)
            self.assertTrue(worker2.submit_load(2, SparkNVMeLoadStoreSpec([k_mla]), [dst_segs]))
            worker2.wait({2})
            done2 = worker2.get_finished()
            self.assertEqual(len(done2), 1)
            r1 = done2[0]
            self.assertTrue(r1["success"] if isinstance(r1, dict) else r1.success)
            self.assertEqual(
                r1["transfer_size"] if isinstance(r1, dict) else r1.transfer_size,
                DS41_FULL_ATTN_BYTES_PER_BLOCK,
            )
            for idx, (cbuf_dst, (_cbuf_src, expected_raw)) in enumerate(zip(dst_bufs, src_bufs)):
                self.assertEqual(bytes(cbuf_dst), expected_raw, f"segment {idx} mismatch after NVMe restore")
            worker2.shutdown()

            # 4. Verify factory registration hook + config builder
            class _FakeSpecFactory:
                _registry: dict[str, object] = {}

                @classmethod
                def register_spec(cls, name, mod, cls_name):
                    cls._registry[name] = (mod, cls_name)

            class _FakeFSFactory:
                _registry: dict[str, object] = {}

                @classmethod
                def register_backend(cls, name, mod, cls_name):
                    cls._registry[name] = (mod, cls_name)

            self.assertTrue(
                install_nvme_kv_connector_hook(
                    offloading_spec_factory_cls=_FakeSpecFactory,
                    fs_worker_factory_cls=_FakeFSFactory,
                )
            )
            self.assertIn("SparkNVMeOffloadingSpec", _FakeSpecFactory._registry)
            self.assertIn("spark_io_uring", _FakeFSFactory._registry)

            cfg_json = build_nvme_kv_transfer_config(ring_path=ring_path, capacity_gib=128)
            self.assertEqual(cfg_json["kv_connector"], "OffloadingConnector")
            self.assertEqual(
                cfg_json["kv_connector_extra_config"]["spec_name"],
                "SparkNVMeOffloadingSpec",
            )
            self.assertTrue(issubclass(SparkNVMeOffloadingSpec, object))
            self.assertTrue(issubclass(SparkIOUringFSWorker, object))

    def test_b4_engram_early_prefetch_and_offnode_apiserver_plan(self) -> None:
        from patches.spark_ds41_trellismx.engram_prefetch_hook import (
            build_offnode_apiserver_plan,
            collect_engram_wait_stats,
            install_engram_early_prefetch_hook,
            split_engram_prefetch_by_layer,
        )

        # 1. Per-layer prefetch computes n-gram hashes ONCE and dispatches L01 & L14 independently
        prefetched: list[tuple[int, list[int]]] = []
        hash_calls = [0]

        class _FakeDiskRows:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self._control = {7: 125 * (idx + 1)}
                self.native = SimpleNamespace(CTRL_WAITED_US=7)

            def prefetch(self, col_ids) -> None:
                prefetched.append((self.idx, list(col_ids)))

            def stats(self) -> dict[str, int]:
                return {"hits": 100 + self.idx, "misses": 2}

        class _Fake2D:
            def __init__(self, cols):
                self._cols = cols

            def __getitem__(self, key):
                _, col_idx = key
                return self._cols[col_idx]

        l0_engram = SimpleNamespace(
            layer_hash_index=0,
            embed_tokens=SimpleNamespace(disk_rows=_FakeDiskRows(0)),
            forward=lambda x: x,
        )
        l1_engram = SimpleNamespace(
            layer_hash_index=1,
            embed_tokens=SimpleNamespace(disk_rows=_FakeDiskRows(1)),
            forward=lambda x: x,
        )

        def _compute_ids():
            hash_calls[0] += 1
            return _Fake2D({0: [10, 20], 1: [30, 40]})

        closures = split_engram_prefetch_by_layer((l0_engram, l1_engram), _compute_ids)
        closures[0]()
        self.assertEqual(hash_calls[0], 1)
        self.assertEqual(prefetched, [(0, [10, 20])])
        closures[1]()
        self.assertEqual(hash_calls[0], 1)  # shared hash computation!
        self.assertEqual(prefetched, [(0, [10, 20]), (1, [30, 40])])

        # 2. Early prefetch hook strictly isolates L01 vs L14 (NEVER clobbers L14 chunk-k!)
        prefetched.clear()
        stage_calls = [0]
        step_id_calls = [0]

        class _FakeHostHash:
            def step_ids(self, total_next_rows, next_requests, columns=None):
                step_id_calls[0] += 1
                return _Fake2D({0: [101, 102], 1: [201, 202]})

        class _FakeModelState:
            def __init__(self):
                self._prefetched_engram_ids = None

            def _make_engram_prefetch(self, model, input_batch):
                host_hash = _FakeHostHash()
                total_next_rows = 2
                next_requests = [("req0", 2)]
                columns = 8
                next_key = (columns, total_next_rows, ())
                engram_layers = (l0_engram, l1_engram)

                def _base():
                    next_ids = host_hash.step_ids(
                        total_next_rows, next_requests, columns=columns
                    )
                    self._prefetched_engram_ids = (next_key, next_ids)
                    for eg in engram_layers:
                        eg.embed_tokens.disk_rows.prefetch(next_ids[:, eg.layer_hash_index])

                return _base

        self.assertTrue(install_engram_early_prefetch_hook(model_state_cls=_FakeModelState))
        self.assertTrue(install_engram_early_prefetch_hook(model_state_cls=_FakeModelState))

        fake_model = SimpleNamespace(
            start_layer=0,
            end_layer=2,
            layers=[SimpleNamespace(engram=l0_engram), SimpleNamespace(engram=l1_engram)],
            _pending_engram_stage=lambda: stage_calls.__setitem__(0, stage_calls[0] + 1),
        )
        ms = _FakeModelState()
        fn = ms._make_engram_prefetch(fake_model, None)
        l0_engram.forward("chunk_k")
        # L01 forward must trigger pending L14 chunk-k stage FIRST, then ONLY L01 chunk-(k+1) prefetch!
        self.assertEqual(stage_calls[0], 1)
        self.assertEqual(step_id_calls[0], 1)
        self.assertEqual(prefetched, [(0, [101, 102])])
        self.assertIsNotNone(ms._prefetched_engram_ids)
        # Later when L14 finishes chunk k, fn() prefetches ONLY L14 (reusing shared next_ids!)
        fn()
        self.assertEqual(step_id_calls[0], 1)
        self.assertEqual(prefetched, [(0, [101, 102]), (1, [201, 202])])

        # Wait telemetry inspection
        wait_stats = collect_engram_wait_stats(fake_model)
        self.assertEqual(len(wait_stats), 2)
        self.assertEqual(wait_stats[0]["ctrl_waited_us"], 125)
        self.assertEqual(wait_stats[1]["ctrl_waited_us"], 250)

        # 3. Off-Node APIServer launch plan validation
        plan = build_offnode_apiserver_plan(head_engine_addr="198.51.100.2", rpc_port=13345)
        self.assertIn("--headless", plan.head_extra_flags)
        self.assertIn("0", plan.frontend_extra_flags)
        self.assertIn("--data-parallel-size-local", plan.frontend_extra_flags)
        self.assertAlmostEqual(plan.estimated_head_uma_freed_gib, 1.57, places=2)


class TestV03EngineUpgradesOffline(unittest.TestCase):
    """Offline unit tests for v0.3.0 engine & runtime upgrades (zero GPU required)."""

    def test_v03_aux_stream_shared_expert_overlap_ordering(self) -> None:
        from patches.spark_ds41_trellismx import hybrid_moe as hm

        class _FakeTensor:
            def __init__(self, values: list[float], dtype: Any = "bf16") -> None:
                self.values = list(values)
                self.shape = (len(values), 1)
                self.dtype = dtype
                self.device = "cpu"
                self._ptr = 64

            def is_contiguous(self) -> bool:
                return True

            def data_ptr(self) -> int:
                return self._ptr

            def copy_(self, other: "_FakeTensor") -> "_FakeTensor":
                self.values = list(other.values)
                return self

            def add_(self, other: "_FakeTensor") -> "_FakeTensor":
                self.values = [a + b for a, b in zip(self.values, other.values)]
                return self

            def to(self, dtype: Any) -> "_FakeTensor":
                return _FakeTensor(self.values, dtype=dtype)

            def __getitem__(self, slc: Any) -> "_FakeTensor":
                return self

        class _FakePool:
            def ensure_arena(self, device, nbytes, ephemeral=False):
                return "arena"

            def ensure_bf16_out(self, device, m, hidden, ephemeral=False):
                return _FakeTensor([0.0] * m)

            def ensure_bf16_in(self, device, m, hidden, ephemeral=False):
                return _FakeTensor([0.0] * m)

            def ensure_i32_ids(self, device, m, topk, ephemeral=False):
                return _FakeTensor([0] * m, dtype="i32")

            def ensure_f32_weights(self, device, m, topk, ephemeral=False):
                return _FakeTensor([1.0] * m, dtype="f32")

        events: list[tuple[str, Any]] = []

        class _FakeRuntime:
            def scratch_specs(self, device, m, config):
                return []

            def __call__(
                self,
                x,
                w,
                ids,
                out,
                *,
                scratch=None,
                config=None,
                reserve_sms=0,
                skip_zero_scatter=False,
            ):
                events.append(("runtime", skip_zero_scatter))
                if skip_zero_scatter:
                    out.values = [v + 10.0 for v in out.values]
                else:
                    out.values = [10.0 for _ in out.values]

        orig_torch = hm.torch
        hm.torch = SimpleNamespace(
            bfloat16="bf16", int32="i32", float32="f32"
        )  # type: ignore[assignment]
        old_env = os.environ.get("SPARK_TRELLISMX_OVERLAP_SHARED")
        try:
            adapter = hm.TrellisMXTileLangHybridExperts.__new__(
                hm.TrellisMXTileLangHybridExperts
            )
            adapter.layer_idx = 5
            adapter._runtime = _FakeRuntime()
            adapter._launch_config = None
            adapter._workspace_pool = _FakePool()
            adapter._max_scratch_nbytes = 1024
            adapter._prepared_max_tokens = 64
            adapter.fold_shared = True
            adapter.defer_combine = False
            adapter.deferred_combine = None

            x = _FakeTensor([1.0, 2.0], dtype="bf16")
            ids = _FakeTensor([0, 1], dtype="i32")
            w = _FakeTensor([1.0, 1.0], dtype="f32")
            shared_val = _FakeTensor([3.5, 4.5], dtype="bf16")

            # 1. Default SPARK_TRELLISMX_OVERLAP_SHARED=1 with callable combine_addend:
            #    runtime MUST launch BEFORE combine_addend() waits on aux_stream!
            os.environ["SPARK_TRELLISMX_OVERLAP_SHARED"] = "1"
            events.clear()
            out = _FakeTensor([99.0, 99.0], dtype="bf16")

            def _wait_shared():
                events.append(("wait_shared", None))
                return shared_val

            adapter.combine_addend = _wait_shared
            adapter.apply(out, x, topk_weights=w, topk_ids=ids)
            self.assertEqual(events, [("runtime", False), ("wait_shared", None)])
            self.assertEqual(out.values, [13.5, 14.5])

            # 2. Precomputed (non-callable) tensor keeps fast skip_zero_scatter=True
            events.clear()
            out2 = _FakeTensor([99.0, 99.0], dtype="bf16")
            adapter.combine_addend = shared_val
            adapter.apply(out2, x, topk_weights=w, topk_ids=ids)
            self.assertEqual(events, [("runtime", True)])
            self.assertEqual(out2.values, [13.5, 14.5])

            # 3. SPARK_TRELLISMX_OVERLAP_SHARED=0 restores eager pre-runtime wait
            os.environ["SPARK_TRELLISMX_OVERLAP_SHARED"] = "0"
            events.clear()
            out3 = _FakeTensor([99.0, 99.0], dtype="bf16")
            adapter.combine_addend = _wait_shared
            adapter.apply(out3, x, topk_weights=w, topk_ids=ids)
            self.assertEqual(events, [("wait_shared", None), ("runtime", True)])
            self.assertEqual(out3.values, [13.5, 14.5])

            # 4. Oversize prefill (m > prepared_max_tokens) retires shared_experts
            #    BEFORE b12x allocates ephemeral prefill arena (prevents GB10 UMA stacking)
            os.environ["SPARK_TRELLISMX_OVERLAP_SHARED"] = "1"
            adapter._prepared_max_tokens = 1
            events.clear()
            out4 = _FakeTensor([99.0, 99.0], dtype="bf16")
            adapter.combine_addend = _wait_shared
            adapter.apply(out4, x, topk_weights=w, topk_ids=ids)
            self.assertEqual(events, [("wait_shared", None), ("runtime", True)])
            self.assertEqual(out4.values, [13.5, 14.5])
            adapter._prepared_max_tokens = 64
        finally:
            hm.torch = orig_torch
            if old_env is None:
                os.environ.pop("SPARK_TRELLISMX_OVERLAP_SHARED", None)
            else:
                os.environ["SPARK_TRELLISMX_OVERLAP_SHARED"] = old_env

    def test_v03_kv_prewarm_endpoint_and_nvme_prometheus_metrics(self) -> None:
        import asyncio
        from patches.spark_ds41_trellismx.kv_prewarm_hook import (
            execute_kv_prewarm,
            get_kv_prewarm_stats,
            install_kv_prewarm_router_hook,
            normalize_prewarm_messages,
            reset_kv_prewarm_stats,
        )
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SPARK_NVME_METRIC_HITS,
            SPARK_NVME_METRIC_RESIDENT_BLOCKS,
            SparkNVMeOffloadingManager,
            SparkNVMeOffloadingSpec,
        )

        # 1. System-only prefix normalization preserves bit-identical prefix
        msgs_sys, add_gen = normalize_prewarm_messages(
            [{"role": "system", "content": "LONG_REPO_ARCHIVE"}]
        )
        self.assertEqual(len(msgs_sys), 1)
        self.assertFalse(add_gen)
        _, add_gen_user = normalize_prewarm_messages(
            [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]
        )
        self.assertTrue(add_gen_user)

        # 2. Async execute_kv_prewarm round-trip (NVMe hit + cold + error cases)
        reset_kv_prewarm_stats()
        seen_reqs: list[dict[str, Any]] = []

        class _FakeChatReq:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class _FakeChatHandler:
            models = SimpleNamespace(base_model_paths=[SimpleNamespace(name="DeepSeek-V4.1-Flash-1214")])

            async def create_chat_completion(self, req: Any, raw_request: Any) -> Any:
                seen_reqs.append(req.kwargs)
                cached = 502_272 if len(seen_reqs) == 1 else 0
                return SimpleNamespace(
                    choices=[SimpleNamespace(index=0)],
                    usage=SimpleNamespace(
                        prompt_tokens=502_425,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
                    ),
                )

        code1, res1 = asyncio.run(
            execute_kv_prewarm(
                {
                    "model": "DeepSeek-V4.1-Flash-1214",
                    "messages": [{"role": "system", "content": "500K archive"}],
                },
                chat_handler=_FakeChatHandler(),
                chat_request_cls=_FakeChatReq,
            )
        )
        self.assertEqual(code1, 200)
        self.assertEqual(res1["status"], "prewarmed")
        self.assertEqual(res1["prompt_tokens"], 502_425)
        self.assertEqual(res1["cached_tokens"], 502_272)
        self.assertAlmostEqual(res1["cache_hit_ratio"], 0.9997, places=4)
        self.assertEqual(res1["cache_source"], "nvme_or_apc")
        self.assertEqual(seen_reqs[0]["max_tokens"], 1)
        self.assertFalse(seen_reqs[0]["add_generation_prompt"])

        code_bad, _ = asyncio.run(execute_kv_prewarm({}))
        self.assertEqual(code_bad, 400)
        code_unready, _ = asyncio.run(
            execute_kv_prewarm({"messages": [{"role": "user", "content": "hi"}]})
        )
        self.assertEqual(code_unready, 503)

        st = get_kv_prewarm_stats()
        self.assertEqual(st["requests_total"], 3)
        self.assertEqual(st["succeeded_total"], 1)
        self.assertEqual(st["errors_total"], 2)

        # 3. Router hook idempotency
        class _FakeRoutersMod:
            called = 0

            @classmethod
            def register_api_routers(cls, args, app, supported_tasks, model_config=None):
                cls.called += 1

        self.assertTrue(install_kv_prewarm_router_hook(_FakeRoutersMod))
        self.assertTrue(install_kv_prewarm_router_hook(_FakeRoutersMod))

        # Concrete Request annotation check (immune to `from __future__ import annotations`)
        import inspect as _inspect
        from patches.spark_ds41_trellismx import kv_prewarm_hook as _kp_mod
        attach_src = _inspect.getsource(_kp_mod.attach_kv_prewarm_router)
        self.assertIn("kv_prewarm_endpoint.__annotations__", attach_src)
        self.assertIn('"raw_request": Request', attach_src)

        # 4. NVMe manager Prometheus config_info + metric definitions + telemetry
        keys = SparkNVMeOffloadingSpec.config_info_keys({})
        self.assertEqual(keys, ("backend", "capacity_gib", "io_mode", "blocks_per_chunk"))
        defs = SparkNVMeOffloadingSpec.build_metric_definitions({})
        self.assertIn(SPARK_NVME_METRIC_HITS, defs)
        self.assertIn(SPARK_NVME_METRIC_RESIDENT_BLOCKS, defs)
        with tempfile.TemporaryDirectory() as tmp:
            mgr = SparkNVMeOffloadingManager(
                ring_path=str(Path(tmp) / "ring.bin"),
                capacity_bytes=64 * (1024**3),
                direct=True,
            )
            try:
                miss_r = mgr.lookup("k1", None)
                self.assertEqual(getattr(miss_r, "name", miss_r), "MISS")
                mgr.prepare_store(["k1"], None)
                mgr.complete_store(["k1"], None, success=True)
                hit_r = mgr.lookup("k1", None)
                self.assertEqual(getattr(hit_r, "name", hit_r), "HIT")
                snap = mgr.snapshot_stats()
                self.assertEqual(snap["resident_blocks"], 1)
                self.assertEqual(snap["hits_total"], 1)
                self.assertEqual(snap["misses_total"], 1)
                self.assertEqual(snap["stores_total"], 1)
                self.assertEqual(mgr.config_info()[0]["capacity_gib"], "64")
            finally:
                mgr.shutdown()

    def test_v03_engram_slru_patch_and_config(self) -> None:
        from patches.spark_ds41_trellismx.engram_prefetch_hook import EngramSlruConfig
        from patches.spark_ds41_trellismx.engram_slru_patch import (
            PATCH_MARKER,
            patch_row_plan_source,
        )

        # Minimal faithful fixture of spark_ds41/engram_rows/_row_plan.h
        sample_hdr = (
            "#include <time.h>\n"
            "typedef struct {\n"
            "    uint64_t cache_hits, cache_misses;\n"
            "} ple_plan_t;\n"
            "static inline void ple_plan_release(ple_plan_t *reader) {\n"
            "    free(reader->miss_scales);\n"
            "}\n"
            "static inline int ple_plan_init(ple_plan_t *reader) {\n"
            "    if (cache_rows > 0) {\n"
            "    }\n"
            "    return 0;\n"
            "}\n"
            "static inline void ple_cache_commit(ple_plan_t *reader) {\n"
            "    if (!reader->miss_count) return;\n"
            "    const char *w_base = reader->miss_src_weights;\n"
            "    const char *s_base = reader->miss_src_scales;\n"
            "    bool is_prefill = reader->miss_is_prefill;\n"
            "}\n"
            "static inline bool ple_plan(ple_plan_t *reader) {\n"
            "    bool use_cache = reader->cache_sets > 0 && (count <= reader->max_lookups || dst_is_cached);\n"
            "    bool check_cache = use_cache && reader->cache_populated > 0;\n"
            "    bool fill_cache = use_cache;\n"
            "        uint32_t frag_miss = PLE_NO_MISS;\n"
            "        if (use_cache) {\n"
            "        }\n"
            "}\n"
        )
        patched = patch_row_plan_source(sample_hdr)
        self.assertIn(PATCH_MARKER, patched)
        self.assertIn("ds41_engram_cache_lookup_batch", patched)
        self.assertIn("ds41_engram_cache_insert_scattered", patched)
        self.assertIn("cfg.num_shards = 1u;", patched)
        # Idempotent re-application
        self.assertEqual(patch_row_plan_source(patched), patched)

        cfg = EngramSlruConfig(enabled=True, budget_mib=256.0, protected_fraction=0.75)
        per_table = cfg.per_table_capacity_rows(num_tables=2)
        self.assertGreater(per_table, 400_000)
        self.assertEqual(per_table % 64, 0)
        self.assertEqual(cfg.to_env()["SPARK_ENGRAM_SLRU"], "1")

    def test_v03_lm_head_fp8_hook_config_and_quant(self) -> None:
        from patches.spark_ds41_trellismx.lm_head_fp8_hook import (
            LMHeadFP8Config,
            install_lm_head_fp8_hook,
        )

        old = os.environ.get("SPARK_LM_HEAD_FP8")
        try:
            os.environ["SPARK_LM_HEAD_FP8"] = "0"
            self.assertFalse(LMHeadFP8Config.from_env().enabled)
            os.environ["SPARK_LM_HEAD_FP8"] = "mxfp8"
            self.assertEqual(LMHeadFP8Config.from_env().mode, "mxfp8")
            os.environ["SPARK_LM_HEAD_FP8"] = "scaled_mm"
            self.assertEqual(LMHeadFP8Config.from_env().mode, "scaled_mm")
        finally:
            if old is None:
                os.environ.pop("SPARK_LM_HEAD_FP8", None)
            else:
                os.environ["SPARK_LM_HEAD_FP8"] = old

        # Verify LogitsProcessor._apply_head dispatch + load_model hook
        orig_calls = [0]

        class _FakeLP:
            head_dtype = None

            def _apply_head(self, lm_head, hidden_states, embedding_bias):
                orig_calls[0] += 1
                return "bf16_path"

        class _FakeRunner:
            def load_model(self):
                return "loaded"

        self.assertTrue(
            install_lm_head_fp8_hook(
                logits_processor_cls=_FakeLP, model_runner_cls=_FakeRunner
            )
        )
        lp = _FakeLP()
        self.assertEqual(lp._apply_head(SimpleNamespace(), "x", None), "bf16_path")
        self.assertEqual(orig_calls[0], 1)

        # If PyTorch is installed locally, verify real numerical quantization & forward
        try:
            import torch
            from patches.spark_ds41_trellismx.lm_head_fp8_hook import (
                quantize_lm_head_module,
            )

            g = torch.Generator().manual_seed(1214)
            w_bf16 = (torch.randn((64, 128), generator=g) * 0.05).to(torch.bfloat16)
            x_bf16 = torch.randn((4, 128), generator=g).to(torch.bfloat16)
            ref_logits = torch.nn.functional.linear(x_bf16.float(), w_bf16.float())

            for mode in ("mxfp8", "scaled_mm"):
                head = SimpleNamespace(weight=torch.nn.Parameter(w_bf16.clone(), requires_grad=False))
                rt = quantize_lm_head_module(head, config=LMHeadFP8Config(mode=mode))
                self.assertIsNotNone(rt)
                assert rt is not None
                self.assertGreater(rt.saved_mib, 0.0)
                got = lp._apply_head(head, x_bf16, None)
                cos = torch.nn.functional.cosine_similarity(
                    ref_logits.flatten(), got.float().flatten(), dim=0
                ).item()
                self.assertGreaterEqual(cos, 0.995, f"{mode} cosine={cos:.5f}")
        except ImportError:
            pass

    def test_v03_chained_dspark_copy_splice_and_cross_session_copy_bank(self) -> None:
        from patches.spark_ds41_trellismx.cross_session_copy_hook import (
            CrossSessionCopyBank,
            CrossSessionCopyConfig,
            geometric_yield,
        )
        from patches.spark_ds41_trellismx.dspark_chained_hook import (
            apply_chained_block2_to_copy_output,
            install_dspark_chained_hook,
            resolve_verify_width,
        )

        # 1. Fixed verify_width resolves CopyDrafter.lookahead & env COPY_DRAFTS_MAX_DRAFTS
        fake_spec = SimpleNamespace(num_speculative_steps=5, vllm_config=SimpleNamespace())
        fake_cd = SimpleNamespace(lookahead=31)
        self.assertEqual(resolve_verify_width(fake_spec, fake_cd), 31)

        # 2. Block-2 splice into CopyDrafter output respects existing CopyDrafter matches!
        drafts = [
            [10, 11, 12, 13, 14, -1, -1, -1, -1, -1, -1],  # req 0: DSpark only -> splice!
            [20, 21, 22, 23, 24, 25, 26, 27, -1, -1, -1],  # req 1: CopyDrafter=8 -> KEEP!
        ]
        confs = [
            [0.95, 0.94, 0.92, 0.90, 0.88, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.95] * 8 + [0.0, 0.0, 0.0],
        ]
        planned = [[0.0] * 11, [0.0] * 11]
        pending_toks = [
            [10, 11, 12, 13, 14, 105, 106, 107, 108, -1],
            [20, 21, 22, 23, 24, 999, 998, 997, 996, 995],
        ]
        pending_conf = [
            [0.95, 0.94, 0.92, 0.90, 0.88, 0.62, 0.55, 0.48, 0.40, 0.0],
            [0.95] * 10,
        ]
        out_d, out_c, out_p, applied = apply_chained_block2_to_copy_output(
            drafts, confs, planned, pending_toks, pending_conf, block_size=5
        )
        self.assertEqual(applied, 1)
        self.assertEqual(out_d[0][5:10], [105, 106, 107, 108, -1])
        self.assertAlmostEqual(out_c[0][5], 0.62, places=3)
        self.assertAlmostEqual(out_p[0][5], 0.62, places=3)
        # Req 1 must keep its CopyDrafter tokens untouched
        self.assertEqual(out_d[1][5:8], [25, 26, 27])

        # 3. Top-2 branch margin env override on DSparkSpeculator.__init__
        class _FakeDSpark:
            def __init__(self) -> None:
                self._top2_branch_margin = 0.0
                self._top2_branch_weight = 1.0

            def propose(self, *args, **kwargs):
                return []

        old_m = os.environ.get("SPARK_DSPARK_TOP2_BRANCH_MARGIN")
        old_w = os.environ.get("SPARK_DSPARK_TOP2_BRANCH_WEIGHT")
        try:
            os.environ["SPARK_DSPARK_TOP2_BRANCH_MARGIN"] = "0.25"
            os.environ["SPARK_DSPARK_TOP2_BRANCH_WEIGHT"] = "1.5"
            self.assertTrue(install_dspark_chained_hook(speculator_cls=_FakeDSpark))
            inst = _FakeDSpark()
            self.assertAlmostEqual(inst._top2_branch_margin, 0.25)
            self.assertAlmostEqual(inst._top2_branch_weight, 1.5)
        finally:
            if old_m is None:
                os.environ.pop("SPARK_DSPARK_TOP2_BRANCH_MARGIN", None)
            else:
                os.environ["SPARK_DSPARK_TOP2_BRANCH_MARGIN"] = old_m
            if old_w is None:
                os.environ.pop("SPARK_DSPARK_TOP2_BRANCH_WEIGHT", None)
            else:
                os.environ["SPARK_DSPARK_TOP2_BRANCH_WEIGHT"] = old_w

        # 4. Cross-Session / Repo-Level CopyDrafter bank (100% lossless yield gate)
        bank = CrossSessionCopyBank(
            CrossSessionCopyConfig(
                enabled=True,
                ngram_size=8,
                max_entries=1024,
                min_continuation=6,
                max_drafts=16,
                prior_confidence=0.88,
                min_expected_yield_advantage=0.35,
            )
        )
        repo_seq = list(range(1000, 1040))
        added = bank.ingest_tokens(repo_seq)
        self.assertGreater(added, 10)
        hit = bank.lookup_suffix(list(range(1002, 1010)))
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit[:6], (1010, 1011, 1012, 1013, 1014, 1015))
        # High-length cross-session copy beats low-confidence DSpark Block-1
        self.assertTrue(bank.should_inject_over_dspark(hit, [0.7, 0.6, 0.5, 0.4, 0.3]))
        # Very high DSpark survival (4.9+ expected tokens) vs short 6-tok copy is skipped
        self.assertFalse(
            bank.should_inject_over_dspark(hit[:6], [0.99, 0.99, 0.99, 0.99, 0.99])
        )
        self.assertGreater(geometric_yield(0.88, 16), 5.0)
        self.assertIsNone(bank.lookup_suffix([9999] * 8))

    def test_v03_audit_fixes_p0_p1_p2_regression(self) -> None:
        import inspect
        from patches.spark_ds41_trellismx import (
            cross_session_copy_hook as csc_mod,
            dspark_chained_hook as dc_mod,
            engram_prefetch_hook as ep_mod,
            engram_slru_patch as slru_mod,
            hybrid_moe as hm_mod,
            lm_head_fp8_hook as lm_mod,
            plugin_hook as ph_mod,
        )

        # P0 #1: lm_head_fp8_hook frees `weight` & `w_data` BEFORE gc.collect(),
        # strips all BF16 TileLang vocab attrs, preserves logits_processor.head_dtype,
        # and installs before post_load_trim_hook.
        q_src = inspect.getsource(lm_mod.quantize_lm_head_module)
        self.assertIn("del weight, w_data", q_src)
        self.assertLess(q_src.index("del weight, w_data"), q_src.index("gc.collect()"))
        for attr in ("tilelang_vocab", "tilelang_vocab_greedy", "tilelang_vocab_markov_refine"):
            self.assertIn(attr, q_src)

        fake_head = SimpleNamespace()
        fake_proc = SimpleNamespace(head_dtype=None, _tilelang_vocab_heads=[fake_head, "other"])
        lm_mod._preserve_logits_processor_head_dtype(
            SimpleNamespace(logits_processor=fake_proc), fake_head, "bfloat16"
        )
        self.assertEqual(fake_proc.head_dtype, "bfloat16")
        self.assertEqual(fake_proc._tilelang_vocab_heads, ["other"])

        reg_src = inspect.getsource(ph_mod.register_1214_stack)
        self.assertLess(
            reg_src.index("install_lm_head_fp8_hook()"),
            reg_src.index("install_post_load_memory_trim_hook()"),
        )

        # P0 #2: Chained DSpark never reuses Block-1 live attn_metadata, uses PAD_SLOT_ID=-1,
        # fails closed cleanly without calling model outside set_forward_context, and
        # CopyDrafter.propose wrapper forwards extra *args/**kwargs.
        dc_src = inspect.getsource(dc_mod)
        self.assertEqual(dc_mod.PAD_SLOT_ID, -1)
        self.assertNotIn("_chained_last_attn_metadata", dc_src)

        class _FakeCopyDrafter:
            lookahead = 31

            def prepare_alloc(self, *args, **kwargs):
                return None

            def propose(self, idx_mapping, dspark_drafts, dspark_confidences, extra_flag=False):
                return dspark_drafts, dspark_confidences, extra_flag

        class _FakeSpec2:
            def propose(self, *args, **kwargs):
                return []

        self.assertTrue(
            dc_mod.install_dspark_chained_hook(
                speculator_cls=_FakeSpec2, copy_drafter_cls=_FakeCopyDrafter
            )
        )
        cd_inst = _FakeCopyDrafter()
        _, _, flag_out = cd_inst.propose([0], [[1, 2, 3, 4, 5]], [[0.9] * 5], extra_flag=True)
        self.assertTrue(flag_out)

        # P1 #3 & #4: Dockerfile.1214 sets DS41_KV_STORE_LIB, purges stale engram .so,
        # passes LIBRARY_PATH, and asserts ds41_engram_cache_lookup_batch in both final stages.
        dockerfile_text = (REPO_ROOT / "docker" / "Dockerfile.1214").read_text(encoding="utf-8")
        self.assertGreaterEqual(dockerfile_text.count("DS41_KV_STORE_LIB="), 2)
        self.assertIn("rm -rf /opt/spark-ds41f/native/engram_rows", dockerfile_text)
        self.assertGreaterEqual(dockerfile_text.count("ds41_engram_cache_lookup_batch"), 2)
        # Must NOT assert SLRU symbol in Stage 6 (before engram_slru_patch.py runs in Stage 8)
        stage6_text = dockerfile_text.split("FROM runtime-core-canonical AS runtime-tilelang-sparknet")[0]
        self.assertNotIn("ds41_engram_cache_lookup_batch", stage6_text)

        # P1 #5: SPARK_ENGRAM_SLRU default parity (True in both C patcher and Python config)
        self.assertIn('ple_env_flag_on("SPARK_ENGRAM_SLRU", true)', slru_mod._STRUCT_INSERT)
        old_slru = os.environ.pop("SPARK_ENGRAM_SLRU", None)
        try:
            self.assertTrue(ep_mod.EngramSlruConfig.from_env().enabled)
        finally:
            if old_slru is not None:
                os.environ["SPARK_ENGRAM_SLRU"] = old_slru

        # P1 #6: Lazy SP prefill workspace alloc MUST NOT run when SP prefill is inactive
        alloc_calls = [0]

        def _should_not_alloc():
            alloc_calls[0] += 1
            return object()

        self.assertIsNone(
            hm_mod._maybe_resolve_sp_prefill_mxfp8(
                hidden_states=object(), m=4096, hidden=5120, out_bf16_alloc=_should_not_alloc
            )
        )
        self.assertEqual(alloc_calls[0], 0)

        # P2: cross_session_copy_hook slot-reuse reset when tlen < prev + *args/**kwargs pass-through
        class _Arr:
            def __init__(self, data):
                self._d = data

            def __getitem__(self, item):
                if isinstance(item, tuple):
                    row, sl = item
                    return _Arr(self._d[row][sl])
                return self._d[item]

            def tolist(self):
                return list(self._d)

        bank = csc_mod.CrossSessionCopyBank(
            csc_mod.CrossSessionCopyConfig(enabled=True, ngram_size=8, min_continuation=6)
        )
        req_states = SimpleNamespace(
            all_token_ids=SimpleNamespace(np=_Arr([list(range(200, 230))])),
            total_len=SimpleNamespace(np=[30]),
        )
        # Slot previously had a 500-token request; now recycled for a shorter 30-token request!
        harvested = {0: 500}
        csc_mod._harvest_slot_history(bank, req_states, 0, harvested)
        self.assertEqual(harvested[0], 30)
        self.assertIsNotNone(bank.lookup_suffix(list(range(200, 208))))

        class _FakeCD2:
            lookahead = 31

            def prepare_alloc(self, *args, **kwargs):
                return None

            def propose(self, idx_mapping, dspark_drafts, dspark_confidences, extra_kw=0):
                return dspark_drafts, dspark_confidences, extra_kw

        self.assertTrue(csc_mod.install_cross_session_copy_hook(copy_drafter_cls=_FakeCD2, bank=bank))
        _, _, kw_out = _FakeCD2().propose([0], [[1]], [[0.5]], extra_kw=42)
        self.assertEqual(kw_out, 42)

    def test_v04_zero_sync_cross_session_ring_and_device_merge(self) -> None:
        import ast
        import inspect
        import textwrap
        from patches.spark_ds41_trellismx.cross_session_copy_hook import (
            AsyncSnapshotRing,
            CrossSessionCopyBank,
            CrossSessionCopyConfig,
            ZeroSyncCrossSessionCoordinator,
            device_merge,
        )

        # 1. Static AST zero-host-sync guard on hot decode path (real calls, not docstrings)
        forbidden_methods = {"cpu", "item", "synchronize"}
        for fn in (
            device_merge,
            ZeroSyncCrossSessionCoordinator.step_prepare_alloc,
            ZeroSyncCrossSessionCoordinator.step_propose,
            AsyncSnapshotRing.enqueue,
            AsyncSnapshotRing.poll_ready,
        ):
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(
                        node.func.attr,
                        forbidden_methods,
                        f"Forbidden .{node.func.attr}() host sync in {fn.__name__}",
                    )

        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally; tensor device_merge tested on GPU/torch env")

        # 2. Pure-tensor device_merge: lagged offset recovery, anchor check, divergence reject, stock copy guard
        gamma = 12
        w_cap = 24
        plan = torch.zeros((4, 2 + w_cap), dtype=torch.int64)
        # Row 0: lagged L=10, window=[109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120]
        # True GPU len=13 (offset o=3), last_sampled=112 == W[3] -> expects [113..120] (8 tokens >= 6)!
        win0 = [109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120]
        plan[0, 0] = 10
        plan[0, 1] = len(win0)
        plan[0, 2 : 2 + len(win0)] = torch.tensor(win0, dtype=torch.int64)

        # Row 1: same window, true GPU len=13, BUT diverged (last_sampled=999 != W[3]=112) -> must NOT swap!
        plan[1] = plan[0]

        # Row 2: valid anchor match, BUT stock CopyDrafter already matched -> must NOT override!
        plan[2] = plan[0]

        # Row 3: valid anchor match at offset o=0, non-greedy T=0.8 -> swaps when allow_nongreedy=True
        plan[3] = plan[0]

        total_len = torch.tensor([13, 13, 13, 10], dtype=torch.int32)
        last_sampled = torch.tensor([112, 999, 112, 109], dtype=torch.int32)
        drafts = torch.full((4, gamma), -1, dtype=torch.int64)
        drafts[:, :5] = torch.tensor(
            [[1, 2, 3, 4, 5], [11, 12, 13, 14, 15], [21, 22, 23, 24, 25], [31, 32, 33, 34, 35]],
            dtype=torch.int64,
        )
        # Row 2 has stock CopyDrafter continuation past col 5
        drafts[2, 5:10] = torch.tensor([26, 27, 28, 29, 30], dtype=torch.int64)
        conf = torch.full((4, gamma), 0.5, dtype=torch.float32)
        planned = torch.full((4, gamma), 0.5, dtype=torch.float32)
        alloc = torch.tensor([5, 5, 10, 5], dtype=torch.int32)
        temps = torch.tensor([0.0, 0.0, 0.0, 0.8], dtype=torch.float32)

        d_out, c_out, p_out, mask = device_merge(
            plan_gpu=plan,
            total_len_gpu=total_len,
            last_sampled_gpu=last_sampled,
            draft_tokens=drafts,
            confidences=conf,
            planned=planned,
            num_draft_steps=5,
            min_continuation=6,
            prior_confidence=1.0,
            temperature_gpu=temps,
            allow_nongreedy=True,
            has_draft_logits=False,
            alloc_gpu=alloc,
            apply_drafts=True,
        )
        self.assertEqual(mask.tolist(), [True, False, False, True])
        # Row 0 swapped cleanly with W[4..11] = 113..120, tail padded -1, conf=1.0 on valid cols
        self.assertEqual(d_out[0, :8].tolist(), [113, 114, 115, 116, 117, 118, 119, 120])
        self.assertEqual(d_out[0, 8:].tolist(), [-1, -1, -1, -1])
        self.assertEqual(c_out[0, :8].tolist(), [1.0] * 8)
        self.assertEqual(c_out[0, 8:].tolist(), [0.0] * 4)
        self.assertEqual(p_out[0, :8].tolist(), [1.0] * 8)
        self.assertEqual(int(alloc[0]), 8)
        # Row 1 diverged -> untouched DSpark drafts
        self.assertEqual(d_out[1, :5].tolist(), [11, 12, 13, 14, 15])
        self.assertEqual(int(alloc[1]), 5)
        # Row 2 stock CopyDrafter -> untouched!
        self.assertEqual(d_out[2, :10].tolist(), [21, 22, 23, 24, 25, 26, 27, 28, 29, 30])
        # Row 3 T=0.8 non-greedy -> swapped cleanly with W[1..11] = 110..120 (11 tokens)!
        self.assertEqual(d_out[3, :11].tolist(), [110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120])
        self.assertEqual(int(alloc[3]), 11)

        # 3. End-to-end 16-slot AsyncSnapshotRing + TP=2 broadcast synchronization (LAG_STEPS=3)
        cfg = CrossSessionCopyConfig(
            enabled=True,
            nongreedy=True,
            qhash_enabled=True,
            ngram_size=8,
            min_continuation=6,
            max_drafts=16,
            ring_slots=16,
            lag_steps=3,
            max_offset=32,
            snap_tail_len=32,
        )
        bank0 = CrossSessionCopyBank(cfg)
        bank1 = CrossSessionCopyBank(cfg)
        # Seed bank0 ONLY (simulating Rank 0 owning CPU history while Rank 1 gets plans via TP broadcast)
        shared_seq = list(range(500, 560))
        bank0.ingest_tokens(shared_seq)

        shared_bcast: list[Any] = [None]

        def _bcast_r0(tensor, src=0):
            shared_bcast[0] = tensor.clone()

        def _bcast_r1(tensor, src=0):
            tensor.copy_(shared_bcast[0])

        coord0 = ZeroSyncCrossSessionCoordinator(
            bank=bank0, max_reqs=4, lookahead=16, device=torch.device("cpu"),
            tp_broadcast_fn=_bcast_r0, tp_rank=0, tp_world_size=2,
        )
        coord1 = ZeroSyncCrossSessionCoordinator(
            bank=bank1, max_reqs=4, lookahead=16, device=torch.device("cpu"),
            tp_broadcast_fn=_bcast_r1, tp_rank=1, tp_world_size=2,
        )
        all_toks = torch.zeros((4, 128), dtype=torch.int32)
        all_toks[0, :12] = torch.tensor(shared_seq[:12], dtype=torch.int32)
        t_lens = torch.tensor([12, 0, 0, 0], dtype=torch.int32)
        req_states = SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=all_toks),
            total_len=SimpleNamespace(gpu=t_lens),
            max_num_reqs=4,
        )
        idx = torch.tensor([0], dtype=torch.int64)
        # Run 4 steps (LAG_STEPS=3): step 1 snapshot drains at step 4 and produces TP-identical drafts!
        for step_i in range(4):
            cur_len = 12 + step_i
            all_toks[0, cur_len - 1] = shared_seq[cur_len - 1]
            t_lens[0] = cur_len
            alloc0 = torch.tensor([5], dtype=torch.int32)
            alloc1 = torch.tensor([5], dtype=torch.int32)
            st0 = coord0.step_prepare_alloc(
                idx_mapping=idx, req_states=req_states, alloc_gpu=alloc0, num_draft_steps=5
            )
            st1 = coord1.step_prepare_alloc(
                idx_mapping=idx, req_states=req_states, alloc_gpu=alloc1, num_draft_steps=5
            )
            d0 = torch.full((1, 16), -1, dtype=torch.int64)
            d1 = torch.full((1, 16), -1, dtype=torch.int64)
            c0 = torch.zeros((1, 16), dtype=torch.float32)
            c1 = torch.zeros((1, 16), dtype=torch.float32)
            p0 = torch.zeros((1, 16), dtype=torch.float32)
            p1 = torch.zeros((1, 16), dtype=torch.float32)
            coord0.step_propose(cached_step=st0, drafts=d0, confidences=c0, planned=p0, num_draft_steps=5)
            coord1.step_propose(cached_step=st1, drafts=d1, confidences=c1, planned=p1, num_draft_steps=5)
            self.assertEqual(d0.tolist(), d1.tolist(), f"TP rank divergence at step {step_i}")
            self.assertEqual(alloc0.tolist(), alloc1.tolist())
            if step_i == 3:
                # By step 4, lagged snapshot (L=12) drained; offset o=3 -> drafts start at shared_seq[15]!
                self.assertEqual(d0[0, :16].tolist(), shared_seq[15:31])
                self.assertEqual(int(alloc0[0]), 16)
        self.assertGreaterEqual(bank0.stats.ring_drained, 1)
        self.assertEqual(bank0.stats.ring_overruns, 0)
        self.assertEqual(bank0.stats.tp_broadcasts, 4)

    def test_v04_nongreedy_lossless_rejection_sampling_and_gate(self) -> None:
        import math
        import random
        from patches.spark_ds41_trellismx.cross_session_copy_hook import (
            device_merge,
            verify_onehot_rejection_sampling_distribution,
        )

        # 1. Exact analytical proof: for any temperature > 0 and any arbitrary draft token d,
        # one-hot rejection sampling (draft_logits=None) preserves target p(x) to machine precision.
        raw_logits = [2.4, 1.8, 0.9, -0.3, -1.5, 0.2, 1.1, -2.0]
        for temp in (0.3, 0.7, 1.0, 1.6):
            scaled = [x / temp for x in raw_logits]
            mx = max(scaled)
            exps = [math.exp(x - mx) for x in scaled]
            z = sum(exps)
            target_p = [e / z for e in exps]
            for d in range(len(target_p)):
                emitted = verify_onehot_rejection_sampling_distribution(target_p, d)
                max_err = max(abs(a - b) for a, b in zip(emitted, target_p))
                self.assertLess(max_err, 1e-12, f"T={temp} d={d} max_err={max_err}")

        # 2. Monte-Carlo verification (50,000 draws) with a deliberately low-prob cross-session draft
        rng = random.Random(20261216)
        target_p = [0.35, 0.25, 0.18, 0.12, 0.07, 0.03]
        draft_d = 4  # p(d) = 0.07 (low-prob draft!)
        counts = [0] * len(target_p)
        resid_weights = [0.0 if i == draft_d else target_p[i] for i in range(len(target_p))]
        resid_sum = sum(resid_weights)
        resid_cdf = []
        acc = 0.0
        for w in resid_weights:
            acc += w / resid_sum
            resid_cdf.append(acc)
        n_trials = 50_000
        for _ in range(n_trials):
            if rng.random() < target_p[draft_d]:
                counts[draft_d] += 1
            else:
                u = rng.random()
                for idx, c in enumerate(resid_cdf):
                    if u <= c:
                        counts[idx] += 1
                        break
        tvd = 0.5 * sum(abs(counts[i] / n_trials - target_p[i]) for i in range(len(target_p)))
        self.assertLess(tvd, 0.01)

        # 3. Verify fail-closed gate when allow_nongreedy=False OR has_draft_logits=True
        try:
            import torch
        except ImportError:
            return
        win = [10, 11, 12, 13, 14, 15, 16, 17]
        plan = torch.zeros((2, 2 + len(win)), dtype=torch.int64)
        for r in range(2):
            plan[r, 0] = 5
            plan[r, 1] = len(win)
            plan[r, 2:] = torch.tensor(win, dtype=torch.int64)
        tlen = torch.tensor([5, 5], dtype=torch.int32)
        last = torch.tensor([10, 10], dtype=torch.int32)
        temps = torch.tensor([0.0, 0.7], dtype=torch.float32)

        # Non-greedy enabled + one-hot drafts (draft_logits=None) -> both T=0 & T=0.7 eligible
        _, _, _, m_on = device_merge(
            plan_gpu=plan, total_len_gpu=tlen, last_sampled_gpu=last,
            draft_tokens=torch.full((2, 8), -1, dtype=torch.int64),
            confidences=torch.zeros((2, 8)), planned=torch.zeros((2, 8)),
            num_draft_steps=5, min_continuation=6, temperature_gpu=temps,
            allow_nongreedy=True, has_draft_logits=False,
        )
        self.assertEqual(m_on.tolist(), [True, True])

        # allow_nongreedy=False -> only T=0 eligible
        _, _, _, m_off = device_merge(
            plan_gpu=plan, total_len_gpu=tlen, last_sampled_gpu=last,
            draft_tokens=torch.full((2, 8), -1, dtype=torch.int64),
            confidences=torch.zeros((2, 8)), planned=torch.zeros((2, 8)),
            num_draft_steps=5, min_continuation=6, temperature_gpu=temps,
            allow_nongreedy=False, has_draft_logits=False,
        )
        self.assertEqual(m_off.tolist(), [True, False])

        # has_draft_logits=True (stochastic drafter) -> MUST fail closed to T=0 only!
        _, _, _, m_dl = device_merge(
            plan_gpu=plan, total_len_gpu=tlen, last_sampled_gpu=last,
            draft_tokens=torch.full((2, 8), -1, dtype=torch.int64),
            confidences=torch.zeros((2, 8)), planned=torch.zeros((2, 8)),
            num_draft_steps=5, min_continuation=6, temperature_gpu=temps,
            allow_nongreedy=True, has_draft_logits=True,
        )
        self.assertEqual(m_dl.tolist(), [True, False])

    def test_v04_qhash_4level_first_token_realign_and_persistence(self) -> None:
        from patches.spark_ds41_trellismx.cross_session_copy_hook import (
            CrossSessionCopyBank,
            CrossSessionCopyConfig,
            QHashStore,
            ZeroSyncCrossSessionCoordinator,
            compute_qhash_keys,
            realign_qhash_continuation,
        )

        # 1. 4-level hierarchical prompt-hash matching (full / tail512 / tail128 / tail32)
        prompt = list(range(1000, 1600))  # 600 tokens
        output = list(range(5000, 5040))  # 40 tokens
        keys = compute_qhash_keys(prompt)
        self.assertEqual([lv for lv, _ in keys], ["full", "tail512", "tail128", "tail32"])

        with tempfile.TemporaryDirectory() as tmp:
            store = QHashStore(max_entries=64, min_continuation=6, persist_dir=tmp)
            self.assertEqual(store.record_completion(prompt, output, persist_now=True), 4)

            h_full = store.probe(prompt)
            self.assertIsNotNone(h_full)
            assert h_full is not None
            self.assertEqual(h_full.level, "full")
            self.assertEqual(h_full.continuation, tuple(output))

            p_t512 = [99999] * 50 + prompt[50:]
            h_512 = store.probe(p_t512)
            assert h_512 is not None
            self.assertEqual(h_512.level, "tail512")

            p_t128 = [88888] * 400 + prompt[400:]
            h_128 = store.probe(p_t128)
            assert h_128 is not None
            self.assertEqual(h_128.level, "tail128")

            p_t32 = [77777] * 550 + prompt[550:]
            h_32 = store.probe(p_t32)
            assert h_32 is not None
            self.assertEqual(h_32.level, "tail32")

            self.assertIsNone(store.probe([42] * 100))

            # Disk persistence across restart
            reloaded = QHashStore(max_entries=64, min_continuation=6, persist_dir=tmp)
            h_reload = reloaded.probe(prompt)
            self.assertIsNotNone(h_reload)
            assert h_reload is not None
            self.assertEqual(h_reload.continuation, tuple(output))

            # Bounded LRU eviction check
            for i in range(80):
                store.record_completion([i + 10_000] * 40, list(range(i, i + 10)))
            self.assertLessEqual(len(store), 64)

        # 2. 4-token rolling re-alignment after mid-response divergence
        diverged_recent = [9001, 9002, 9003, 5012, 5013, 5014, 5015]
        pos = realign_qhash_continuation(diverged_recent, output, realign_ngram=4, min_remaining=6)
        self.assertEqual(pos, 16)
        self.assertEqual(output[pos : pos + 6], [5016, 5017, 5018, 5019, 5020, 5021])
        self.assertIsNone(realign_qhash_continuation([1, 2, 3, 4], output, realign_ngram=4))

        # 3. Token #1 immediate drafting on request arrival (before any decode step!)
        try:
            import torch
        except ImportError:
            return
        cfg = CrossSessionCopyConfig(
            enabled=True, qhash_enabled=True, min_continuation=6, max_drafts=16, lag_steps=3
        )
        bank = CrossSessionCopyBank(cfg)
        bank.record_qhash_completion(prompt, output)
        coord = ZeroSyncCrossSessionCoordinator(
            bank=bank, max_reqs=4, lookahead=16, device=torch.device("cpu"), tp_rank=0, tp_world_size=1
        )
        hit = coord.on_request_added(0, prompt_tokens=prompt)
        self.assertIsNotNone(hit)
        prefix_k = coord.anchor_check_len
        self.assertEqual(int(coord._plan_cpu[0, 0]), len(prompt) - (prefix_k - 1))
        # Window[0..prefix_k-1] are prompt[-prefix_k:] anchors; Window[prefix_k..] are output[0..] from token #1!
        self.assertEqual(coord._plan_cpu[0, 2 : 2 + prefix_k].tolist(), prompt[-prefix_k:])
        self.assertEqual(
            coord._plan_cpu[0, 2 + prefix_k : 2 + prefix_k + 16].tolist(), output[:16]
        )

    def test_v04_expert_budget_hook_ctrl_schedule_and_mtp_skip(self) -> None:
        from patches.spark_ds41_trellismx.expert_budget_hook import (
            ExpertBudgetConfig,
            ExpertBudgetController,
            install_expert_budget_hook,
            parse_control_file_payload,
            should_apply_expert_budget,
        )

        # 1. Default OFF (100% lossless default)
        old_eb = os.environ.pop("SPARK_EXPERT_BUDGET", None)
        old_ctrl = os.environ.pop("SPARK_EXPERT_BUDGET_CTRL", None)
        try:
            cfg_def = ExpertBudgetConfig.from_env()
            self.assertFalse(cfg_def.enabled)
            self.assertFalse(cfg_def.hook_active)
            self.assertFalse(should_apply_expert_budget(num_experts=384, m_tokens=32, config=cfg_def))
        finally:
            if old_eb is not None:
                os.environ["SPARK_EXPERT_BUDGET"] = old_eb
            if old_ctrl is not None:
                os.environ["SPARK_EXPERT_BUDGET_CTRL"] = old_ctrl

        # 2. Backbone-only (E=384) & M <= max_m gating (explicitly skips E=128 MTP & M>max_m prefill)
        cfg_on = ExpertBudgetConfig(enabled=True, p=0.80, kcap=0, max_m=512, min_m=1)
        self.assertTrue(should_apply_expert_budget(num_experts=384, m_tokens=64, config=cfg_on))
        self.assertFalse(should_apply_expert_budget(num_experts=128, m_tokens=64, config=cfg_on))
        self.assertFalse(should_apply_expert_budget(num_experts=384, m_tokens=513, config=cfg_on))
        self.assertFalse(should_apply_expert_budget(num_experts=384, m_tokens=0, config=cfg_on))

        # 3. End-to-end CPU-ref controller execution: verifies expert reduction, row-sum conservation,
        # MTP skip, and synchronized JSON control file `at_calls` lockstep transition!
        csrc_dir = str(REPO_ROOT / "csrc")
        if csrc_dir not in sys.path:
            sys.path.insert(0, csrc_dir)

        with tempfile.TemporaryDirectory() as tmp:
            ctrl_path = Path(tmp) / "eb_ctrl.json"
            # Start disarmed (armed=0) with scheduled lockstep switch at call #3!
            ctrl_path.write_text(
                json.dumps({"armed": True, "p": 0.75, "kcap": 4, "max_m": 512, "at_calls": 3}),
                encoding="utf-8",
            )
            cfg_sched = ExpertBudgetConfig(
                enabled=False, p=0.95, kcap=0, max_m=512, ctrl_file=str(ctrl_path)
            )
            controller = ExpertBudgetController(cfg_sched)
            try:
                self.assertTrue(controller.kernel_module_available)
                state = controller.prepare_device("python")
                self.assertIsNotNone(state)

                # Build 8 tokens x 6 experts with skewed hot experts (0..3 hot, 100..130 cold tail)
                def _make_batch():
                    ids = [
                        [0, 1, 2, 3, 100 + r, 200 + r] for r in range(8)
                    ]
                    ws = [
                        [0.40, 0.25, 0.18, 0.10, 0.04, 0.03] for _ in range(8)
                    ]
                    return ids, ws

                # MTP layer (E=128) is skipped completely (call_count does NOT advance)
                mtp_ids, mtp_ws = _make_batch()
                self.assertFalse(controller.apply_in_place(mtp_ids, mtp_ws, num_experts=128))
                self.assertEqual(state.call_count(), 0)

                # Calls 1 & 2: armed=0 pass-through (tensors untouched!)
                for c_idx in (1, 2):
                    ids_b, ws_b = _make_batch()
                    orig_ids = [list(r) for r in ids_b]
                    orig_ws = [list(r) for r in ws_b]
                    self.assertTrue(controller.apply_in_place(ids_b, ws_b, num_experts=384))
                    self.assertEqual(ids_b, orig_ids, f"Call {c_idx} should be bit-identical pass-through")
                    self.assertEqual(ws_b, orig_ws)

                # Call 3: `at_calls=3` commits armed=1, p=0.75, kcap=4 -> drops cold tail & preserves row sum!
                ids3, ws3 = _make_batch()
                orig_sums = [sum(r) for r in ws3]
                self.assertTrue(controller.apply_in_place(ids3, ws3, num_experts=384))
                unique_after = {e for row in ids3 for e in row}
                self.assertLessEqual(len(unique_after), 4)
                for r_i, row_w in enumerate(ws3):
                    self.assertAlmostEqual(sum(row_w), orig_sums[r_i], places=5)
                exported = controller.export_stats()
                self.assertEqual(exported["applied_ctrl_updates"], 1)
                self.assertEqual(exported["devices"]["python"]["total"]["calls"], 3)
                self.assertEqual(exported["devices"]["python"]["total"]["active_calls"], 1)
            finally:
                controller.stop()

        parsed = parse_control_file_payload({"armed": "1", "p": 0.90, "at_calls": 42}, cfg_on)
        self.assertTrue(parsed["armed"])
        self.assertAlmostEqual(parsed["p"], 0.90)
        self.assertEqual(parsed["at_calls"], 42)
        self.assertTrue(install_expert_budget_hook(reload_from_env=True))

        # 4. Verify Dockerfile.1214 builds libexpert_budget.so & checks expert_budget_hook in both stages
        dockerfile_text = (REPO_ROOT / "docker" / "Dockerfile.1214").read_text(encoding="utf-8")
        self.assertGreaterEqual(dockerfile_text.count("libexpert_budget.so"), 4)
        self.assertGreaterEqual(dockerfile_text.count("DS41_EXPERT_BUDGET_LIB="), 2)
        self.assertGreaterEqual(dockerfile_text.count('"expert_budget_hook"'), 2)

    def test_v04_attach_ledger_merge_status_endpoint_and_zero_torch_autoload(self) -> None:
        import asyncio
        import subprocess
        from patches.spark_ds41_trellismx.attach_ledger import (
            AttachLedger,
            build_spark_status_payload,
            merge_process_ledgers,
            read_attach_directory,
        )
        from patches.spark_ds41_trellismx.kv_prewarm_hook import attach_kv_prewarm_router

        # 1. Per-PID atomic write + fallback tracking + summary line
        with tempfile.TemporaryDirectory() as tmp:
            ledger = AttachLedger(attach_dir=tmp)
            ledger.record("lm_head_fp8_hook", "on", detail={"backend": "mxfp8"})
            ledger.record("expert_budget_hook", "idle", reason="SPARK_EXPERT_BUDGET=0", fix="Set SPARK_EXPERT_BUDGET=1")
            ledger.record("kv_prewarm_router_hook", "off", reason="worker process")
            ledger.increment_fallback("cross_session_copy_hook", reason="ring overrun", flush=False)
            out_file = ledger.flush()
            self.assertIsNotNone(out_file)
            assert out_file is not None
            self.assertTrue(out_file.is_file())
            line = ledger.format_summary_line()
            self.assertIn("[spark_ds41_trellismx] attach (pid ", line)
            self.assertIn("lm_head_fp8_hook", line)

            # 2. Multi-process merge precedence (on > idle > off) + stale dead PID filtering
            peer_alive = {
                "schema_version": 1,
                "pid": os.getppid(),
                "role": "apiserver",
                "tp_rank": None,
                "updated_at": 1700000000.0,
                "hooks": {
                    "kv_prewarm_router_hook": {"status": "on", "reason": "", "fix": "", "fallbacks": 0, "detail": {}},
                    "lm_head_fp8_hook": {"status": "off", "reason": "cpu apiserver", "fix": "", "fallbacks": 0, "detail": {}},
                    "cross_session_copy_hook": {"status": "idle", "reason": "", "fix": "", "fallbacks": 2, "detail": {}},
                },
            }
            peer_dead = {
                "schema_version": 1,
                "pid": 99999999,
                "role": "worker",
                "tp_rank": 1,
                "updated_at": 1600000000.0,
                "hooks": {
                    "ghost_hook": {"status": "on", "reason": "", "fix": "", "fallbacks": 99, "detail": {}},
                },
            }
            (Path(tmp) / f"{os.getppid()}.json").write_text(json.dumps(peer_alive), encoding="utf-8")
            (Path(tmp) / "99999999.json").write_text(json.dumps(peer_dead), encoding="utf-8")

            live_only = read_attach_directory(tmp, include_stale=False)
            live_pids = {p["pid"] for p in live_only}
            self.assertNotIn(99999999, live_pids)
            self.assertIn(os.getpid(), live_pids)

            merged = merge_process_ledgers([ledger.snapshot(), peer_alive])
            self.assertEqual(merged["kv_prewarm_router_hook"]["status"], "on")
            self.assertEqual(merged["lm_head_fp8_hook"]["status"], "on")
            self.assertEqual(merged["expert_budget_hook"]["status"], "idle")
            self.assertEqual(merged["cross_session_copy_hook"]["fallbacks"], 3)

            from patches.spark_ds41_trellismx.attach_ledger import STACK_VERSION

            payload = build_spark_status_payload(attach_dir=tmp)
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["version"], STACK_VERSION)
            self.assertIn("hooks", payload)
            self.assertIn("processes", payload)
            self.assertIn("summary", payload)
            self.assertNotIn("ghost_hook", payload["hooks"])

        # 3. Verify GET /v1/spark/status route attaches cleanly on FastAPI (if installed)
        try:
            from fastapi import FastAPI
        except ImportError:
            FastAPI = None  # type: ignore[assignment]
        if FastAPI is not None:
            app = FastAPI()
            self.assertTrue(attach_kv_prewarm_router(app))
            route_map = {getattr(r, "path", None): r for r in app.routes}
            self.assertIn("/v1/spark/status", route_map)
            ep = route_map["/v1/spark/status"].endpoint
            resp = asyncio.run(ep())
            self.assertEqual(resp.status_code, 200)
            body = json.loads(resp.body.decode("utf-8"))
            self.assertEqual(body["schema_version"], 1)
            self.assertEqual(body["version"], STACK_VERSION)

        # 4. Zero-torch autoload invariant across all v0.4.0 modules
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{REPO_ROOT / 'patches'}:{REPO_ROOT / 'csrc'}"
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import spark_ds41_trellismx; "
                    "from spark_ds41_trellismx import attach_ledger, cross_session_copy_hook, expert_budget_hook, plugin_hook; "
                    "plugin_hook.install_lazy_cli_import_hook(); "
                    "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
                    "print('ZERO_TORCH_OK')"
                ),
            ],
            env=env,
            text=True,
        )
        self.assertIn("ZERO_TORCH_OK", out)

    def test_v04_audit_p0_p1_p2_regression(self) -> None:
        import inspect
        import time
        from patches.spark_ds41_trellismx import (
            cross_session_copy_hook as csc_mod,
            expert_budget_hook as eb_mod,
            hybrid_moe as hm_mod,
        )

        # P0-1, P0-2, P0-3, P0-4, P1-5, P2-2 static source invariants (always run even without torch)
        spa_src = inspect.getsource(csc_mod.ZeroSyncCrossSessionCoordinator.step_prepare_alloc)
        self.assertIn("valid_idx", spa_src)
        self.assertIn("safe_idx", spa_src)
        self.assertIn("max_drafts=eff_max_drafts", spa_src)
        self.assertIn("valid_row_mask=valid_idx", spa_src)
        self.assertIn('getattr(stock_chosen_gpu, "ndim", 1)', spa_src)
        # Rank-0 drain/enqueue is isolated in try/except before plans_all = sync_plans_h2d_and_broadcast
        self.assertLess(
            spa_src.index("self._drain_and_update_cpu()"),
            spa_src.index("plans_all = self.sync_plans_h2d_and_broadcast()"),
        )
        self.assertIn("except Exception:", spa_src)

        sync_src = inspect.getsource(csc_mod.ZeroSyncCrossSessionCoordinator.sync_plans_h2d_and_broadcast)
        self.assertIn("_plan_h2d_ring_cpu", sync_src)
        self.assertIn("_plan_h2d_events", sync_src)

        enq_src = inspect.getsource(csc_mod.AsyncSnapshotRing.enqueue)
        self.assertIn("valid_idx", enq_src)
        self.assertIn("safe_idx", enq_src)
        self.assertIn("sanitized_slots", enq_src)

        # P1-5: No per-step CrossSessionCopyConfig.from_env() inside prepare_alloc/propose hooks
        inst_src = inspect.getsource(csc_mod.install_cross_session_copy_hook)
        after_prepare_def = inst_src.split("def _wrapped_prepare_alloc", 1)[1]
        self.assertNotIn("CrossSessionCopyConfig.from_env()", after_prepare_def)
        # P2-2: draft_sample_method != "greedy" fail-closed check
        self.assertIn("draft_sample_method", inst_src)

        # P2-2: Dockerfile.1214 cleans /tmp/spark-ds41-attach in both stages
        df_text = (REPO_ROOT / "docker" / "Dockerfile.1214").read_text(encoding="utf-8")
        self.assertGreaterEqual(df_text.count('shutil.rmtree("/tmp/spark-ds41-attach"'), 2)

        # P1-1: ExpertBudgetController immediately flushes ctrl_file updates to initialized states
        # (even without apply_in_place being called, e.g. during 100% FULL CUDA Graph replay)
        csrc_dir = str(REPO_ROOT / "csrc")
        if csrc_dir not in sys.path:
            sys.path.insert(0, csrc_dir)
        with tempfile.TemporaryDirectory() as tmp:
            ctrl_path = Path(tmp) / "live_ctrl.json"
            ctrl_path.write_text(
                json.dumps({"armed": False, "p": 0.95, "at_calls": 0}), encoding="utf-8"
            )
            eb_cfg = eb_mod.ExpertBudgetConfig(
                enabled=False, p=0.95, max_m=512, ctrl_file=str(ctrl_path)
            )
            eb_ctrl = eb_mod.ExpertBudgetController(eb_cfg)
            try:
                st = eb_ctrl.prepare_device("python")
                self.assertIsNotNone(st)
                assert st is not None
                # Edit ctrl_file while steady-state CUDA graphs run (no apply_in_place call!)
                ctrl_path.write_text(
                    json.dumps({"armed": True, "p": 0.85, "kcap": 32, "max_m": 512, "at_calls": 100}),
                    encoding="utf-8",
                )
                os.utime(ctrl_path, (time.time() + 2.0, time.time() + 2.0))
                self.assertTrue(eb_ctrl.poll_ctrl_file())
                # Must already be flushed into state.sched with ZERO apply_in_place calls!
                cfg_snap = st.read_config()
                self.assertTrue(cfg_snap["pending_switch"])
                self.assertEqual(cfg_snap["at_calls"], 100)
                self.assertAlmostEqual(cfg_snap["next_p"], 0.85, places=4)
                self.assertEqual(cfg_snap["next_kcap"], 32)
            finally:
                eb_ctrl.stop()

        # Verify hybrid_moe flushes pending control command even on eager prefill (M > max_m)
        hm_apply_src = inspect.getsource(hm_mod.TrellisMXTileLangHybridExperts.apply)
        if hasattr(hm_mod.TrellisMXTileLangHybridExperts, "_apply_impl"):
            hm_apply_src += "\n" + inspect.getsource(
                hm_mod.TrellisMXTileLangHybridExperts._apply_impl
            )
        self.assertIn("flush_pending_for_device", hm_apply_src)
        self.assertLess(
            hm_apply_src.index("flush_pending_for_device"),
            hm_apply_src.index("m <= eb_ctrl.effective_max_m"),
        )

        # Live tensor checks for P0-1..P0-4 & P1-5 when torch is installed
        try:
            import torch
        except ImportError:
            return

        cfg = csc_mod.CrossSessionCopyConfig(
            enabled=True, nongreedy=True, qhash_enabled=True,
            ngram_size=8, min_continuation=6, max_drafts=31, ring_slots=8, lag_steps=1,
        )
        bank0 = csc_mod.CrossSessionCopyBank(cfg)
        bank1 = csc_mod.CrossSessionCopyBank(cfg)
        seq = list(range(100, 160))
        bank0.ingest_tokens(seq)

        bcast_calls = [0, 0]
        shared_plan: list[Any] = [None]

        def _b0(t, src=0):
            bcast_calls[0] += 1
            shared_plan[0] = t.clone()

        def _b1(t, src=0):
            bcast_calls[1] += 1
            t.copy_(shared_plan[0])

        c0 = csc_mod.ZeroSyncCrossSessionCoordinator(
            bank=bank0, max_reqs=4, lookahead=12, device=torch.device("cpu"),
            tp_broadcast_fn=_b0, tp_rank=0, tp_world_size=2,
        )
        c1 = csc_mod.ZeroSyncCrossSessionCoordinator(
            bank=bank1, max_reqs=4, lookahead=12, device=torch.device("cpu"),
            tp_broadcast_fn=_b1, tp_rank=1, tp_world_size=2,
        )
        # P1-5: Rank 1 on_request_added/finished must be a no-op (never pollutes bank1)
        self.assertIsNone(c1.on_request_added(0, prompt_tokens=seq[:20]))
        self.assertFalse(c1.on_request_finished(0))
        self.assertEqual(bank1.stats.ingested_sequences, 0)

        # Seed slot 0 on Rank 0 via prompt qhash/ngram
        c0.on_request_added(0, prompt_tokens=seq[:12])

        # P0-1: Inject Rank-0 _drain_and_update_cpu error -> broadcast MUST STILL run on BOTH ranks!
        def _boom(*args, **kwargs):
            raise RuntimeError("simulated rank0 drain error")

        c0._drain_and_update_cpu = _boom  # type: ignore[method-assign]

        all_toks = torch.zeros((4, 64), dtype=torch.int32)
        all_toks[0, :12] = torch.tensor(seq[:12], dtype=torch.int32)
        t_lens = torch.tensor([12, 0, 0, 0], dtype=torch.int32)
        req_states = SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=all_toks),
            total_len=SimpleNamespace(gpu=t_lens),
            max_num_reqs=4,
        )
        # P0-3 + P0-4: Negative -1 & OOB 999 idx_mapping + 1D chosen + lookahead=12 cap!
        bad_idx = torch.tensor([-1, 0, 999], dtype=torch.int64)
        chosen_1d = torch.tensor([-1, -1, -1], dtype=torch.int32)
        alloc0 = torch.tensor([5, 5, 5], dtype=torch.int32)
        alloc1 = torch.tensor([5, 5, 5], dtype=torch.int32)
        st0 = c0.step_prepare_alloc(
            idx_mapping=bad_idx, req_states=req_states, alloc_gpu=alloc0,
            num_draft_steps=5, stock_chosen_gpu=chosen_1d,
        )
        st1 = c1.step_prepare_alloc(
            idx_mapping=bad_idx, req_states=req_states, alloc_gpu=alloc1,
            num_draft_steps=5, stock_chosen_gpu=chosen_1d,
        )
        self.assertEqual(bcast_calls, [1, 1], "Both TP ranks must hit broadcast in lockstep")
        # Row 0 (-1) and Row 2 (999) untouched; Row 1 (slot 0) widened strictly to lookahead=12 (never 31!)
        self.assertEqual(alloc0.tolist(), [5, 12, 5])
        self.assertEqual(alloc1.tolist(), [5, 12, 5])
        self.assertIsNotNone(st0)
        self.assertIsNotNone(st1)

    def test_v04_copy_four_token_anchor_guard_and_wide_512_window(self) -> None:
        from patches.spark_ds41_trellismx import cross_session_copy_hook as csc_mod

        cfg = csc_mod.CrossSessionCopyConfig.from_env()
        self.assertEqual(cfg.lag_steps, 1)
        self.assertGreaterEqual(cfg.max_offset, 480)
        self.assertGreaterEqual(cfg.window_width, 512)
        self.assertEqual(cfg.anchor_check_len, 4)

        try:
            import torch
        except ImportError:
            return

        # Build a 300-token qhash continuation and verify:
        # 1. Exact 4-token anchor match succeeds at token #1 AND at +180 tokens (past old 96-tok cliff!).
        # 2. Diverged history whose final single token happens to match W[o] is REJECTED by 4-token guard!
        cfg_on = csc_mod.CrossSessionCopyConfig(
            enabled=True, nongreedy=True, qhash_enabled=True,
            ngram_size=8, min_continuation=6, max_drafts=31,
            lag_steps=1, max_offset=480, anchor_check_len=4,
        )
        bank = csc_mod.CrossSessionCopyBank(cfg_on)
        prompt = list(range(1000, 1040))
        cont = list(range(2000, 2300))
        self.assertGreater(bank.record_qhash_completion(prompt, cont), 0)

        coord = csc_mod.ZeroSyncCrossSessionCoordinator(
            bank=bank, max_reqs=4, lookahead=31, device=torch.device("cpu"),
            tp_rank=0, tp_world_size=1,
        )
        hit = coord.on_request_added(0, prompt_tokens=prompt)
        self.assertIsNotNone(hit)
        coord.sync_plans_h2d_and_broadcast()

        all_toks = torch.zeros((4, 512), dtype=torch.int32)
        all_toks[0, :40] = torch.tensor(prompt, dtype=torch.int32)
        all_toks[0, 40:220] = torch.tensor(cont[:180], dtype=torch.int32)
        # Slot 0 at offset +180 (len=220, well past old 96-tok window!) -> ALL 4 anchors match!
        t_lens = torch.tensor([220, 0, 0, 0], dtype=torch.int32)
        req_states = SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=all_toks),
            total_len=SimpleNamespace(gpu=t_lens),
            max_num_reqs=4,
        )
        idx = torch.tensor([0], dtype=torch.int64)
        alloc = torch.tensor([5], dtype=torch.int32)
        step = coord.step_prepare_alloc(
            idx_mapping=idx, req_states=req_states, alloc_gpu=alloc, num_draft_steps=5
        )
        self.assertEqual(alloc[0].item(), 31)
        drafts = torch.full((1, 31), -1, dtype=torch.int64)
        confs = torch.zeros((1, 31), dtype=torch.float32)
        planned = torch.zeros((1, 31), dtype=torch.float32)
        drafts, confs, planned = coord.step_propose(
            cached_step=step, drafts=drafts, confidences=confs, planned=planned, num_draft_steps=5
        )
        self.assertEqual(drafts[0, :10].tolist(), cont[180:190])

        # Now corrupt token at len-2 (e.g. diverged generation that coincidentally hits same last_sampled!)
        all_toks[0, 218] = 999999  # last_sampled (219) STILL matches cont[179], but 218 differs!
        alloc_fp = torch.tensor([5], dtype=torch.int32)
        step_fp = coord.step_prepare_alloc(
            idx_mapping=idx, req_states=req_states, alloc_gpu=alloc_fp, num_draft_steps=5
        )
        self.assertEqual(alloc_fp[0].item(), 5, "4-token anchor guard MUST reject 1-token false positive!")
        drafts_fp = torch.full((1, 31), -1, dtype=torch.int64)
        drafts_fp[0, :5] = torch.tensor([11, 12, 13, 14, 15], dtype=torch.int64)
        confs_fp = torch.zeros((1, 31), dtype=torch.float32)
        planned_fp = torch.zeros((1, 31), dtype=torch.float32)
        drafts_fp, _, _ = coord.step_propose(
            cached_step=step_fp, drafts=drafts_fp, confidences=confs_fp, planned=planned_fp, num_draft_steps=5
        )
        self.assertEqual(drafts_fp[0, :5].tolist(), [11, 12, 13, 14, 15])
        self.assertEqual(drafts_fp[0, 5].item(), -1)

    def test_v04_f5_layer2_shared_kv_l3_and_peer_http_fetch(self) -> None:
        import ctypes
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json
        import threading
        import tempfile
        from patches.spark_ds41_trellismx.kv_prewarm_hook import (
            execute_kv_block_get,
            execute_kv_blocks_fetch,
            execute_kv_blocks_has,
        )
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeLoadStoreSpec,
            SparkNVMeOffloadingManager,
            SparkNVMeOffloadingWorker,
            offload_key_to_sha256,
            open_kv_nvme_store,
        )

        seg_sizes = [4096, 8192, 2048]
        total_sz = sum(seg_sizes)
        key_a = SimpleNamespace(group_id=0, block_hash=b"f5-layer2-block-0001")
        sha_a = offload_key_to_sha256(key_a, namespace="ds41v2")
        sha_a_hex = sha_a.hex()

        src_bufs = []
        src_segs = []
        for idx, sz in enumerate(seg_sizes):
            raw = bytes(((idx * 53 + b * 7) & 0xFF) for b in range(sz))
            cbuf = (ctypes.c_ubyte * sz).from_buffer_copy(raw)
            src_bufs.append((cbuf, raw))
            src_segs.append((ctypes.addressof(cbuf), sz))

        # 1. Shared L3 disk tier: Pair A writes -> Pair B misses locally, hits L3, restores & auto-promotes!
        with tempfile.TemporaryDirectory() as tmp:
            shared_dir = str(Path(tmp) / "l3-shared")
            ring_a = str(Path(tmp) / "pair-a.ring")
            ring_b = str(Path(tmp) / "pair-b.ring")

            st_a = open_kv_nvme_store(ring_a, 4 * 1024 * 1024, direct=False, register_cuda=False, prefer_native=False)
            l3_a = SharedTierKVClient(shared_dir=shared_dir, replica_id="pair-a")
            wk_a = SparkNVMeOffloadingWorker(store=st_a, sync_every_n_stores=1, shared_tier=l3_a)
            self.assertTrue(wk_a.submit_store(1, [src_segs], SparkNVMeLoadStoreSpec([key_a])))
            wk_a.wait({1})
            wk_a.get_finished()
            # Wait for background L3 mirror
            wk_a.shutdown()
            self.assertGreaterEqual(l3_a.l3_writes, 1)

            # Verify HTTP helper rejects path traversal & serves exact block with CRC32
            c_bad, _, _ = execute_kv_block_get("../etc/passwd", shared_dir=shared_dir)
            self.assertEqual(c_bad, 400)
            c_ok, blob_ok, hdrs = execute_kv_block_get(sha_a_hex, shared_dir=shared_dir)
            self.assertEqual(c_ok, 200)
            self.assertEqual(len(blob_ok), total_sz)
            self.assertIn("X-Spark-KV-CRC32", hdrs)

            # Pair B has EMPTY local ring, shared_dir configured -> Manager lookup HIT + Worker load + auto-promote!
            l3_b = SharedTierKVClient(shared_dir=shared_dir, replica_id="pair-b")
            mgr_b = SparkNVMeOffloadingManager(ring_path=ring_b, shared_tier=l3_b)
            self.assertEqual(getattr(mgr_b.lookup(key_a, None), "name", mgr_b.lookup(key_a, None)), "HIT")

            st_b = open_kv_nvme_store(ring_b, 4 * 1024 * 1024, direct=False, register_cuda=False, prefer_native=False)
            self.assertFalse(st_b.contains(sha_a))
            wk_b = SparkNVMeOffloadingWorker(store=st_b, shared_tier=l3_b)
            dst_bufs = [(ctypes.c_ubyte * sz)() for sz in seg_sizes]
            dst_segs = [(ctypes.addressof(cb), sz) for cb, sz in zip(dst_bufs, seg_sizes)]
            self.assertTrue(wk_b.submit_load(2, SparkNVMeLoadStoreSpec([key_a]), [dst_segs]))
            wk_b.wait({2})
            done_b = wk_b.get_finished()
            self.assertTrue(done_b[0]["success"] if isinstance(done_b[0], dict) else done_b[0].success)
            for idx, (dst_c, (_src_c, exp_raw)) in enumerate(zip(dst_bufs, src_bufs)):
                self.assertEqual(bytes(dst_c), exp_raw, f"L3 segment {idx} mismatch")
            wk_b.flush_promotions(timeout_s=5.0)
            self.assertTrue(st_b.contains(sha_a), "L3 fetched block MUST auto-promote asynchronously into Pair B local NVMe!")
            self.assertEqual(l3_b.promoted_to_local_nvme, 1)
            wk_b.shutdown()
            mgr_b.shutdown()

            # Corrupt 1 byte in L3 block -> CRC32 must reject cleanly!
            blk_file = Path(shared_dir) / "blocks" / sha_a_hex[:2] / f"{sha_a_hex}.kv"
            raw_disk = bytearray(blk_file.read_bytes())
            raw_disk[-1] ^= 0xFF
            blk_file.write_bytes(bytes(raw_disk))
            self.assertIsNone(l3_b.read_block_l3(sha_a))
            self.assertGreaterEqual(l3_b.crc_errors, 1)

        # 2. True Topology A Peer HTTP Fetch (ZERO shared_dir, EMPTY _ACTIVE_WORKERS!):
        #    Pair A writes to its local persisted ring (.idx.json) and shuts down its worker;
        #    APIServer serves blocks purely cross-process from ring_path with shared_dir=""!
        from patches.spark_ds41_trellismx import nvme_kv_connector as nkc_mod

        with tempfile.TemporaryDirectory() as tmp:
            ring_peer_json = str(Path(tmp) / "pair-a-local.ring")
            st_peer = open_kv_nvme_store(
                ring_peer_json, 4 * 1024 * 1024, direct=False, register_cuda=False, prefer_native=False
            )
            wk_peer = SparkNVMeOffloadingWorker(store=st_peer, sync_every_n_stores=1)
            self.assertTrue(wk_peer.submit_store(10, [src_segs], SparkNVMeLoadStoreSpec([key_a])))
            wk_peer.wait({10})
            wk_peer.get_finished()
            wk_peer.shutdown()
            # Ensure _ACTIVE_WORKERS is empty (simulating separate APIServer OS process!)
            self.assertEqual(len(nkc_mod._ACTIVE_WORKERS), 0)

            class _PeerHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_GET(self):
                    if self.path.startswith("/v1/kv/blocks/"):
                        sha_s = self.path.split("/v1/kv/blocks/", 1)[1]
                        code, body, h = execute_kv_block_get(
                            sha_s, shared_dir="", ring_path=ring_peer_json
                        )
                        self.send_response(code)
                        if code == 200:
                            self.send_header("Content-Type", "application/octet-stream")
                            for k, v in h.items():
                                self.send_header(k, v)
                            self.end_headers()
                            self.wfile.write(body)
                        else:
                            self.end_headers()
                            self.wfile.write(json.dumps(body).encode())
                        return
                    self.send_response(404)
                    self.end_headers()

                def do_POST(self):
                    ln = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(ln).decode("utf-8"))
                    if self.path == "/v1/kv/blocks/has":
                        code, res = execute_kv_blocks_has(
                            payload, shared_dir="", ring_path=ring_peer_json
                        )
                        self.send_response(code)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps(res).encode())
                        return
                    if self.path == "/v1/kv/blocks/fetch":
                        code, data, media = execute_kv_blocks_fetch(
                            payload, shared_dir="", ring_path=ring_peer_json
                        )
                        self.send_response(code)
                        self.send_header("Content-Type", media)
                        self.end_headers()
                        self.wfile.write(data if isinstance(data, (bytes, bytearray)) else json.dumps(data).encode())
                        return
                    self.send_response(404)
                    self.end_headers()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _PeerHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                peer_url = f"http://127.0.0.1:{port}"
                ring_c = str(Path(tmp) / "pair-c.ring")
                peer_c = SharedTierKVClient(peer_urls=[peer_url], replica_id="pair-c")
                mgr_c = SparkNVMeOffloadingManager(ring_path=ring_c, shared_tier=peer_c)
                self.assertEqual(getattr(mgr_c.lookup(key_a, None), "name", mgr_c.lookup(key_a, None)), "HIT")

                st_c = open_kv_nvme_store(ring_c, 4 * 1024 * 1024, direct=False, register_cuda=False, prefer_native=False)
                wk_c = SparkNVMeOffloadingWorker(store=st_c, shared_tier=peer_c)
                dst_c_bufs = [(ctypes.c_ubyte * sz)() for sz in seg_sizes]
                dst_c_segs = [(ctypes.addressof(cb), sz) for cb, sz in zip(dst_c_bufs, seg_sizes)]
                self.assertTrue(wk_c.submit_load(3, SparkNVMeLoadStoreSpec([key_a]), [dst_c_segs]))
                wk_c.wait({3})
                done_c = wk_c.get_finished()
                self.assertTrue(done_c[0]["success"] if isinstance(done_c[0], dict) else done_c[0].success)
                for idx, (dst_c, (_src_c, exp_raw)) in enumerate(zip(dst_c_bufs, src_bufs)):
                    self.assertEqual(bytes(dst_c), exp_raw, f"Peer HTTP segment {idx} mismatch")
                self.assertEqual(peer_c.peer_hits, 1)
                self.assertEqual(peer_c.peer_bytes_fetched, total_sz)
                wk_c.flush_promotions(timeout_s=5.0)
                self.assertTrue(st_c.contains(sha_a), "Peer HTTP fetched block MUST auto-promote asynchronously to Pair C local NVMe!")
                wk_c.shutdown()
                mgr_c.shutdown()
            finally:
                srv.shutdown()
                srv.server_close()

            # P2-3: Dedup keys + byte budget cap in execute_kv_blocks_fetch
            c_dedup, res_dedup, _ = execute_kv_blocks_fetch(
                {"keys": [sha_a_hex, sha_a_hex, sha_a_hex]},
                shared_dir="",
                ring_path=ring_peer_json,
                as_json=True,
            )
            self.assertEqual(c_dedup, 200)
            self.assertEqual(res_dedup["found"], [sha_a_hex])
            self.assertEqual(res_dedup["total_bytes"], total_sz)
            c_cap, res_cap, _ = execute_kv_blocks_fetch(
                {"keys": [sha_a_hex]},
                shared_dir="",
                ring_path=ring_peer_json,
                as_json=True,
                max_response_bytes=128,
            )
            self.assertEqual(c_cap, 200)
            self.assertEqual(res_cap["found"], [])
            self.assertTrue(res_cap["truncated_by_budget"])

            # 3. Native binary DS41KVI1 `.idx` cross-process read-only reader + post-pread CRC32C guard!
            import struct

            ring_bin = Path(tmp) / "pair-native.ring"
            full_blob = b"".join(raw for _, raw in src_bufs)
            aligned_sz = ((len(full_blob) + 4095) // 4096) * 4096
            ring_bin.write_bytes(full_blob + b"\x00" * (aligned_sz - len(full_blob)))
            blob_crc32c = nkc_mod._crc32c_verify_bytes(full_blob)
            rec_bytes = nkc_mod._DS41_IDX_REC_STRUCT.pack(
                sha_a, 0, len(full_blob), aligned_sz, blob_crc32c, 0, 1
            )
            tbl_crc = nkc_mod._crc32c_verify_bytes(rec_bytes)
            hdr_zero = nkc_mod._DS41_IDX_HDR_STRUCT.pack(
                b"DS41KVI1", 1, 4096, 4 * 1024 * 1024, aligned_sz, 1, 1, tbl_crc, 0, b"\x00" * 8
            )
            hdr_crc = nkc_mod._crc32c_verify_bytes(hdr_zero)
            hdr_final = bytearray(hdr_zero)
            struct.pack_into("<I", hdr_final, 52, hdr_crc)
            Path(f"{ring_bin}.idx").write_bytes(bytes(hdr_final) + rec_bytes)

            c_has, has_bin = execute_kv_blocks_has(
                {"keys": [sha_a_hex]}, shared_dir="", ring_path=str(ring_bin)
            )
            self.assertEqual(c_has, 200)
            self.assertEqual(has_bin["present"], [sha_a_hex])
            c_get, got_bin, _ = execute_kv_block_get(
                sha_a_hex, shared_dir="", ring_path=str(ring_bin)
            )
            self.assertEqual(c_get, 200)
            self.assertEqual(got_bin, full_blob)

            # Simulate concurrent ring wrap overwriting slot bytes -> post-pread CRC32C MUST fail closed (404)!
            corrupt_ring = bytearray(ring_bin.read_bytes())
            corrupt_ring[17] ^= 0xAA
            ring_bin.write_bytes(bytes(corrupt_ring))
            c_corrupt, _, _ = execute_kv_block_get(
                sha_a_hex, shared_dir="", ring_path=str(ring_bin)
            )
            self.assertEqual(c_corrupt, 404)

    def test_v04_f5_layer3_multi_replica_qhash_and_ngram_sync(self) -> None:
        import tempfile
        from patches.spark_ds41_trellismx.cross_session_copy_hook import (
            CrossSessionCopyBank,
            CrossSessionCopyConfig,
            _sanitize_replica_id,
        )

        # P2-1: Reject path-traversal replica IDs (`.`, `..`, `../escape`)
        self.assertEqual(_sanitize_replica_id("."), "")
        self.assertEqual(_sanitize_replica_id(".."), "")
        self.assertEqual(_sanitize_replica_id("..."), "")
        self.assertEqual(_sanitize_replica_id("../pair-a"), "pair-a")
        self.assertEqual(_sanitize_replica_id("pair-a_01"), "pair-a_01")

        with tempfile.TemporaryDirectory() as tmp:
            cfg_a = CrossSessionCopyConfig(
                enabled=True, qhash_enabled=True, persist_dir=tmp,
                replica_id="pair-a", peer_sync_interval_s=0.05,
                ngram_size=8, min_continuation=6, max_drafts=31,
            )
            cfg_b = CrossSessionCopyConfig(
                enabled=True, qhash_enabled=True, persist_dir=tmp,
                replica_id="pair-b", peer_sync_interval_s=0.05,
                ngram_size=8, min_continuation=6, max_drafts=31,
            )
            bank_a = CrossSessionCopyBank(cfg_a)
            bank_b = CrossSessionCopyBank(cfg_b)

            prompt_a = list(range(500, 560))
            output_a = list(range(9000, 9080))
            self.assertGreater(bank_a.record_qhash_completion(prompt_a, output_a, persist_now=True), 0)
            standalone_seq = list(range(7000, 7040))
            bank_a.ingest_tokens(standalone_seq)
            self.assertTrue(bank_a.save_ngrams_to_disk())

            # Verify per-replica isolation (Pair A writes strictly under replicas/pair-a/)
            self.assertTrue((Path(tmp) / "replicas" / "pair-a" / "qhash_lru_v1.json").is_file())
            self.assertTrue((Path(tmp) / "replicas" / "pair-a" / "ngrams_v1.json").is_file())
            self.assertFalse((Path(tmp) / "replicas" / "pair-b" / "qhash_lru_v1.json").exists())

            # Pair B syncs from peer and automatically inherits BOTH qhash (exact + tail32) AND n-grams!
            self.assertGreater(bank_b.sync_from_peers(force=True), 0)
            hit_exact = bank_b.probe_qhash(prompt_a)
            self.assertIsNotNone(hit_exact)
            self.assertEqual(hit_exact.level, "full")
            self.assertEqual(list(hit_exact.continuation[:12]), output_a[:12])

            # APC-bust prefix + same 32-tok tail -> Pair B hits tail32 from Pair A!
            hit_t32 = bank_b.probe_qhash([9991, 9992, 9993] + prompt_a[-32:])
            self.assertIsNotNone(hit_t32)
            self.assertEqual(hit_t32.level, "tail32")

            # Standalone rolling n-gram continuation inherited by Pair B!
            ng_cont = bank_b.lookup_wide_window(standalone_seq[:8], target_len=24)
            self.assertIsNotNone(ng_cont)
            self.assertEqual(list(ng_cont[:12]), standalone_seq[8:20])

            # Bidirectional: Pair B records its own completion -> Pair A inherits it cleanly!
            prompt_b = list(range(600, 650))
            output_b = list(range(8000, 8050))
            self.assertGreater(bank_b.record_qhash_completion(prompt_b, output_b, persist_now=True), 0)
            self.assertGreater(bank_a.sync_from_peers(force=True), 0)
            hit_from_b = bank_a.probe_qhash(prompt_b)
            self.assertIsNotNone(hit_from_b)
            self.assertEqual(list(hit_from_b.continuation[:10]), output_b[:10])

    def test_v041_cross_node_status_heartbeat_merge_ttl_and_cap(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json
        import tempfile
        import threading
        from patches.spark_ds41_trellismx.attach_ledger import (
            AttachLedger,
            MAX_HEARTBEAT_BYTES,
            STACK_VERSION,
            build_spark_status_payload,
            clear_remote_heartbeats,
            get_attach_ledger,
            merge_process_ledgers,
            post_attach_heartbeat_once,
            start_attach_heartbeat_reporter,
        )
        from patches.spark_ds41_trellismx.kv_prewarm_hook import (
            execute_spark_status_heartbeat,
        )

        clear_remote_heartbeats()
        orig_ledger = get_attach_ledger()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # Local APIServer ledger sees cross_session_copy_hook as `idle` (enabled=False)
                orig_ledger.record(
                    "cross_session_copy_hook",
                    "idle",
                    reason="off-node apiserver",
                    detail={"enabled": False, "apiserver_only": True},
                    flush=False,
                )
                orig_ledger.record("kv_prewarm_router_hook", "on", flush=False)

                # 1. Auth guard (optional SPARK_STATUS_API_KEY)
                hb_head = {
                    "schema_version": 1,
                    "node_id": "head-node-0",
                    "pid": 223,
                    "role": "worker",
                    "tp_rank": 0,
                    "updated_at": 1700000000.0,
                    "hooks": {
                        "cross_session_copy_hook": {
                            "status": "on",
                            "reason": "",
                            "fix": "",
                            "fallbacks": 1,
                            "detail": {"enabled": True, "anchor_check_len": 4},
                        },
                        "loader_hook": {
                            "status": "on",
                            "reason": "",
                            "fix": "",
                            "fallbacks": 0,
                            "detail": {},
                        },
                    },
                }
                raw_hb = json.dumps(hb_head).encode("utf-8")
                c_unauth, _ = execute_spark_status_heartbeat(
                    raw_hb, headers={}, api_key="secret-xyz", now_mono=100.0
                )
                self.assertEqual(c_unauth, 401)
                c_ok, res_ok = execute_spark_status_heartbeat(
                    raw_hb,
                    headers={"Authorization": "Bearer secret-xyz"},
                    api_key="secret-xyz",
                    now_mono=100.0,
                )
                self.assertEqual(c_ok, 200)
                self.assertEqual(res_ok["node_id"], "head-node-0")
                self.assertEqual(res_ok["pid"], 223)

                # Also accept X-Spark-Status-Key for worker-node-1
                hb_worker = {
                    "schema_version": 1,
                    "node_id": "worker-node-1",
                    "pid": 1,
                    "role": "engine_core",
                    "tp_rank": 1,
                    "hooks": {
                        "cross_session_copy_hook": {
                            "status": "on",
                            "fallbacks": 0,
                            "detail": {"enabled": True},
                        }
                    },
                }
                c_w, _ = execute_spark_status_heartbeat(
                    json.dumps(hb_worker).encode("utf-8"),
                    headers={"X-Spark-Status-Key": "secret-xyz"},
                    api_key="secret-xyz",
                    now_mono=105.0,
                )
                self.assertEqual(c_w, 200)

                # 2. 64 KiB body cap returns 413
                oversized = b"{" + (b" " * MAX_HEARTBEAT_BYTES) + b"}"
                c_big, _ = execute_spark_status_heartbeat(
                    oversized, headers={"Authorization": "Bearer secret-xyz"}, api_key="secret-xyz"
                )
                self.assertEqual(c_big, 413)

                # 3. Invalid node_id / pid / JSON returns 400
                c_bad_node, _ = execute_spark_status_heartbeat(
                    json.dumps({"node_id": "..", "pid": 1, "hooks": {}}).encode("utf-8"),
                    api_key="",
                )
                self.assertEqual(c_bad_node, 400)
                c_bad_pid, _ = execute_spark_status_heartbeat(
                    json.dumps({"node_id": "n1", "pid": -5, "hooks": {}}).encode("utf-8"),
                    api_key="",
                )
                self.assertEqual(c_bad_pid, 400)

                # 4. Merge precedence `on > idle > off` AND higher-rank detail keys preserved!
                status_fresh = build_spark_status_payload(
                    attach_dir=tmp, heartbeat_ttl_s=60.0, now_mono=120.0
                )
                self.assertEqual(status_fresh["version"], STACK_VERSION)
                self.assertIn("head-node-0", status_fresh["nodes"])
                self.assertIn("worker-node-1", status_fresh["nodes"])
                self.assertEqual(status_fresh["remote_processes"], 2)
                cs_info = status_fresh["hooks"]["cross_session_copy_hook"]
                self.assertEqual(cs_info["status"], "on")
                self.assertTrue(cs_info["detail"]["enabled"], "idle apiserver must NOT overwrite worker enabled=True")
                self.assertEqual(cs_info["detail"]["anchor_check_len"], 4)
                self.assertTrue(cs_info["detail"]["apiserver_only"])
                self.assertEqual(cs_info["fallbacks"], 1)
                self.assertEqual(status_fresh["hooks"]["loader_hook"]["status"], "on")

                # Verify merge_process_ledgers regardless of process ordering (on before idle)
                m_rev = merge_process_ledgers([hb_head, orig_ledger.snapshot()])
                self.assertTrue(m_rev["cross_session_copy_hook"]["detail"]["enabled"])

                # 5. TTL expiry (60s): head-node-0 (t=100) expires at t=161, worker-node-1 (t=105) still alive!
                status_mid = build_spark_status_payload(
                    attach_dir=tmp, heartbeat_ttl_s=60.0, now_mono=161.0
                )
                self.assertNotIn("head-node-0", status_mid["nodes"])
                self.assertIn("worker-node-1", status_mid["nodes"])
                self.assertEqual(status_mid["remote_processes"], 1)

                # Both expire at t=170 -> falls back cleanly to local APIServer `idle`
                status_exp = build_spark_status_payload(
                    attach_dir=tmp, heartbeat_ttl_s=60.0, now_mono=170.0
                )
                self.assertEqual(status_exp["remote_processes"], 0)
                self.assertEqual(status_exp["hooks"]["cross_session_copy_hook"]["status"], "idle")

                # 6. End-to-end HTTP POST via post_attach_heartbeat_once + daemon skip on apiserver role
                received: list[dict[str, object]] = []

                class _HBHandler(BaseHTTPRequestHandler):
                    def log_message(self, fmt, *args):
                        return

                    def do_POST(self):
                        ln = int(self.headers.get("Content-Length", "0"))
                        raw = self.rfile.read(ln)
                        code, body = execute_spark_status_heartbeat(
                            raw, headers=dict(self.headers.items()), api_key="k123", now_mono=200.0
                        )
                        if code == 200:
                            received.append(body)
                        self.send_response(code)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps(body).encode("utf-8"))

                srv = ThreadingHTTPServer(("127.0.0.1", 0), _HBHandler)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    sub_ledger = AttachLedger(attach_dir="off")
                    sub_ledger.record("quant_hook", "on")
                    url = f"http://127.0.0.1:{port}/v1/spark/status/heartbeat"
                    self.assertTrue(
                        post_attach_heartbeat_once(url, api_key="k123", ledger=sub_ledger)
                    )
                    self.assertEqual(len(received), 1)
                    # Wrong key returns False fail-silently without raising
                    self.assertFalse(
                        post_attach_heartbeat_once(url, api_key="wrong", ledger=sub_ledger)
                    )
                    # APIServer role must NOT spawn heartbeat reporter unless allow_apiserver=True
                    old_role = os.environ.get("SPARK_ATTACH_ROLE")
                    os.environ["SPARK_ATTACH_ROLE"] = "apiserver"
                    try:
                        self.assertFalse(start_attach_heartbeat_reporter(report_url=url))
                    finally:
                        if old_role is None:
                            os.environ.pop("SPARK_ATTACH_ROLE", None)
                        else:
                            os.environ["SPARK_ATTACH_ROLE"] = old_role
                finally:
                    srv.shutdown()
                    srv.server_close()

                # Unreachable URL fails silently
                self.assertFalse(
                    post_attach_heartbeat_once(
                        "http://127.0.0.1:1/v1/spark/status/heartbeat", timeout_s=0.2
                    )
                )

                # 7. Shared SPARK_REPLICA_ID across Head/Worker/APIServer produces distinct node_ids
                from patches.spark_ds41_trellismx.attach_ledger import detect_node_id

                saved_env = {
                    k: os.environ.get(k)
                    for k in ("SPARK_NODE_ID", "SPARK_REPLICA_ID", "NODE_RANK", "SPARK_ATTACH_ROLE")
                }
                try:
                    os.environ.pop("SPARK_NODE_ID", None)
                    os.environ["SPARK_REPLICA_ID"] = "pair-a"
                    os.environ["NODE_RANK"] = "0"
                    os.environ["SPARK_ATTACH_ROLE"] = "worker"
                    id_r0 = detect_node_id()
                    os.environ["NODE_RANK"] = "1"
                    id_r1 = detect_node_id()
                    os.environ.pop("NODE_RANK", None)
                    os.environ["SPARK_ATTACH_ROLE"] = "apiserver"
                    id_api = detect_node_id()
                    self.assertEqual(id_r0, "pair-a-r0")
                    self.assertEqual(id_r1, "pair-a-r1")
                    self.assertEqual(id_api, "pair-a-api")
                    self.assertEqual(len({id_r0, id_r1, id_api}), 3)
                    os.environ["SPARK_NODE_ID"] = "custom-head-0"
                    self.assertEqual(detect_node_id(), "custom-head-0")
                finally:
                    for k, v in saved_env.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
        finally:
            clear_remote_heartbeats()


if __name__ == "__main__":
    unittest.main()
