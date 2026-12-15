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

        # Verify all 8/8 hooks activate under live CUDA/vLLM runtime
        reg = register_1214_stack()
        self.assertEqual(len(reg), 8, reg)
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


if __name__ == "__main__":
    unittest.main()
