#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-GPU static pre-flight probe & live attach ledger reader for DeepSeek-V4.1-Flash-1214.

Capabilities (stdlib-only, ZERO torch/CUDA imports, ZERO GPU touch):
  1. Static Source & Hook Probe (default mode / ``./start.sh probe``):
     - Parses ``patches/spark_ds41_trellismx/*.py`` & ``patches/deepseek_v41_1214_encoding.py``
       with Python ``ast`` (never importing or executing module code) and checks all
       v0.3.0 / v0.4.0 hook symbols.
     - Checks C++/CUDA native kernel sources (``csrc/*``) and compiled ELF ``.so``
       shared libraries (``libkv_nvme_store.so``, ``libengram_lru_cache.so``,
       ``libfused_hadamard_mxfp8.so``, ``libtrellismx_viterbi.so``,
       ``libexpert_budget.so``) without calling ``dlopen``.
     - Statically locates upstream engine packages (``vllm``, ``spark_ds41``,
       ``b12x``) via ``importlib.util.find_spec`` / ``--python-roots`` and verifies
       target class/function signatures via AST.
     - Classifies every check as ``ready`` | ``partial`` | ``unavailable`` with an
       exact remediation command/fix, supporting ``--json`` and ``--strict``.
  2. Live Attach Ledger Viewer (``--attach`` / ``./start.sh attach``):
     - Queries ``GET <base-url>/v1/spark/status`` and falls back to merging atomic
       per-process JSON files in ``SPARK_ATTACH_DIR`` (default ``/tmp/spark-ds41-attach``).
     - Prints per-hook ``on`` / ``idle`` / ``off`` status, fallback counters, reason,
       and exact fix (or raw JSON with ``--json``).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_ATTACH_DIR = "/tmp/spark-ds41-attach"

# ELF machine IDs (e_machine field in 64-bit ELF header)
_ELF_MACHINES = {
    62: "x86_64",
    183: "aarch64",
}

# Canonical hook static specifications:
#   (name, rel_path, required_symbols, v04_symbols, fix_hint)
HOOK_SPECS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...], str], ...] = (
    (
        "encoding_hook",
        "patches/deepseek_v41_1214_encoding.py",
        ("install_vllm_1214_encoding_patch",),
        (),
        "Restore patches/deepseek_v41_1214_encoding.py from the repository.",
    ),
    (
        "plugin_hook",
        "patches/spark_ds41_trellismx/plugin_hook.py",
        (
            "register_1214_stack",
            "install_cli_arg_hook",
            "install_quant_config_hook",
            "install_direct_loader_skip_hook",
            "install_post_load_memory_trim_hook",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/plugin_hook.py and reinstall plugin editable.",
    ),
    (
        "hybrid_moe",
        "patches/spark_ds41_trellismx/hybrid_moe.py",
        (
            "SparkTrellisMXHybridMoEMethod",
            "TrellisMXTileLangHybridExperts",
            "build_p8_runtime_from_sidecar",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/hybrid_moe.py.",
    ),
    (
        "sparse_cudagraph_hook",
        "patches/spark_ds41_trellismx/sparse_cudagraph_hook.py",
        ("install_sparse_cudagraph_hook", "compute_sparse_varlen_decode_shapes"),
        (),
        "Restore patches/spark_ds41_trellismx/sparse_cudagraph_hook.py.",
    ),
    (
        "nvme_kv_connector",
        "patches/spark_ds41_trellismx/nvme_kv_connector.py",
        (
            "SparkNVMeOffloadingSpec",
            "TrellisMXNVMeOffloadingSpec",
            "SparkNVMeOffloadingWorker",
            "install_nvme_kv_connector_hook",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/nvme_kv_connector.py.",
    ),
    (
        "kv_prewarm_hook",
        "patches/spark_ds41_trellismx/kv_prewarm_hook.py",
        (
            "install_kv_prewarm_router_hook",
            "execute_kv_prewarm",
            "normalize_prewarm_messages",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/kv_prewarm_hook.py.",
    ),
    (
        "lm_head_fp8_hook",
        "patches/spark_ds41_trellismx/lm_head_fp8_hook.py",
        ("install_lm_head_fp8_hook", "maybe_quantize_model_lm_head"),
        (),
        "Restore patches/spark_ds41_trellismx/lm_head_fp8_hook.py.",
    ),
    (
        "engram_prefetch_hook",
        "patches/spark_ds41_trellismx/engram_prefetch_hook.py",
        ("install_engram_early_prefetch_hook", "build_offnode_apiserver_plan"),
        (),
        "Restore patches/spark_ds41_trellismx/engram_prefetch_hook.py.",
    ),
    (
        "engram_slru_patch",
        "patches/spark_ds41_trellismx/engram_slru_patch.py",
        ("apply_engram_slru_patch_file", "patch_row_plan_source"),
        (),
        "Restore patches/spark_ds41_trellismx/engram_slru_patch.py.",
    ),
    (
        "dspark_chained_hook",
        "patches/spark_ds41_trellismx/dspark_chained_hook.py",
        ("install_dspark_chained_hook", "maybe_extend_dspark_with_block2"),
        (),
        "Restore patches/spark_ds41_trellismx/dspark_chained_hook.py.",
    ),
    (
        "cross_session_copy_hook",
        "patches/spark_ds41_trellismx/cross_session_copy_hook.py",
        (
            "install_cross_session_copy_hook",
            "CrossSessionCopyConfig",
            "CrossSessionCopyBank",
        ),
        ("device_merge", "qhash", "nongreedy"),
        "Upgrade patches/spark_ds41_trellismx/cross_session_copy_hook.py to v0.4.0 (zero-host-sync device_merge + qhash + non-greedy).",
    ),
    (
        "expert_budget_hook",
        "patches/spark_ds41_trellismx/expert_budget_hook.py",
        ("install_expert_budget_hook",),
        (),
        "Add patches/spark_ds41_trellismx/expert_budget_hook.py and wire into hybrid_moe.py.",
    ),
    (
        "attach_ledger",
        "patches/spark_ds41_trellismx/attach_ledger.py",
        (
            "build_spark_status_payload",
            "read_attach_directory",
            "merge_process_ledgers",
        ),
        (),
        "Add patches/spark_ds41_trellismx/attach_ledger.py and mount GET /v1/spark/status.",
    ),
    (
        "headless_inline_core_hook",
        "patches/spark_ds41_trellismx/headless_inline_core_hook.py",
        (
            "HeadlessInlineCoreConfig",
            "install_headless_inline_core_hook",
            "should_run_inline",
        ),
        (),
        "Add patches/spark_ds41_trellismx/headless_inline_core_hook.py (reclaims ~946 MiB idle PID 1 PSS on headless rank 0).",
    ),
    (
        "sink_request_error_hook",
        "patches/spark_ds41_trellismx/sink_request_error_hook.py",
        (
            "install_sink_request_error_hook",
            "coerce_sink_quarantine_errors",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/sink_request_error_hook.py (prevents EngineCore ZMQ Msgpack crash on sink quarantine).",
    ),
    (
        "cuda133_compat_hook",
        "patches/spark_ds41_trellismx/cuda133_compat_hook.py",
        (
            "install_cuda133_cp_async_compat_hook",
            "install_direct_mesh_startup_sync_hook",
            "patch_workspace_floor",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/cuda133_compat_hook.py (v0.5.0 DirectMesh timeout, Engram barrier, workspace floor & CUDA <13.4 guard).",
    ),
    (
        "p8_direct_roce",
        "patches/spark_ds41_trellismx/p8_direct_roce.py",
        (
            "get_p8_roce_module",
            "render_p8_roce_cuda_source",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/p8_direct_roce.py (v0.6.0 fused P8 DirectMesh RoCE & banded SP epilogue).",
    ),
    (
        "p8_prepack_input",
        "patches/spark_ds41_trellismx/p8_prepack_input.py",
        (
            "get_p8_prepack_module",
            "render_p8_prepack_cuda_source",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/p8_prepack_input.py (v0.6.0 fused SP Hadamard + MXFP8 prepack kernel).",
    ),
    (
        "dynamic_mixed_prefill_hook",
        "patches/spark_ds41_trellismx/dynamic_mixed_prefill_hook.py",
        (
            "DynamicMixedPrefillConfig",
            "compute_dynamic_mixed_chunk_threshold",
            "install_dynamic_mixed_prefill_hook",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/dynamic_mixed_prefill_hook.py (v0.6.0 mixed-batch dynamic prefill chunking).",
    ),
    (
        "short_indexer_skip_hook",
        "patches/spark_ds41_trellismx/short_indexer_skip_hook.py",
        (
            "ShortIndexerSkipStats",
            "fill_short_iota_indices",
            "install_short_indexer_skip_hook",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/short_indexer_skip_hook.py (v0.6.0 short-context Lightning Indexer bypass).",
    ),
    (
        "copy_first_hook",
        "patches/spark_ds41_trellismx/copy_first_hook.py",
        (
            "CopyFirstStats",
            "should_skip_dspark_for_copy_first",
            "install_copy_first_hook",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/copy_first_hook.py (v0.6.0 CopyFirst DSpark skip on high-confidence CopyDrafter runs).",
    ),
    (
        "scheduler_priority_hook",
        "patches/spark_ds41_trellismx/scheduler_priority_hook.py",
        (
            "SchedulerPriorityConfig",
            "get_ram_cached_tokens",
            "install_scheduler_priority_hook",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/scheduler_priority_hook.py (v0.6.2 RAM prefix-blindness fix, native integer priority preemption & CPU spin cap).",
    ),
    (
        "copy_drafter_dual_window_hook",
        "patches/spark_ds41_trellismx/copy_drafter_dual_window_hook.py",
        (
            "DualWindowCopyConfig",
            "DualWindowHeadIndex",
            "Copy524KStride2Index",
            "install_copy_drafter_dual_window_hook",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/copy_drafter_dual_window_hook.py (v0.6.2/v0.7.0 generation-safe pinned 2-stride head & 524K 18-bit prefix index).",
    ),
    (
        "mtp_carveout",
        "patches/spark_ds41_trellismx/mtp_carveout.py",
        (
            "maybe_allocate_mtp_w2",
            "register_mtp_w2_ownership",
            "verify_registered_mtp_checksums",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/mtp_carveout.py (v0.7.0 direct-stream MTP w2_trellis DISPLAY_FRM carveout helper).",
    ),
    (
        "v070_spec_hooks",
        "patches/spark_ds41_trellismx/v070_spec_hooks.py",
        (
            "V070SpecConfig",
            "install_v070_spec_hooks",
            "install_v080_spec_hooks",
            "should_broadcast_tp_confidences",
            "slice_async_output_tokens",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/v070_spec_hooks.py (v0.7.0/v0.8.0 Dinkelbach adaptive tau, row pricing, AsyncOutput slicing & CopyDrafter 524K/v3 hooks).",
    ),
    (
        "v080_online_spec_controller",
        "patches/spark_ds41_trellismx/v080_online_spec_controller.py",
        (
            "V080SpecEwmaConfig",
            "OnlineSpecEwmaController",
            "install_v080_online_spec_controller_hook",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/v080_online_spec_controller.py (v0.8.0 Rank-0 TP=2-broadcast online EWMA speculation controller).",
    ),
    (
        "uma_tier_guard",
        "patches/spark_ds41_trellismx/uma_tier_guard.py",
        (
            "UMATierDecision",
            "evaluate_uma_tier",
            "normalize_expanded_kv_tier",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/uma_tier_guard.py (v0.7.1/v0.8.0 independent dual-node GB10 UMA excursion & tier guard).",
    ),
    (
        "vision_mxfp8_hook",
        "patches/spark_ds41_trellismx/vision_mxfp8_hook.py",
        (
            "VisionMXFP8Config",
            "prepare_vision_linear_for_direct_mxfp8",
            "install_vision_mxfp8_hook",
        ),
        (),
        "Restore patches/spark_ds41_trellismx/vision_mxfp8_hook.py (v0.8.0 research-only Direct-Load Block-32 MXFP8 Vision Tower & Aligner hook).",
    ),
)

# Native C++/CUDA artifacts:
#   (name, so_filename, source_files, build_fix)
NATIVE_LIB_SPECS: tuple[tuple[str, str | None, tuple[str, ...], str], ...] = (
    (
        "kv_nvme_store",
        "libkv_nvme_store.so",
        ("csrc/kv_nvme_store.h", "csrc/kv_nvme_store.cpp", "csrc/kv_nvme_store.py"),
        "Compile on Linux ARM64/x86_64: make -C csrc libkv_nvme_store.so (or rebuild docker/Dockerfile.1214).",
    ),
    (
        "engram_lru_cache",
        "libengram_lru_cache.so",
        ("csrc/engram_lru_cache.h", "csrc/engram_lru_cache.cpp", "csrc/engram_lru_cache.py"),
        "Compile on Linux: make -C csrc libengram_lru_cache.so (or rebuild docker/Dockerfile.1214).",
    ),
    (
        "fused_hadamard_mxfp8",
        "libfused_hadamard_mxfp8.so",
        ("csrc/fused_hadamard_mxfp8.h", "csrc/fused_hadamard_mxfp8.cu", "csrc/fused_hadamard_mxfp8.py"),
        "Compile with nvcc -arch=sm_121a: make -C csrc libfused_hadamard_mxfp8.so (or rebuild docker/Dockerfile.1214).",
    ),
    (
        "trellismx_viterbi",
        "libtrellismx_viterbi.so",
        ("csrc/trellismx_viterbi.h", "csrc/trellismx_viterbi.cu"),
        "Compile with nvcc -arch=sm_121a: make -C csrc libtrellismx_viterbi.so.",
    ),
    (
        "expert_budget_kernel",
        "libexpert_budget.so",
        ("csrc/expert_budget_kernel.h", "csrc/expert_budget_kernel.cu", "csrc/expert_budget_kernel.py"),
        "Compile with nvcc -arch=sm_121a: make -C csrc libexpert_budget.so (or rebuild docker/Dockerfile.1214).",
    ),
    (
        "b12x_gb10_opt_patch",
        None,
        ("csrc/b12x_gb10_opt.patch",),
        "Restore csrc/b12x_gb10_opt.patch (48-SM GB10 b12x TrellisMX P8 Gen-2 patch).",
    ),
)

# Upstream engine static signature checks:
#   (name, module_candidates, required_symbols, optional_markers, fix_hint)
ENGINE_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], str], ...] = (
    (
        "vllm.engine_args",
        ("vllm.engine.arg_utils",),
        ("EngineArgs", "add_cli_args", "from_cli_args"),
        (),
        "Run probe inside the serving container (docker exec <container> python3 /opt/deepseek-v41-1214/scripts/spark_probe.py).",
    ),
    (
        "vllm.api_routers",
        (
            "vllm.entrypoints.launchers.api_server.routers",
            "vllm.entrypoints.openai.api_server",
        ),
        ("register_api_routers",),
        (),
        "Verify vLLM OpenAI API router entrypoint inside the serving container.",
    ),
    (
        "spark_ds41.quant_config",
        ("spark_ds41.model.quant_config",),
        ("DeepseekV41FP8Config", "get_quant_method", "SparkMxfp4MoEMethod"),
        (),
        "Ensure BASE_IMAGE includes spark_ds41 (spark-ds41f-1209) and run probe inside the container.",
    ),
    (
        "spark_ds41.engram_rows",
        ("spark_ds41.engram_rows.rows", "spark_ds41.engram_rows"),
        ("EngramDiskRows",),
        ("SPARK_DS41_SLRU_PATCHED",),
        "Verify EngramDiskRows / SLRU _row_plan.h patch inside docker/Dockerfile.1214.",
    ),
    (
        "b12x.trellismx_p8",
        (
            "b12x.moe._shared.p8.plan",
            "b12x.moe.fused_moe.trellismx_p8_runtime",
            "flashinfer.experimental.b12x.moe._shared.p8.plan",
            "b12x",
        ),
        (),
        ("B12X_P8_UNIFORM_GEN2",),
        "Apply csrc/b12x_gb10_opt.patch during docker/Dockerfile.1214 build.",
    ),
)


def _extract_ast_symbols(path: Path) -> tuple[set[str], str, str | None]:
    """Parse ``path`` with ``ast`` without executing code.

    Returns ``(defined_symbols, raw_source, error_message)``.
    """
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return set(), "", f"read error: {exc}"
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        return set(), src, f"SyntaxError line {exc.lineno}: {exc.msg}"

    symbols: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.add(node.target.id)
    return symbols, src, None


def _inspect_elf_so(path: Path) -> dict[str, Any]:
    """Inspect ELF header of a shared library without calling dlopen."""
    info: dict[str, Any] = {
        "path": str(path),
        "size_bytes": 0,
        "valid_elf": False,
        "arch": "unknown",
    }
    try:
        st = path.stat()
        info["size_bytes"] = int(st.st_size)
        with path.open("rb") as fh:
            hdr = fh.read(20)
    except OSError as exc:
        info["error"] = str(exc)
        return info

    if len(hdr) >= 20 and hdr[:4] == b"\x7fELF":
        info["valid_elf"] = True
        ei_data = hdr[5]
        endian = "<" if ei_data == 1 else ">"
        e_machine = struct.unpack(endian + "H", hdr[18:20])[0]
        info["arch"] = _ELF_MACHINES.get(e_machine, f"elf_machine_{e_machine}")
    else:
        info["error"] = "not an ELF binary"
    return info


def _find_module_source_no_import(
    module_name: str, extra_roots: list[Path]
) -> Path | None:
    """Locate a Python module's source file without importing/executing it."""
    parts = module_name.split(".")
    for root in extra_roots:
        pkg_init = root.joinpath(*parts, "__init__.py")
        if pkg_init.is_file():
            return pkg_init
        mod_file = root.joinpath(*parts[:-1], f"{parts[-1]}.py")
        if mod_file.is_file():
            return mod_file

    # Walk sys.path statically to avoid executing parent package __init__.py
    # (which in vllm/spark_ds41 would import torch/CUDA).
    for entry in sys.path:
        if not entry:
            continue
        base = Path(entry)
        if not base.is_dir():
            continue
        pkg_init = base.joinpath(*parts, "__init__.py")
        if pkg_init.is_file():
            return pkg_init
        mod_file = base.joinpath(*parts[:-1], f"{parts[-1]}.py")
        if mod_file.is_file():
            return mod_file

    # Top-level only fallback via importlib.util.find_spec (never imports parent for single-segment)
    if "." not in module_name:
        try:
            spec = importlib.util.find_spec(module_name)
        except Exception:
            spec = None
        if spec and spec.origin and spec.origin not in ("built-in", "frozen"):
            p = Path(spec.origin)
            if p.is_file():
                return p
    return None


def probe_hooks(repo_root: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name, rel_path, req_syms, v04_markers, fix in HOOK_SPECS:
        full_path = repo_root / rel_path
        if not full_path.is_file():
            results.append(
                {
                    "category": "hook",
                    "name": name,
                    "status": "unavailable",
                    "path": str(full_path),
                    "reason": f"missing file: {rel_path}",
                    "fix": fix,
                }
            )
            continue

        symbols, src, err = _extract_ast_symbols(full_path)
        if err is not None:
            results.append(
                {
                    "category": "hook",
                    "name": name,
                    "status": "unavailable",
                    "path": str(full_path),
                    "reason": err,
                    "fix": fix,
                }
            )
            continue

        missing_req = [s for s in req_syms if s not in symbols]
        # v0.4.0 capability markers may appear as symbols or config/env tokens
        src_lower = src.lower()
        missing_v04 = [
            m
            for m in v04_markers
            if m not in symbols and m.lower() not in src_lower
        ]

        if missing_req:
            # Check if file defines at least some install_* / class symbols -> partial
            has_any_hook = any(
                s.startswith("install_") or s.endswith("Hook") or s.endswith("Ledger")
                for s in symbols
            )
            results.append(
                {
                    "category": "hook",
                    "name": name,
                    "status": "partial" if has_any_hook else "unavailable",
                    "path": str(full_path),
                    "reason": f"missing required symbols: {', '.join(missing_req)}",
                    "fix": fix,
                }
            )
        elif missing_v04:
            results.append(
                {
                    "category": "hook",
                    "name": name,
                    "status": "partial",
                    "path": str(full_path),
                    "reason": f"v0.3 baseline present; missing v0.4 markers: {', '.join(missing_v04)}",
                    "fix": fix,
                }
            )
        else:
            results.append(
                {
                    "category": "hook",
                    "name": name,
                    "status": "ready",
                    "path": str(full_path),
                    "reason": f"AST verified ({len(req_syms)} core + {len(v04_markers)} v0.4 checks)",
                    "fix": "",
                }
            )
    return results


def probe_native_libs(repo_root: Path, so_dirs: list[Path]) -> list[dict[str, Any]]:
    search_dirs: list[Path] = [repo_root / "csrc" / "build", repo_root / "csrc"]
    search_dirs.extend(so_dirs)
    for env_dir in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if env_dir.strip():
            search_dirs.append(Path(env_dir.strip()))
    for std_dir in (
        Path("/opt/deepseek-v41-1214/csrc/build"),
        Path("/opt/spark-ds41-1214/csrc/build"),
        Path("/opt/spark-ds41-1214/csrc"),
        Path("/usr/local/lib"),
    ):
        if std_dir not in search_dirs:
            search_dirs.append(std_dir)

    results: list[dict[str, Any]] = []
    for name, so_filename, source_files, build_fix in NATIVE_LIB_SPECS:
        present_src = [f for f in source_files if (repo_root / f).is_file()]
        missing_src = [f for f in source_files if not (repo_root / f).is_file()]

        # Validate any Python wrapper in source_files with AST
        py_err = None
        for f in present_src:
            if f.endswith(".py"):
                _, _, err = _extract_ast_symbols(repo_root / f)
                if err:
                    py_err = f"{f}: {err}"
                    break

        if py_err:
            results.append(
                {
                    "category": "native",
                    "name": name,
                    "status": "unavailable",
                    "reason": py_err,
                    "fix": build_fix,
                }
            )
            continue

        if not present_src:
            results.append(
                {
                    "category": "native",
                    "name": name,
                    "status": "unavailable",
                    "reason": f"missing sources: {', '.join(missing_src)}",
                    "fix": build_fix,
                }
            )
            continue

        if so_filename is None:
            status = "ready" if not missing_src else "partial"
            results.append(
                {
                    "category": "native",
                    "name": name,
                    "status": status,
                    "reason": (
                        "patch artifact present"
                        if not missing_src
                        else f"missing: {', '.join(missing_src)}"
                    ),
                    "fix": "" if status == "ready" else build_fix,
                }
            )
            continue

        # Search for compiled .so
        found_elf: dict[str, Any] | None = None
        for d in search_dirs:
            cand = d / so_filename
            if cand.is_file():
                elf_info = _inspect_elf_so(cand)
                if elf_info["valid_elf"]:
                    found_elf = elf_info
                    break

        if found_elf and not missing_src:
            results.append(
                {
                    "category": "native",
                    "name": name,
                    "status": "ready",
                    "path": found_elf["path"],
                    "reason": (
                        f"source + valid ELF {found_elf['arch']} "
                        f"({found_elf['size_bytes']} B)"
                    ),
                    "fix": "",
                }
            )
        elif found_elf and missing_src:
            results.append(
                {
                    "category": "native",
                    "name": name,
                    "status": "partial",
                    "path": found_elf["path"],
                    "reason": f"compiled ELF found, missing source: {', '.join(missing_src)}",
                    "fix": build_fix,
                }
            )
        else:
            src_note = (
                "all sources present"
                if not missing_src
                else f"missing source: {', '.join(missing_src)}"
            )
            results.append(
                {
                    "category": "native",
                    "name": name,
                    "status": "partial" if not missing_src else "unavailable",
                    "reason": f"{src_note}; compiled {so_filename} not found in search paths",
                    "fix": build_fix,
                }
            )
    return results


def probe_engine_signatures(extra_python_roots: list[Path]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name, candidates, req_syms, opt_markers, fix in ENGINE_SPECS:
        mod_path: Path | None = None
        matched_mod = ""
        for cand in candidates:
            mod_path = _find_module_source_no_import(cand, extra_python_roots)
            if mod_path is not None:
                matched_mod = cand
                break

        if mod_path is None:
            results.append(
                {
                    "category": "engine",
                    "name": name,
                    "status": "unavailable",
                    "reason": f"module not installed in current Python ({' | '.join(candidates)})",
                    "fix": fix,
                }
            )
            continue

        # If mod_path is __init__.py and optional markers may live in submodules, scan package tree boundedly
        symbols, src, err = _extract_ast_symbols(mod_path)
        if err:
            results.append(
                {
                    "category": "engine",
                    "name": name,
                    "status": "unavailable",
                    "path": str(mod_path),
                    "reason": err,
                    "fix": fix,
                }
            )
            continue

        combined_src = src
        # Also scan sibling C/H patch targets (e.g. spark_ds41/engram_rows/_row_plan.h)
        # and package submodules when checking optional patch markers.
        if opt_markers:
            for hdr in sorted(mod_path.parent.glob("*.h")):
                try:
                    combined_src += "\n" + hdr.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    pass
        if mod_path.name == "__init__.py" and (req_syms or opt_markers):
            pkg_dir = mod_path.parent
            scanned = 0
            for sub in sorted(pkg_dir.rglob("*.py")):
                if scanned >= 40:
                    break
                if sub == mod_path:
                    continue
                sub_syms, sub_src, sub_err = _extract_ast_symbols(sub)
                if sub_err is None:
                    symbols.update(sub_syms)
                    combined_src += "\n" + sub_src
                scanned += 1

        missing_req = [s for s in req_syms if s not in symbols]
        missing_opt = [m for m in opt_markers if m not in combined_src]

        if missing_req:
            results.append(
                {
                    "category": "engine",
                    "name": name,
                    "status": "partial",
                    "path": str(mod_path),
                    "reason": f"{matched_mod} found, missing symbols: {', '.join(missing_req)}",
                    "fix": fix,
                }
            )
        elif missing_opt:
            results.append(
                {
                    "category": "engine",
                    "name": name,
                    "status": "partial",
                    "path": str(mod_path),
                    "reason": f"{matched_mod} found, unpatched markers: {', '.join(missing_opt)}",
                    "fix": fix,
                }
            )
        else:
            results.append(
                {
                    "category": "engine",
                    "name": name,
                    "status": "ready",
                    "path": str(mod_path),
                    "reason": f"{matched_mod} signatures verified",
                    "fix": "",
                }
            )
    return results


def probe_env_invariants(env: dict[str, str]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    # 1. GB10 / SM121 forbidden flags check
    bad_flags: list[str] = []
    if "expandable_segments:True" in env.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        bad_flags.append("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
    if env.get("NCCL_NVLS_ENABLE") == "1":
        bad_flags.append("NCCL_NVLS_ENABLE=1")
    if env.get("NCCL_CUMEM_ENABLE") == "1":
        bad_flags.append("NCCL_CUMEM_ENABLE=1")
    if env.get("B12X_P8_FC1_PREFILL_CTAS_PER_SM") not in ("", None, "1"):
        bad_flags.append(
            f"B12X_P8_FC1_PREFILL_CTAS_PER_SM={env.get('B12X_P8_FC1_PREFILL_CTAS_PER_SM')}"
        )

    if bad_flags:
        results.append(
            {
                "category": "env",
                "name": "gb10_safety_invariants",
                "status": "unavailable",
                "reason": f"unsafe GB10 flags set: {', '.join(bad_flags)}",
                "fix": "Unset unsafe flags and keep B12X_P8_FC1_PREFILL_CTAS_PER_SM=1, NCCL_NVLS_ENABLE=0, NCCL_CUMEM_ENABLE=0.",
            }
        )
    else:
        results.append(
            {
                "category": "env",
                "name": "gb10_safety_invariants",
                "status": "ready",
                "reason": "no unsafe GB10/SM121 env overrides detected",
                "fix": "",
            }
        )

    # 2. Expert budget sanity (lossless default 0; if 1, verify 0.50 <= p <= 1.0)
    eb_on = env.get("SPARK_EXPERT_BUDGET", "0").strip().lower() in ("1", "true", "yes", "on")
    eb_p_raw = env.get("SPARK_EXPERT_BUDGET_P", "0.95").strip()
    try:
        eb_p = float(eb_p_raw) if eb_p_raw else 0.95
    except ValueError:
        eb_p = -1.0

    if eb_on and not (0.5 <= eb_p <= 1.0):
        results.append(
            {
                "category": "env",
                "name": "expert_budget_config",
                "status": "unavailable",
                "reason": f"SPARK_EXPERT_BUDGET=1 with invalid SPARK_EXPERT_BUDGET_P={eb_p_raw!r}",
                "fix": "Set SPARK_EXPERT_BUDGET_P in [0.50, 1.00] (recommended 0.95 or 0.90) or SPARK_EXPERT_BUDGET=0 for lossless default.",
            }
        )
    else:
        mode = f"opt-in p={eb_p:.2f}" if eb_on else "off (100% lossless default)"
        results.append(
            {
                "category": "env",
                "name": "expert_budget_config",
                "status": "ready",
                "reason": mode,
                "fix": "",
            }
        )

    # 3. Multimodal ENABLE_VISION=1 UMA budget check
    vision_on = env.get("ENABLE_VISION", "0").strip().lower() in ("1", "true", "yes", "on")
    if vision_on:
        slru_mib = env.get("SPARK_ENGRAM_SLRU_BUDGET_MIB", "64").strip()
        kv_gib = env.get("KV_CACHE_GIB", "").strip()
        notes: list[str] = []
        if slru_mib.isdigit() and int(slru_mib) > 64 and env.get("SPARK_ENGRAM_SLRU", "1") != "0":
            notes.append(f"SPARK_ENGRAM_SLRU_BUDGET_MIB={slru_mib} (>64 MiB under vision)")
        if kv_gib:
            try:
                if float(kv_gib) > 0.72:
                    notes.append(f"KV_CACHE_GIB={kv_gib} (>0.72 GiB under 524K vision)")
            except ValueError:
                notes.append(f"invalid KV_CACHE_GIB={kv_gib}")
        if notes:
            results.append(
                {
                    "category": "env",
                    "name": "multimodal_uma_budget",
                    "status": "partial",
                    "reason": "; ".join(notes),
                    "fix": "For 524K ENABLE_VISION=1 on 121 GiB GB10, use KV_CACHE_GIB=0.68 SPARK_ENGRAM_SLRU_BUDGET_MIB=64 (or SPARK_ENGRAM_SLRU=0) MAX_NUM_BATCHED_TOKENS=2048.",
                }
            )
        else:
            results.append(
                {
                    "category": "env",
                    "name": "multimodal_uma_budget",
                    "status": "ready",
                    "reason": "ENABLE_VISION=1 UMA knobs within safe 524K GB10 envelope",
                    "fix": "",
                }
            )

    return results


def run_probe(
    repo_root: Path,
    *,
    so_dirs: list[Path] | None = None,
    python_roots: list[Path] | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    checks.extend(probe_hooks(repo_root))
    checks.extend(probe_native_libs(repo_root, so_dirs or []))
    checks.extend(probe_engine_signatures(python_roots or []))
    checks.extend(probe_env_invariants(dict(os.environ) if env is None else env))

    counts = {"ready": 0, "partial": 0, "unavailable": 0}
    by_category: dict[str, dict[str, int]] = {}
    for c in checks:
        st = c["status"]
        counts[st] = counts.get(st, 0) + 1
        cat = c["category"]
        by_category.setdefault(cat, {"ready": 0, "partial": 0, "unavailable": 0})
        by_category[cat][st] = by_category[cat].get(st, 0) + 1

    # Overall status: unavailable if any hook or env invariant is unavailable;
    # partial if any native/engine/hook is partial or engine unavailable on host.
    hook_env_unavail = any(
        c["category"] in ("hook", "env") and c["status"] == "unavailable"
        for c in checks
    )
    if hook_env_unavail:
        overall = "unavailable"
    elif counts["partial"] > 0 or counts["unavailable"] > 0:
        overall = "partial"
    else:
        overall = "ready"

    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "spark_probe",
        "repo_root": str(repo_root),
        "overall": overall,
        "summary": counts,
        "by_category": by_category,
        "checks": checks,
    }


def _normalize_hook_entry(raw: Any) -> dict[str, Any]:
    """Normalize a single hook status entry from HTTP or file attach ledgers."""
    if isinstance(raw, str):
        return {
            "status": raw.lower(),
            "reason": "",
            "fix": "",
            "fallbacks": 0,
            "detail": {},
        }
    if not isinstance(raw, dict):
        return {
            "status": "off",
            "reason": str(raw),
            "fix": "",
            "fallbacks": 0,
            "detail": {},
        }
    status = str(raw.get("status") or raw.get("state") or "off").strip().lower()
    if status not in ("on", "idle", "off"):
        status = "on" if status in ("active", "enabled", "ok", "true", "ready") else "off"
    fallbacks = int(raw.get("fallbacks", raw.get("fallback_count", 0)) or 0)
    return {
        "status": status,
        "reason": str(raw.get("reason") or ""),
        "fix": str(raw.get("fix") or ""),
        "fallbacks": fallbacks,
        "detail": raw.get("detail") if isinstance(raw.get("detail"), dict) else {},
    }


def _merge_hook_status(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Merge hook statuses across multiple processes (on > idle > off; sum fallbacks)."""
    rank = {"off": 0, "idle": 1, "on": 2}
    winner = b if rank.get(b["status"], 0) >= rank.get(a["status"], 0) else a
    loser = a if winner is b else b
    merged = dict(winner)
    merged["fallbacks"] = int(a.get("fallbacks", 0)) + int(b.get("fallbacks", 0))
    if not merged.get("reason") and loser.get("reason"):
        merged["reason"] = loser["reason"]
    if not merged.get("fix") and loser.get("fix"):
        merged["fix"] = loser["fix"]
    return merged


def _summarize_hooks(hooks: dict[str, dict[str, Any]]) -> dict[str, int]:
    summary = {"on": 0, "idle": 0, "off": 0, "total_fallbacks": 0}
    for entry in hooks.values():
        st = entry.get("status", "off")
        if st in ("on", "idle", "off"):
            summary[st] += 1
        summary["total_fallbacks"] += int(entry.get("fallbacks", 0))
    return summary


def load_attach_dir(attach_dir: Path) -> dict[str, Any]:
    """Read and merge all atomic per-process attach ledger JSON files in ``attach_dir``."""
    processes: list[dict[str, Any]] = []
    merged_hooks: dict[str, dict[str, Any]] = {}

    if attach_dir.is_dir():
        for fp in sorted(attach_dir.glob("*.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            raw_hooks = data.get("hooks") or {}
            norm_hooks: dict[str, dict[str, Any]] = {}
            if isinstance(raw_hooks, dict):
                for hk, hv in raw_hooks.items():
                    norm_hooks[str(hk)] = _normalize_hook_entry(hv)
            elif isinstance(raw_hooks, list):
                for item in raw_hooks:
                    if isinstance(item, dict) and item.get("name"):
                        norm_hooks[str(item["name"])] = _normalize_hook_entry(item)

            proc_entry = {
                "file": fp.name,
                "pid": data.get("pid"),
                "role": str(data.get("role") or "unknown"),
                "tp_rank": data.get("tp_rank"),
                "updated_at": data.get("updated_at"),
                "hooks": norm_hooks,
            }
            processes.append(proc_entry)
            for hk, hv in norm_hooks.items():
                if hk in merged_hooks:
                    merged_hooks[hk] = _merge_hook_status(merged_hooks[hk], hv)
                else:
                    merged_hooks[hk] = dict(hv)

    return {
        "schema_version": SCHEMA_VERSION,
        "source": "attach_dir",
        "attach_dir": str(attach_dir),
        "hooks": merged_hooks,
        "processes": processes,
        "summary": _summarize_hooks(merged_hooks),
    }


def fetch_attach_status(
    *,
    status_url: str | None = None,
    attach_dir: Path | None = None,
    api_key: str = "",
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Fetch runtime attach ledger from HTTP ``GET /v1/spark/status`` with file fallback."""
    http_error: str | None = None
    if status_url:
        req = urllib.request.Request(status_url, method="GET")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(raw, dict):
                raw_hooks = raw.get("hooks") or {}
                norm_hooks: dict[str, dict[str, Any]] = {}
                if isinstance(raw_hooks, dict):
                    for hk, hv in raw_hooks.items():
                        norm_hooks[str(hk)] = _normalize_hook_entry(hv)
                elif isinstance(raw_hooks, list):
                    for item in raw_hooks:
                        if isinstance(item, dict) and item.get("name"):
                            norm_hooks[str(item["name"])] = _normalize_hook_entry(item)
                return {
                    "schema_version": int(raw.get("schema_version") or SCHEMA_VERSION),
                    "source": f"http:{status_url}",
                    "version": raw.get("version", ""),
                    "pid": raw.get("pid"),
                    "attach_dir": raw.get("attach_dir", str(attach_dir or "")),
                    "hooks": norm_hooks,
                    "processes": raw.get("processes") or [],
                    "summary": raw.get("summary") or _summarize_hooks(norm_hooks),
                }
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            http_error = str(exc)

    target_dir = attach_dir or Path(os.environ.get("SPARK_ATTACH_DIR", DEFAULT_ATTACH_DIR))
    result = load_attach_dir(target_dir)
    if http_error:
        result["http_fallback_reason"] = http_error
    return result


def format_probe_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    s = report["summary"]
    lines.append(
        f"spark_probe ({report['overall'].upper()}) | "
        f"ready={s['ready']} partial={s['partial']} unavailable={s['unavailable']} | "
        f"repo={report['repo_root']}"
    )
    lines.append("-" * 96)
    lines.append(f"{'CAT':<8} {'COMPONENT':<26} {'STATUS':<12} {'DETAIL / FIX'}")
    lines.append("-" * 96)
    for c in report["checks"]:
        detail = c["reason"]
        if c["status"] != "ready" and c.get("fix"):
            detail = f"{detail} | FIX: {c['fix']}"
        lines.append(
            f"{c['category']:<8} {c['name']:<26} {c['status'].upper():<12} {detail}"
        )
    lines.append("-" * 96)
    return "\n".join(lines)


def format_attach_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    s = report.get("summary") or {}
    lines.append(
        f"spark attach ({report.get('source', 'unknown')}) | "
        f"on={s.get('on', 0)} idle={s.get('idle', 0)} off={s.get('off', 0)} "
        f"fallbacks={s.get('total_fallbacks', 0)} | "
        f"procs={len(report.get('processes') or [])}"
    )
    if report.get("http_fallback_reason"):
        lines.append(f"  note: HTTP unreachable ({report['http_fallback_reason']}); read {report.get('attach_dir')}")
    lines.append("-" * 96)
    hooks = report.get("hooks") or {}
    if not hooks:
        lines.append("  (no hook ledger entries found — start serving or set SPARK_ATTACH_DIR)")
        lines.append("-" * 96)
        return "\n".join(lines)
    lines.append(f"{'HOOK':<28} {'STATUS':<8} {'FALLBACKS':<10} {'REASON / FIX'}")
    lines.append("-" * 96)
    for name in sorted(hooks.keys()):
        h = hooks[name]
        note = h.get("reason", "")
        if h.get("fix"):
            note = f"{note} | FIX: {h['fix']}" if note else f"FIX: {h['fix']}"
        lines.append(
            f"{name:<28} {h.get('status', 'off'):<8} {int(h.get('fallbacks', 0)):<10} {note}"
        )
    lines.append("-" * 96)
    return "\n".join(lines)


class _MockStatusServer(ThreadingHTTPServer):
    request_queue_size = 32
    allow_reuse_address = True


def run_offline_self_test() -> int:
    """Comprehensive zero-GPU self-test covering probe + attach HTTP & dir fallback."""
    with tempfile.TemporaryDirectory(prefix="spark_probe_test_") as td:
        root = Path(td)
        # 1. Create synthetic repo with ready, partial, and unavailable hooks & libs
        (root / "patches" / "spark_ds41_trellismx").mkdir(parents=True)
        (root / "csrc").mkdir(parents=True)
        (root / "patches" / "deepseek_v41_1214_encoding.py").write_text(
            "def install_vllm_1214_encoding_patch(): return True\n", encoding="utf-8"
        )
        (root / "patches" / "spark_ds41_trellismx" / "plugin_hook.py").write_text(
            "\n".join(
                [
                    "def register_1214_stack(): pass",
                    "def install_cli_arg_hook(): pass",
                    "def install_quant_config_hook(): pass",
                    "def install_direct_loader_skip_hook(): pass",
                    "def install_post_load_memory_trim_hook(): pass",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "patches" / "spark_ds41_trellismx" / "cross_session_copy_hook.py").write_text(
            "\n".join(
                [
                    "class CrossSessionCopyConfig: pass",
                    "class CrossSessionCopyBank: pass",
                    "def install_cross_session_copy_hook(): pass",
                    "def device_merge(): pass",
                    "# qhash + nongreedy support",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        # Valid synthetic aarch64 ELF header (20 bytes)
        fake_elf = b"\x7fELF\x02\x01\x01" + b"\x00" * 9 + struct.pack("<HH", 3, 183)
        (root / "csrc" / "kv_nvme_store.h").write_text("// ok\n", encoding="utf-8")
        (root / "csrc" / "kv_nvme_store.cpp").write_text("// ok\n", encoding="utf-8")
        (root / "csrc" / "kv_nvme_store.py").write_text("X = 1\n", encoding="utf-8")
        (root / "csrc" / "libkv_nvme_store.so").write_bytes(fake_elf)
        (root / "csrc" / "b12x_gb10_opt.patch").write_text("--- a\n+++ b\n", encoding="utf-8")

        # Synthetic engine package tree
        site_dir = root / "mock_site"
        (site_dir / "vllm" / "engine").mkdir(parents=True)
        (site_dir / "vllm" / "engine" / "arg_utils.py").write_text(
            "class EngineArgs:\n  def add_cli_args(cls): pass\n  def from_cli_args(cls): pass\n",
            encoding="utf-8",
        )
        (site_dir / "spark_ds41" / "model").mkdir(parents=True)
        (site_dir / "spark_ds41" / "model" / "quant_config.py").write_text(
            "class SparkMxfp4MoEMethod: pass\nclass DeepseekV41FP8Config:\n  def get_quant_method(self): pass\n",
            encoding="utf-8",
        )
        (site_dir / "spark_ds41" / "engram_rows").mkdir(parents=True)
        (site_dir / "spark_ds41" / "engram_rows" / "rows.py").write_text(
            "class EngramDiskRows: pass\n",
            encoding="utf-8",
        )
        (site_dir / "spark_ds41" / "engram_rows" / "_row_plan.h").write_text(
            "/* SPARK_DS41_SLRU_PATCHED */\n",
            encoding="utf-8",
        )
        (site_dir / "b12x" / "moe" / "_shared" / "p8").mkdir(parents=True)
        (site_dir / "b12x" / "moe" / "_shared" / "p8" / "plan.py").write_text(
            "USE_GEN2 = 'B12X_P8_UNIFORM_GEN2'\n",
            encoding="utf-8",
        )

        rep = run_probe(
            root,
            so_dirs=[root / "csrc"],
            python_roots=[site_dir],
            env={"SPARK_EXPERT_BUDGET": "0", "ENABLE_VISION": "1", "KV_CACHE_GIB": "0.68"},
        )
        by_name = {c["name"]: c for c in rep["checks"]}
        assert by_name["encoding_hook"]["status"] == "ready", by_name["encoding_hook"]
        assert by_name["cross_session_copy_hook"]["status"] == "ready", by_name["cross_session_copy_hook"]
        assert by_name["kv_nvme_store"]["status"] == "ready", by_name["kv_nvme_store"]
        assert "aarch64" in by_name["kv_nvme_store"]["reason"], by_name["kv_nvme_store"]
        assert by_name["vllm.engine_args"]["status"] == "ready", by_name["vllm.engine_args"]
        assert by_name["spark_ds41.quant_config"]["status"] == "ready", by_name["spark_ds41.quant_config"]
        assert by_name["spark_ds41.engram_rows"]["status"] == "ready", by_name["spark_ds41.engram_rows"]
        assert by_name["b12x.trellismx_p8"]["status"] == "ready", by_name["b12x.trellismx_p8"]
        assert by_name["expert_budget_hook"]["status"] == "unavailable", by_name["expert_budget_hook"]
        assert by_name["multimodal_uma_budget"]["status"] == "ready", by_name["multimodal_uma_budget"]
        table = format_probe_table(rep)
        assert "spark_probe" in table and "kv_nvme_store" in table

        # 2. Test attach_dir atomic merge across 2 processes (on > idle > off + fallback sum)
        adir = root / "attach"
        adir.mkdir()
        (adir / "1001.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "pid": 1001,
                    "role": "engine_core",
                    "tp_rank": 0,
                    "updated_at": time.time(),
                    "hooks": {
                        "cross_session_copy_hook": {
                            "status": "on",
                            "reason": "async ring active",
                            "fix": "",
                            "fallbacks": 1,
                        },
                        "expert_budget_hook": {
                            "status": "off",
                            "reason": "SPARK_EXPERT_BUDGET=0",
                            "fix": "Set SPARK_EXPERT_BUDGET=1",
                            "fallbacks": 0,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        (adir / "1002.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "pid": 1002,
                    "role": "worker",
                    "tp_rank": 1,
                    "updated_at": time.time(),
                    "hooks": {
                        "cross_session_copy_hook": {
                            "status": "idle",
                            "reason": "",
                            "fix": "",
                            "fallbacks": 2,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        dir_rep = fetch_attach_status(status_url=None, attach_dir=adir)
        assert dir_rep["hooks"]["cross_session_copy_hook"]["status"] == "on"
        assert dir_rep["hooks"]["cross_session_copy_hook"]["fallbacks"] == 3
        assert dir_rep["hooks"]["expert_budget_hook"]["status"] == "off"
        assert dir_rep["summary"]["on"] == 1 and dir_rep["summary"]["off"] == 1
        assert dir_rep["summary"]["total_fallbacks"] == 3
        assert "cross_session_copy_hook" in format_attach_table(dir_rep)

        # 3. Test live HTTP GET /v1/spark/status path
        payload = {
            "schema_version": 1,
            "version": "v0.6.2",
            "pid": 2001,
            "hooks": {
                "lm_head_fp8_hook": {"status": "on", "reason": "mxfp8", "fix": "", "fallbacks": 0},
                "expert_budget_hook": {"status": "idle", "reason": "armed=0", "fix": "", "fallbacks": 0},
            },
            "processes": [{"pid": 2001, "role": "apiserver"}],
        }

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/spark/status":
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        srv = _MockStatusServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            http_rep = fetch_attach_status(
                status_url=f"http://127.0.0.1:{port}/v1/spark/status",
                attach_dir=adir,
            )
            assert http_rep["source"].startswith("http:"), http_rep
            assert http_rep["hooks"]["lm_head_fp8_hook"]["status"] == "on"
            assert http_rep["summary"]["idle"] == 1
        finally:
            srv.shutdown()
            srv.server_close()

    print("spark_probe.py --offline-self-test PASS")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-GPU static pre-flight probe and runtime attach ledger reader."
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of scripts/).",
    )
    p.add_argument(
        "--so-dir",
        action="append",
        default=[],
        help="Additional directory to search for compiled .so libraries (repeatable).",
    )
    p.add_argument(
        "--python-root",
        action="append",
        default=[],
        help="Additional Python site-packages directory for static AST signature checks.",
    )
    p.add_argument(
        "--attach",
        action="store_true",
        help="Read runtime hook attach status (GET /v1/spark/status with SPARK_ATTACH_DIR fallback).",
    )
    p.add_argument(
        "--status-url",
        default="",
        help="Override GET /v1/spark/status URL for --attach mode.",
    )
    p.add_argument(
        "--attach-dir",
        default="",
        help="Override SPARK_ATTACH_DIR for --attach fallback.",
    )
    p.add_argument(
        "--api-key",
        default="",
        help="Optional Bearer API key for GET /v1/spark/status.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero unless overall probe status is READY.",
    )
    p.add_argument(
        "--offline-self-test",
        action="store_true",
        help="Run zero-GPU offline self-test and exit.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.offline_self_test:
        return run_offline_self_test()

    if args.attach:
        status_url = args.status_url.strip() or None
        attach_dir = Path(args.attach_dir) if args.attach_dir.strip() else None
        rep = fetch_attach_status(
            status_url=status_url,
            attach_dir=attach_dir,
            api_key=args.api_key,
        )
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(format_attach_table(rep))
        return 0

    rep = run_probe(
        args.repo_root.resolve(),
        so_dirs=[Path(d) for d in args.so_dir],
        python_roots=[Path(d) for d in args.python_root],
    )
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_probe_table(rep))

    if args.strict and rep["overall"] != "ready":
        return 2
    if rep["overall"] == "unavailable":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
