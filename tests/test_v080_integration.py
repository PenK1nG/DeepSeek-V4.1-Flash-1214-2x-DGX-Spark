# SPDX-License-Identifier: Apache-2.0
"""Offline integration tests for Track 4 (v0.7.1 + v0.8.0):

1. All 19 locked ``SPARK_V071_*`` and ``SPARK_V080_*`` feature switches default
   to ``0`` across ``.env.example``, ``start.sh``, and ``docker/Dockerfile.v080``.
2. Strict Dual-Node GB10 UMA Auto-Tier Guard (``uma_tier_guard.py`` & ``start.sh``):
   - Enforces exact real-excursion (2,316 + 64 = 2,380 MiB) thresholds:
     * Baseline (1.20 GiB / 64 MiB -> 1,536 MiB floor): >= 3,916 MiB on BOTH nodes
     * Tier 1.25/128 (+116 MiB -> 2,048 MiB floor):     >= 4,544 MiB on BOTH nodes
     * Tier 1.50/128 (+372 MiB -> 2,048 MiB floor):     >= 4,800 MiB on BOTH nodes
   - Rejects weak 3,620 / 3,880 MiB thresholds, rejects single-node failures even
     when the sibling node has >5,400 MiB, grants ZERO unconditional
     ``APISERVER_MODE=offnode`` exemptions, and forbids negative speculative
     memory credits.
3. Research-only Direct-Load Block-32 MXFP8 Vision Tower + Aligner hook
   (``vision_mxfp8_hook.py``):
   - Pure-stdlib import safety (zero eager ``torch`` / ``numpy`` imports).
   - Default ``SPARK_V080_VISION_MXFP8=0`` leaves ViT/Aligner 100% untouched.
   - ``SPARK_V080_VISION_MXFP8=1`` pre-allocates 1-byte FP8 + packed UE8M0 scales
     at meta/deferred stage BEFORE ``bind_weight_arena`` (saving ~48.4% of
     Vision/Aligner parameter arena up front with zero post-load ``free()``),
     refuses post-arena conversion, preserves TP=1/TP=2 column & row sharding,
     keeps ``0-ULP`` isolation on all ``language_model`` / text modules, protects
     ``_process_image_input`` BF16 patch normalization, and achieves >25 dB SQNR.
4. Build-time ``symtable`` zero-undefined-global-symbol gate across repository
   patch and script Python files + manifest disjointness check.
"""

from __future__ import annotations

import builtins
import json
import math
import os
from pathlib import Path
import re
import subprocess
import symtable
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = REPO_ROOT / "patches"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))

from spark_ds41_trellismx import uma_tier_guard, vision_mxfp8_hook  # noqa: E402

LOCKED_V071_FLAGS: tuple[str, ...] = (
    "SPARK_V071_EAGER_DIAG",
    "SPARK_V071_PREFIX_ROUTER",
    "SPARK_V071_SLRU_EXACT_BUDGET",
    "SPARK_V071_UMA_TIER_GUARD",
    "SPARK_V071_PRIORITY_FAIRNESS",
)

LOCKED_V080_FLAGS: tuple[str, ...] = (
    "SPARK_V080_MHC_PERSIST",
    "SPARK_V080_MHC_DECODE",
    "SPARK_V080_INDEX_STRIP_V2",
    "SPARK_V080_FC2_CS",
    "SPARK_V080_SMLA32",
    "SPARK_V080_SMLA_TAIL",
    "SPARK_V080_SPEC_EWMA",
    "SPARK_V080_COPY_V3",
    "SPARK_V080_RECALL_SLRU",
    "SPARK_V080_KVPEER_V2",
    "SPARK_V080_KV_ZEROCOPY",
    "SPARK_V080_NVME_QOS",
    "SPARK_V080_EXPANDED_KV",
    "SPARK_V080_VISION_MXFP8",
)

ALL_LOCKED_FLAGS: tuple[str, ...] = LOCKED_V071_FLAGS + LOCKED_V080_FLAGS


def _find_undefined_globals_in_file(py_path: Path) -> list[str]:
    builtin_names = set(dir(builtins)) | {
        "__annotations__",
        "__annotate__",
        "__conditional_annotations__",
        "__class__",
        "__classcell__",
        "__classdict__",
        "__doc__",
        "__file__",
        "__firstlineno__",
        "__name__",
        "__package__",
        "__spec__",
        "__static_attributes__",
    }
    src = py_path.read_text(encoding="utf-8")
    if "import *" in src:
        return []
    top = symtable.symtable(src, str(py_path), "exec")
    top_defined = {
        sym.get_name()
        for sym in top.get_symbols()
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace()
    }
    missing: set[str] = set()

    def walk(tbl: symtable.SymbolTable, enclosing_defs: set[str]) -> None:
        local_defs = set(enclosing_defs)
        for sym in tbl.get_symbols():
            if (
                sym.is_assigned()
                or sym.is_imported()
                or sym.is_parameter()
                or sym.is_namespace()
            ):
                local_defs.add(sym.get_name())
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if (
                sym.is_global()
                and sym.is_referenced()
                and not (sym.is_assigned() or sym.is_imported())
            ):
                if (
                    name not in top_defined
                    and name not in local_defs
                    and name not in builtin_names
                ):
                    missing.add(f"{tbl.get_name()}:{name}")
        for child in tbl.get_children():
            next_defs = enclosing_defs if tbl.get_type() == "class" else local_defs
            walk(child, next_defs)

    walk(top, top_defined)
    return sorted(missing)


class TestV071V080FlagDefaults(unittest.TestCase):
    """Verify all 19 v0.7.1 / v0.8.0 switches default to 0 everywhere."""

    def test_all_19_flags_default_zero_in_env_example(self) -> None:
        env_txt = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        for flag in ALL_LOCKED_FLAGS:
            self.assertRegex(
                env_txt,
                rf"(?m)^{re.escape(flag)}=0\s*$",
                f"{flag}=0 missing in .env.example",
            )

    def test_all_19_flags_default_zero_and_forwarded_in_start_sh(self) -> None:
        sh_txt = (REPO_ROOT / "start.sh").read_text(encoding="utf-8")
        for flag in ALL_LOCKED_FLAGS:
            self.assertIn(
                f'{flag}="${{{flag}:-0}}"',
                sh_txt,
                f"{flag} default 0 missing in start.sh",
            )
            self.assertIn(
                f'-e "{flag}=${{{flag}}}"',
                sh_txt,
                f"{flag} Docker -e forwarding missing in start.sh",
            )

    def test_all_19_flags_default_zero_in_dockerfile_v080(self) -> None:
        df_txt = (REPO_ROOT / "docker" / "Dockerfile.v080").read_text(encoding="utf-8")
        self.assertIn("ARG BASE_IMAGE=deepseek-v41-1214-spark:v0.7.0", df_txt)
        for flag in ALL_LOCKED_FLAGS:
            self.assertRegex(
                df_txt,
                rf"\b{re.escape(flag)}=0\b",
                f"{flag}=0 missing in docker/Dockerfile.v080 ENV",
            )


class TestUMATierGuardMathAndStartSh(unittest.TestCase):
    """Verify locked real-excursion UMA Tier Guard math (3916 / 4544 / 4800 MiB)."""

    def test_locked_excursion_constants(self) -> None:
        self.assertEqual(uma_tier_guard.OBSERVED_EXCURSION_MIB, 2316)
        self.assertEqual(uma_tier_guard.CONTINGENCY_MIB, 64)
        self.assertEqual(uma_tier_guard.BASELINE_IDLE_MIN_MIB, 3916)
        self.assertEqual(uma_tier_guard.TIER_125_INCREMENT_MIB, 116)
        self.assertEqual(uma_tier_guard.TIER_125_IDLE_MIN_MIB, 4544)
        self.assertEqual(uma_tier_guard.TIER_150_INCREMENT_MIB, 372)
        self.assertEqual(uma_tier_guard.TIER_150_IDLE_MIN_MIB, 4800)
        self.assertEqual(uma_tier_guard.POST_EXPANSION_EXPANDED_IDLE_MIN_MIB, 4428)

    def test_rejects_weak_3620_3880_and_enforces_both_nodes_independently(self) -> None:
        # Weak 3,620 and 3,880 MiB idle values MUST be rejected even on baseline
        for weak in (3620.0, 3880.0, 3915.9):
            d_head = uma_tier_guard.evaluate_uma_tier(
                requested_tier="baseline",
                head_idle_mib=weak,
                worker_idle_mib=5200.0,
            )
            self.assertFalse(d_head.allowed, f"head={weak} should fail 3916 MiB gate")
            self.assertFalse(d_head.head_pass)
            self.assertTrue(d_head.worker_pass)

            d_worker = uma_tier_guard.evaluate_uma_tier(
                requested_tier="baseline",
                head_idle_mib=5200.0,
                worker_idle_mib=weak,
            )
            self.assertFalse(
                d_worker.allowed, f"worker={weak} should fail 3916 MiB gate"
            )
            self.assertTrue(d_worker.head_pass)
            self.assertFalse(d_worker.worker_pass)

        # Real 2x GB10 colocated observation (head=3921.9, worker=4969.6):
        # passes baseline (3916), rejects 1.25/128 (4544) and 1.50/128 (4800)
        d_base = uma_tier_guard.evaluate_uma_tier(
            requested_tier="baseline",
            head_idle_mib=3921.9,
            worker_idle_mib=4969.6,
        )
        self.assertTrue(d_base.allowed)
        self.assertEqual(d_base.projected_floor_mib, 1536)

        d_125_fail = uma_tier_guard.evaluate_uma_tier(
            requested_tier="1.25",
            head_idle_mib=3921.9,
            worker_idle_mib=4969.6,
        )
        self.assertFalse(d_125_fail.allowed)
        self.assertEqual(d_125_fail.required_idle_mib, 4544)

    def test_no_unconditional_offnode_exemption_and_no_speculative_credits(self) -> None:
        # Even with apiserver_mode="offnode" and head=5490 MiB, a worker with un-reclaimed
        # gnome-shell at 4490 MiB (< 4544 MiB) MUST be rejected for 1.25/128!
        d_offnode_worker_short = uma_tier_guard.evaluate_uma_tier(
            requested_tier="1.25",
            head_idle_mib=5490.0,
            worker_idle_mib=4490.0,
            apiserver_mode="offnode",
        )
        self.assertFalse(d_offnode_worker_short.allowed)
        self.assertTrue(d_offnode_worker_short.head_pass)
        self.assertFalse(d_offnode_worker_short.worker_pass)
        self.assertEqual(d_offnode_worker_short.required_idle_mib, 4544)

        # Once worker reclaims +480 MiB -> 4970 MiB (>= 4800 MiB), BOTH 1.25 and 1.50 pass!
        d_150_ok = uma_tier_guard.evaluate_uma_tier(
            requested_tier="1.50",
            head_idle_mib=5490.0,
            worker_idle_mib=4970.0,
            apiserver_mode="offnode",
        )
        self.assertTrue(d_150_ok.allowed)
        self.assertEqual(d_150_ok.required_idle_mib, 4800)
        self.assertEqual(d_150_ok.target_kv_gib, "1.50")
        self.assertEqual(d_150_ok.target_slru_mib, 128)
        self.assertEqual(d_150_ok.target_admission_floor_mib, 2048)

        # Negative extra_alloc_mib (speculative credit) is strictly forbidden
        with self.assertRaises(ValueError):
            uma_tier_guard.evaluate_uma_tier(
                requested_tier="baseline",
                head_idle_mib=3900.0,
                worker_idle_mib=3900.0,
                extra_alloc_mib=-100,
            )

    def test_optin_extra_allocations_raise_threshold_and_auto_selects_safely(self) -> None:
        # Enabling KVPEER_V2 (+24 MiB) + RECALL_SLRU (+7 MiB) adds +31 MiB -> 4831 MiB for 1.50/128
        d_extra = uma_tier_guard.evaluate_uma_tier(
            requested_tier="1.50",
            head_idle_mib=4815.0,
            worker_idle_mib=4900.0,
            kvpeer_v2_enabled=True,
            recall_slru_enabled=True,
        )
        self.assertFalse(d_extra.allowed)
        self.assertEqual(d_extra.required_idle_mib, 4800 + 24 + 7)

        # Auto tier picks 1.25/128 when min(head, worker) = 4650 is in [4544, 4800)
        d_auto = uma_tier_guard.evaluate_uma_tier(
            requested_tier="auto",
            head_idle_mib=4650.0,
            worker_idle_mib=5100.0,
        )
        self.assertTrue(d_auto.allowed)
        self.assertEqual(d_auto.selected_tier, "1.25/128")
        self.assertEqual(d_auto.target_kv_gib, "1.25")
        self.assertEqual(d_auto.target_slru_mib, 128)
        self.assertEqual(d_auto.target_admission_floor_mib, 2048)

    def test_start_sh_dry_run_enforces_uma_tier_guard_pass_and_fail(self) -> None:
        base_env = os.environ.copy()
        base_env["DRY_RUN"] = "1"
        base_env["ENABLE_VISION"] = "1"

        # 1. Fail-closed when SPARK_V080_EXPANDED_KV=1.50 and worker is at 4700 < 4800 MiB (even under offnode!)
        fail_env = dict(base_env)
        fail_env.update(
            {
                "APISERVER_MODE": "offnode",
                "SPARK_V080_EXPANDED_KV": "1.50",
                "SPARK_UMA_GUARD_HEAD_IDLE_MIB": "5400",
                "SPARK_UMA_GUARD_WORKER_IDLE_MIB": "4700",
            }
        )
        proc_fail = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "doctor"],
            env=fail_env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertNotEqual(proc_fail.returncode, 0)
        self.assertIn("UMA-TIER-GUARD", proc_fail.stderr + proc_fail.stdout)

        # 2. Pass & promote KV_CACHE_GIB=1.50, SLRU=128, SPARK_UMA_ADMISSION_FLOOR_MIB=2048 when both >= 4800 MiB
        pass_env = dict(base_env)
        pass_env.update(
            {
                "APISERVER_MODE": "offnode",
                "SPARK_V080_EXPANDED_KV": "1.50",
                "SPARK_UMA_GUARD_HEAD_IDLE_MIB": "4850",
                "SPARK_UMA_GUARD_WORKER_IDLE_MIB": "4920",
            }
        )
        proc_pass = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "serve"],
            env=pass_env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(
            proc_pass.returncode, 0, proc_pass.stderr + "\n" + proc_pass.stdout
        )
        combined = proc_pass.stdout
        # 1.50 GiB = 1610612736 bytes
        self.assertIn("--kv-cache-memory-bytes 1610612736", combined)
        self.assertIn("SPARK_ENGRAM_SLRU_BUDGET_MIB=128", combined)
        self.assertIn("SPARK_UMA_ADMISSION_FLOOR_MIB=2048", combined)

        # 3. Reject invalid SPARK_V080_EXPANDED_KV value
        bad_env = dict(base_env, SPARK_V080_EXPANDED_KV="99")
        proc_bad = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "doctor"],
            env=bad_env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertNotEqual(proc_bad.returncode, 0)

    def test_p0_12_regressions_auto_latch_fresh_fail_closed_manual_override_and_teardown(
        self,
    ) -> None:
        """[R] P0-12: auto 4530/4520 latching, cold-host & unmeasured rejection, manual override guard, standalone block, and post-boot teardown."""
        import shutil
        import tempfile

        # (a) [R] At head=4530, worker=4520 MiB, pre_expansion 'auto' latches 'baseline' (1.20/64),
        #     post_expansion 'auto' is forbidden, and post_expansion 'baseline' keeps 'baseline'!
        pre_auto = uma_tier_guard.evaluate_uma_tier(
            requested_tier="auto",
            head_idle_mib=4530.0,
            worker_idle_mib=4520.0,
            phase="pre_expansion",
        )
        self.assertTrue(pre_auto.allowed)
        self.assertEqual(pre_auto.selected_tier, "baseline")
        self.assertEqual(pre_auto.target_kv_gib, "1.20")
        self.assertEqual(pre_auto.target_slru_mib, 64)

        with self.assertRaises(ValueError):
            uma_tier_guard.evaluate_uma_tier(
                requested_tier="auto",
                head_idle_mib=4530.0,
                worker_idle_mib=4520.0,
                phase="post_expansion",
            )

        post_latched = uma_tier_guard.evaluate_uma_tier(
            requested_tier=pre_auto.selected_tier,
            head_idle_mib=4530.0,
            worker_idle_mib=4520.0,
            phase="post_expansion",
        )
        self.assertTrue(post_latched.allowed)
        self.assertEqual(post_latched.selected_tier, "baseline")
        self.assertEqual(post_latched.target_kv_gib, "1.20")

        # (b) [R] Unloaded cold-host MemAvailable (~118,000 MiB > 32,768 MiB) MUST fail closed
        cold_host = uma_tier_guard.evaluate_uma_tier(
            requested_tier="1.50",
            head_idle_mib=118200.0,
            worker_idle_mib=118500.0,
            phase="pre_expansion",
        )
        self.assertFalse(cold_host.allowed)
        self.assertIn("outside loaded-engine range", cold_host.reason)

        # (c) [R] Fresh/unmeasured launch with SPARK_V080_EXPANDED_KV=1.25 OR manual KV_CACHE_GIB=1.50
        #     OR manual SPARK_ENGRAM_SLRU_BUDGET_MIB=128 (with ENABLE_VISION=1) MUST fail closed!
        base_env = os.environ.copy()
        base_env.pop("SPARK_UMA_GUARD_HEAD_IDLE_MIB", None)
        base_env.pop("SPARK_UMA_GUARD_WORKER_IDLE_MIB", None)
        base_env["DRY_RUN"] = "1"
        base_env["ENABLE_VISION"] = "1"
        base_env["SPARK_UMA_GUARD_ATTEST_FILE"] = "/nonexistent/uma_attest.json"

        for case_label, extra_vars in (
            ("unmeasured EXPANDED_KV=1.25", {"SPARK_V080_EXPANDED_KV": "1.25"}),
            ("unmeasured EXPANDED_KV=auto", {"SPARK_V080_EXPANDED_KV": "auto"}),
            ("unmeasured manual KV_CACHE_GIB=1.50", {"KV_CACHE_GIB": "1.50"}),
            (
                "unmeasured manual SLRU=128 w/ vision",
                {"SPARK_ENGRAM_SLRU_BUDGET_MIB": "128"},
            ),
            (
                "measured manual KV_CACHE_GIB=1.50 w/ insufficient worker=4700",
                {
                    "KV_CACHE_GIB": "1.50",
                    "SPARK_UMA_GUARD_HEAD_IDLE_MIB": "5200",
                    "SPARK_UMA_GUARD_WORKER_IDLE_MIB": "4700",
                },
            ),
        ):
            env_case = dict(base_env, **extra_vars)
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "start.sh"), "serve"],
                env=env_case,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(
                proc.returncode,
                0,
                f"{case_label} should have failed closed:\n{proc.stdout}\n{proc.stderr}",
            )

        # (d) [R] Standalone start.sh copied without patches/uma_tier_guard.py MUST fail closed on expansion
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            shutil.copy2(REPO_ROOT / "start.sh", td_path / "start.sh")
            standalone_exp = subprocess.run(
                ["bash", str(td_path / "start.sh"), "serve"],
                env=dict(
                    base_env,
                    SPARK_V080_EXPANDED_KV="1.25",
                    SPARK_UMA_GUARD_HEAD_IDLE_MIB="5000",
                    SPARK_UMA_GUARD_WORKER_IDLE_MIB="5000",
                ),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(standalone_exp.returncode, 0)
            self.assertIn("uma_tier_guard.py is missing", standalone_exp.stderr)

        # (e) [R] Post-boot UMA guard failure MUST tear down BOTH Head & Worker containers before exiting nonzero
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "teardown_calls.log"
            script = f"""
set -euo pipefail
SCRIPT_DIR={str(REPO_ROOT)!r}
HEAD_CONTAINER="test-head-c"
WORKER_CONTAINER="test-worker-c"
ENABLE_VISION="1"
APISERVER_MODE="colocated"
KV_CACHE_GIB="1.50"
SPARK_ENGRAM_SLRU_BUDGET_MIB="128"
SPARK_UMA_ADMISSION_FLOOR_MIB="2048"
SPARK_V071_UMA_TIER_GUARD="1"
SPARK_V080_EXPANDED_KV="1.50"
SPARK_V080_KVPEER_V2="0"
SPARK_V080_RECALL_SLRU="0"
SPARK_UMA_GUARD_EXTRA_ALLOC_MIB="0"
LATCHED_UMA_TIER="1.50/128"
DRY_RUN="0"
PID_FILE="{td}/vllm.pid"
touch "$PID_FILE"
warn() {{ printf '[WARN] %s\\n' "$*" >&2; }}
error() {{ printf '[ERROR] %s\\n' "$*" >&2; }}
ok() {{ printf '[OK] %s\\n' "$*"; }}
stop_memguard_local() {{ echo "stop_memguard_local" >> {str(log_path)!r}; }}
stop_memguard_worker() {{ echo "stop_memguard_worker" >> {str(log_path)!r}; }}
cleanup_orphan_shm_local() {{ :; }}
cleanup_orphan_shm_worker() {{ :; }}
cleanup_followers() {{ :; }}
docker() {{
  if [[ "$1" == "inspect" ]]; then
    echo '[{{"Config":{{"Args":["--kv-cache-memory-bytes","1610612736"],"Env":["SPARK_LATCHED_UMA_TIER=1.50/128","SPARK_ENGRAM_SLRU_BUDGET_MIB=128"]}}}}]'
  else
    echo "head_docker $*" >> {str(log_path)!r}
  fi
}}
worker_docker() {{
  if [[ "$1" == "inspect" ]]; then
    echo '[{{"Config":{{"Args":["--kv-cache-memory-bytes","1610612736"],"Env":["SPARK_LATCHED_UMA_TIER=1.50/128","SPARK_ENGRAM_SLRU_BUDGET_MIB=128"]}}}}]'
  else
    echo "worker_docker $*" >> {str(log_path)!r}
  fi
}}
read_node_memavailable_mib() {{
  if [[ "$1" == "head" ]]; then echo "4600.00"; else echo "4100.00"; fi
}}
"""
            # Extract UMA helper functions from start.sh, override read_node_memavailable_mib
            # after sourcing so /proc/meminfo is not read on macOS, and invoke check_uma_tier_guard_post_boot
            sh_src = (REPO_ROOT / "start.sh").read_text(encoding="utf-8")
            marker_start = "# ---- Strict Dual-Node GB10 UMA Auto-Tier Guard"
            marker_end = "# ---- ConnectX-7 RoCE / L3 TCP-Ring probe helper"
            s_idx = sh_src.index(marker_start)
            e_idx = sh_src.index(marker_end)
            mock_mem_override = """
read_node_memavailable_mib() {
  if [[ "$1" == "head" ]]; then echo "4600.00"; else echo "4100.00"; fi
}
"""
            full_bash = (
                script
                + "\n"
                + sh_src[s_idx:e_idx]
                + "\n"
                + mock_mem_override
                + "\ncheck_uma_tier_guard_post_boot\n"
            )
            res_td = subprocess.run(
                ["bash", "-c", full_bash],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(res_td.returncode, 0)
            recorded = log_path.read_text(encoding="utf-8")
            self.assertIn("stop_memguard_local", recorded)
            self.assertIn("stop_memguard_worker", recorded)
            self.assertIn("head_docker rm -f test-head-c", recorded)
            self.assertIn("worker_docker rm -f test-worker-c", recorded)
            self.assertFalse(Path(f"{td}/vllm.pid").exists())

    def test_p0_12_delta_signed_norm_positive_drain_retained_reconfig_and_exit255_rollback(
        self,
    ) -> None:
        """[R] P0-12 delta: signed smaller-active delta (-205 MiB for 1.00 GiB), positive /metrics drain, retained admission across cmd_stop->preflight, and exit-255 rollback."""
        norm_1gib = uma_tier_guard.normalize_running_idle_to_baseline_mib(
            4801.0, active_kv_gib=1.00, active_slru_mib=64, enable_vision=True
        )
        self.assertEqual(norm_1gib, 4596.0)
        res_1gib = uma_tier_guard.evaluate_uma_tier(
            requested_tier="1.50/128",
            head_idle_mib=norm_1gib,
            worker_idle_mib=norm_1gib,
            enable_vision=True,
        )
        self.assertFalse(res_1gib.allowed)
        norm_small_slru = uma_tier_guard.normalize_running_idle_to_baseline_mib(
            4820.0, active_kv_gib=1.20, active_slru_mib=32, enable_vision=True
        )
        self.assertEqual(norm_small_slru, 4788.0)

        sh_src = (REPO_ROOT / "start.sh").read_text(encoding="utf-8")
        marker_start = "# ---- Strict Dual-Node GB10 UMA Auto-Tier Guard"
        marker_end = "# ---- ConnectX-7 RoCE / L3 TCP-Ring probe helper"
        uma_funcs = sh_src[sh_src.index(marker_start) : sh_src.index(marker_end)]

        for bad_curl_body, curl_rc in (
            ("", 22),
            ("", 0),
            ("vllm:num_requests_running 0.0\n", 0),
            ("vllm:num_requests_running 0.0\nvllm:num_requests_waiting 1.0\n", 0),
        ):
            drain_bash = f"""#!/usr/bin/env bash
set -euo pipefail
PORT="8000"
AUTH_CURL=()
error() {{ :; }}
curl() {{
  if (( {curl_rc} != 0 )); then return {curl_rc}; fi
  printf '%s' {bad_curl_body!r}
}}
{uma_funcs}
check_running_pair_drained
"""
            proc_d = subprocess.run(
                ["bash", "-c", drain_bash], capture_output=True, text=True, timeout=10
            )
            self.assertNotEqual(proc_d.returncode, 0)

        good_drain_bash = f"""#!/usr/bin/env bash
set -euo pipefail
PORT="8000"
AUTH_CURL=()
error() {{ :; }}
curl() {{
  printf 'vllm:num_requests_running{{model="ds"}} 0.0\\nvllm:num_requests_waiting{{model="ds"}} 0\\n'
}}
{uma_funcs}
check_running_pair_drained
"""
        proc_gd = subprocess.run(
            ["bash", "-c", good_drain_bash], capture_output=True, text=True, timeout=10
        )
        self.assertEqual(proc_gd.returncode, 0, proc_gd.stderr)

        with tempfile.TemporaryDirectory() as td:
            state_running = Path(td) / "pair_running"
            state_running.write_text("1", encoding="utf-8")
            events_log = Path(td) / "reconfig_events.log"
            reconfig_bash = f"""#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR={str(REPO_ROOT)!r}
HEAD_CONTAINER="test-head-c"
WORKER_CONTAINER="test-worker-c"
PROFILE="ram-3.04bpw"
KV_CACHE_GIB="1.20"
SPARK_ENGRAM_SLRU_BUDGET_MIB="64"
SPARK_UMA_ADMISSION_FLOOR_MIB="1536"
ENABLE_VISION="1"
APISERVER_MODE="inproc"
SPARK_V071_UMA_TIER_GUARD="0"
SPARK_V080_EXPANDED_KV="1.50/128"
SPARK_V080_KVPEER_V2="0"
SPARK_V080_RECALL_SLRU="0"
SPARK_UMA_GUARD_EXTRA_ALLOC_MIB="0"
SPARK_UMA_GUARD_HEAD_IDLE_MIB=""
SPARK_UMA_GUARD_WORKER_IDLE_MIB=""
SPARK_UMA_GUARD_ATTEST_FILE="{td}/nonexistent_attest.json"
SPARK_UMA_RECONFIGURE="0"
LATCHED_UMA_TIER="baseline"
UMA_TIER_RESOLVED="0"
RETAINED_UMA_PRE_HEAD_MIB=""
RETAINED_UMA_PRE_WORKER_MIB=""
LAUNCH_TRANSACTION_ACTIVE="0"
DRY_RUN="0"
PORT="8000"
AUTH_CURL=()
PID_FILE="{td}/vllm.pid"
info() {{ :; }}
warn() {{ :; }}
ok() {{ :; }}
error() {{ printf '[ERROR] %s\\n' "$*" >&2; }}
curl() {{
  printf 'vllm:num_requests_running 0\\nvllm:num_requests_waiting 0\\n'
}}
docker() {{
  if [[ "$1" == "ps" ]]; then
    [[ -f {str(state_running)!r} ]] && echo "test-head-c" || true
  elif [[ "$1" == "inspect" ]]; then
    echo '[{{"Config":{{"Args":["--kv-cache-memory-bytes","1288490188"],"Env":["SPARK_LATCHED_UMA_TIER=baseline","SPARK_ENGRAM_SLRU_BUDGET_MIB=64"]}}}}]'
  fi
}}
worker_docker() {{
  if [[ "$1" == "ps" ]]; then
    [[ -f {str(state_running)!r} ]] && echo "test-worker-c" || true
  elif [[ "$1" == "inspect" ]]; then
    echo '[{{"Config":{{"Args":["--kv-cache-memory-bytes","1288490188"],"Env":["SPARK_LATCHED_UMA_TIER=baseline","SPARK_ENGRAM_SLRU_BUDGET_MIB=64"]}}}}]'
  fi
}}
{uma_funcs}
read_node_memavailable_mib() {{
  [[ -f {str(state_running)!r} ]] || exit 255
  echo "4850.00"
}}
resolve_and_latch_uma_tier
echo "after_first_resolve tier=$LATCHED_UMA_TIER kv=$KV_CACHE_GIB slru=$SPARK_ENGRAM_SLRU_BUDGET_MIB" >> {str(events_log)!r}
rm -f {str(state_running)!r}
echo "stopped_old_pair" >> {str(events_log)!r}
resolve_and_latch_uma_tier
echo "after_preflight_resolve tier=$LATCHED_UMA_TIER kv=$KV_CACHE_GIB slru=$SPARK_ENGRAM_SLRU_BUDGET_MIB" >> {str(events_log)!r}
"""
            res_rcfg = subprocess.run(
                ["bash", "-c", reconfig_bash], capture_output=True, text=True, timeout=15
            )
            self.assertEqual(res_rcfg.returncode, 0, res_rcfg.stderr)
            ev_txt = events_log.read_text(encoding="utf-8")
            self.assertIn("after_first_resolve tier=1.50/128 kv=1.50 slru=128", ev_txt)
            self.assertIn("stopped_old_pair", ev_txt)
            self.assertIn(
                "after_preflight_resolve tier=1.50/128 kv=1.50 slru=128", ev_txt
            )

            td_255_log = Path(td) / "teardown_255.log"
            exit255_bash = f"""#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR={str(REPO_ROOT)!r}
HEAD_CONTAINER="test-head-c"
WORKER_CONTAINER="test-worker-c"
KV_CACHE_GIB="1.50"
SPARK_ENGRAM_SLRU_BUDGET_MIB="128"
SPARK_V071_UMA_TIER_GUARD="1"
LATCHED_UMA_TIER="1.50/128"
LAUNCH_TRANSACTION_ACTIVE="1"
DRY_RUN="0"
PID_FILE="{td}/vllm255.pid"
touch "$PID_FILE"
warn() {{ :; }}
error() {{ :; }}
ok() {{ :; }}
stop_memguard_local() {{ echo "stop_memguard_local" >> {str(td_255_log)!r}; }}
stop_memguard_worker() {{ echo "stop_memguard_worker" >> {str(td_255_log)!r}; }}
cleanup_orphan_shm_local() {{ :; }}
cleanup_orphan_shm_worker() {{ :; }}
cleanup_followers() {{ echo "cleanup_followers" >> {str(td_255_log)!r}; }}
docker() {{
  if [[ "$1" == "inspect" ]]; then
    echo '[{{"Config":{{"Args":["--kv-cache-memory-bytes","1610612736"],"Env":["SPARK_LATCHED_UMA_TIER=1.50/128","SPARK_ENGRAM_SLRU_BUDGET_MIB=128"]}}}}]'
  else
    echo "head_docker $*" >> {str(td_255_log)!r}
  fi
}}
worker_docker() {{
  if [[ "$1" == "inspect" ]]; then
    echo '[{{"Config":{{"Args":["--kv-cache-memory-bytes","1610612736"],"Env":["SPARK_LATCHED_UMA_TIER=1.50/128","SPARK_ENGRAM_SLRU_BUDGET_MIB=128"]}}}}]'
  else
    echo "worker_docker $*" >> {str(td_255_log)!r}
  fi
}}
{uma_funcs}
trap launch_transaction_rollback_on_exit EXIT
read_node_memavailable_mib() {{
  if [[ "$1" == "head" ]]; then echo "4600.00"; else return 255; fi
}}
check_uma_tier_guard_post_boot
"""
            res_255 = subprocess.run(
                ["bash", "-c", exit255_bash], capture_output=True, text=True, timeout=15
            )
            self.assertNotEqual(res_255.returncode, 0)
            rec_255 = td_255_log.read_text(encoding="utf-8")
            self.assertIn("stop_memguard_local", rec_255)
            self.assertIn("stop_memguard_worker", rec_255)
            self.assertIn("head_docker rm -f test-head-c", rec_255)
            self.assertIn("worker_docker rm -f test-worker-c", rec_255)
            self.assertFalse(Path(f"{td}/vllm255.pid").exists())

    def test_p1_15_start_sh_exports_unified_spark_kv_nvme_ring_path(self) -> None:
        """[R] P1-15: start.sh exports SPARK_KV_NVME_RING_PATH=/var/cache/deepseek-kv/kv_ring.bin on both nodes."""
        env = dict(os.environ, DRY_RUN="1")
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "serve"],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertGreaterEqual(
            proc.stdout.count("SPARK_KV_NVME_RING_PATH=/var/cache/deepseek-kv/kv_ring.bin"),
            2,
            "Both worker and head containers must receive SPARK_KV_NVME_RING_PATH",
        )


class TestVisionMXFP8DirectLoadHook(unittest.TestCase):
    """Verify Direct-Load Vision MXFP8 pre-allocation, zero post-load free, and 0-ULP text isolation."""

    def test_pure_stdlib_safety_with_torch_and_numpy_blocked(self) -> None:
        code = (
            "import sys; "
            "sys.modules['torch'] = None; "
            "sys.modules['numpy'] = None; "
            f"sys.path.insert(0, {str(PATCHES_DIR)!r}); "
            "import spark_ds41_trellismx.uma_tier_guard as utg; "
            "import spark_ds41_trellismx.vision_mxfp8_hook as vmh; "
            "assert vmh.VisionMXFP8Config.from_env().enabled is False; "
            "assert vmh.install_vision_mxfp8_hook() is False; "
            "assert utg.BASELINE_IDLE_MIN_MIB == 3916"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_stdlib_mock_torch_pre_arena_alloc_post_arena_reject_and_patch_dtype_guard(self) -> None:
        """Verify pre-arena allocation math, post-arena fail-closed guard, and BF16 patch cast without real torch."""
        import types

        class _FakeDType:
            def __init__(self, name: str, itemsize: int) -> None:
                self.name = name
                self.itemsize = itemsize

            def __repr__(self) -> str:
                return f"torch.{self.name}"

        class _FakeDevice:
            def __init__(self, dev_type: str = "cuda") -> None:
                self.type = dev_type

        class _FakeTensor:
            def __init__(
                self,
                shape: tuple[int, ...],
                dtype: _FakeDType,
                device: _FakeDevice | None = None,
            ) -> None:
                self.shape = tuple(shape)
                self.ndim = len(self.shape)
                self.dtype = dtype
                self.device = device or _FakeDevice("cuda")
                self.is_meta = False
                self.is_cuda = self.device.type == "cuda"
                self.data = self

            def element_size(self) -> int:
                return self.dtype.itemsize

            def fill_(self, _val: int) -> "_FakeTensor":
                return self

            def to(self, dtype: _FakeDType | None = None, **_kw: object) -> "_FakeTensor":
                return _FakeTensor(self.shape, dtype or self.dtype, self.device)

            def __truediv__(self, _other: float) -> "_FakeTensor":
                return self

            def __sub__(self, _other: float) -> "_FakeTensor":
                return self

            def tolist(self) -> list[list[int]]:
                return [[2, 2]]

        class _FakeParameter(_FakeTensor):
            def __init__(self, tensor: _FakeTensor, requires_grad: bool = False) -> None:
                super().__init__(tensor.shape, tensor.dtype, tensor.device)
                self.requires_grad = requires_grad

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = _FakeDType("bfloat16", 2)  # type: ignore[attr-defined]
        fake_torch.float32 = _FakeDType("float32", 4)  # type: ignore[attr-defined]
        fake_torch.float8_e4m3fn = _FakeDType("float8_e4m3fn", 1)  # type: ignore[attr-defined]
        fake_torch.uint8 = _FakeDType("uint8", 1)  # type: ignore[attr-defined]
        fake_torch.int8 = _FakeDType("int8", 1)  # type: ignore[attr-defined]
        fake_torch.empty = lambda shape, dtype=fake_torch.float32, device=None: _FakeTensor(  # type: ignore[attr-defined]
            shape, dtype, device
        )
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Parameter = _FakeParameter  # type: ignore[attr-defined]
        fake_torch.nn = fake_nn  # type: ignore[attr-defined]

        class _FakeStream:
            def synchronize(self) -> None:
                pass

        fake_cuda = types.SimpleNamespace(
            is_current_stream_capturing=lambda: False,
            current_stream=lambda _dev=None: _FakeStream(),
        )
        fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

        saved_torch = sys.modules.get("torch")
        saved_nn = sys.modules.get("torch.nn")
        try:
            sys.modules["torch"] = fake_torch
            sys.modules["torch.nn"] = fake_nn

            class _DeferredLinear:
                def __init__(self, n: int, k: int) -> None:
                    self.weight = _FakeParameter(
                        _FakeTensor((n, k), fake_torch.bfloat16)  # type: ignore[attr-defined]
                    )
                    self.weight._direct_deferred_alloc = True  # type: ignore[attr-defined]
                    self.weight._direct_offload_arena = True  # type: ignore[attr-defined]

            # Aligner w1 [5120, 9216]: 90.00 MiB BF16 -> 46.41 MiB MXFP8 (saves 43.59 MiB)
            al_w1 = _DeferredLinear(5120, 9216)
            meta = vision_mxfp8_hook.prepare_vision_linear_for_direct_mxfp8(
                al_w1, module_path="aligner.w1"
            )
            assert meta is not None
            self.assertEqual(meta.orig_bf16_bytes, 5120 * 9216 * 2)
            self.assertEqual(
                meta.mxfp8_total_bytes,
                5120 * 9216 * 1 + (5120 // 32) * (4 * (9216 // 128)),
            )
            self.assertTrue(getattr(al_w1.weight, "_direct_deferred_alloc", False))
            self.assertTrue(getattr(al_w1.weight_scale, "_direct_deferred_alloc", False))
            self.assertTrue(getattr(al_w1.weight, "_direct_offload_arena", False))
            self.assertTrue(getattr(al_w1.weight_scale, "_direct_offload_arena", False))
            self.assertTrue(getattr(al_w1.quant_method, "uses_meta_device", False))

            # Post-arena _Linear MUST fail closed so permanent arena slices are never abandoned
            backed = _DeferredLinear(1024, 1024)
            backed.weight._direct_arena_backed = True  # type: ignore[attr-defined]
            with self.assertRaises(RuntimeError):
                vision_mxfp8_hook.prepare_vision_linear_for_direct_mxfp8(
                    backed, module_path="vision.blocks.0.attn.wo"
                )

            # _patch_vl_causal_lm_class must preserve bfloat16 patch dtype even when aligner.w1.weight is float8
            seen_patch_dtypes: list[str] = []

            class _FakeVLModel:
                def __init__(self) -> None:
                    self.embed_dtype = fake_torch.bfloat16  # type: ignore[attr-defined]
                    self.vision = object()
                    self.aligner = types.SimpleNamespace(
                        _ds41_vision_mxfp8_active=True, w1=al_w1
                    )
                    self.use_data_parallel = False

                def _encode_images(self, _v: object, _a: object, patches: _FakeTensor, _g: object) -> list[_FakeTensor]:
                    seen_patch_dtypes.append(patches.dtype.name)
                    return [_FakeTensor((1, 5120), fake_torch.bfloat16)]  # type: ignore[attr-defined]

                def _build_image_span(self, emb: _FakeTensor, _types: object) -> _FakeTensor:
                    return emb

                def _process_image_input(self, image_input: object) -> tuple[_FakeTensor, ...]:
                    raise AssertionError("unpatched _process_image_input should not run when mxfp8 active")

            vision_mxfp8_hook._patch_vl_causal_lm_class(_FakeVLModel)
            vl_inst = _FakeVLModel()
            img_in = types.SimpleNamespace(
                patches=_FakeTensor((4, 588), fake_torch.uint8),  # type: ignore[attr-defined]
                vit_grid=_FakeTensor((1, 2), fake_torch.uint8),  # type: ignore[attr-defined]
                llm_grid=types.SimpleNamespace(tolist=lambda: [[1, 1]]),
                types=[0, 1, 2, 3],
            )
            spans = vl_inst._process_image_input(img_in)
            self.assertEqual(len(spans), 1)
            self.assertEqual(seen_patch_dtypes, ["bfloat16"])

            # ---- [R] P1-18 Regressions (without real torch) ----
            # (a) Partial tree eligibility failure MUST abort atomically with 0 mutated parameters!
            good_lin = _DeferredLinear(3072, 1024)
            bad_lin = _DeferredLinear(1024, 588)  # K=588 not divisible by 64
            partial_vit = types.SimpleNamespace(
                tp_size=1,
                blocks=[
                    types.SimpleNamespace(
                        attn=types.SimpleNamespace(
                            wqkv=good_lin, wo=_DeferredLinear(1024, 1024)
                        ),
                        mlp=types.SimpleNamespace(
                            w1=_DeferredLinear(5632, 1024), w2=bad_lin
                        ),
                    )
                ],
            )
            with self.assertRaises(ValueError):
                vision_mxfp8_hook.prepare_vision_module_tree_for_direct_mxfp8(
                    partial_vit, prefix="vision"
                )
            self.assertEqual(good_lin.weight.dtype.name, "bfloat16")
            self.assertFalse(getattr(partial_vit, "_ds41_vision_mxfp8_active", False))

            # (b) TP>1 without callable _reduce_rows MUST fail closed before replacing any parameter!
            tp2_aligner = types.SimpleNamespace(
                tp_size=2,
                w1=_DeferredLinear(2560, 9216),
                w2=_DeferredLinear(5120, 2560),
            )
            with self.assertRaises(RuntimeError):
                vision_mxfp8_hook.prepare_vision_module_tree_for_direct_mxfp8(
                    tp2_aligner, prefix="aligner", reduce_fn=None
                )
            self.assertEqual(tp2_aligner.w1.weight.dtype.name, "bfloat16")

            # (c) CUDA device tensor with unbound TileLang cache MUST fail closed (no FP32 dequant!)
            x_cuda = _FakeTensor((16, 9216), fake_torch.bfloat16, _FakeDevice("cuda"))  # type: ignore[attr-defined]
            x_cuda.is_contiguous = lambda: True  # type: ignore[attr-defined]
            out_cuda = _FakeTensor((16, 5120), fake_torch.bfloat16, _FakeDevice("cuda"))  # type: ignore[attr-defined]
            out_cuda.is_contiguous = lambda: True  # type: ignore[attr-defined]
            with self.assertRaises(RuntimeError):
                vision_mxfp8_hook.vision_mxfp8_project(
                    x_cuda, al_w1, out_cuda, cache=None
                )

            # (d) Flat 1-D arena slice views MUST have exact contiguous (cols, 1) strides even for narrow k < max_k
            class _Strided1DTensor:
                def __init__(self, numel: int, dtype: _FakeDType) -> None:
                    self.numel_val = numel
                    self.dtype = dtype

                def __getitem__(self, sl: slice) -> "_Strided1DTensor":
                    stop = sl.stop if sl.stop is not None else self.numel_val
                    start = sl.start if sl.start is not None else 0
                    return _Strided1DTensor(stop - start, self.dtype)

                def view(self, r: int, c: int) -> object:
                    assert r * c == self.numel_val
                    return types.SimpleNamespace(
                        shape=(r, c),
                        stride=lambda: (c, 1),
                        is_contiguous=lambda: True,
                    )

            fake_torch.zeros = lambda shape, dtype=fake_torch.uint8, device=None: _Strided1DTensor(  # type: ignore[attr-defined]
                shape[0], dtype
            )
            fake_torch.empty = lambda shape, dtype=fake_torch.bfloat16, device=None: _Strided1DTensor(  # type: ignore[attr-defined]
                shape[0], dtype
            )
            cache = vision_mxfp8_hook._VisionMXFP8ExecutionCache(
                device=_FakeDevice("cpu"),
                max_rows=128,
                shapes=[(5120, 9216), (1024, 1024)],
                swiglu_two_inter=5632,
                tl_ops_override={
                    "pdl": object(),
                    "scale_words": lambda k_dim: (k_dim + 127) // 128,
                    "mxfp8_gemm": lambda n_dim, k_dim: (n_dim, k_dim),
                    "mxfp8_gemm_decode": lambda n_dim, k_dim, tm: (n_dim, k_dim, tm),
                },
            )
            narrow_xq = cache.slice_xq(16, 1024)
            narrow_sf = cache.slice_sf(16, 32)
            narrow_out = cache.slice_small_out(16, 1024)
            self.assertEqual(narrow_xq.stride(), (1024, 1))
            self.assertEqual(narrow_sf.stride(), (32, 1))
            self.assertEqual(narrow_out.stride(), (1024, 1))

            # [R] P1-18 delta: injected second-projection allocation failure leaves w1=BF16, w2=BF16, active=False!
            al_ok_w1 = _DeferredLinear(2560, 9216)
            al_fail_w2 = _DeferredLinear(5120, 2560)
            orig_w1_param = al_ok_w1.weight
            orig_w2_param = al_fail_w2.weight
            oom_aligner = types.SimpleNamespace(
                tp_size=1,
                w1=al_ok_w1,
                w2=al_fail_w2,
            )
            empty_calls = 0

            def _oom_on_second_proj_empty(
                shape: tuple[int, ...], dtype: object = None, device: object = None
            ) -> _FakeTensor:
                nonlocal empty_calls
                empty_calls += 1
                if empty_calls == 3:
                    raise RuntimeError("simulated allocation failure on projection 2")
                dt = dtype if dtype is not None else fake_torch.bfloat16  # type: ignore[attr-defined]
                return _FakeTensor(shape, dt)  # type: ignore[arg-type]

            fake_torch.empty = _oom_on_second_proj_empty  # type: ignore[attr-defined]
            with self.assertRaises(RuntimeError):
                vision_mxfp8_hook.prepare_vision_module_tree_for_direct_mxfp8(
                    oom_aligner, prefix="aligner"
                )
            self.assertIs(al_ok_w1.weight, orig_w1_param)
            self.assertIs(al_fail_w2.weight, orig_w2_param)
            self.assertEqual(al_ok_w1.weight.dtype.name, "bfloat16")
            self.assertEqual(al_fail_w2.weight.dtype.name, "bfloat16")
            self.assertFalse(hasattr(al_ok_w1, "weight_scale"))
            self.assertFalse(hasattr(al_ok_w1, "_ds41_vision_mxfp8_meta"))
            self.assertFalse(getattr(oom_aligner, "_ds41_vision_mxfp8_active", False))

            # Mid-commit exception rollback restores already-committed w1 back to exact original BF16
            fake_torch.empty = lambda shape, dtype=fake_torch.bfloat16, device=None: _FakeTensor(shape, dtype)  # type: ignore[attr-defined]
            rb_w1 = _DeferredLinear(2560, 9216)
            rb_w1_orig = rb_w1.weight

            class _PoisonW2(_DeferredLinear):
                def __setattr__(self, name: str, value: object) -> None:
                    if name == "_ds41_vision_mxfp8_meta":
                        raise RuntimeError("simulated mid-commit failure on w2")
                    super().__setattr__(name, value)

            rb_w2 = _PoisonW2(5120, 2560)
            rb_w2_orig = rb_w2.weight
            rb_aligner = types.SimpleNamespace(tp_size=1, w1=rb_w1, w2=rb_w2)
            with self.assertRaises(RuntimeError):
                vision_mxfp8_hook.prepare_vision_module_tree_for_direct_mxfp8(
                    rb_aligner, prefix="aligner"
                )
            self.assertIs(rb_w1.weight, rb_w1_orig)
            self.assertIs(rb_w2.weight, rb_w2_orig)
            self.assertFalse(hasattr(rb_w1, "weight_scale"))
            self.assertFalse(hasattr(rb_w1, "_ds41_vision_mxfp8_meta"))
            self.assertFalse(getattr(rb_aligner, "_ds41_vision_mxfp8_active", False))
        finally:
            if saved_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = saved_torch
            if saved_nn is None:
                sys.modules.pop("torch.nn", None)
            else:
                sys.modules["torch.nn"] = saved_nn

    def test_eligibility_strictly_isolates_text_and_patch_embed(self) -> None:
        class _FakeWeight:
            def __init__(self, shape: tuple[int, ...], dtype: str = "torch.bfloat16"):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = dtype

        class _FakeMod:
            def __init__(self, shape: tuple[int, ...]):
                self.weight = _FakeWeight(shape)

        # Eligible ViT / Aligner projections (both TP=1 and TP=2 shapes)
        self.assertTrue(
            vision_mxfp8_hook.is_eligible_vision_linear(
                "vision.blocks.0.attn.wqkv", _FakeMod((3072, 1024))
            )
        )
        self.assertTrue(
            vision_mxfp8_hook.is_eligible_vision_linear(
                "vision.blocks.31.mlp.w2", _FakeMod((1024, 1408))
            )
        )
        self.assertTrue(
            vision_mxfp8_hook.is_eligible_vision_linear(
                "aligner.w1", _FakeMod((5120, 9216))
            )
        )
        # Forbidden: patch_embed (K=588), language_model, lm_head, mtp, norms, routers
        self.assertFalse(
            vision_mxfp8_hook.is_eligible_vision_linear(
                "vision.patch_embed.proj", _FakeMod((1024, 588))
            )
        )
        for text_path in (
            "language_model.model.layers.0.self_attn.wq_b",
            "language_model.lm_head",
            "language_model.model.mtp.0.proj",
            "vision.blocks.0.norm1",
            "language_model.model.embed_tokens",
        ):
            self.assertFalse(
                vision_mxfp8_hook.is_eligible_vision_linear(
                    text_path, _FakeMod((5120, 5120))
                ),
                f"{text_path} must NEVER be eligible for vision MXFP8",
            )

    def test_direct_load_meta_prealloc_tp_sharding_and_sqnr_when_torch_present(self) -> None:
        try:
            import torch
            from torch import nn
        except Exception:
            self.skipTest("torch not installed in this Python interpreter")

        if torch is None:
            self.skipTest("torch blocked in sys.modules")

        torch.manual_seed(42)

        class _MockVisionLinear(nn.Module):
            def __init__(
                self,
                in_f: int,
                out_f: int,
                *,
                bias: bool = True,
                tp_size: int = 1,
                tp_rank: int = 0,
                shard_dim: int | None = None,
                parts: int = 1,
                full_features: int | None = None,
            ) -> None:
                super().__init__()
                self.tp_size = tp_size
                self.tp_rank = tp_rank
                self.shard_dim = shard_dim
                self.parts = parts
                self.full_features = full_features
                self.weight = nn.Parameter(
                    torch.empty((out_f, in_f), dtype=torch.bfloat16),
                    requires_grad=False,
                )
                self.weight._direct_deferred_alloc = True  # type: ignore[attr-defined]
                self.bias = (
                    nn.Parameter(
                        torch.zeros((out_f,), dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    if bias
                    else None
                )

        # 1. Pre-arena conversion succeeds, preserves _direct_deferred_alloc, and cuts arena bytes by ~48.4%
        lin = _MockVisionLinear(256, 384, tp_size=2, tp_rank=1, shard_dim=0, parts=3, full_features=256)
        meta = vision_mxfp8_hook.prepare_vision_linear_for_direct_mxfp8(
            lin, module_path="vision.blocks.0.attn.wqkv"
        )
        assert meta is not None
        self.assertTrue(getattr(lin.weight, "_direct_deferred_alloc", False))
        self.assertTrue(getattr(lin.weight_scale, "_direct_deferred_alloc", False))
        self.assertTrue(getattr(lin.quant_method, "uses_meta_device", False))
        self.assertGreater(meta.saved_bytes, int(0.45 * meta.orig_bf16_bytes))

        # 2. Post-arena conversion MUST fail closed (never post-load free() an arena slice!)
        lin_post = _MockVisionLinear(256, 256)
        lin_post.weight._direct_arena_backed = True  # type: ignore[attr-defined]
        with self.assertRaises(RuntimeError):
            vision_mxfp8_hook.prepare_vision_linear_for_direct_mxfp8(
                lin_post, module_path="vision.blocks.0.attn.wo"
            )

        # 3. Streamed checkpoint weight_loader quantizes TP=2 shard on-the-fly with >26 dB SQNR
        full_qkv = (torch.randn(3 * 256, 256, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )
        bias_rank1 = (torch.randn(384, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        assert lin.bias is not None
        lin.bias.data.copy_(bias_rank1)
        lin.weight.weight_loader(lin.weight, full_qkv)  # type: ignore[attr-defined]

        # Expected rank-1 3-part slice (128 valid rows per part out of 256)
        expected_w = torch.zeros((384, 256), dtype=torch.bfloat16)
        for p in range(3):
            expected_w[p * 128 : (p + 1) * 128].copy_(
                full_qkv[p * 256 + 128 : p * 256 + 256]
            )

        x = (torch.randn(20, 256, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        ref_out = (x.float() @ expected_w.float().t() + bias_rank1.float()).to(
            torch.bfloat16
        )
        got_out = torch.empty_like(ref_out)
        vision_mxfp8_hook.vision_mxfp8_project(x, lin, got_out)

        signal_power = float((ref_out.float() ** 2).mean().item())
        noise_power = float(((ref_out.float() - got_out.float()) ** 2).mean().item())
        sqnr_db = 10.0 * math.log10(signal_power / max(noise_power, 1e-12))
        self.assertGreater(sqnr_db, 26.0, f"MXFP8 SQNR too low: {sqnr_db:.2f} dB")


class TestSymtableAndManifestGates(unittest.TestCase):
    """Ensure zero undefined global symbols across all patches/scripts & v0.8.0 manifest/stack parity."""

    def test_all_patches_and_scripts_have_zero_undefined_globals(self) -> None:
        scan_files = sorted(PATCHES_DIR.glob("**/*.py")) + sorted(
            (REPO_ROOT / "scripts").glob("*.py")
        )
        self.assertGreaterEqual(len(scan_files), 40)
        failures: dict[str, list[str]] = {}
        for path in scan_files:
            bad = _find_undefined_globals_in_file(path)
            if bad:
                failures[str(path.relative_to(REPO_ROOT))] = bad
        self.assertEqual(
            failures, {}, f"Undefined globals detected in repo Python files: {failures}"
        )

    def test_v080_merged_manifest_and_stack_version_and_30_hooks(self) -> None:
        from unittest import mock
        from spark_ds41_trellismx import attach_ledger, plugin_hook

        self.assertEqual(attach_ledger.STACK_VERSION, "v0.8.0")
        with mock.patch.dict(os.environ, {"SPARK_ATTACH_DIR": "off"}, clear=False):
            reg = plugin_hook.register_1214_stack()
        self.assertEqual(len(reg), 30, sorted(reg))
        for h in ("v080_copy_v3_hook", "v080_spec_ewma_hook", "vision_mxfp8_hook"):
            self.assertIn(h, reg)
        snap = attach_ledger.build_spark_status_payload()
        self.assertEqual(snap["version"], "v0.8.0")
        for h in ("v080_copy_v3_hook", "v080_spec_ewma_hook", "vision_mxfp8_hook"):
            self.assertEqual(snap["hooks"][h]["status"], "idle")

        m061 = json.loads(
            (REPO_ROOT / "patches/v061_upstream/MANIFEST.json").read_text(encoding="utf-8")
        )
        m070 = json.loads(
            (REPO_ROOT / "patches/v070_upstream/MANIFEST.json").read_text(encoding="utf-8")
        )
        m080 = json.loads(
            (REPO_ROOT / "patches/v080_upstream/MANIFEST.json").read_text(encoding="utf-8")
        )
        mkern = json.loads(
            (REPO_ROOT / "patches/v080_upstream/MANIFEST.kernels.json").read_text(
                encoding="utf-8"
            )
        )
        mspec = json.loads(
            (REPO_ROOT / "patches/v080_upstream/MANIFEST.spec.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(m080["version"], "v0.8.0")
        self.assertEqual(m080["files"], mkern["files"] + mspec["files"])
        self.assertEqual(len(m080["files"]), 3)

        dests_061 = {e["container_dest"]: e["source"] for e in m061["files"]}
        dests_070 = {e["container_dest"]: e["source"] for e in m070["files"]}
        dests_080: dict[str, str] = {}
        for item in m080["files"]:
            src = REPO_ROOT / item["source"]
            dest = item["container_dest"]
            self.assertTrue(src.is_file(), f"v080 MANIFEST missing source {src}")
            self.assertNotIn(dest, dests_080, f"Duplicate dest in v080 MANIFEST: {dest}")
            self.assertEqual(len(item.get("base_v070_sha256", "")), 64)
            self.assertNotIn(dest, dests_061, f"v080 overlaps v061 dest: {dest}")
            if dest in dests_070:
                self.assertEqual(
                    item["source"],
                    dests_070[dest],
                    f"Conflicting v070/v080 source for {dest}",
                )
            dests_080[dest] = item["source"]

        # [R] P1-19 & P0-8 & P1-3 provenance checks on MANIFEST.json and Dockerfile.v080
        digest = m080["base_image_digest"]
        self.assertTrue(digest.startswith("sha256:"))
        self.assertEqual(len(digest), 71, f"Truncated base_image_digest: {digest}")
        pinned_dests = m080["v070_base_dest_sha256"]
        all_dests = set(dests_061) | set(dests_070) | set(dests_080)
        self.assertEqual(set(pinned_dests), all_dests)
        for d_key, sha_val in pinned_dests.items():
            self.assertRegex(sha_val, r"^[0-9a-f]{64}$", d_key)
        for c_key, sha_val in m080["pristine_engram_sha256"].items():
            self.assertRegex(sha_val, r"^[0-9a-f]{64}$", c_key)

        df_txt = (REPO_ROOT / "docker" / "Dockerfile.v080").read_text(encoding="utf-8")
        self.assertIn(digest, df_txt)
        self.assertNotIn("prev_copy", df_txt, "Permissive prev_copy bypass must not exist")
        self.assertNotIn(
            'not mod_name.startswith(("b12x.", "flashinfer."))',
            df_txt,
            "b12x import-origin checks must not be skipped",
        )
        self.assertIn("PLE_SLRU_PACKED_SCALES_V080", df_txt)
        self.assertIn("apply_v080_tilelang_cuda_header_patches", df_txt)
        self.assertIn("verify_v080_tilelang_cuda_header_patches", df_txt)
        self.assertIn("cvt.rn.bf16x2.e2m1x2", df_txt)
        self.assertIn("HOST_VERIFIED_BASE_IMAGE_ID", df_txt)
        self.assertIn("assert host_verified_id == expected_digest", df_txt)

    def test_p0_8_dockerfile_c99_packed_scale_probe_compiles_and_executes(self) -> None:
        """[R] P0-8 delta: extract c_probe verbatim from Dockerfile.v080, compile with cc -std=c99 -Wall -Wextra -Werror against csrc/engram_lru_cache.{h,cpp}, and execute."""
        import re

        df_txt = (REPO_ROOT / "docker" / "Dockerfile.v080").read_text(encoding="utf-8")
        m = re.search(r'c_probe\s*=\s*r"""\n(.*?)\n"""', df_txt, re.S)
        self.assertIsNotNone(m, "c_probe block missing from docker/Dockerfile.v080")
        assert m is not None
        local_hdr = str(REPO_ROOT / "csrc" / "engram_lru_cache.h")
        c_src = m.group(1).replace(
            "/opt/deepseek-v41-1214/csrc/engram_lru_cache.h", local_hdr
        )
        cpp_src = str(REPO_ROOT / "csrc" / "engram_lru_cache.cpp")

        with tempfile.TemporaryDirectory() as td:
            obj_cpp = Path(td) / "engram_lru_cache.o"
            obj_c = Path(td) / "packed_scale_probe.o"
            c_file = Path(td) / "packed_scale_probe.c"
            bin_file = Path(td) / "packed_scale_probe"
            c_file.write_text(c_src + "\n", encoding="utf-8")

            res_cpp = subprocess.run(
                [
                    "c++",
                    "-O2",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                    cpp_src,
                    "-o",
                    str(obj_cpp),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res_cpp.returncode, 0, res_cpp.stderr)

            res_c99 = subprocess.run(
                [
                    "cc",
                    "-O2",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                    str(c_file),
                    "-o",
                    str(obj_c),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res_c99.returncode, 0, res_c99.stderr)

            res_link = subprocess.run(
                ["c++", str(obj_c), str(obj_cpp), "-pthread", "-o", str(bin_file)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res_link.returncode, 0, res_link.stderr)

            res_exec = subprocess.run(
                [str(bin_file)], capture_output=True, text=True, timeout=15
            )
            self.assertEqual(res_exec.returncode, 0, res_exec.stderr)

    def test_p1_19_build_v080_entrypoint_enforces_host_base_image_digest(self) -> None:
        """[R] P1-19 delta: scripts/build_v080.sh & start.sh build-v080 enforce host docker image inspect {{.Id}} == 64-hex manifest digest before invoking docker build."""
        m080 = json.loads(
            (REPO_ROOT / "patches/v080_upstream/MANIFEST.json").read_text(
                encoding="utf-8"
            )
        )
        expected_digest = m080["base_image_digest"]
        build_script = REPO_ROOT / "scripts" / "build_v080.sh"
        self.assertTrue(build_script.is_file())

        with tempfile.TemporaryDirectory() as td:
            bin_dir = Path(td) / "bin"
            bin_dir.mkdir()
            build_calls = Path(td) / "docker_build_calls.log"
            mock_docker = bin_dir / "docker"
            mock_docker.write_text(
                f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
  if [[ "${{MOCK_IMAGE_MISSING:-0}}" == "1" ]]; then
    exit 1
  fi
  printf '%s\\n' "${{MOCK_IMAGE_ID}}"
  exit 0
fi
if [[ "$1" == "build" ]]; then
  printf '%s\\n' "$*" >> {str(build_calls)!r}
  exit 0
fi
exit 1
""",
                encoding="utf-8",
            )
            mock_docker.chmod(0o755)
            base_env = dict(
                os.environ,
                PATH=f"{bin_dir}:{os.environ.get('PATH', '')}",
                DRY_RUN="0",
            )

            env_missing = dict(base_env, MOCK_IMAGE_MISSING="1")
            r_miss = subprocess.run(
                ["bash", str(build_script)],
                env=env_missing,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(r_miss.returncode, 0)
            self.assertFalse(build_calls.exists())

            env_bad = dict(base_env, MOCK_IMAGE_ID="sha256:" + ("0" * 64))
            r_bad = subprocess.run(
                ["bash", str(build_script)],
                env=env_bad,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(r_bad.returncode, 0)
            self.assertFalse(build_calls.exists())

            env_ok = dict(base_env, MOCK_IMAGE_ID=expected_digest)
            r_ok = subprocess.run(
                ["bash", str(build_script)],
                env=env_ok,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertTrue(build_calls.is_file())
            logged = build_calls.read_text(encoding="utf-8")
            self.assertIn(
                f"HOST_VERIFIED_BASE_IMAGE_ID={expected_digest}", logged
            )
            self.assertIn("--pull=false", logged)

            r_start = subprocess.run(
                ["bash", str(REPO_ROOT / "start.sh"), "build-v080"],
                env=dict(os.environ, DRY_RUN="1"),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(r_start.returncode, 0, r_start.stderr)
            self.assertIn(expected_digest, r_start.stdout)

            # [R] #553 P1-19 -> P0: conflicting passthrough --build-arg / -f flags MUST fail closed!
            build_calls.unlink()
            for bad_args in (
                ["--build-arg", "BASE_IMAGE=alternate:tag"],
                ["--build-arg=BASE_IMAGE=alternate:tag"],
                ["--build-arg", "HOST_VERIFIED_BASE_IMAGE_ID=sha256:" + ("a" * 64)],
                ["--build-arg=EXPECTED_BASE_IMAGE_DIGEST=sha256:" + ("b" * 64)],
                ["-f", "/tmp/other.Dockerfile"],
                ["--build-arg"],
            ):
                r_conflict = subprocess.run(
                    ["bash", str(build_script), *bad_args],
                    env=env_ok,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(
                    r_conflict.returncode,
                    0,
                    f"build_v080.sh failed to reject conflicting args {bad_args}",
                )
                self.assertFalse(build_calls.exists())

    def test_p1_19_all_embedded_dockerfile_and_script_python_heredocs_have_zero_undefined_globals(
        self,
    ) -> None:
        """[R] #553 P1-19 -> P0: every embedded Python heredoc in docker/Dockerfile*, start.sh, and scripts/*.sh compiles and passes symtable undefined-global check."""
        heredoc_targets = (
            sorted((REPO_ROOT / "docker").glob("Dockerfile*"))
            + [REPO_ROOT / "start.sh"]
            + sorted((REPO_ROOT / "scripts").glob("*.sh"))
        )
        def _extract_quoted_py_heredocs(txt: str) -> list[tuple[str, str]]:
            lines = txt.splitlines()
            blocks: list[tuple[str, str]] = []
            i = 0
            open_re = re.compile(r"<<'([A-Za-z0-9_]+)'")
            while i < len(lines):
                m = open_re.search(lines[i])
                if m is None:
                    i += 1
                    continue
                tag = m.group(1)
                in_wrun_dq = 'wrun "' in lines[i]
                ctx_start = i
                while ctx_start > 0 and lines[ctx_start - 1].rstrip().endswith("\\"):
                    ctx_start -= 1
                cmd_ctx = " ".join(lines[ctx_start : i + 1])
                is_py = (tag == "PY") or ("python3" in cmd_ctx)
                body: list[str] = []
                i += 1
                while i < len(lines):
                    cur = lines[i]
                    stripped = cur.strip()
                    if stripped == tag or (
                        in_wrun_dq and cur.lstrip().startswith(f'{tag}"')
                    ):
                        break
                    if in_wrun_dq:
                        cur = (
                            cur.replace('\\"', '"')
                            .replace("\\$", "$")
                            .replace("\\\\", "\\")
                        )
                    body.append(cur)
                    i += 1
                body_txt = "\n".join(body) + "\n"
                if is_py:
                    blocks.append((tag, body_txt))
                else:
                    blocks.extend(_extract_quoted_py_heredocs(body_txt))
                i += 1
            return blocks

        builtin_names = set(dir(builtins)) | {
            "__annotations__",
            "__annotate__",
            "__conditional_annotations__",
            "__class__",
            "__classcell__",
            "__classdict__",
            "__doc__",
            "__file__",
            "__firstlineno__",
            "__name__",
            "__package__",
            "__spec__",
            "__static_attributes__",
        }
        checked = 0
        start_sh_checked = 0
        dockerfile_v080_checked = 0
        failures: dict[str, list[str]] = {}
        for target in heredoc_targets:
            if not target.is_file():
                continue
            txt = target.read_text(encoding="utf-8")
            for idx, (tag, code) in enumerate(_extract_quoted_py_heredocs(txt), start=1):
                label = f"{target.relative_to(REPO_ROOT)}#heredoc{idx}({tag})"
                compile(code, label, "exec")
                top = symtable.symtable(code, label, "exec")
                top_defined = {
                    s.get_name()
                    for s in top.get_symbols()
                    if s.is_imported()
                    or s.is_assigned()
                    or s.is_namespace()
                    or s.is_parameter()
                }
                bad: list[str] = []

                def _walk(tbl: symtable.SymbolTable, encl: set[str]) -> None:
                    loc = set(encl)
                    if tbl.get_type() != "class":
                        for sym in tbl.get_symbols():
                            if (
                                sym.is_local()
                                or sym.is_imported()
                                or sym.is_parameter()
                                or sym.is_namespace()
                            ):
                                loc.add(sym.get_name())
                    for sym in tbl.get_symbols():
                        nm = sym.get_name()
                        if (
                            sym.is_global()
                            and sym.is_referenced()
                            and not sym.is_assigned()
                            and not sym.is_imported()
                        ):
                            if (
                                nm not in top_defined
                                and nm not in loc
                                and nm not in builtin_names
                            ):
                                bad.append(f"{tbl.get_name()}:{nm}")
                    for ch in tbl.get_children():
                        _walk(ch, loc)

                _walk(top, top_defined)
                if bad:
                    failures[label] = sorted(set(bad))
                checked += 1
                if target.name == "start.sh":
                    start_sh_checked += 1
                elif target.name == "Dockerfile.v080":
                    dockerfile_v080_checked += 1

        self.assertGreaterEqual(start_sh_checked, 12)
        self.assertGreaterEqual(dockerfile_v080_checked, 5)
        self.assertGreaterEqual(checked, 17)
        self.assertEqual(
            failures,
            {},
            f"Undefined globals in embedded Dockerfile/shell Python heredocs: {failures}",
        )

    def test_p0_12_inspect_running_container_fails_closed_on_exit255_empty_or_missing_kv_slru(
        self,
    ) -> None:
        """[R] #553 P0-12: worker docker inspect exit 255, empty JSON, missing KV/SLRU, or parse errors fail closed instead of assuming 1.20 GiB baseline (4,801 -> 4,596 MiB)."""
        sh_src = (REPO_ROOT / "start.sh").read_text(encoding="utf-8")
        marker_start = "# ---- Strict Dual-Node GB10 UMA Auto-Tier Guard"
        marker_end = "# ---- ConnectX-7 RoCE / L3 TCP-Ring probe helper"
        uma_funcs = sh_src[sh_src.index(marker_start) : sh_src.index(marker_end)]

        bad_cases = [
            ("exit 255", 255, ""),
            ("empty list", 0, "[]"),
            (
                "missing kv arg",
                0,
                '[{"Config":{"Args":[],"Env":["SPARK_ENGRAM_SLRU_BUDGET_MIB=64"]}}]',
            ),
            (
                "missing slru env",
                0,
                '[{"Config":{"Args":["--kv-cache-memory-bytes","1073741824"],"Env":[]}}]',
            ),
            (
                "malformed kv int",
                0,
                '[{"Config":{"Args":["--kv-cache-memory-bytes","notanint"],"Env":["SPARK_ENGRAM_SLRU_BUDGET_MIB=64"]}}]',
            ),
            (
                "slru budget > 4096 when enabled (#558 #2)",
                0,
                '[{"Config":{"Args":["--kv-cache-memory-bytes","1288490189"],"Env":["SPARK_ENGRAM_SLRU=1","SPARK_ENGRAM_SLRU_BUDGET_MIB=5000"]}}]',
            ),
            (
                "slru budget < 32 when enabled (#558 #2)",
                0,
                '[{"Config":{"Args":["--kv-cache-memory-bytes","1288490189"],"Env":["SPARK_ENGRAM_SLRU=1","SPARK_ENGRAM_SLRU_BUDGET_MIB=16"]}}]',
            ),
            (
                "slru budget PEP-515 underscore 1_024 diverges from strtod (#562 #2)",
                0,
                '[{"Config":{"Args":["--kv-cache-memory-bytes","1288490189"],"Env":["SPARK_ENGRAM_SLRU=1","SPARK_ENGRAM_SLRU_BUDGET_MIB=1_024"]}}]',
            ),
            (
                "slru budget leading plus +128 (#562 #2)",
                0,
                '[{"Config":{"Args":["--kv-cache-memory-bytes","1288490189"],"Env":["SPARK_ENGRAM_SLRU=1","SPARK_ENGRAM_SLRU_BUDGET_MIB=+128"]}}]',
            ),
            (
                "kv bytes PEP-515 underscore (#562 #2)",
                0,
                '[{"Config":{"Args":["--kv-cache-memory-bytes","1_288_490_189"],"Env":["SPARK_ENGRAM_SLRU=1","SPARK_ENGRAM_SLRU_BUDGET_MIB=64"]}}]',
            ),
            (
                "slru budget NBSP prefix \\u00a01024 (#566 #2)",
                0,
                '[{"Config":{"Args":["--kv-cache-memory-bytes","1288490189"],"Env":["SPARK_ENGRAM_SLRU=1","SPARK_ENGRAM_SLRU_BUDGET_MIB=\\u00a01024"]}}]',
            ),
            (
                "slru budget ASCII space prefix (#566 #2)",
                0,
                '[{"Config":{"Args":["--kv-cache-memory-bytes","1288490189"],"Env":["SPARK_ENGRAM_SLRU=1","SPARK_ENGRAM_SLRU_BUDGET_MIB= 1024"]}}]',
            ),
        ]
        for label, rc, payload in bad_cases:
            bash_code = f"""#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR={str(REPO_ROOT)!r}
HEAD_CONTAINER="test-head-c"
WORKER_CONTAINER="test-worker-c"
ENABLE_VISION="1"
error() {{ :; }}
worker_docker() {{
  if (( {rc} != 0 )); then return {rc}; fi
  printf '%s' {payload!r}
}}
{uma_funcs}
inspect_running_container_baseline_norm worker 4801.00
"""
            proc = subprocess.run(
                ["bash", "-c", bash_code], capture_output=True, text=True, timeout=10
            )
            self.assertNotEqual(
                proc.returncode,
                0,
                f"inspect_running_container_baseline_norm failed open on {label}: stdout={proc.stdout!r}",
            )

        # Valid 1.00 GiB (1073741824 B) + 64 MiB SLRU inspect reporting 4801.00 MiB normalizes to 4596.00 MiB (< 4800)!
        ok_1gib_payload = '[{"Config":{"Args":["--kv-cache-memory-bytes","1073741824"],"Env":["SPARK_ENGRAM_SLRU_BUDGET_MIB=64"]}}]'
        ok_bash = f"""#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR={str(REPO_ROOT)!r}
HEAD_CONTAINER="test-head-c"
WORKER_CONTAINER="test-worker-c"
ENABLE_VISION="1"
error() {{ :; }}
worker_docker() {{
  printf '%s' {ok_1gib_payload!r}
}}
{uma_funcs}
inspect_running_container_baseline_norm worker 4801.00
"""
        proc_ok = subprocess.run(
            ["bash", "-c", ok_bash], capture_output=True, text=True, timeout=10
        )
        self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
        self.assertEqual(proc_ok.stdout.strip(), "4596.00")

        # [R] #558 #2: SPARK_ENGRAM_SLRU=0 MUST unconditionally override SPARK_ENGRAM_SLRU_BUDGET_MIB=128
        # (`active_slru = 0`, so 4801.00 MiB @ 1.20 GiB KV normalizes to 4737.00 MiB < 4800, NOT 4865.00)!
        slru_off_payload = '[{"Config":{"Args":["--kv-cache-memory-bytes","1288490189"],"Env":["SPARK_ENGRAM_SLRU=0","SPARK_ENGRAM_SLRU_BUDGET_MIB=128"]}}]'
        slru_off_bash = f"""#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR={str(REPO_ROOT)!r}
HEAD_CONTAINER="test-head-c"
WORKER_CONTAINER="test-worker-c"
ENABLE_VISION="1"
error() {{ :; }}
worker_docker() {{
  printf '%s' {slru_off_payload!r}
}}
{uma_funcs}
inspect_running_container_baseline_norm worker 4801.00
"""
        proc_slru_off = subprocess.run(
            ["bash", "-c", slru_off_bash], capture_output=True, text=True, timeout=10
        )
        self.assertEqual(proc_slru_off.returncode, 0, proc_slru_off.stderr)
        self.assertEqual(proc_slru_off.stdout.strip(), "4737.00")

        # [R] #558 #2: start.sh top-level validation rejects SPARK_ENGRAM_SLRU=1 + BUDGET=5000, accepts SLRU=0 + BUDGET=128
        bad_env = dict(
            os.environ,
            DRY_RUN="1",
            SPARK_ENGRAM_SLRU="1",
            SPARK_ENGRAM_SLRU_BUDGET_MIB="5000",
        )
        proc_bad_budget = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "serve"],
            env=bad_env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(proc_bad_budget.returncode, 0)

        # [R] #562 #2: start.sh rejects 1_024 and accepts max native budget 4096 (reconciled start.sh:1024)
        bad_underscore_env = dict(
            os.environ,
            DRY_RUN="1",
            SPARK_ENGRAM_SLRU="1",
            SPARK_ENGRAM_SLRU_BUDGET_MIB="1_024",
        )
        proc_bad_us = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "serve"],
            env=bad_underscore_env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(proc_bad_us.returncode, 0)

        ok_4096_env = dict(
            os.environ,
            DRY_RUN="1",
            SPARK_ENGRAM_SLRU="1",
            SPARK_ENGRAM_SLRU_BUDGET_MIB="4096",
            SPARK_UMA_GUARD_HEAD_IDLE_MIB="9000",
            SPARK_UMA_GUARD_WORKER_IDLE_MIB="9000",
        )
        proc_ok_4096 = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "serve"],
            env=ok_4096_env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_ok_4096.returncode, 0, proc_ok_4096.stderr)

        # [R] #566 #2: Zero-prefixed base-10 budget `0064` succeeds (not octal 52), while `0008` (< 32) rejects cleanly without octal error!
        ok_0064_env = dict(
            os.environ,
            DRY_RUN="1",
            SPARK_ENGRAM_SLRU="1",
            SPARK_ENGRAM_SLRU_BUDGET_MIB="0064",
        )
        proc_0064 = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "serve"],
            env=ok_0064_env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_0064.returncode, 0, proc_0064.stderr)

        bad_0008_env = dict(
            os.environ,
            DRY_RUN="1",
            SPARK_ENGRAM_SLRU="1",
            SPARK_ENGRAM_SLRU_BUDGET_MIB="0008",
        )
        proc_0008 = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "serve"],
            env=bad_0008_env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(proc_0008.returncode, 0)
        self.assertNotIn("value too great for base", proc_0008.stderr)

        off_env = dict(
            os.environ,
            DRY_RUN="1",
            SPARK_ENGRAM_SLRU="0",
            SPARK_ENGRAM_SLRU_BUDGET_MIB="128",
        )
        proc_off_ok = subprocess.run(
            ["bash", str(REPO_ROOT / "start.sh"), "serve"],
            env=off_env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_off_ok.returncode, 0, proc_off_ok.stderr)


if __name__ == "__main__":
    unittest.main()
