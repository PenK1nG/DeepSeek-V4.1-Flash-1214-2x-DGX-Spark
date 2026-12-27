#!/usr/bin/env python3
"""CPU-only offline unit tests for repository tooling, evals, benchmark harness,
and .env.example configuration invariants (no GPU / SSH / internet required)."""

from __future__ import annotations

import hashlib
import io
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "evals"))

import benchmark_1214  # noqa: E402
import eval_1214  # noqa: E402
import eval_realworld_scenarios  # noqa: E402
import expert_budget_autoshed  # noqa: E402
import prefix_router  # noqa: E402
import ring_download  # noqa: E402
import spark_probe  # noqa: E402
import spark_tune  # noqa: E402
import step_breakdown  # noqa: E402


class _MockOriginServer:
    """Loopback HTTP file server supporting Range 206 requests for ring_download tests."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                rel = self.path.lstrip("/")
                if rel not in files:
                    self.send_response(404)
                    self.end_headers()
                    return
                blob = files[rel]
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start_s, end_s = rng[6:].split("-", 1)
                    start = int(start_s)
                    end = int(end_s) if end_s else len(blob) - 1
                    chunk = blob[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class RingDownloaderTests(unittest.TestCase):
    def test_manifest_normalization_modelscope_and_hf(self) -> None:
        ms = [
            {"Type": "tree", "Path": "encoding", "Size": 0, "Sha256": ""},
            {"Type": "blob", "Path": "config.json", "Size": 42, "Sha256": "ABCD"},
        ]
        norm_ms = ring_download.normalize_manifest_entries(ms)
        self.assertEqual(len(norm_ms), 1)
        self.assertEqual(norm_ms[0], {"path": "config.json", "size": 42, "sha256": "abcd"})

        hf = [
            {"type": "directory", "path": "assets"},
            {
                "type": "file",
                "path": "model-00001.safetensors",
                "size": 100,
                "lfs": {"oid": "deadbeef", "size": 100},
            },
        ]
        norm_hf = ring_download.normalize_manifest_entries(hf)
        self.assertEqual(len(norm_hf), 1)
        self.assertEqual(norm_hf[0]["sha256"], "deadbeef")

    def test_multi_worker_ring_download_verify_and_resume(self) -> None:
        payloads = {
            "config.json": b'{"architectures":["DeepseekV41ForCausalLM"]}\n',
            "nested/empty.txt": b"",
            "shards/model-00001.bin": os.urandom(300_000),
            "shards/model-00002.bin": os.urandom(210_000),
        }
        manifest = [
            {
                "path": path,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            for path, data in payloads.items()
        ]

        origin = _MockOriginServer(payloads)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                target = root / "model"
                state = root / "state"
                coord = ring_download.CoordinatorState(
                    manifest,
                    target,
                    state,
                    chunk_size=65_536,  # 64 KiB chunks -> multiple chunks per shard
                    local_worker="worker-0",
                    small_file_threshold=1024,
                )
                srv = ring_download.create_coordinator_server(coord, bind="127.0.0.1", port=0)
                srv_port = srv.server_address[1]
                srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
                srv_thread.start()
                try:
                    coord_url = f"http://127.0.0.1:{srv_port}"
                    resolver = ring_download.make_url_resolver(
                        "direct-http", "test/repo", "main", endpoint=origin.url
                    )
                    headers = {"User-Agent": "test"}

                    t1 = threading.Thread(
                        target=ring_download.run_worker_loop,
                        kwargs={
                            "server_url": coord_url,
                            "worker_name": "worker-0",
                            "url_resolver": resolver,
                            "headers_base": headers,
                            "slots": 2,
                            "sub_conns": 2,
                            "subrange_size": 16_384,
                            "idle_poll_s": 0.05,
                        },
                    )
                    t2 = threading.Thread(
                        target=ring_download.run_worker_loop,
                        kwargs={
                            "server_url": coord_url,
                            "worker_name": "worker-1",
                            "url_resolver": resolver,
                            "headers_base": headers,
                            "slots": 2,
                            "sub_conns": 2,
                            "subrange_size": 16_384,
                            "idle_poll_s": 0.05,
                        },
                    )
                    t1.start()
                    t2.start()
                    t1.join(timeout=20)
                    t2.join(timeout=20)
                    self.assertFalse(t1.is_alive())
                    self.assertFalse(t2.is_alive())

                    # Wait briefly for background verifier queue
                    deadline = time.time() + 5.0
                    while not coord.get_status()["complete"] and time.time() < deadline:
                        time.sleep(0.05)

                    st = coord.get_status()
                    self.assertTrue(st["complete"])
                    self.assertEqual(st["verified_files"], len(payloads))
                    self.assertEqual(st["failed_verifications"], {})

                    ok, errs = ring_download.verify_directory(manifest, target)
                    self.assertTrue(ok, f"verify_directory failed: {errs}")

                    # No leftover .part files
                    self.assertEqual(list(target.rglob("*.part")), [])

                    # Restart coordinator on same state_dir -> resumes cleanly at 100%
                    coord2 = ring_download.CoordinatorState(
                        manifest, target, state, chunk_size=65_536, start_background_threads=False
                    )
                    self.assertTrue(coord2.get_status()["complete"])
                    coord2.close()
                finally:
                    srv.shutdown()
                    srv.server_close()
                    coord.close()
        finally:
            origin.close()

    def test_bad_chunk_sha_and_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(ValueError):
                ring_download.CoordinatorState(
                    [{"path": "../escape.bin", "size": 4, "sha256": ""}],
                    root / "model",
                    root / "state",
                    start_background_threads=False,
                )

            coord = ring_download.CoordinatorState(
                [{"path": "ok.bin", "size": 4, "sha256": hashlib.sha256(b"abcd").hexdigest()}],
                root / "model",
                root / "state",
                chunk_size=4,
                start_background_threads=False,
            )
            ok, msg = coord.commit_chunk_stream(0, "w0", io.BytesIO(b"abcd"), 4, "0" * 64)
            self.assertFalse(ok)
            self.assertIn("sha256 mismatch", msg)
            coord.close()

            # verify_directory must also reject path-traversal entries
            ok_v, errs_v = ring_download.verify_directory(
                [{"path": "../escape.bin", "size": 4, "sha256": ""}],
                root / "model",
            )
            self.assertFalse(ok_v)
            self.assertTrue(any("UNSAFE PATH" in e for e in errs_v))


class BenchmarkHarnessTests(unittest.TestCase):
    def test_baseline_and_extended_cases(self) -> None:
        base_cases = benchmark_1214.select_cases("baseline")
        self.assertEqual(len(base_cases), 11)
        for c in base_cases:
            self.assertIn(c.name, benchmark_1214.BASELINE_1017)

        full_cases = benchmark_1214.select_cases("full")
        names = {c.name for c in full_cases}
        self.assertIn("c64_in2048_out256_nothink", names)
        self.assertIn("c128_in2048_out256_nothink", names)
        self.assertIn("c16_apc_in8192_delta256_out256", names)
        self.assertIn("c32_apc_in8192_delta256_out256", names)

    def test_salted_prose_uniqueness_and_markdown_table(self) -> None:
        a = benchmark_1214.make_salted_prose(512, "salt-a")
        b = benchmark_1214.make_salted_prose(512, "salt-b")
        self.assertNotEqual(a, b)
        self.assertEqual(benchmark_1214.run_offline_self_test(), 0)


class EvalSuiteTests(unittest.TestCase):
    def test_offline_self_test_and_gotcha_guards(self) -> None:
        self.assertEqual(eval_1214.run_offline_self_test(), 0)

        # Verify every required #16 Gotcha #2 literal string is tracked
        for literal in ("<think>", "</think>", "<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "｜DSML｜", "<｜deepseek_image｜>"):
            self.assertIn(literal, eval_1214.CONTROL_TOKEN_IDS)

        # Verify token-0 exclamation loop detection
        bad_loop = {
            "finish_reason": "tool_calls",
            "message": {"content": "!!!!!!!!!!!!!!!!!!!!", "tool_calls": []},
        }
        ok, detail = eval_1214.validate_tool_call_response(bad_loop, min_calls=1)
        self.assertFalse(ok)
        self.assertIn("token-0", detail)


class RealWorldScenarioTests(unittest.TestCase):
    def test_offline_self_test_all_4_scenarios(self) -> None:
        self.assertEqual(eval_realworld_scenarios.run_offline_self_test(), 0)

    def test_dry_run_and_corpus_depth_ordering(self) -> None:
        self.assertEqual(
            eval_realworld_scenarios.main(["--dry-run", "--scenarios", "all", "--salt", "unit01"]),
            0,
        )
        corpus, meta = eval_realworld_scenarios.build_long_codebase_corpus(4096, "unit01")
        positions = meta["planted_positions"]
        self.assertLess(
            positions["ALPHA_QUORUM_TIMEOUT_MS"],
            positions["COBALT_RING_EPOCH_CAP"],
        )
        self.assertLess(
            positions["COBALT_RING_EPOCH_CAP"],
            positions["QUARTZ_SNAPSHOT_STRIDE"],
        )
        for fact in eval_realworld_scenarios.LONGDOC_FACTS:
            self.assertIn(fact.file_path, corpus)
            self.assertIn(fact.tag, corpus)
            self.assertIn(str(fact.value), corpus)

    def test_validators_reject_regressions_and_unsafe_code(self) -> None:
        # Reject unsafe import in coding patch
        ok_unsafe, _ = eval_realworld_scenarios.check_safe_python_ast("import subprocess\nsubprocess.run(['ls'])")
        self.assertFalse(ok_unsafe)

        # Allow realistic test imports (token_bucket, pytest, concurrent.futures) in Turn 3 AST-only check
        ok_t3, detail_t3 = eval_realworld_scenarios.validate_coding_turn3_regression(
            "```python\n"
            "from concurrent.futures import ThreadPoolExecutor\n"
            "import pytest\n"
            "from token_bucket import TokenBucket\n\n"
            "def test_concurrent_consume():\n"
            "    b = TokenBucket(10.0, 0.0)\n"
            "    with ThreadPoolExecutor(max_workers=4) as ex:\n"
            "        res = list(ex.map(lambda _: b.consume(1.0), range(20)))\n"
            "    assert sum(res) == 10\n"
            "```\n"
        )
        self.assertTrue(ok_t3, f"Turn 3 regression test unexpectedly rejected: {detail_t3}")

        # Reject raw DSML leak in Turn 1 tool call
        ok_leak, detail_leak, _ = eval_realworld_scenarios.validate_coding_turn1_tools(
            {"content": '<｜DSML｜ invoke name="read_file"></｜DSML｜ invoke>', "tool_calls": []}
        )
        self.assertFalse(ok_leak)
        self.assertIn("DSML", detail_leak)

        # Reject wrong math answer
        ok_math, _ = eval_realworld_scenarios._verify_math_answer("FINAL_ANSWER: 67", 68)
        self.assertFalse(ok_math)
        ok_math_good, _ = eval_realworld_scenarios._verify_math_answer("FINAL_ANSWER: 68", 68)
        self.assertTrue(ok_math_good)

        # Reject missing Chinese section in bilingual synthesis
        ok_bi, _, _ = eval_realworld_scenarios.validate_reasoning_bilingual(
            "445.0 MB takes 44.5 ms over PCIe Gen5 NVMe in English only without any Chinese text.",
            "thinking...",
        )
        self.assertFalse(ok_bi)

        # Verify percentile & c=10 aggregator math
        self.assertEqual(eval_realworld_scenarios.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50), 3.0)
        self.assertAlmostEqual(eval_realworld_scenarios.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95), 4.8)

        # Verify /v1/kv/prewarm gracefully handles 404 on engines without prewarm endpoint
        origin = _MockOriginServer({})
        try:
            pw = eval_realworld_scenarios.call_kv_prewarm(
                origin.url, "DeepSeek-V4.1-Flash-1214", [{"role": "user", "content": "hi"}]
            )
            self.assertFalse(pw["supported"])
            self.assertTrue(pw["ok"])
            self.assertIn(pw["status"], (404, 405, 501))
        finally:
            origin.close()

    def test_vision_helpers_and_opt_in_flag(self) -> None:
        # Synthetic stdlib PNG begins with PNG signature and decodes cleanly
        png = eval_realworld_scenarios.make_solid_png_bytes(16, 16, (235, 30, 30))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))

        # Ordered color validator catches reversed order and passes exact order
        ok_good, _ = eval_realworld_scenarios.validate_ordered_colors(
            "Frame 1: red, Frame 2: blue, Frame 3: green", ["red", "blue", "green"]
        )
        self.assertTrue(ok_good)
        ok_bad, _ = eval_realworld_scenarios.validate_ordered_colors(
            "Frame 1: green, Frame 2: blue, Frame 3: red", ["red", "blue", "green"]
        )
        self.assertFalse(ok_bad)

        # PyAV video synthesizer returns valid frame URLs (with or without av installed)
        vid = eval_realworld_scenarios.encode_and_decode_color_mp4_pyav(
            [(235, 30, 30), (30, 80, 235), (30, 210, 45)], width=32, height=32, fps=1
        )
        self.assertEqual(len(vid["decoded_frame_urls"]), 3)
        self.assertTrue(all(u.startswith("data:image/png;base64,") for u in vid["decoded_frame_urls"]))

        # --vision dry-run appends vision cleanly; default --scenarios all omits it
        self.assertEqual(eval_realworld_scenarios.main(["--dry-run", "--vision", "--salt", "vis01"]), 0)


class EnvTemplateTests(unittest.TestCase):
    def test_required_custom_levers_present(self) -> None:
        text = (ROOT / ".env.example").read_text(encoding="utf-8")
        required_keys = [
            "PROFILE=ram-3.04bpw",
            "DOCKER_MEMORY_LIMIT=112g",
            "DOCKER_LOG_MAX_SIZE=100m",
            "DOCKER_LOG_MAX_FILE=3",
            "MEMGUARD_ENABLE=1",
            "MEMGUARD_MIN_AVAIL_MIB=1536",
            "MEMGUARD_POLL_SEC=0.25",
            "TRANSPORT_MODE=roce",
            "NCCL_SOCKET_NTHREADS=1",
            "NCCL_NSOCKS_PERTHREAD=2",
            "NCCL_BUFFSIZE=",
            "SPARK_TRELLISMX_MTP=auto",
            "SERVED_MODEL_NAME=DeepSeek-V4.1-Flash-1214",
            "SERVED_MODEL_ALIASES=DeepSeek-V4.1-Flash-1214,DeepSeek-V4.1-Flash-1017,DeepSeek-V4.1-Flash-TF,deepseek-v4.1-flash,deepseek-v4.1-flash-1017,deepseek-flash",
            "TRELLISMX_DIR=",
            "QUANTIZE_INCLUDE_MTP=",
            "VLLM_DS41_EXPERT_SLOTS=",
            "VLLM_USE_BREAKABLE_CUDAGRAPH=",
            "VLLM_DS41_PACKED_BF16_LM_HEAD=0",
            "SPARK_DS41F_ENGRAM_PACKED_DIR=",
            "VLLM_CUDA_PREALLOC_POOL_MIB=0",
            "MAX_CUDAGRAPH_CAPTURE_SIZE=60",
            "CUDAGRAPH_CAPTURE_SIZES=1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,60",
            "PREFILL_LAYER_SEGMENTS_MIN_TOKENS=2048",
            "MAX_MODEL_LEN=524288",
            "MAX_NUM_SEQS=10",
            "MAX_NUM_BATCHED_TOKENS=8320",
            "LONG_PREFILL_TOKEN_THRESHOLD=8192",
            "KV_CACHE_GIB=1.20",
            "SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1",
            "ENABLE_V05_ADDITIONAL_CONFIG=1",
            "ENABLE_DIRECT_MESH=1",
            "SPARKNET_ROCE_DIRECT_MESH_MB=320",
            "SPARK_WORKSPACE_FLOOR_MIB=64",
            "SPARK_TRELLISMX_AB_FFN=1",
            "KV_NVME_SPEC_NAME=TrellisMXNVMeOffloadingSpec",
            "DOCKER_IPC_MODE=private",
            "DOCKER_SHM_SIZE=2g",
            "MAX_PARALLEL_PREFILLS=1",
            "ENABLE_VISION=0",
            "APISERVER_MODE=colocated",
            "APISERVER_MEMORY_LIMIT=8g",
            "ADAPTIVE_VERIFICATION_ROW_COST=0.08",
            "COPY_DRAFTS_MAX_DRAFTS=31",
            "B12X_P8_UNIFORM_GEN2=1",
            "B12X_P8_FC1_PREFILL_CTAS_PER_SM=1",
            "B12X_P8_SELECT_TILE_M32_MAX=256",
            "SPARK_LM_HEAD_FP8=0",
            "SPARK_ENGRAM_SLRU=1",
            "SPARK_ENGRAM_SLRU_BUDGET_MIB=128",
            "SPARK_TRELLISMX_OVERLAP_SHARED=1",
            "SPARK_TRELLISMX_FUSED_SP_DEQUANT=1",
            "SPARK_DSPARK_CHAINED=0",
            "SPARK_CROSS_SESSION_COPY=0",
            "SPARK_CROSS_SESSION_QHASH=1",
            "SPARK_CROSS_SESSION_NONGREEDY=1",
            "SPARK_CROSS_SESSION_COPY_DIR=",
            "SPARK_EXPERT_BUDGET=0",
            "SPARK_EXPERT_BUDGET_P=0.95",
            "SPARK_EXPERT_BUDGET_KCAP=0",
            "SPARK_EXPERT_BUDGET_MAX_M=512",
            "SPARK_EXPERT_BUDGET_CTRL=",
            "SPARK_ATTACH_DIR=",
            "SPARK_ATTACH_REPORT_URL=",
            "SPARK_STATUS_API_KEY=",
            "SPARK_EXPERT_BUDGET_AUTOSHED=0",
            "AUTOSHED_POLL_S=1.0",
            "AUTOSHED_ARM_RUNNING=6",
            "AUTOSHED_ARM_WAITING=1",
            "AUTOSHED_TIER2_RUNNING=8",
            "AUTOSHED_TIER2_WAITING=3",
            "AUTOSHED_ARM_HOLD_S=3.0",
            "AUTOSHED_DISARM_RUNNING=4",
            "AUTOSHED_DISARM_HOLD_S=10.0",
            "AUTOSHED_CTRL_PATHS=",
            "OMP_NUM_THREADS=1",
            "OMP_WAIT_POLICY=PASSIVE",
            "GOMP_SPINCOUNT=0",
            "SPARK_MIXED_PREFILL_HIGH_C=3",
            "SPARK_MIXED_PREFILL_CHUNK_HIGH_C=2048",
            "SPARK_COPY_FIRST_PARTIAL=0",
            "SPARK_COPY_DRAFTER_DUAL_WINDOW=0",
            "SPARK_SCHEDULER_POLICY=priority",
            "SPARK_PRIORITY_AGING_S=30",
            "SPARK_UMA_ADMISSION_FLOOR_MIB=1536",
            "SPARK_KV_PEER_PROBE_DEADLINE_MS=150",
            "SPARK_V070_L2_ONCE=0",
            "SPARK_V070_L2_PERSIST_MB=12",
            "SPARK_V070_PREFILL_POOL=0",
            "SPARK_V070_COPY_ELISION=0",
            "SPARK_V070_RP2_HIST=0",
            "SPARK_V070_RESERVE_SMS=0",
            "SPARK_V070_OUTPUT_SLICE=0",
            "SPARK_V070_ADAPTIVE_TAU=0",
            "SPARK_V070_C1_DINKELBACH_RC_SCALE=2.75",
            "SPARK_V070_ROW_PRICE=0",
            "SPARK_V070_ROW_PRICE_BONUS=0.24",
            "SPARK_V070_MTP_FRM=0",
            "SPARK_V070_MTP_FRM_CACHEABLE=0",
            "SPARK_V070_ENGRAM_RIGHTSIZE=0",
            "SPARK_V070_ENGRAM_PAR_QD=0",
            "SPARK_V070_INDEX_STRIP=0",
            "SPARK_V070_FC2_STRIP=0",
            "SPARK_V070_WQA_MESH=0",
            "SPARK_V070_COPY_524K=0",
            "SPARK_V070_KVPEER_STREAM=0",
            "KV_NVME_ENABLE=",
            "KV_NVME_CAPACITY_GIB=64",
            "KV_NVME_QUEUE_DEPTH=16",
            "KV_NVME_VERIFY_CRC=1",
            "SPARK_REPLICA_ID=",
            "SPARK_KV_SHARED_DIR=",
            "SPARK_KV_PEER_URLS=",
            "ROUTER_BACKENDS=",
            "ROUTER_PORT=8080",
            "ROUTER_MAX_INFLIGHT_SKEW=2",
            "SPARK_TRELLISMX_CSF_INLINE_SCALES=auto",
            "SPARK_TRELLISMX_GROUPED_TILE_M=0",
            "SPARK_TRELLISMX_PREFILL_CHUNK=0",
            "SPARK_TRELLISMX_RP2_DIRECT_MAX_TOKENS=16",
            "SPARK_TRELLISMX_MAC_OVERRIDE=",
            "ENABLE_1214_ENCODING_PATCH=1",
            "VLLM_DSV41_STRUCTURAL_DSML=1",
            "ENC_PIN_RATIO=",
            "ENABLE_E8M0_LUT2=",
            "ENABLE_TWO_WAVE_MOE=",
            "ENABLE_L1_STREAM_RING=",
            "DSPARK_MODE=",
            "SPARKNET_ROCE_TIMEOUT_MS=",
            "NVME_URING_QD=4",
            "CPUSET=0-9,15-19",
            "GPU_LOCK_CLOCK=2450",
            "TORCH_CUDA_ARCH_LIST=12.1a",
            "FLASHINFER_CUDA_ARCH_LIST=12.1a",
            "NCCL_NVLS_ENABLE=0",
            "NCCL_CUMEM_ENABLE=0",
            "USE_HOST_NCCL=0",
        ]
        for key in required_keys:
            self.assertIn(key, text, f"Missing required key {key} in .env.example")


class EngineeringToolingF4Tests(unittest.TestCase):
    def test_spark_probe_and_attach_offline(self) -> None:
        self.assertEqual(spark_probe.run_offline_self_test(), 0)
        rep = spark_probe.run_probe(ROOT)
        self.assertEqual(rep["schema_version"], 1)
        self.assertIn(rep["overall"], ("ready", "partial", "unavailable"))
        names = {c["name"] for c in rep["checks"]}
        by_name = {c["name"]: c for c in rep["checks"]}
        self.assertIn("plugin_hook", names)
        self.assertIn("cross_session_copy_hook", names)
        self.assertIn("expert_budget_hook", names)
        self.assertIn("attach_ledger", names)
        self.assertIn("expert_budget_kernel", names)
        self.assertIn("scheduler_priority_hook", names)
        self.assertIn("copy_drafter_dual_window_hook", names)
        self.assertIn("mtp_carveout", names)
        self.assertIn("v070_spec_hooks", names)
        self.assertIn("v080_online_spec_controller", names)
        self.assertIn("uma_tier_guard", names)
        self.assertIn("vision_mxfp8_hook", names)
        self.assertEqual(by_name["scheduler_priority_hook"]["status"], "ready")
        self.assertEqual(by_name["copy_drafter_dual_window_hook"]["status"], "ready")
        self.assertEqual(by_name["mtp_carveout"]["status"], "ready")
        self.assertEqual(by_name["v070_spec_hooks"]["status"], "ready")
        self.assertEqual(by_name["v080_online_spec_controller"]["status"], "ready")
        self.assertEqual(by_name["uma_tier_guard"]["status"], "ready")
        self.assertEqual(by_name["vision_mxfp8_hook"]["status"], "ready")

    def test_v062_v070_gateways_manifests_and_stack_version(self) -> None:
        import json as _json
        import api_gateway_v062
        import api_gateway_v071
        import kvpeer_v062
        import kvpeer_v070
        import kvpeer_v080

        if str(ROOT / "patches") not in sys.path:
            sys.path.insert(0, str(ROOT / "patches"))
        from spark_ds41_trellismx import attach_ledger

        self.assertEqual(attach_ledger.STACK_VERSION, "v0.8.0")
        self.assertEqual(api_gateway_v062.run_offline_self_test(), 0)
        self.assertEqual(api_gateway_v071.run_offline_self_test(), 0)
        kvpeer_res = kvpeer_v062.run_offline_self_test()
        self.assertEqual(kvpeer_res["status"], "ok")
        kvpeer070_res = kvpeer_v070.run_offline_self_test()
        self.assertEqual(kvpeer070_res["status"], "ok")
        kvpeer080_res = kvpeer_v080.run_offline_self_test()
        self.assertEqual(kvpeer080_res["status"], "ok")

        m061 = _json.loads((ROOT / "patches/v061_upstream/MANIFEST.json").read_text(encoding="utf-8"))
        m070 = _json.loads((ROOT / "patches/v070_upstream/MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(m070["version"], "v0.7.0")
        files_070 = m070["files"]
        self.assertEqual(len(files_070), 10)
        dests_061 = {e["container_dest"] for e in m061["files"]}
        dests_070 = {e["container_dest"] for e in files_070}
        self.assertEqual(len(dests_070), 10)
        self.assertTrue(dests_061.isdisjoint(dests_070))
        track_union: list[dict] = []
        for track_name in ("architect", "kernels", "spec"):
            tm = _json.loads(
                (ROOT / f"patches/v070_upstream/MANIFEST.{track_name}.json").read_text(encoding="utf-8")
            )
            track_union.extend(tm["files"])
        self.assertEqual(files_070, track_union)
        for entry in files_070:
            self.assertTrue((ROOT / entry["source"]).is_file(), entry["source"])
            self.assertEqual(len(entry["base_v062_sha256"]), 64)

    def test_step_breakdown_interval_math_and_offline_self_test(self) -> None:
        self.assertEqual(step_breakdown.run_offline_self_test(), 0)
        # Verify exact set difference: comm [2, 8] \ compute [0, 5] = [5, 8] (dur = 3)
        diff = step_breakdown.subtract_intervals([(2.0, 8.0)], [(0.0, 5.0)])
        self.assertEqual(diff, [(5.0, 8.0)])
        self.assertAlmostEqual(step_breakdown.interval_total(diff), 3.0)
        self.assertEqual(step_breakdown.infer_rank_from_path(pathlib.Path("tp1_trace.json.gz"), 0), 1)

    def test_spark_tune_parsing_and_offline_self_test(self) -> None:
        arms = spark_tune.parse_features("cross_session_copy,custom_eb:SPARK_EXPERT_BUDGET=1;SPARK_EXPERT_BUDGET_P=0.92")
        self.assertEqual([a["name"] for a in arms], ["baseline", "cross_session_copy", "custom_eb"])
        self.assertTrue(arms[1]["lossless"])
        self.assertFalse(arms[2]["lossless"])
        self.assertEqual(arms[2]["env"]["SPARK_EXPERT_BUDGET_P"], "0.92")
        self.assertGreaterEqual(len(spark_tune.load_prompts("builtin")), 4)
        self.assertEqual(spark_tune.run_offline_self_test(), 0)

    def test_prefix_router_f5_hashing_and_offline_self_test(self) -> None:
        # Shared 256-tok-aligned system prompt produces identical affinity key across different user turns
        sys_prompt = "SHARED_CODEBASE_CONTEXT " * 80
        k1, _ = prefix_router.extract_prefix_keys(
            {},
            {"model": "DeepSeek-V4.1-Flash-1214", "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Q1"}]},
        )
        k2, _ = prefix_router.extract_prefix_keys(
            {},
            {"model": "DeepSeek-V4.1-Flash-1214", "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Q2"}]},
        )
        self.assertEqual(k1, k2)
        # Prometheus metrics parser extracts running/waiting/kv_usage cleanly
        r, w, kv = prefix_router.parse_prometheus_metrics(
            "vllm:num_requests_running{m=\"x\"} 3.0\nvllm:num_requests_waiting 1\nvllm:kv_cache_usage_perc 0.42\n"
        )
        self.assertEqual((r, w, kv), (3.0, 1.0, 0.42))
        self.assertEqual(prefix_router.run_offline_self_test(), 0)

    def test_expert_budget_autoshed_offline_self_test(self) -> None:
        self.assertEqual(expert_budget_autoshed.run_offline_self_test(), 0)


if __name__ == "__main__":
    unittest.main()
