# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for Track U1 (inline headless EngineCore) and Track U2 (recall seeding)."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
PATCHES_DIR = ROOT / "patches"
SCRIPTS_DIR = ROOT / "scripts"
for _p in (str(ROOT), str(PATCHES_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import seed_recall  # noqa: E402
import spark_probe  # noqa: E402
from spark_ds41_trellismx import attach_ledger  # noqa: E402
from spark_ds41_trellismx import cross_session_copy_hook as csc  # noqa: E402
from spark_ds41_trellismx import headless_inline_core_hook as hic  # noqa: E402
from spark_ds41_trellismx import kv_prewarm_hook as kvp  # noqa: E402
from spark_ds41_trellismx import plugin_hook  # noqa: E402


def _make_vllm_config(*, node_rank_within_dp: int = 0, data_parallel_size: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        shutdown_timeout=5,
        parallel_config=SimpleNamespace(
            node_rank_within_dp=node_rank_within_dp,
            data_parallel_size=data_parallel_size,
            data_parallel_rank=0,
        ),
    )


class _FakeTokenizer:
    def __init__(self) -> None:
        self.seen_texts: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        self.seen_texts.append(text)
        # Deterministic positive token IDs
        return [100 + (b % 500) for b in text.encode("utf-8")]


class ZeroTorchAutoloadTests(unittest.TestCase):
    def test_imports_do_not_load_torch_or_vllm(self) -> None:
        code = (
            "import sys; "
            "sys.path.insert(0, %r); sys.path.insert(0, %r); "
            "import spark_ds41_trellismx as pkg; "
            "pkg.install_lazy_cli_import_hook(); "
            "import spark_ds41_trellismx.headless_inline_core_hook; "
            "import seed_recall; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
            "assert 'vllm' not in sys.modules, 'vllm eagerly imported'; "
            "print('OK')"
        ) % (str(PATCHES_DIR), str(SCRIPTS_DIR))
        out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        self.assertEqual(out, "OK")


class HeadlessInlineCoreHookTests(unittest.TestCase):
    def tearDown(self) -> None:
        attach_ledger.stop_attach_heartbeat_reporter(join_timeout_s=1.0)

    def test_config_from_env(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in (
                "SPARK_HEADLESS_INLINE_CORE",
                "SPARK_HEADLESS_INLINE_TRIM",
                "SPARK_HEADLESS_DEFER_HEARTBEAT",
            ):
                os.environ.pop(k, None)
            cfg = hic.HeadlessInlineCoreConfig.from_env()
            self.assertTrue(cfg.enabled)
            self.assertTrue(cfg.trim_host_heap)
            self.assertTrue(cfg.defer_heartbeat)

        with mock.patch.dict(
            os.environ,
            {
                "SPARK_HEADLESS_INLINE_CORE": "0",
                "SPARK_HEADLESS_INLINE_TRIM": "false",
                "SPARK_HEADLESS_DEFER_HEARTBEAT": "off",
            },
            clear=False,
        ):
            cfg2 = hic.HeadlessInlineCoreConfig.from_env()
            self.assertFalse(cfg2.enabled)
            self.assertFalse(cfg2.trim_host_heap)
            self.assertFalse(cfg2.defer_heartbeat)

    def test_should_run_inline_gating(self) -> None:
        vcfg = _make_vllm_config()
        cfg_on = hic.HeadlessInlineCoreConfig(enabled=True)
        cfg_off = hic.HeadlessInlineCoreConfig(enabled=False)

        ok, _ = hic.should_run_inline(
            config=cfg_on,
            local_engine_count=1,
            start_index=0,
            vllm_config=vcfg,
            local_client=False,
            client_handshake_address=None,
            cuda_initialized=False,
        )
        self.assertTrue(ok)

        cases = [
            dict(config=cfg_off, local_engine_count=1, vllm_config=vcfg, cuda_initialized=False),
            dict(config=cfg_on, local_engine_count=2, vllm_config=vcfg, cuda_initialized=False),
            dict(config=cfg_on, local_engine_count=1, start_index=1, vllm_config=vcfg, cuda_initialized=False),
            dict(config=cfg_on, local_engine_count=1, vllm_config=_make_vllm_config(node_rank_within_dp=1), cuda_initialized=False),
            dict(config=cfg_on, local_engine_count=1, vllm_config=_make_vllm_config(data_parallel_size=2), cuda_initialized=False),
            dict(config=cfg_on, local_engine_count=1, vllm_config=vcfg, local_client=True, cuda_initialized=False),
            dict(config=cfg_on, local_engine_count=1, vllm_config=vcfg, client_handshake_address="tcp://127.0.0.1:9", cuda_initialized=False),
            dict(config=cfg_on, local_engine_count=1, vllm_config=SimpleNamespace(), cuda_initialized=False),
        ]
        for kw in cases:
            eligible, reason = hic.should_run_inline(**kw)  # type: ignore[arg-type]
            self.assertFalse(eligible, f"Expected False for {kw}, got True ({reason})")

        # When CUDA is already initialized, inline is still eligible (enforces spawn worker).
        ok_cuda, reason_cuda = hic.should_run_inline(
            config=cfg_on, local_engine_count=1, vllm_config=vcfg, cuda_initialized=True
        )
        self.assertTrue(ok_cuda)
        self.assertIn("spawn", reason_cuda)

    def test_inline_execution_idempotency_and_clean_exit(self) -> None:
        stock_calls: list[dict[str, object]] = []
        inline_calls: list[dict[str, object]] = []
        init_events: list[str] = []

        class _StockManager:
            def __init__(
                self,
                local_engine_count,
                start_index,
                local_start_index,
                vllm_config,
                local_client,
                handshake_address,
                executor_class,
                collect_stats,
                client_handshake_address=None,
                tensor_queue=None,
            ) -> None:
                stock_calls.append({"local_engine_count": local_engine_count})

            def monitor_engine_liveness(self) -> None:
                pass

            def shutdown(self, timeout=None) -> None:
                pass

        class _FakeEngineCoreProc:
            def __init__(self, *args, **kwargs) -> None:
                init_events.append("in_init_deferred=" + str(attach_ledger.is_heartbeat_deferred()))

            @staticmethod
            def run_engine_core(**kwargs) -> None:
                inline_calls.append(kwargs)
                _FakeEngineCoreProc(**kwargs)
                init_events.append("post_init_deferred=" + str(attach_ledger.is_heartbeat_deferred()))
                raise SystemExit(0)

        serve_mod = SimpleNamespace(CoreEngineProcManager=_StockManager)

        def _run_headless(args) -> None:
            mgr = serve_mod.CoreEngineProcManager(
                local_engine_count=args.local_engine_count,
                start_index=0,
                local_start_index=0,
                vllm_config=args.vllm_config,
                local_client=args.client_addr is not None,
                handshake_address="tcp://10.0.0.1:29500",
                executor_class=object,
                collect_stats=True,
                client_handshake_address=args.client_addr,
            )
            try:
                mgr.monitor_engine_liveness()
            finally:
                mgr.shutdown(timeout=5)
                # Idempotent second shutdown
                mgr.shutdown(timeout=5)

        serve_mod.run_headless = _run_headless

        with mock.patch.dict(
            os.environ,
            {
                "SPARK_HEADLESS_INLINE_CORE": "1",
                "SPARK_HEADLESS_DEFER_HEARTBEAT": "1",
                "SPARK_ATTACH_REPORT_URL": "http://api-host:8001/v1/spark/status/heartbeat",
                "SPARK_ATTACH_DIR": "off",
            },
            clear=False,
        ), mock.patch.object(
            sys, "argv", ["vllm", "serve", "/models/raw", "--headless"]
        ), mock.patch.object(
            attach_ledger, "start_attach_heartbeat_reporter", return_value=True
        ) as mock_start_hb:
            os.environ.pop("NODE_RANK", None)
            os.environ.pop("SPARK_ATTACH_ROLE", None)
            self.assertTrue(
                hic.install_headless_inline_core_hook(
                    serve_mod, engine_core_proc_cls=_FakeEngineCoreProc
                )
            )
            # Idempotent re-install
            self.assertTrue(
                hic.install_headless_inline_core_hook(
                    serve_mod, engine_core_proc_cls=_FakeEngineCoreProc
                )
            )
            # Startup attach summary should defer heartbeat thread creation
            attach_ledger.emit_startup_attach_summary(attach_dir="off")
            self.assertTrue(attach_ledger.is_heartbeat_deferred())
            mock_start_hb.assert_not_called()

            vcfg = _make_vllm_config()
            serve_mod.run_headless(
                SimpleNamespace(local_engine_count=1, vllm_config=vcfg, client_addr=None)
            )
            self.assertEqual(len(stock_calls), 0)
            self.assertEqual(len(inline_calls), 1)
            kw = inline_calls[0]
            self.assertIs(kw["vllm_config"], vcfg)
            self.assertFalse(kw["local_client"])
            self.assertEqual(kw["handshake_address"], "tcp://10.0.0.1:29500")
            self.assertEqual(kw["dp_rank"], 0)
            self.assertEqual(kw["local_dp_rank"], 0)
            self.assertTrue(kw["collect_stats"])
            self.assertIsNone(kw["tensor_queue"])
            self.assertEqual(
                init_events,
                ["in_init_deferred=True", "post_init_deferred=False"],
            )
            mock_start_hb.assert_called_once()
            self.assertIs(serve_mod.CoreEngineProcManager, _StockManager)
            snap = attach_ledger.get_attach_ledger().snapshot()
            self.assertEqual(snap["hooks"]["headless_inline_core_hook"]["status"], "on")

            # Now test fallback when disabled -> stock manager called & deferred heartbeat flushed
            attach_ledger.emit_startup_attach_summary(attach_dir="off")
            self.assertTrue(attach_ledger.is_heartbeat_deferred())
            os.environ["SPARK_HEADLESS_INLINE_CORE"] = "0"
            serve_mod.run_headless(
                SimpleNamespace(local_engine_count=1, vllm_config=vcfg, client_addr=None)
            )
            self.assertEqual(len(stock_calls), 1)
            self.assertFalse(attach_ledger.is_heartbeat_deferred())
            self.assertEqual(mock_start_hb.call_count, 2)
            snap2 = attach_ledger.get_attach_ledger().snapshot()
            self.assertEqual(snap2["hooks"]["headless_inline_core_hook"]["status"], "idle")

    def test_signature_drift_falls_back_cleanly(self) -> None:
        class _DriftedManager:
            def __init__(self, totally_different_arg: int) -> None:
                self.x = totally_different_arg

        serve_mod = SimpleNamespace(
            CoreEngineProcManager=_DriftedManager,
            run_headless=lambda args: None,
        )
        orig_fn = serve_mod.run_headless
        with mock.patch.dict(os.environ, {"SPARK_ATTACH_DIR": "off"}, clear=False):
            ok = hic.install_headless_inline_core_hook(serve_mod)
        self.assertFalse(ok)
        self.assertIs(serve_mod.run_headless, orig_fn)

    def test_defer_heartbeat_guards(self) -> None:
        base_env = {
            "SPARK_HEADLESS_INLINE_CORE": "1",
            "SPARK_HEADLESS_DEFER_HEARTBEAT": "1",
            "SPARK_ATTACH_REPORT_URL": "http://api-host:8001/v1/spark/status/heartbeat",
            "SPARK_ATTACH_ROLE": "engine_core",
        }
        with mock.patch.dict(os.environ, base_env, clear=False):
            os.environ.pop("NODE_RANK", None)
            with mock.patch.object(sys, "argv", ["vllm", "serve", "/m", "--headless"]):
                self.assertTrue(attach_ledger.should_defer_heartbeat_reporter())
            with mock.patch.object(sys, "argv", ["vllm", "serve", "/m", "--headless", "--node-rank", "1"]):
                self.assertFalse(attach_ledger.should_defer_heartbeat_reporter())
            with mock.patch.object(sys, "argv", ["vllm", "serve", "/m", "--headless", "--node-rank=1"]):
                self.assertFalse(attach_ledger.should_defer_heartbeat_reporter())
            with mock.patch.object(sys, "argv", ["vllm", "serve", "/m"]):
                self.assertFalse(attach_ledger.should_defer_heartbeat_reporter())
            os.environ["NODE_RANK"] = "1"
            with mock.patch.object(sys, "argv", ["vllm", "serve", "/m", "--headless"]):
                self.assertFalse(attach_ledger.should_defer_heartbeat_reporter())

    def test_lazy_finder_and_trim_helpers(self) -> None:
        self.assertIn("vllm.entrypoints.cli.serve", plugin_hook._LazyVllmArgUtilsFinder._TARGETS)
        self.assertIsInstance(hic.trim_process_host_heap(), bool)
        self.assertEqual(hic.reap_zombie_children(), 0)


class CrossSessionRecallSeedTests(unittest.TestCase):
    def test_config_max_entries_alias_and_prompt_flags(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "SPARK_CROSS_SESSION_MAX_ENTRIES": "200000",
                "SPARK_CROSS_SESSION_COPY_ENTRIES": "10000",
                "SPARK_CROSS_SESSION_INDEX_PROMPTS": "0",
                "SPARK_CROSS_SESSION_INDEX_PROMPT_MAX_TOKENS": "2048",
            },
            clear=False,
        ):
            cfg = csc.CrossSessionCopyConfig.from_env()
            self.assertEqual(cfg.max_entries, 200000)
            self.assertFalse(cfg.index_prompts)
            self.assertEqual(cfg.index_prompt_max_tokens, 2048)

        with mock.patch.dict(
            os.environ, {"SPARK_CROSS_SESSION_MAX_ENTRIES": "999999"}, clear=False
        ):
            self.assertEqual(csc.CrossSessionCopyConfig.from_env().max_entries, 262_144)

    def test_prompt_auto_index_dedup_and_cap(self) -> None:
        bank = csc.CrossSessionCopyBank(
            csc.CrossSessionCopyConfig(
                enabled=True,
                ngram_size=4,
                min_continuation=4,
                max_drafts=12,
                index_prompts=True,
                index_prompt_max_tokens=20,
            )
        )
        prompt = list(range(1, 50))
        added1 = bank.ingest_prompt_dedup(prompt)
        self.assertGreater(added1, 0)
        self.assertEqual(bank.stats.prompt_sequences_indexed, 1)
        self.assertEqual(bank.stats.prompt_dedup_skips, 0)
        # Prefix inside cap is indexed
        self.assertIsNotNone(bank.lookup_suffix(prompt[:4]))
        # Tail beyond cap (20) is NOT indexed
        self.assertIsNone(bank.lookup_suffix(prompt[25:29]))
        # Identical prefix (even with different suffix past cap) deduplicates
        added2 = bank.ingest_prompt_dedup(prompt[:20] + list(range(500, 530)))
        self.assertEqual(added2, 0)
        self.assertEqual(bank.stats.prompt_dedup_skips, 1)

    def test_seed_snapshot_lifecycle_update_delete_and_live_protection(self) -> None:
        for bad in ("", ".", "..", "../etc", "a/b", "a\\b", "foo..bar", "x\x00y", "___"):
            with self.assertRaises(ValueError):
                csc.sanitize_seed_namespace(bad)
        self.assertEqual(csc.sanitize_seed_namespace("My Repo_1!"), "My-Repo_1")

        with tempfile.TemporaryDirectory(prefix="recall_seed_") as td:
            seq_a_v1 = [10, 11, 12, 13, 14, 15, 16, 17, 100, 101, 102, 103, 104, 105]
            seq_a_v2 = [10, 11, 12, 13, 14, 15, 16, 17, 200, 201, 202, 203, 204, 205]
            seq_shared = [20, 21, 22, 23, 24, 25, 26, 27, 300, 301, 302, 303, 304, 305]
            seq_live = [30, 31, 32, 33, 34, 35, 36, 37, 400, 401, 402, 403, 404, 405]
            q_prompt = [70, 71, 72, 73]
            q_out_v1 = [80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93]
            q_out_v2 = [800, 801, 802, 803, 804, 805]

            csc.write_recall_seed_snapshot(
                td,
                "alpha",
                token_sequences=[seq_a_v1, seq_shared, seq_live],
                qhash_pairs=[(q_prompt, q_out_v1)],
            )
            csc.write_recall_seed_snapshot(td, "beta", token_sequences=[seq_shared])

            # Single-pair bank (replica_id == "") must still load replicas/seed-* automatically
            bank = csc.CrossSessionCopyBank(
                csc.CrossSessionCopyConfig(enabled=True, persist_dir=td, replica_id="")
            )
            # Record a live completion sharing seq_live prefix to verify seed eviction won't touch it
            bank.ingest_tokens([30, 31, 32, 33, 34, 35, 36, 37, 999, 998, 997, 996, 995, 994])

            self.assertEqual(bank.lookup_suffix(seq_a_v1[:8]), (100, 101, 102, 103, 104, 105))
            self.assertEqual(bank.lookup_suffix(seq_live[:8]), (999, 998, 997, 996, 995, 994))
            hit1 = bank.probe_qhash(q_prompt)
            self.assertIsNotNone(hit1)
            assert hit1 is not None
            self.assertEqual(hit1.continuation, tuple(q_out_v1))
            # qhash-derived n-gram also indexed
            self.assertIsNotNone(bank.lookup_suffix(q_out_v1[:8]))

            # Update alpha: new continuation for seq_a, drop seq_shared & seq_live, update qhash
            csc.write_recall_seed_snapshot(
                td,
                "alpha",
                token_sequences=[seq_a_v2],
                qhash_pairs=[(q_prompt, q_out_v2)],
            )
            bank.sync_from_peers(force=True)
            self.assertEqual(bank.lookup_suffix(seq_a_v2[:8]), (200, 201, 202, 203, 204, 205))
            # seq_shared still owned by beta
            self.assertEqual(bank.lookup_suffix(seq_shared[:8]), (300, 301, 302, 303, 304, 305))
            # seq_live still owned by live replica
            self.assertEqual(bank.lookup_suffix(seq_live[:8]), (999, 998, 997, 996, 995, 994))
            # qhash updated and stale qhash-derived n-gram evicted
            hit2 = bank.probe_qhash(q_prompt)
            self.assertIsNotNone(hit2)
            assert hit2 is not None
            self.assertEqual(hit2.continuation, tuple(q_out_v2))
            self.assertIsNone(bank.lookup_suffix(q_out_v1[:8]))

            # Update alpha to ngrams-only -> stale qhash_lru_v1.json unlinked & evicted
            csc.write_recall_seed_snapshot(td, "alpha", token_sequences=[seq_a_v2])
            self.assertFalse((Path(td) / "replicas" / "seed-alpha" / "qhash_lru_v1.json").exists())
            bank.sync_from_peers(force=True)
            self.assertIsNone(bank.probe_qhash(q_prompt))

            # Delete alpha -> seq_a_v2 evicted, beta & live remain
            self.assertTrue(csc.delete_recall_seed_snapshot(td, "alpha"))
            self.assertFalse(csc.delete_recall_seed_snapshot(td, "alpha"))
            bank.sync_from_peers(force=True)
            self.assertIsNone(bank.lookup_suffix(seq_a_v2[:8]))
            self.assertIsNotNone(bank.lookup_suffix(seq_shared[:8]))
            self.assertIsNotNone(bank.lookup_suffix(seq_live[:8]))

            listed = csc.list_recall_seed_namespaces(td)
            self.assertEqual([x["namespace"] for x in listed], ["beta"])


class RecallEndpointHandlerTests(unittest.TestCase):
    def test_seed_stats_delete_auth_and_unmounted_hint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="recall_api_") as td:
            # Unauthorized
            code, _ = asyncio.run(
                kvp.execute_recall_seed(
                    {"namespace": "ns1", "token_ids": [list(range(20))]},
                    headers={},
                    api_key="secret",
                    persist_dir=td,
                )
            )
            self.assertEqual(code, 401)

            # Raw text without tokenizer -> 503
            code, body = asyncio.run(
                kvp.execute_recall_seed(
                    {"namespace": "ns1", "texts": ["hello world"]},
                    headers={"Authorization": "Bearer secret"},
                    api_key="secret",
                    persist_dir=td,
                    tokenizer=None,
                )
            )
            self.assertEqual(code, 503)
            self.assertIn("tokenizer", body["error"].lower())

            # Full seed with texts, canonical tools, token_ids, and text pairs
            tok = _FakeTokenizer()
            code, body = asyncio.run(
                kvp.execute_recall_seed(
                    {
                        "namespace": "ns1",
                        "texts": ["def hello_world(name): return f'hi {name}'"],
                        "tools": [{"b": 2, "a": 1}],
                        "token_ids": [list(range(1, 30))],
                        "pairs": [{"prompt": "schema?", "output": '{"status":"ok","value":42}'}],
                    },
                    headers={"X-Spark-Status-Key": "secret"},
                    api_key="secret",
                    persist_dir=td,
                    tokenizer=tok,
                )
            )
            self.assertEqual(code, 200, body)
            self.assertIn('{"a":1,"b":2}', tok.seen_texts)
            self.assertGreater(body["ngram_entries"], 0)
            self.assertGreater(body["qhash_entries"], 0)

            # Stats
            scode, sbody = kvp.execute_recall_stats(persist_dir=td)
            self.assertEqual(scode, 200)
            self.assertTrue(sbody["persist_dir_configured"])
            self.assertEqual(sbody["namespace_count"], 1)

            # Delete auth + 404 + 200
            dcode, _ = asyncio.run(
                kvp.execute_recall_delete("ns1", headers={}, api_key="secret", persist_dir=td)
            )
            self.assertEqual(dcode, 401)
            dcode, _ = asyncio.run(
                kvp.execute_recall_delete(
                    "missing", headers={"X-Spark-Status-Key": "secret"}, api_key="secret", persist_dir=td
                )
            )
            self.assertEqual(dcode, 404)
            dcode, _ = asyncio.run(
                kvp.execute_recall_delete(
                    "ns1", headers={"X-Spark-Status-Key": "secret"}, api_key="secret", persist_dir=td
                )
            )
            self.assertEqual(dcode, 200)

        # Unmounted + no relay -> 503 with --ssh-target hint
        code, body = asyncio.run(
            kvp.execute_recall_seed(
                {"namespace": "ns1", "token_ids": [list(range(20))]},
                persist_dir="",
                relay_url="",
            )
        )
        self.assertEqual(code, 503)
        self.assertIn("--ssh-target", body["hint"])

    def test_relay_forwarding(self) -> None:
        received: list[tuple[str, str, dict[str, object] | None, str]] = []

        class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        class _H(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                received.append(("POST", self.path, data, self.headers.get("X-Spark-Status-Key", "")))
                out = json.dumps({"status": "seeded", "namespace": data["namespace"]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_DELETE(self) -> None:  # noqa: N802
                received.append(("DELETE", self.path, None, self.headers.get("X-Spark-Status-Key", "")))
                out = json.dumps({"status": "deleted"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = _Srv(("127.0.0.1", 0), _H)
        relay_url = f"http://127.0.0.1:{srv.server_address[1]}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            code, body = asyncio.run(
                kvp.execute_recall_seed(
                    {"namespace": "relayed", "texts": ["hello world example"]},
                    headers={"X-Spark-Status-Key": "k1"},
                    api_key="k1",
                    persist_dir="",
                    relay_url=relay_url,
                    tokenizer=_FakeTokenizer(),
                )
            )
            self.assertEqual(code, 200, body)
            self.assertTrue(body.get("relayed"))
            self.assertEqual(received[0][0], "POST")
            self.assertEqual(received[0][1], "/v1/recall/seed")
            assert isinstance(received[0][2], dict)
            self.assertIn("token_ids", received[0][2])
            self.assertEqual(received[0][3], "k1")

            dcode, dbody = asyncio.run(
                kvp.execute_recall_delete(
                    "relayed",
                    headers={"X-Spark-Status-Key": "k1"},
                    api_key="k1",
                    persist_dir="",
                    relay_url=relay_url,
                )
            )
            self.assertEqual(dcode, 200, dbody)
            self.assertEqual(received[1][:2], ("DELETE", "/v1/recall/seed/relayed"))
        finally:
            srv.shutdown()
            srv.server_close()


class SeedRecallCLITests(unittest.TestCase):
    def test_parse_ssh_target(self) -> None:
        self.assertEqual(
            seed_recall.parse_ssh_target("user@head-host:/var/cache/recall/"),
            ("user@head-host", "/var/cache/recall"),
        )
        for bad in (
            "no-colon",
            ":/abs",
            "host:relative/path",
            "bad host:/abs",
            "-oProxyCommand=id:/abs",
            "host\n:/abs",
            "host:/abs\x00x",
            "",
        ):
            with self.assertRaises(ValueError):
                seed_recall.parse_ssh_target(bad)

    def test_offline_self_test_and_probe(self) -> None:
        self.assertEqual(seed_recall.run_offline_self_test(), 0)
        rep = spark_probe.run_probe(ROOT)
        by_name = {c["name"]: c for c in rep["checks"]}
        self.assertIn("headless_inline_core_hook", by_name)
        self.assertEqual(by_name["headless_inline_core_hook"]["status"], "ready")
        with mock.patch.dict(os.environ, {"SPARK_ATTACH_DIR": "off"}, clear=False):
            reg = plugin_hook.register_1214_stack()
        self.assertEqual(len(reg), 30)
        self.assertIn("headless_inline_core_hook", reg)
        self.assertIn("sink_request_error_hook", reg)
        self.assertIn("dynamic_mixed_prefill_hook", reg)
        self.assertIn("short_indexer_skip_hook", reg)
        self.assertIn("copy_first_hook", reg)
        self.assertIn("scheduler_priority_hook", reg)
        self.assertIn("copy_drafter_dual_window_hook", reg)
        self.assertIn("v070_adaptive_tau_hook", reg)
        self.assertIn("v070_row_price_hook", reg)
        self.assertIn("v070_output_slice_hook", reg)
        self.assertIn("v070_copy_524k_hook", reg)
        self.assertIn("v080_copy_v3_hook", reg)
        self.assertIn("v080_spec_ewma_hook", reg)
        self.assertIn("vision_mxfp8_hook", reg)

    def test_p1_p2_audit_regressions(self) -> None:
        import io
        import tarfile

        # P1-1 & P2-1: no SPARK_ATTACH_ROLE env mutation; early exit does NOT spawn heartbeat
        class _StockMgr:
            def __init__(
                self,
                local_engine_count,
                start_index,
                local_start_index,
                vllm_config,
                local_client,
                handshake_address,
                executor_class,
                collect_stats,
                client_handshake_address=None,
                tensor_queue=None,
            ) -> None:
                pass

            def monitor_engine_liveness(self) -> None:
                pass

            def shutdown(self, timeout=None) -> None:
                pass

        class _BoomCore:
            @staticmethod
            def run_engine_core(**kwargs) -> None:
                # Worker child role check: env var must remain unset
                assert "SPARK_ATTACH_ROLE" not in os.environ
                with mock.patch(
                    "multiprocessing.current_process",
                    return_value=SimpleNamespace(name="Worker_TP0"),
                ):
                    assert attach_ledger.detect_process_role() == "worker"
                raise RuntimeError("early boom before init")

        serve_mod = SimpleNamespace(CoreEngineProcManager=_StockMgr)

        def _run_h(args, extra_kw: str = "") -> None:
            _ = extra_kw
            mgr = serve_mod.CoreEngineProcManager(
                local_engine_count=1,
                start_index=0,
                local_start_index=0,
                vllm_config=_make_vllm_config(),
                local_client=False,
                handshake_address="tcp://10.0.0.1:29500",
                executor_class=object,
                collect_stats=False,
            )
            try:
                mgr.monitor_engine_liveness()
            finally:
                mgr.shutdown(timeout=1)

        serve_mod.run_headless = _run_h
        with mock.patch.dict(
            os.environ,
            {
                "SPARK_HEADLESS_INLINE_CORE": "1",
                "SPARK_HEADLESS_DEFER_HEARTBEAT": "1",
                "SPARK_ATTACH_REPORT_URL": "http://api-host:8001/v1/spark/status/heartbeat",
                "SPARK_ATTACH_DIR": "off",
            },
            clear=False,
        ), mock.patch.object(
            sys, "argv", ["vllm", "serve", "/m", "--headless"]
        ), mock.patch.object(
            attach_ledger, "start_attach_heartbeat_reporter", return_value=True
        ) as mock_hb:
            os.environ.pop("SPARK_ATTACH_ROLE", None)
            os.environ.pop("NODE_RANK", None)
            self.assertTrue(hic.install_headless_inline_core_hook(serve_mod, engine_core_proc_cls=_BoomCore))
            attach_ledger.emit_startup_attach_summary(attach_dir="off")
            self.assertTrue(attach_ledger.is_heartbeat_deferred())
            # P2-2: wrapper accepts *args, **kwargs
            with self.assertRaises(RuntimeError):
                serve_mod.run_headless(SimpleNamespace(), extra_kw="ok")
            mock_hb.assert_not_called()
            self.assertFalse(attach_ledger.is_heartbeat_deferred())
            self.assertNotIn("SPARK_ATTACH_ROLE", os.environ)

        # P2-6: fork reset zeroes inherited fallbacks
        attach_ledger.record_hook_status("dummy_hook", "on", fallbacks=7)
        attach_ledger._reset_after_fork_in_child()
        self.assertEqual(
            attach_ledger.get_attach_ledger().snapshot()["hooks"]["dummy_hook"]["fallbacks"], 0
        )

        # P1-2 & P2-4: deleted seed is NOT persisted/resurrected on save+reload; malformed JSON ignored
        with tempfile.TemporaryDirectory(prefix="zombie_seed_") as td:
            seed_seq = [1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 52, 53, 54, 55]
            live_seq = [9, 10, 11, 12, 13, 14, 15, 16, 60, 61, 62, 63, 64, 65]
            csc.write_recall_seed_snapshot(
                td,
                "ephemeral",
                token_sequences=[seed_seq],
                qhash_pairs=[([101, 102, 103, 104], [201, 202, 203, 204, 205, 206])],
            )
            # Malformed seed/peer files must not crash sync
            bad_dir = Path(td) / "replicas" / "seed-corrupt"
            bad_dir.mkdir(parents=True)
            (bad_dir / "ngrams_v1.json").write_text(
                json.dumps({"ngram_size": "oops", "entries": [[["bad"], [1]]]}), encoding="utf-8"
            )
            (bad_dir / "qhash_lru_v1.json").write_text(
                json.dumps({"entries": [{"k": "full:x", "a": "bad", "c": ["x"] * 8}]}),
                encoding="utf-8",
            )
            bad_dir2 = Path(td) / "replicas" / "seed-badentry"
            bad_dir2.mkdir(parents=True)
            (bad_dir2 / "ngrams_v1.json").write_text(
                json.dumps({"ngram_size": 8, "entries": [[[1, 2, 3, 4, 5, 6, 7, "nope"], [1] * 8]]}),
                encoding="utf-8",
            )

            bank1 = csc.CrossSessionCopyBank(
                csc.CrossSessionCopyConfig(enabled=True, persist_dir=td, replica_id="pair-a")
            )
            bank1.ingest_tokens(live_seq)
            bank1.qhash.record_completion([301, 302, 303, 304], [401, 402, 403, 404, 405, 406], persist_now=True)
            self.assertTrue(bank1.qhash.save_to_disk())
            self.assertTrue(bank1.save_ngrams_to_disk())

            # Verify saved pair-a snapshot files contain only live entries (no seed-only keys)
            saved_ng = json.loads(
                (Path(td) / "replicas" / "pair-a" / "ngrams_v1.json").read_text(encoding="utf-8")
            )["entries"]
            saved_ng_keys = {tuple(k) for k, _ in saved_ng}
            self.assertIn(tuple(live_seq[:8]), saved_ng_keys)
            self.assertNotIn(tuple(seed_seq[:8]), saved_ng_keys)

            # Delete seed, then reload from scratch (both same replica and a second peer replica)
            self.assertTrue(csc.delete_recall_seed_snapshot(td, "ephemeral"))
            for rid in ("pair-a", "pair-b"):
                reloaded = csc.CrossSessionCopyBank(
                    csc.CrossSessionCopyConfig(enabled=True, persist_dir=td, replica_id=rid)
                )
                self.assertIsNone(reloaded.lookup_suffix(seed_seq[:8]), f"seed ngram resurrected on {rid}")
                self.assertIsNone(reloaded.probe_qhash([101, 102, 103, 104]), f"seed qhash resurrected on {rid}")
                self.assertIsNotNone(reloaded.probe_qhash([301, 302, 303, 304]))
                if rid == "pair-b":
                    # Peer replica ingests pair-a's saved ngrams_v1.json (live only)
                    self.assertIsNotNone(reloaded.lookup_suffix(live_seq[:8]))

        # P1-3: list_ssh_snapshots snippet has valid Python 3 syntax & tolerates corrupt JSON
        with tempfile.TemporaryDirectory(prefix="ssh_list_") as td:
            csc.write_recall_seed_snapshot(
                td, "good", token_sequences=[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]]
            )
            broken = Path(td) / "replicas" / "seed-broken"
            broken.mkdir(parents=True)
            (broken / "ngrams_v1.json").write_text("{not json", encoding="utf-8")
            snippet = seed_recall._build_list_ssh_snippet(str(Path(td) / "replicas"))
            out = subprocess.check_output([sys.executable, "-c", snippet], text=True)
            parsed = json.loads(out)
            by_ns = {x["namespace"]: x for x in parsed}
            self.assertEqual(by_ns["good"]["ngram_entries"], 1)
            self.assertEqual(by_ns["broken"]["ngram_entries"], 0)

        # P1-4: publish_ssh_snapshot uses tar-over-SSH with BatchMode=yes, --, and rollback
        with tempfile.TemporaryDirectory(prefix="ssh_pub_") as td:
            meta = csc.write_recall_seed_snapshot(
                td, "ns1", token_sequences=[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]]
            )
            with mock.patch("subprocess.run") as mock_run:
                seed_recall.publish_ssh_snapshot(
                    "user@head-host:/var/cache/recall dir", "ns1", Path(meta["path"])
                )
                cmd = mock_run.call_args[0][0]
                self.assertEqual(cmd[:5], ["ssh", "-o", "BatchMode=yes", "--", "user@head-host"])
                self.assertIn("tar -xf - -C", cmd[5])
                self.assertIn("rm -rf", cmd[5])
                self.assertIn("'/var/cache/recall dir/replicas'", cmd[5])
                tar_data = mock_run.call_args[1]["input"]
                with tarfile.open(fileobj=io.BytesIO(tar_data), mode="r") as tf:
                    self.assertIn("ngrams_v1.json", tf.getnames())

        # P1-5: start.sh seed-recall must not inject --persist-dir when --ssh-target or --url is explicit
        out_ssh = subprocess.check_output(
            [
                "bash",
                str(ROOT / "start.sh"),
                "seed-recall",
                "--delete",
                "--ssh-target",
                "user@head-host:/remote",
                "--namespace",
                "ns1",
            ],
            env={**os.environ, "DRY_RUN": "1", "SPARK_CROSS_SESSION_COPY_DIR": "/tmp/local-recall"},
            text=True,
        )
        self.assertNotIn("--persist-dir", out_ssh)
        out_def = subprocess.check_output(
            ["bash", str(ROOT / "start.sh"), "seed-recall", "--list"],
            env={**os.environ, "DRY_RUN": "1", "SPARK_CROSS_SESSION_COPY_DIR": "/tmp/local-recall"},
            text=True,
        )
        self.assertIn("--persist-dir /tmp/local-recall", out_def)

        # P2-3: relay & seed_recall block 302 redirects and cap responses at 1 MiB
        class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        redirect_hit = []

        class _H(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path == "/redir/v1/recall/seed":
                    self.send_response(302)
                    self.send_header("Location", "/target")
                    self.end_headers()
                elif self.path == "/target":
                    redirect_hit.append(self.headers.get("X-Spark-Status-Key"))
                    self.send_response(200)
                    self.end_headers()
                elif self.path == "/huge/v1/recall/seed":
                    blob = b" " * (1024 * 1024 + 64)
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/redir":
                    self.send_response(302)
                    self.send_header("Location", "/target")
                    self.end_headers()
                elif self.path == "/target":
                    redirect_hit.append(self.headers.get("X-Spark-Status-Key"))
                    self.send_response(200)
                    self.end_headers()
                elif self.path == "/huge":
                    blob = b"x" * (1024 * 1024 + 64)
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = _Srv(("127.0.0.1", 0), _H)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            rc, rb = asyncio.run(
                kvp.execute_recall_seed(
                    {"namespace": "x", "token_ids": [[1] * 20]},
                    api_key="topsecret",
                    headers={"X-Spark-Status-Key": "topsecret"},
                    persist_dir="",
                    relay_url=f"{base}/redir",
                )
            )
            self.assertEqual(rc, 502, rb)
            hc, hb = asyncio.run(
                kvp.execute_recall_seed(
                    {"namespace": "x", "token_ids": [[1] * 20]},
                    api_key="topsecret",
                    headers={"X-Spark-Status-Key": "topsecret"},
                    persist_dir="",
                    relay_url=f"{base}/huge",
                )
            )
            self.assertEqual(hc, 502, hb)
            sc, sb = seed_recall._http_json("GET", f"{base}/redir", api_key="topsecret")
            self.assertEqual(sc, 502, sb)
            shc, shb = seed_recall._http_json("GET", f"{base}/huge", api_key="topsecret")
            self.assertEqual(shc, 502, shb)
            self.assertEqual(redirect_hit, [])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
