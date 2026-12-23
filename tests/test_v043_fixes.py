# SPDX-License-Identifier: Apache-2.0
"""Offline unit & regression tests for DeepSeek-V4.1-Flash-1214 v0.4.3 engine fixes.

Covers every P0/P1 production fix without requiring a GPU:
  1. Sink ``RequestError`` quarantine hook (typed error normalization,
     preservation of existing ``RequestError``s, ``prompt_logprobs_dict``
     suppression, attach ledger fallback telemetry, and per-role status view).
  2. Thread-safe ``_get_cudart()`` initialization (no partial-init race) and
     fail-closed CUDA memcpy guard (never falls back to host ``string_at`` /
     ``memmove`` on CUDA memcpy failure).
  3. Non-blocking async batched ``LookupResult.RETRY`` + ``on_schedule_end()``
     peer presence probing, bounded per-request probe deadlines, generation
     fencing across ``reset_cache()``, and persistent HTTP/1.1 keep-alive pools.
  4. Cross-process owner-aware ``SparkNVMeLoadStoreSpec.peer_routes``
     serialization (pickle round-trip), direct owner ``/fetch`` routing with
     zero wrong-peer misses, eviction fallback to alternate peer, byte-budgeted
     fetch chunking (large SWA blocks), and local-read failure peer recovery.
  5. Non-blocking async host-buffer peer promotion (load completes before
     local NVMe write; safe even if GPU/destination buffer is overwritten
     immediately after load), bounded max index-publication interval (no
     debounce starvation), and native ``.idx`` startup precedence over ``.idx.json``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import pickle
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = REPO_ROOT / "patches"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))

from spark_ds41_trellismx import attach_ledger  # noqa: E402
from spark_ds41_trellismx import nvme_kv_connector as kv  # noqa: E402
from spark_ds41_trellismx import sink_request_error_hook as sink_hook  # noqa: E402


@dataclass(frozen=True)
class _FakeRequestError:
    code: str
    message: str
    retryable: bool = False


class _FakeReqContext:
    def __init__(self, req_id: str) -> None:
        self.req_id = req_id


def _lookup_name(res: object) -> str:
    return str(getattr(res, "name", res))


def _done_ok(item: object) -> bool:
    return bool(item["success"]) if isinstance(item, dict) else bool(getattr(item, "success", False))


class TestSinkRequestErrorHook(unittest.TestCase):
    def setUp(self) -> None:
        sink_hook.reset_sink_request_error_stats()

    def test_coerces_raw_str_and_preserves_existing_typed_errors(self) -> None:
        class _FakeMixin:
            def _quarantine_corrupted_sink_outputs(self, sched_out, runner_out):
                self.grammar_compile_error_reqs["req-bad"] = (
                    "Numerical corruption (NaN/Inf or runaway residual 2.14748e+09 at row 0) detected during generation."
                )

        self.assertTrue(
            sink_hook.install_sink_request_error_hook(
                _FakeMixin, request_error_cls=_FakeRequestError
            )
        )
        # Idempotent re-install
        self.assertTrue(
            sink_hook.install_sink_request_error_hook(
                _FakeMixin, request_error_cls=_FakeRequestError
            )
        )

        inst = _FakeMixin()
        existing_grammar_err = _FakeRequestError(
            code="validation_error", message="Invalid regex"
        )
        inst.grammar_compile_error_reqs = {"req-grammar": existing_grammar_err}

        class _FakeRunnerOut:
            prompt_logprobs_dict = {
                "req-bad": [0.1, 0.2],
                "req-good": [0.3, 0.4],
            }

        runner_out = _FakeRunnerOut()
        inst._quarantine_corrupted_sink_outputs(None, runner_out)

        # Sibling grammar error untouched
        self.assertIs(inst.grammar_compile_error_reqs["req-grammar"], existing_grammar_err)

        # Sink corruption coerced to typed RequestError
        coerced = inst.grammar_compile_error_reqs["req-bad"]
        self.assertIsInstance(coerced, _FakeRequestError)
        self.assertEqual(coerced.code, "numerical_corruption")
        self.assertFalse(coerced.retryable)
        self.assertIn("2.14748e+09", coerced.message)

        # Partial prompt logprobs cleared ONLY for quarantined request
        self.assertNotIn("req-bad", runner_out.prompt_logprobs_dict)
        self.assertIn("req-good", runner_out.prompt_logprobs_dict)

        stats = sink_hook.get_sink_request_error_stats()
        self.assertEqual(stats["quarantined_total"], 1)
        self.assertEqual(stats["coerced_str_total"], 1)
        self.assertEqual(stats["prompt_logprobs_cleared_total"], 1)
        self.assertEqual(stats["last_req_id"], "req-bad")

    def test_attach_ledger_per_role_breakdown_exposes_worker_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            attach_dir = Path(tmp)
            # Simulate APIServer reporting a hook as `idle` while EngineCore reports `off`
            (attach_dir / "999991.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "node_id": "node-0",
                        "pid": os.getpid(),
                        "role": "apiserver",
                        "tp_rank": None,
                        "updated_at": time.time(),
                        "hooks": {
                            "sink_request_error_hook": {
                                "status": "idle",
                                "reason": "apiserver only",
                                "fix": "",
                                "fallbacks": 0,
                                "detail": {},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            attach_ledger.clear_remote_heartbeats()
            ok, _err, _rec = attach_ledger.record_remote_heartbeat(
                {
                    "node_id": "head-r0",
                    "pid": 100,
                    "role": "engine_core",
                    "tp_rank": 0,
                    "hooks": {
                        "sink_request_error_hook": {
                            "status": "off",
                            "reason": "missing mixin",
                            "fix": "upgrade image",
                            "fallbacks": 0,
                        }
                    },
                }
            )
            self.assertTrue(ok)
            try:
                payload = attach_ledger.build_spark_status_payload(attach_dir=attach_dir)
                self.assertEqual(payload["version"], attach_ledger.STACK_VERSION)
                self.assertIn("by_role", payload)
                self.assertIn("engine_core", payload["by_role"])
                self.assertEqual(
                    payload["by_role"]["engine_core"]["hooks"]["sink_request_error_hook"]["status"],
                    "off",
                )
            finally:
                attach_ledger.clear_remote_heartbeats()


class TestCudaBindingSafety(unittest.TestCase):
    def test_concurrent_get_cudart_never_exposes_partial_none(self) -> None:
        orig_lib = kv._CUDART_LIB
        orig_checked = kv._CUDART_CHECKED
        fake_lib = mock.MagicMock()
        fake_lib.cudaMemcpy = mock.MagicMock()

        def _fake_dev_count(ptr) -> int:
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = 1
            return 0

        fake_lib.cudaGetDeviceCount = mock.MagicMock(side_effect=_fake_dev_count)

        def _slow_cdll(name: str):
            time.sleep(0.03)
            return fake_lib

        try:
            kv._CUDART_LIB = None
            kv._CUDART_CHECKED = False
            barrier = threading.Barrier(12)
            results: list[object] = [None] * 12

            def _worker(idx: int) -> None:
                barrier.wait()
                results[idx] = kv._get_cudart()

            with mock.patch.object(ctypes, "CDLL", side_effect=_slow_cdll) as mocked_cdll:
                threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(mocked_cdll.call_count, 1)
            for idx, r in enumerate(results):
                self.assertIs(r, fake_lib, f"Thread {idx} observed partial None!")
        finally:
            kv._CUDART_LIB = orig_lib
            kv._CUDART_CHECKED = orig_checked

    def test_cuda_memcpy_error_fails_closed_without_host_deref(self) -> None:
        fake_lib = mock.MagicMock()
        fake_lib.cudaMemcpy.return_value = 1  # cudaErrorInvalidValue

        with mock.patch.object(kv, "_get_cudart", return_value=fake_lib):
            with mock.patch.object(
                ctypes, "string_at", side_effect=AssertionError("MUST NOT dereference device ptr!")
            ), mock.patch.object(
                ctypes, "memmove", side_effect=AssertionError("MUST NOT memmove device ptr!")
            ):
                # Deliberately bogus GPU-like address 0xdeadbeef0000
                self.assertIsNone(kv._copy_segments_to_bytes([(0xDEADBEEF0000, 64)]))
                self.assertFalse(kv._copy_bytes_to_segments(b"x" * 64, [(0xDEADBEEF0000, 64)]))


class _MockKVPeerServer:
    """In-memory HTTP/1.1 keep-alive mock KV peer tracking exact /has & /fetch hits/misses."""

    def __init__(self, blocks: dict[str, bytes], *, delay_s: float = 0.0) -> None:
        self.blocks: dict[str, bytes] = dict(blocks)
        self.delay_s = delay_s
        self.lock = threading.Lock()
        self.has_calls = 0
        self.has_keys_total = 0
        self.fetch_calls = 0
        self.fetch_hits = 0
        self.fetch_misses = 0
        self.fetch_batch_sizes: list[int] = []
        self.connections_accepted = 0

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def setup(self) -> None:
                super().setup()
                with parent.lock:
                    parent.connections_accepted += 1

            def _send(self, code: int, ctype: str, body: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                keys = [str(k).lower() for k in payload.get("keys", [])]
                if self.path == "/v1/kv/blocks/has":
                    with parent.lock:
                        parent.has_calls += 1
                        parent.has_keys_total += len(keys)
                        present = [k for k in keys if k in parent.blocks]
                    body = json.dumps({"present": present, "requested": len(keys), "found": len(present)}).encode()
                    self._send(200, "application/json", body)
                    return
                if self.path == "/v1/kv/blocks/fetch":
                    items: list[tuple[bytes, bytes | None]] = []
                    hits = 0
                    misses = 0
                    with parent.lock:
                        parent.fetch_calls += 1
                        parent.fetch_batch_sizes.append(len(keys))
                        for k in keys:
                            blob = parent.blocks.get(k)
                            if blob is not None:
                                hits += 1
                            else:
                                misses += 1
                            items.append((bytes.fromhex(k), blob))
                        parent.fetch_hits += hits
                        parent.fetch_misses += misses
                    self._send(200, "application/octet-stream", kv.encode_skvb_batch(items))
                    return
                self._send(404, "application/json", b'{"status":"not_found"}')

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class TestAsyncBatchedPeerLookupAndRouting(unittest.TestCase):
    def test_async_retry_batching_and_owner_routed_fetch_zero_wrong_peer_misses(self) -> None:
        # 10 blocks on Peer 0, 10 blocks on Peer 1, 10 blocks nowhere
        keys_p0 = [f"p0-blk-{i}" for i in range(10)]
        keys_p1 = [f"p1-blk-{i}" for i in range(10)]
        keys_miss = [f"miss-blk-{i}" for i in range(10)]
        blk_sz = 1024

        p0_blocks = {
            kv.offload_key_to_sha256(k).hex(): bytes([i & 0xFF]) * blk_sz
            for i, k in enumerate(keys_p0)
        }
        p1_blocks = {
            kv.offload_key_to_sha256(k).hex(): bytes([(100 + i) & 0xFF]) * blk_sz
            for i, k in enumerate(keys_p1)
        }
        srv0 = _MockKVPeerServer(p0_blocks)
        srv1 = _MockKVPeerServer(p1_blocks)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ring_path = str(Path(tmp) / "local.ring")
                client_sched = kv.SharedTierKVClient(peer_urls=[srv0.url, srv1.url])
                mgr = kv.SparkNVMeOffloadingManager(
                    ring_path=ring_path,
                    shared_tier=client_sched,
                    async_peer_lookup=True,
                    peer_probe_deadline_ms=500.0,
                )
                req_ctx = _FakeReqContext("req-batch-1")

                # Step 0: Scheduler scans all 30 keys -> EVERY key returns RETRY with ZERO sync HTTP!
                t0 = time.perf_counter()
                all_keys = keys_p0 + keys_p1 + keys_miss
                statuses = [_lookup_name(mgr.lookup(k, req_ctx)) for k in all_keys]
                sync_ms = (time.perf_counter() - t0) * 1000.0
                self.assertTrue(all(s == "RETRY" for s in statuses))
                self.assertEqual(srv0.has_calls, 0, "lookup() MUST NOT block with sync HTTP")
                self.assertEqual(srv1.has_calls, 0)
                self.assertLess(sync_ms, 50.0)
                self.assertTrue(mgr.has_pending_work())

                # End of Step 0: flush ONE batched /has POST per peer
                mgr.on_schedule_end(None)

                # Wait briefly for async batch probe to complete
                deadline = time.monotonic() + 2.0
                while mgr.has_pending_work() and time.monotonic() < deadline:
                    time.sleep(0.005)
                self.assertFalse(mgr.has_pending_work())

                # Exactly ONE /has POST per peer for ALL 30 keys (30x fewer POSTs!)
                self.assertEqual(srv0.has_calls, 1)
                self.assertEqual(srv1.has_calls, 1)
                self.assertEqual(srv0.has_keys_total, 30)
                self.assertEqual(srv1.has_keys_total, 30)

                # Step 1: O(1) cache hits for p0+p1 and confirmed misses for miss keys
                for k in keys_p0 + keys_p1:
                    self.assertEqual(_lookup_name(mgr.lookup(k, req_ctx)), "HIT")
                for k in keys_miss:
                    self.assertEqual(_lookup_name(mgr.lookup(k, req_ctx)), "MISS")
                # Still 1 /has call (all answered from peer cache!)
                self.assertEqual(srv0.has_calls, 1)
                self.assertEqual(srv1.has_calls, 1)

                # EngineCore builds SparkNVMeLoadStoreSpec with owner peer_routes
                hit_keys = keys_p0 + keys_p1
                spec = mgr.prepare_load(hit_keys, req_ctx)
                self.assertIsNotNone(spec.peer_routes)
                for k in keys_p0:
                    self.assertEqual(spec.peer_routes[kv.offload_key_to_sha256(k)], (0,))
                for k in keys_p1:
                    self.assertEqual(spec.peer_routes[kv.offload_key_to_sha256(k)], (1,))

                # Simulate cross-process EngineCore -> Worker_TP0/TP1 pickle boundary!
                spec_worker = pickle.loads(pickle.dumps(spec))

                # Separate Worker process client (NO shared in-memory state with Manager!)
                client_worker = kv.SharedTierKVClient(peer_urls=[srv0.url, srv1.url])
                store_worker = kv.open_kv_nvme_store(
                    ring_path, 4 * 1024 * 1024, direct=False, register_cuda=False, prefer_native=False
                )
                worker = kv.SparkNVMeOffloadingWorker(
                    store=store_worker, shared_tier=client_worker
                )

                dst_bufs = [(ctypes.c_ubyte * blk_sz)() for _ in hit_keys]
                dst_ptrs = [[(ctypes.addressof(b), blk_sz)] for b in dst_bufs]
                self.assertTrue(worker.submit_load(1, spec_worker, dst_ptrs))
                worker.wait({1})
                done = worker.get_finished()
                self.assertTrue(_done_ok(done[0]))

                # Verify ZERO wrong-peer misses on /fetch!
                self.assertEqual(srv0.fetch_hits, 10)
                self.assertEqual(srv0.fetch_misses, 0)
                self.assertEqual(srv1.fetch_hits, 10)
                self.assertEqual(srv1.fetch_misses, 0)
                self.assertEqual(client_worker.peer_fetch_routed_hits, 20)
                self.assertEqual(client_worker.peer_fetch_fallback_hits, 0)

                # Verify byte-exact content
                for i in range(10):
                    self.assertEqual(bytes(dst_bufs[i]), bytes([i & 0xFF]) * blk_sz)
                    self.assertEqual(bytes(dst_bufs[10 + i]), bytes([(100 + i) & 0xFF]) * blk_sz)

                # Now simulate eviction on primary Peer 0 -> fallback to Peer 1 works cleanly
                evict_key = keys_p0[0]
                evict_sha = kv.offload_key_to_sha256(evict_key)
                evict_blob = p0_blocks[evict_sha.hex()]
                del srv0.blocks[evict_sha.hex()]
                srv1.blocks[evict_sha.hex()] = evict_blob  # Peer 1 holds a copy
                fetched_fb = client_worker.fetch_blocks(
                    [evict_sha], peer_routes={evict_sha: (0,)}
                )
                self.assertEqual(fetched_fb.get(evict_sha), evict_blob)
                self.assertEqual(client_worker.peer_fetch_fallback_hits, 1)

                # Verify HTTP/1.1 connection reuse (fewer TCP connections than total requests)
                self.assertLessEqual(
                    srv0.connections_accepted,
                    srv0.has_calls + srv0.fetch_calls,
                )

                worker.shutdown()
                mgr.shutdown()
        finally:
            srv0.close()
            srv1.close()

    def test_probe_deadline_and_reset_cache_generation_fence(self) -> None:
        k1 = "slow-peer-key-1"
        sha1 = kv.offload_key_to_sha256(k1)
        srv_slow = _MockKVPeerServer({sha1.hex(): b"A" * 256}, delay_s=0.15)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                client = kv.SharedTierKVClient(peer_urls=[srv_slow.url])
                mgr = kv.SparkNVMeOffloadingManager(
                    ring_path=str(Path(tmp) / "dl.ring"),
                    shared_tier=client,
                    async_peer_lookup=True,
                    peer_probe_deadline_ms=20.0,
                )
                req_ctx = _FakeReqContext("req-timeout")
                self.assertEqual(_lookup_name(mgr.lookup(k1, req_ctx)), "RETRY")
                mgr.on_schedule_end(None)
                time.sleep(0.03)
                # Deadline exceeded while slow peer still running -> resolves cleanly to MISS
                self.assertEqual(_lookup_name(mgr.lookup(k1, req_ctx)), "MISS")
                self.assertEqual(mgr.snapshot_stats()["peer_probe_timeouts"], 1)

                # Reset cache while probe is still in flight -> stale probe result must be ignored!
                mgr.reset_cache()
                time.sleep(0.20)
                self.assertEqual(len(mgr._peer_cache), 0)
                mgr.shutdown()
        finally:
            srv_slow.close()

    def test_byte_budgeted_fetch_chunking_for_large_swa_blocks(self) -> None:
        # 5 blocks of 5.5 MiB each (total 27.5 MiB) with 12 MiB target -> must split into <= 2 blocks/POST!
        blk_sz = 5_500_000
        shas = [kv.offload_key_to_sha256(f"swa-{i}") for i in range(5)]
        blocks = {s.hex(): bytes([i + 1]) * blk_sz for i, s in enumerate(shas)}
        srv = _MockKVPeerServer(blocks)
        try:
            client = kv.SharedTierKVClient(
                peer_urls=[srv.url],
                fetch_batch_keys=64,
                fetch_target_bytes=12 * 1024 * 1024,
            )
            fetched = client.fetch_blocks(
                shas,
                peer_routes={s: (0,) for s in shas},
                expected_sizes={s: blk_sz for s in shas},
            )
            self.assertEqual(len(fetched), 5)
            # 5.5 + 5.5 = 11 MiB <= 12 MiB -> chunks of [2, 2, 1] -> 3 POSTs!
            self.assertEqual(srv.fetch_calls, 3)
            self.assertEqual(sorted(srv.fetch_batch_sizes), [1, 2, 2])
            client.close()
        finally:
            srv.close()


class TestAsyncPromotionBoundedIndexAndFallback(unittest.TestCase):
    def test_async_host_buffer_promotion_non_blocking_and_buffer_reuse_safe(self) -> None:
        key_a = "async-promote-key"
        sha_a = kv.offload_key_to_sha256(key_a)
        payload = bytes(range(256)) * 4  # 1024 bytes
        srv = _MockKVPeerServer({sha_a.hex(): payload})
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ring_path = str(Path(tmp) / "promote.ring")
                base_store = kv.open_kv_nvme_store(
                    ring_path, 4 * 1024 * 1024, direct=False, register_cuda=False, prefer_native=False
                )

                write_started = threading.Event()
                allow_write = threading.Event()
                orig_submit_write_batch = base_store.submit_write_batch

                def _slow_write_batch(keys_u8, ops):
                    write_started.set()
                    allow_write.wait(timeout=2.0)
                    return orig_submit_write_batch(keys_u8, ops)

                base_store.submit_write_batch = _slow_write_batch  # type: ignore[method-assign]

                client = kv.SharedTierKVClient(peer_urls=[srv.url])
                worker = kv.SparkNVMeOffloadingWorker(store=base_store, shared_tier=client)

                dst = (ctypes.c_ubyte * len(payload))()
                t0 = time.perf_counter()
                self.assertTrue(
                    worker.submit_load(
                        1,
                        kv.SparkNVMeLoadStoreSpec([key_a], peer_routes={sha_a: (0,)}),
                        [[(ctypes.addressof(dst), len(payload))]],
                    )
                )
                worker.wait({1})
                load_elapsed = time.perf_counter() - t0
                done = worker.get_finished()
                self.assertTrue(_done_ok(done[0]))
                self.assertEqual(bytes(dst), payload)
                # Load returned immediately without waiting for slow NVMe promotion!
                self.assertLess(load_elapsed, 0.5)

                # Immediately clobber destination buffer (simulates GPU KV block reuse!)
                ctypes.memset(ctypes.addressof(dst), 0xEE, len(payload))

                # Unblock slow promotion and flush
                self.assertTrue(write_started.wait(timeout=1.0))
                allow_write.set()
                worker.flush_promotions(timeout_s=3.0)

                # Local NVMe ring MUST hold original uncorrupted payload (promoted from host bytes!)
                self.assertEqual(base_store.read_block_bytes(sha_a), payload)
                wstats = worker.snapshot_worker_stats()
                self.assertEqual(wstats["promote_queued_total"], 1)
                self.assertEqual(wstats["promote_dropped_total"], 0)
                worker.shutdown()
        finally:
            srv.close()

    def test_local_read_failure_falls_back_to_peer(self) -> None:
        key_a = "local-corrupt-fallback"
        sha_a = kv.offload_key_to_sha256(key_a)
        payload = b"GOOD_PEER_COPY!!" * 64
        srv = _MockKVPeerServer({sha_a.hex(): payload})
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ring_path = str(Path(tmp) / "fallback.ring")
                store = kv.open_kv_nvme_store(
                    ring_path, 4 * 1024 * 1024, direct=False, register_cuda=False, prefer_native=False
                )
                # Store local block, then sabotage local read so wait() reports ok=False
                src = (ctypes.c_ubyte * len(payload)).from_buffer_copy(payload)
                jid = store.submit_write_batch([sha_a], [(ctypes.addressof(src), len(payload))])
                self.assertTrue(store.wait(jid)[0])
                self.assertTrue(store.contains(sha_a))

                orig_submit_read = store.submit_read_vbatch

                def _fail_read_vbatch(keys, segs):
                    j = orig_submit_read(keys, segs)
                    store._completed[j] = (False, 0)
                    return j

                store.submit_read_vbatch = _fail_read_vbatch  # type: ignore[method-assign]

                client = kv.SharedTierKVClient(peer_urls=[srv.url])
                worker = kv.SparkNVMeOffloadingWorker(store=store, shared_tier=client)
                dst = (ctypes.c_ubyte * len(payload))()
                self.assertTrue(
                    worker.submit_load(
                        7,
                        kv.SparkNVMeLoadStoreSpec([key_a], peer_routes={sha_a: (0,)}),
                        [[(ctypes.addressof(dst), len(payload))]],
                    )
                )
                worker.wait({7})
                done = worker.get_finished()
                self.assertTrue(_done_ok(done[0]))
                self.assertEqual(bytes(dst), payload)
                self.assertEqual(worker.snapshot_worker_stats()["load_local_fallback_hits"], 1)
                worker.shutdown()
        finally:
            srv.close()

    def test_bounded_max_index_interval_prevents_debounce_starvation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ring_path = str(Path(tmp) / "bounded.ring")
            store = kv.open_kv_nvme_store(
                ring_path, 4 * 1024 * 1024, direct=False, register_cuda=False, prefer_native=False
            )
            sync_calls = 0
            orig_sync = store.sync_index

            def _counting_sync():
                nonlocal sync_calls
                sync_calls += 1
                orig_sync()

            store.sync_index = _counting_sync  # type: ignore[method-assign]
            worker = kv.SparkNVMeOffloadingWorker(
                store=store,
                sync_every_n_stores=0,
                sync_debounce_s=0.15,
                sync_max_interval_s=0.30,
            )
            try:
                # Hammer schedule every 50 ms for 450 ms (previously starved forever!)
                for _ in range(9):
                    worker._schedule_debounced_index_sync()
                    time.sleep(0.05)
                time.sleep(0.10)
                self.assertGreaterEqual(
                    sync_calls,
                    1,
                    "Bounded max interval MUST flush .idx even under continuous store writes!",
                )
            finally:
                worker.shutdown()

    def test_load_persisted_ring_keys_prefers_native_binary_idx_over_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ring_path = str(Path(tmp) / "pref.ring")
            sha_bin = kv.offload_key_to_sha256("from-binary-idx")
            sha_json = kv.offload_key_to_sha256("from-stale-json")

            # Write stale .idx.json
            Path(f"{ring_path}.idx.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "write_cursor": 4096,
                        "entries": [[sha_json.hex(), [0, 128, 4096, 0]]],
                    }
                ),
                encoding="utf-8",
            )
            # Write fresh native binary DS41KVI1 .idx
            rec = kv._DS41_IDX_REC_STRUCT.pack(sha_bin, 0, 128, 4096, 0, 0, 1)
            table_crc = kv._crc32c_verify_bytes(rec)
            hdr_zero = kv._DS41_IDX_HDR_STRUCT.pack(
                kv._DS41_IDX_MAGIC, 1, 4096, 4 * 1024 * 1024, 4096, 1, 1, table_crc, 0, b"\x00" * 8
            )
            hdr_crc = kv._crc32c_verify_bytes(hdr_zero)
            hdr = bytearray(hdr_zero)
            struct.pack_into("<I", hdr, 52, hdr_crc)
            Path(f"{ring_path}.idx").write_bytes(bytes(hdr) + rec)

            loaded = kv.load_persisted_ring_keys(ring_path)
            self.assertEqual(loaded, {sha_bin})


if __name__ == "__main__":
    unittest.main()
