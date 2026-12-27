# SPDX-License-Identifier: Apache-2.0
"""Offline stdlib-compatible unit tests for v0.6.2 KV Peer, NVMe Connector, DS41QHB2 Recall, Engram & Sparse CUDA Graph fixes."""

from __future__ import annotations

from collections.abc import Mapping
import ctypes
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCH_PKG_PARENT = REPO_ROOT / "patches"
for _p in (str(REPO_ROOT), str(PATCH_PKG_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _MiniTensor:
    """Minimal pure-Python 1D/2D tensor stand-in for testing ``device_merge`` and coordinator state when ``torch`` is unavailable/blocked."""

    def __init__(self, data, dtype="int64", device="cpu", *, _share: bool = False):
        if isinstance(data, _MiniTensor):
            raw = data._data if _share else data._clone_nested(data._data)
        else:
            raw = data if _share else self._clone_nested(data)
        self._data = raw
        self.dtype = dtype
        self.device = device

    @classmethod
    def _clone_nested(cls, obj):
        if isinstance(obj, list):
            return [cls._clone_nested(x) for x in obj]
        return obj

    @property
    def ndim(self) -> int:
        if isinstance(self._data, list) and self._data and isinstance(self._data[0], list):
            return 2
        return 1

    @property
    def shape(self) -> tuple[int, ...]:
        if self.ndim == 2:
            return (len(self._data), len(self._data[0]) if self._data else 0)
        if isinstance(self._data, list):
            return (len(self._data),)
        return ()

    def to(self, dtype=None, device=None):
        target_dtype = self.dtype if dtype is None else dtype
        target_dev = self.device if device is None else device
        return _MiniTensor(self._data, dtype=target_dtype, device=target_dev)

    def tolist(self):
        return self._clone_nested(self._data)

    def unsqueeze(self, dim: int):
        if self.ndim == 1:
            if dim in (0, -2):
                return _MiniTensor([list(self._data)], dtype=self.dtype, device=self.device)
            return _MiniTensor([[x] for x in self._data], dtype=self.dtype, device=self.device)
        raise NotImplementedError

    def squeeze(self, dim: int):
        if self.ndim == 2 and dim == 1:
            return _MiniTensor([row[0] for row in self._data], dtype=self.dtype, device=self.device)
        raise NotImplementedError

    def clamp(self, min=None, max=None):  # noqa: A002
        def _c(v):
            out = v
            if min is not None and out < min:
                out = min
            if max is not None and out > max:
                out = max
            return out

        if self.ndim == 2:
            return _MiniTensor([[_c(x) for x in row] for row in self._data], self.dtype, self.device)
        return _MiniTensor([_c(x) for x in self._data], self.dtype, self.device)

    def gather(self, dim: int, index: "_MiniTensor"):
        assert self.ndim == 2 and dim == 1
        out = []
        for r_idx, row in enumerate(self._data):
            idx_row = index._data[r_idx]
            out.append([row[int(c)] for c in idx_row])
        return _MiniTensor(out, self.dtype, self.device)

    def copy_(self, other: "_MiniTensor", non_blocking: bool = False):  # noqa: ARG002
        self._data = self._clone_nested(other._data)
        return self

    def fill_(self, val):
        if self.ndim == 2:
            for row in self._data:
                for c in range(len(row)):
                    row[c] = val
        elif isinstance(self._data, list):
            for i in range(len(self._data)):
                self._data[i] = val
        return self

    def zero_(self):
        return self.fill_(0)

    def __setitem__(self, key, val):
        raw_v = val._data if isinstance(val, _MiniTensor) else val
        if isinstance(key, tuple):
            r_sel, c_sel = key
            rows = [self._data[r_sel]] if isinstance(r_sel, int) else self._data[r_sel]
            for row in rows:
                if isinstance(c_sel, slice):
                    for idx in range(*c_sel.indices(len(row))):
                        row[idx] = raw_v
                else:
                    row[c_sel] = raw_v
            return
        if isinstance(key, slice):
            for idx in range(*key.indices(len(self._data))):
                self._data[idx] = raw_v
        else:
            self._data[key] = raw_v

    def __getitem__(self, key):
        if isinstance(key, tuple):
            r_sel, c_sel = key
            rows = self._data[r_sel]
            if isinstance(r_sel, int):
                if isinstance(c_sel, slice):
                    return _MiniSliceView(rows, c_sel, dtype=self.dtype, device=self.device)
                return _MiniTensor(rows[c_sel], self.dtype, self.device)
            if isinstance(c_sel, int):
                return _MiniTensor([r[c_sel] for r in rows], self.dtype, self.device)
            return _MiniTensor([r[c_sel] for r in rows], self.dtype, self.device)
        if self.ndim == 2 and isinstance(key, int):
            return _MiniTensor(self._data[key], self.dtype, self.device, _share=True)
        if self.ndim == 1 and isinstance(key, slice):
            return _MiniSliceView(self._data, key, dtype=self.dtype, device=self.device)
        return _MiniTensor(self._data[key], self.dtype, self.device)

    def _binop(self, other, fn, out_dtype=None):
        dt = self.dtype if out_dtype is None else out_dtype
        if self.ndim == 1:
            if isinstance(other, _MiniTensor):
                if other.ndim == 1:
                    return _MiniTensor([fn(a, b) for a, b in zip(self._data, other._data)], dt, self.device)
            return _MiniTensor([fn(a, other) for a in self._data], dt, self.device)
        if isinstance(other, _MiniTensor):
            r_self, c_self = self.shape
            r_oth, c_oth = other.shape
            rows = max(r_self, r_oth)
            cols = max(c_self, c_oth)
            out = []
            for r in range(rows):
                row_a = self._data[0 if r_self == 1 else r]
                row_b = other._data[0 if r_oth == 1 else r]
                out.append(
                    [
                        fn(
                            row_a[0 if c_self == 1 else c],
                            row_b[0 if c_oth == 1 else c],
                        )
                        for c in range(cols)
                    ]
                )
            return _MiniTensor(out, dt, self.device)
        return _MiniTensor([[fn(x, other) for x in row] for row in self._data], dt, self.device)

    def __sub__(self, other):
        return self._binop(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._binop(other, lambda a, b: b - a)

    def __add__(self, other):
        return self._binop(other, lambda a, b: a + b)

    def __gt__(self, other):
        return self._binop(other, lambda a, b: bool(a > b), "bool")

    def __ge__(self, other):
        return self._binop(other, lambda a, b: bool(a >= b), "bool")

    def __lt__(self, other):
        return self._binop(other, lambda a, b: bool(a < b), "bool")

    def __eq__(self, other):  # type: ignore[override]
        return self._binop(other, lambda a, b: bool(a == b), "bool")

    def __ne__(self, other):  # type: ignore[override]
        return self._binop(other, lambda a, b: bool(a != b), "bool")

    def __and__(self, other):
        return self._binop(other, lambda a, b: bool(a) and bool(b), "bool")

    def __or__(self, other):
        return self._binop(other, lambda a, b: bool(a) or bool(b), "bool")

    def __invert__(self):
        if self.ndim == 2:
            return _MiniTensor([[not bool(x) for x in row] for row in self._data], "bool", self.device)
        return _MiniTensor([not bool(x) for x in self._data], "bool", self.device)


class _MiniSliceView(_MiniTensor):
    """Mutable slice view over a 1D list row inside ``_MiniTensor`` (also full ``_MiniTensor``!)."""

    def __init__(self, backing_list: list, sl: slice, dtype="int64", device="cpu"):
        super().__init__(backing_list[sl], dtype=dtype, device=device)
        self._list = backing_list
        self._sl = sl

    def fill_(self, val):
        super().fill_(val)
        for i in range(*self._sl.indices(len(self._list))):
            self._list[i] = val
        return self

    def zero_(self):
        return self.fill_(0)


def _build_mini_torch_module() -> SimpleNamespace:
    def _zeros(shape, dtype="float32", device="cpu", pin_memory: bool = False):  # noqa: ARG001
        fill = False if dtype == "bool" else (0.0 if dtype == "float32" else 0)
        if len(shape) == 1:
            return _MiniTensor([fill] * shape[0], dtype=dtype, device=device)
        if len(shape) == 3:
            return _MiniTensor(
                [[[fill] * shape[2] for _ in range(shape[1])] for _ in range(shape[0])],
                dtype=dtype,
                device=device,
            )
        return _MiniTensor([[fill] * shape[1] for _ in range(shape[0])], dtype=dtype, device=device)

    def _ones(shape, dtype="float32", device="cpu", pin_memory: bool = False):  # noqa: ARG001
        fill = True if dtype == "bool" else (1.0 if dtype == "float32" else 1)
        if len(shape) == 1:
            return _MiniTensor([fill] * shape[0], dtype=dtype, device=device)
        return _MiniTensor([[fill] * shape[1] for _ in range(shape[0])], dtype=dtype, device=device)

    def _full(shape, val, dtype="int64", device="cpu", pin_memory: bool = False):  # noqa: ARG001
        if len(shape) == 1:
            return _MiniTensor([val] * shape[0], dtype=dtype, device=device)
        return _MiniTensor([[val] * shape[1] for _ in range(shape[0])], dtype=dtype, device=device)

    def _full_like(t: _MiniTensor, val):
        return _full(t.shape, val, dtype=t.dtype, device=t.device)

    def _arange(start: int, end: int | None = None, dtype="int64", device="cpu"):
        vals = list(range(int(start))) if end is None else list(range(int(start), int(end)))
        return _MiniTensor(vals, dtype=dtype, device=device)

    def _maximum(a: _MiniTensor, b: _MiniTensor):
        return a._binop(b, max, a.dtype)

    def _where(cond: _MiniTensor, x: _MiniTensor, y: _MiniTensor):
        if x.ndim == 1:
            return _MiniTensor(
                [xv if bool(cv) else yv for cv, xv, yv in zip(cond._data, x._data, y._data)],
                dtype=x.dtype,
                device=x.device,
            )
        rows, cols = x.shape
        c_rows, c_cols = cond.shape
        out = []
        for r in range(rows):
            crow = cond._data[0 if c_rows == 1 else r]
            out.append(
                [
                    x._data[r][c] if bool(crow[0 if c_cols == 1 else c]) else y._data[r][c]
                    for c in range(cols)
                ]
            )
        return _MiniTensor(out, dtype=x.dtype, device=x.device)

    return SimpleNamespace(
        int64="int64",
        int32="int32",
        float32="float32",
        bool="bool",
        zeros=_zeros,
        ones=_ones,
        full=_full,
        full_like=_full_like,
        arange=_arange,
        maximum=_maximum,
        where=_where,
        cuda=SimpleNamespace(is_available=lambda: False),
    )


class TestV062KVPeerAndConnector(unittest.TestCase):
    def test_zero_background_threads_and_stdlib_only_imports(self) -> None:
        base_threads = threading.active_count()
        mod_names = (
            "patches.spark_ds41_trellismx.nvme_kv_connector",
            "patches.spark_ds41_trellismx.kv_prewarm_hook",
            "patches.spark_ds41_trellismx.cross_session_copy_hook",
            "patches.spark_ds41_trellismx.engram_slru_patch",
            "patches.spark_ds41_trellismx.engram_prefetch_hook",
            "patches.spark_ds41_trellismx.sparse_cudagraph_hook",
            "scripts.kvpeer_v062",
        )
        for name in mod_names:
            mod = importlib.import_module(name)
            self.assertIsNotNone(mod)
        self.assertEqual(
            threading.active_count(),
            base_threads,
            "Modules must NEVER spawn background threads at import time",
        )

    def test_kvpeer_v062_260k_mmap_sorted_unsorted_and_shared_tier_interop(self) -> None:
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            _RO_RING_CACHE,
        )
        from scripts.kvpeer_v062 import (
            ZeroDictKVPeerStore,
            _KVPeerRequestHandler,
            _ThreadedKVPeerServer,
            build_synthetic_ds41_idx,
            run_offline_self_test,
        )

        # 1. Full 260,000-entry zero-dict mmap + SKVB HTTP qualification check
        res = run_offline_self_test(num_entries=260_000)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["entries"], 260_000)
        self.assertLess(res["py_heap_mib"], 5.0)

        # 2. Verify unsorted legacy DS41KVI1 (reserved[0]=0) + SharedTierKVClient interop
        with tempfile.TemporaryDirectory() as tmp:
            ring_path = Path(tmp) / "legacy_ring.bin"
            p0 = b"LEGACY_BLOCK_0_" + (b"X" * 4081)
            p1 = b"LEGACY_BLOCK_1_" + (b"Y" * 4081)
            sampled = build_synthetic_ds41_idx(
                ring_path,
                num_entries=2048,
                live_blocks={0: p0, 2047: p1},
                sorted_flag=False,
            )
            # _RO_RING_CACHE returns a zero-dict Mapping view, not a massive dict
            entries_view = _RO_RING_CACHE.get_entries(str(ring_path))
            self.assertIsInstance(entries_view, Mapping)
            self.assertNotIsInstance(entries_view, dict)
            self.assertEqual(len(entries_view), 2048)
            for sk in sampled:
                self.assertIn(sk.hex(), entries_view)
            self.assertEqual(_RO_RING_CACHE.read_block(str(ring_path), sampled[-1].hex()), p0)

            # Start kvpeer_v062 HTTP server and fetch via SharedTierKVClient
            peer_store = ZeroDictKVPeerStore(ring_path=str(ring_path), prefer_c_lib=True)
            srv = _ThreadedKVPeerServer(
                ("127.0.0.1", 0),
                _KVPeerRequestHandler,
                store=peer_store,
                api_key="peer-secret",
            )
            port = int(srv.server_address[1])
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            client = SharedTierKVClient(
                peer_urls=[f"http://127.0.0.1:{port}"],
                peer_api_key="peer-secret",
            )
            try:
                # sampled[0] and sampled[-1] were swapped for unsorted test
                k_a = sampled[0]
                k_b = sampled[-1]
                k_miss = b"\xee" * 32
                probe_res = client.has_blocks_peer_batch([k_a, k_b, k_miss])
                self.assertEqual(probe_res[k_a], ((0,), True))
                self.assertEqual(probe_res[k_b], ((0,), True))
                self.assertEqual(probe_res[k_miss], ((), True))

                fetched = client.fetch_blocks(
                    [k_a, k_miss, k_b],
                    peer_routes={k_a: (0,), k_b: (0,)},
                    expected_sizes={k_a: 4096, k_b: 4096, k_miss: 4096},
                )
                self.assertEqual(set(fetched.keys()), {k_a, k_b})
                self.assertEqual({fetched[k_a], fetched[k_b]}, {p0, p1})
            finally:
                client.close()
                srv.shutdown()
                srv.server_close()
                peer_store.close()

    def test_p0_failed_load_evicts_present_and_enables_store_repair(self) -> None:
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SparkNVMeOffloadingManager,
            offload_key_to_sha256,
        )

        with tempfile.TemporaryDirectory() as tmp:
            mgr = SparkNVMeOffloadingManager(ring_path=str(Path(tmp) / "ring.bin"))
            try:
                key = "blk-corrupt-1"
                sha = offload_key_to_sha256(key)
                mgr._remember_sha(sha)
                self.assertEqual(str(mgr.lookup(key, None)).endswith("HIT"), True)

                # Prepare load in current generation, then simulate failed load transfer in on_step_end
                req_ctx = SimpleNamespace(req_id="req-1")
                _ = mgr.prepare_load([key], req_ctx)
                failed_transfer = SimpleNamespace(
                    keys=[key],
                    req_context=req_ctx,
                    trigger=None,
                    success=False,
                )
                mgr.on_step_end(SimpleNamespace(transfers=[failed_transfer]))

                # Stale _present entry MUST be evicted so lookup misses and prepare_store repairs!
                self.assertTrue(str(mgr.lookup(key, None)).endswith("MISS"))
                prep = mgr.prepare_store([key], None)
                keys_to_store = (
                    prep["keys_to_store"]
                    if isinstance(prep, dict)
                    else prep.keys_to_store
                )
                self.assertEqual(keys_to_store, [key])
                self.assertEqual(mgr.snapshot_stats()["load_failures_total"], 1)
            finally:
                mgr.shutdown()

    def test_p0_reset_cache_fences_inflight_store_and_async_promotion(self) -> None:
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeOffloadingManager,
            SparkNVMeOffloadingWorker,
            open_kv_nvme_store,
        )

        with tempfile.TemporaryDirectory() as tmp:
            ring_path = str(Path(tmp) / "ring.bin")
            shared_dir = str(Path(tmp) / "shared")
            shared = SharedTierKVClient(shared_dir=shared_dir)
            mgr = SparkNVMeOffloadingManager(ring_path=ring_path, shared_tier=shared)
            store = open_kv_nvme_store(
                ring_path=ring_path,
                capacity_bytes=16 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            wk = SparkNVMeOffloadingWorker(store=store, shared_tier=shared)
            try:
                # 1. Start store before reset_cache(), complete after reset_cache() -> MUST drop!
                k_stale = "blk-pre-reset"
                prep = mgr.prepare_store([k_stale], None)
                spec = prep["store_spec"] if isinstance(prep, dict) else prep.store_spec
                self.assertEqual(spec.generation, 0)

                mgr.reset_cache()
                mgr.complete_store([k_stale], None, success=True, generation=spec.generation)
                self.assertTrue(str(mgr.lookup(k_stale, None)).endswith("MISS"))
                self.assertEqual(mgr.snapshot_stats()["stale_store_drops_total"], 1)

                # 2. Gate async host promotion across reset_cache() -> MUST NOT resurrect!
                gate = threading.Event()
                orig_write = store.submit_write_batch

                def _delayed_write(keys_u8, ops):
                    gate.wait(timeout=2.0)
                    return orig_write(keys_u8, ops)

                store.submit_write_batch = _delayed_write
                sha_prom = b"\x77" * 32
                wk._submit_async_host_promotion([(sha_prom, b"P" * 4096)])
                mgr.reset_cache()
                gate.set()
                wk.flush_promotions(timeout_s=3.0)
                self.assertNotIn(sha_prom, mgr._present)
            finally:
                wk.shutdown()
                mgr.shutdown()

    def test_p0_cuda_fail_closed_guards(self) -> None:
        import patches.spark_ds41_trellismx.nvme_kv_connector as nvc

        # 1. Broken/erroring CUDA runtime must refuse ctypes.string_at / ctypes.memmove
        buf = ctypes.create_string_buffer(b"ABCD" * 16, 64)
        segs = [(ctypes.addressof(buf), 64)]
        with mock.patch.object(nvc, "_get_cudart", return_value=None), mock.patch.object(
            nvc, "_CUDART_ERROR", True
        ):
            self.assertIsNone(nvc._copy_segments_to_bytes(segs))
            self.assertFalse(nvc._copy_bytes_to_segments(b"Z" * 64, segs))

        # 2. Active CUDA process must refuse _PosixFallbackKVStore when native open fails
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                nvc, "_is_cuda_active_or_broken", return_value=True
            ), mock.patch.object(nvc, "load_native_kv_nvme_store_cls", return_value=None):
                with self.assertRaises(RuntimeError):
                    nvc.open_kv_nvme_store(
                        str(Path(tmp) / "ring.bin"),
                        16 * 1024 * 1024,
                        register_cuda=True,
                        prefer_native=True,
                    )

        # 3. _record_ready_event must propagate CUDA Event.record() errors instead of returning None
        class _BrokenEvent:
            def record(self):
                raise RuntimeError("cudaErrorIllegalAddress")

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, Event=_BrokenEvent)
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = nvc.open_kv_nvme_store(
                str(Path(tmp) / "ring2.bin"),
                8 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            wk = nvc.SparkNVMeOffloadingWorker(store=store)
            try:
                with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                    with self.assertRaises(RuntimeError):
                        wk._record_ready_event()
            finally:
                wk.shutdown()

    def test_p1_http_pool_503_single_release_backoff_l3_selfheal_and_byte_bounds(self) -> None:
        from patches.spark_ds41_trellismx.kv_prewarm_hook import execute_kv_blocks_fetch
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeOffloadingManager,
            SparkNVMeOffloadingWorker,
            _PeerHttpPool,
            open_kv_nvme_store,
        )

        # 1. _PeerHttpPool HTTP 503 must NOT double-release (pooled socket remains open & reusable!)
        status_seq = [503, 200]

        class _KeepAlive503Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):  # noqa: N802
                cl = int(self.headers.get("Content-Length", "0"))
                if cl:
                    self.rfile.read(cl)
                code = status_seq.pop(0) if status_seq else 200
                body = b'{"present":[]}'
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), _KeepAlive503Handler)
        port = int(srv.server_address[1])
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        pool = _PeerHttpPool(f"http://127.0.0.1:{port}", timeout_s=2.0, max_conns=2)
        try:
            with self.assertRaises(OSError):
                pool.post("/v1/kv/blocks/has", b"{}", {}, max_response_bytes=4096)
            self.assertEqual(pool._pool.qsize(), 1)
            pooled_conn = pool._pool.queue[0]
            self.assertIsNotNone(
                pooled_conn.sock,
                "Pooled HTTP/1.1 connection must remain open after drained 503 response!",
            )
            st_ok, data_ok = pool.post("/v1/kv/blocks/has", b"{}", {}, max_response_bytes=4096)
            self.assertEqual(st_ok, 200)
            self.assertIn(b"present", data_ok)
        finally:
            pool.close()
            srv.shutdown()
            srv.server_close()

        # 2. Default 150ms probe deadline + progressive 2s / 5s / 15s peer backoff
        with tempfile.TemporaryDirectory() as tmp:
            old_env = os.environ.pop("SPARK_KV_PEER_PROBE_DEADLINE_MS", None)
            try:
                mgr = SparkNVMeOffloadingManager(ring_path=str(Path(tmp) / "r.bin"))
                self.assertAlmostEqual(mgr._peer_probe_deadline_s, 0.150, places=3)
                mgr.shutdown()
            finally:
                if old_env is not None:
                    os.environ["SPARK_KV_PEER_PROBE_DEADLINE_MS"] = old_env

            client = SharedTierKVClient(
                shared_dir=str(Path(tmp) / "l3"),
                peer_urls=["http://127.0.0.1:9"],
            )
            try:
                u = "http://127.0.0.1:9"
                client._record_peer_err(u)
                client._record_peer_err(u)
                self.assertEqual(client._peer_backoff_until[u], 0.0)
                t0 = time.monotonic()
                client._record_peer_err(u)  # fail #3 -> ~2s
                d3 = client._peer_backoff_until[u] - t0
                self.assertTrue(1.5 <= d3 <= 3.0, f"expected ~2s backoff, got {d3}")
                t1 = time.monotonic()
                client._record_peer_err(u)  # fail #4 -> ~5s
                d4 = client._peer_backoff_until[u] - t1
                self.assertTrue(4.0 <= d4 <= 6.5, f"expected ~5s backoff, got {d4}")
                t2 = time.monotonic()
                client._record_peer_err(u)  # fail #5 -> ~15s
                d5 = client._peer_backoff_until[u] - t2
                self.assertTrue(13.5 <= d5 <= 16.5, f"expected ~15s backoff, got {d5}")

                # 3. Corrupt L3 SKV3 file unlinked & self-healed
                sha_c = b"\x42" * 32
                p_c = client._block_path(sha_c.hex())
                assert p_c is not None
                p_c.parent.mkdir(parents=True, exist_ok=True)
                p_c.write_bytes(b"SKV3_CORRUPT_GARBAGE")
                self.assertIsNone(client.read_block_l3(sha_c))
                self.assertFalse(p_c.exists(), "Corrupt SKV3 file must be unlinked on read")
                self.assertEqual(client.l3_corrupt_unlinked, 1)

                # Corrupt existing file overwritten on write_block_l3
                p_c.write_bytes(b"TRUNC")
                self.assertTrue(client.write_block_l3(sha_c, b"HEALTHY_PAYLOAD"))
                self.assertEqual(client.read_block_l3(sha_c), b"HEALTHY_PAYLOAD")
                self.assertEqual(client.l3_corrupt_unlinked, 2)
            finally:
                client.close()

            # 4. Byte-bounded async host promotion (1 MiB cap drops oversized burst items)
            shared2 = SharedTierKVClient(shared_dir=str(Path(tmp) / "l3_b"))
            store2 = open_kv_nvme_store(
                str(Path(tmp) / "ring_b.bin"),
                16 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            wk2 = SparkNVMeOffloadingWorker(
                store=store2,
                shared_tier=shared2,
                max_pending_promotion_bytes=1024 * 1024,
            )
            try:
                oversized_items = [
                    (bytes([i]) * 32, b"Q" * (600 * 1024)) for i in range(3)
                ]
                wk2._submit_async_host_promotion(oversized_items)
                wk2.flush_promotions(timeout_s=3.0)
                wst = wk2.snapshot_worker_stats()
                self.assertEqual(wst["promote_queued_total"], 1)
                self.assertEqual(wst["promote_dropped_total"], 2)
                self.assertGreaterEqual(wst["promote_dropped_bytes_total"], 1_200_000)
            finally:
                wk2.shutdown()

            # 5. execute_kv_blocks_fetch strict SKVB byte budget (57 bytes with 80 missing keys)
            many_keys = [f"{i:064x}" for i in range(80)]
            code, raw_skvb, media = execute_kv_blocks_fetch(
                {"keys": many_keys},
                ring_path=str(Path(tmp) / "nonexistent.bin"),
                shared_dir="",
                max_response_bytes=57,
            )
            self.assertEqual(code, 200)
            self.assertEqual(media, "application/octet-stream")
            assert isinstance(raw_skvb, bytes)
            self.assertLessEqual(len(raw_skvb), 57)

    def test_offnode_kv_and_recall_stats_aggregation_from_ledger(self) -> None:
        from patches.spark_ds41_trellismx import kv_prewarm_hook as kph

        fake_ledger = {
            "processes": [
                {
                    "role": "engine",
                    "hooks": {
                        "nvme_kv_connector": {
                            "status": "on",
                            "detail": {
                                "nvme_managers": [{"resident_blocks": 1234, "hits_total": 99}],
                                "nvme_workers": [{"store_jobs_total": 42}],
                            },
                        },
                        "cross_session_copy_hook": {
                            "status": "on",
                            "detail": {
                                "persist_dir_configured": True,
                                "bank_stats": {"qhash_hits": 17, "resident_entries": 512},
                            },
                        },
                    },
                }
            ]
        }
        with mock.patch(
            "patches.spark_ds41_trellismx.nvme_kv_connector.get_active_nvme_kv_stats",
            return_value=[],
        ), mock.patch(
            "patches.spark_ds41_trellismx.nvme_kv_connector.get_active_nvme_worker_stats",
            return_value=[],
        ), mock.patch(
            "patches.spark_ds41_trellismx.attach_ledger.build_spark_status_payload",
            return_value=fake_ledger,
        ), mock.patch(
            "patches.spark_ds41_trellismx.cross_session_copy_hook.get_existing_cross_session_copy_bank",
            return_value=None,
        ):
            kv_st = kph.execute_kv_stats()
            self.assertEqual(len(kv_st["nvme_managers"]), 1)
            self.assertEqual(kv_st["nvme_managers"][0]["resident_blocks"], 1234)
            self.assertEqual(kv_st["nvme_workers"][0]["store_jobs_total"], 42)

            code, rec_st = kph.execute_recall_stats(persist_dir="", relay_url="")
            self.assertEqual(code, 200)
            self.assertTrue(rec_st["persist_dir_configured"])
            self.assertEqual(rec_st["bank_stats"]["qhash_hits"], 17)


class TestV062BinaryRecallSlotGenAndHooks(unittest.TestCase):
    def test_ds41qhb2_binary_roundtrip_dedup_compactness_and_offthread_sync(self) -> None:
        from patches.spark_ds41_trellismx.cross_session_copy_hook import (
            CrossSessionCopyBank,
            CrossSessionCopyConfig,
            DS41QHB2_MAGIC,
            QHASH_BIN_FILENAME,
            decode_ds41qhb2,
            encode_ds41qhb2,
        )

        # 1. Verify DS41QHB2 deduplicates 4-level continuations (>5x smaller than JSON)
        shared_out = list(range(10_000, 10_600))
        entries = [
            (f"{lvl}:{idx:024x}", 999, shared_out, 1700000000.5)
            for idx in range(32)
            for lvl in ("full", "tail512", "tail128", "tail32")
            for shared_out in [list(range(10_000 + idx, 10_600 + idx))]
        ]
        raw_bin = encode_ds41qhb2(entries, replica_id="replica-a")
        self.assertEqual(raw_bin[:8], DS41QHB2_MAGIC)
        raw_json = json.dumps(
            [{"k": k, "a": a, "c": c, "t": t} for k, a, c, t in entries]
        ).encode("utf-8")
        self.assertLess(len(raw_bin) * 5, len(raw_json))

        decoded = decode_ds41qhb2(raw_bin, max_output_tokens=2048, min_continuation=6)
        self.assertIsNotNone(decoded)
        assert decoded is not None
        self.assertEqual(len(decoded), len(entries))
        self.assertEqual(decoded[0][0], entries[0][0])
        self.assertEqual(decoded[0][2], tuple(entries[0][2]))

        # Corrupting 1 byte in body MUST fail CRC32C closed
        corrupted = bytearray(raw_bin)
        corrupted[-5] ^= 0xFF
        self.assertIsNone(decode_ds41qhb2(bytes(corrupted)))

        # 2. Off-thread background peer sync: probe_qhash NEVER calls sync_from_peers inline!
        with tempfile.TemporaryDirectory() as tmp:
            cfg_a = CrossSessionCopyConfig(
                enabled=True,
                persist_dir=tmp,
                replica_id="replica-a",
                peer_sync_interval_s=0.1,
                persist_debounce_s=0.2,
            )
            cfg_b = CrossSessionCopyConfig(
                enabled=True,
                persist_dir=tmp,
                replica_id="replica-b",
                peer_sync_interval_s=0.1,
                persist_debounce_s=0.2,
            )
            bank_a = CrossSessionCopyBank(cfg_a)
            bank_b = CrossSessionCopyBank(cfg_b)
            try:
                prompt = list(range(200, 280))
                output = list(range(8000, 8030))
                bank_a.record_qhash_completion(prompt, output, persist_now=False)
                # Trigger background daemon on bank_b and verify probe_qhash never blocks on sync_from_peers
                with mock.patch.object(
                    bank_b, "sync_from_peers", wraps=bank_b.sync_from_peers
                ) as spy_sync:
                    _ = bank_b.probe_qhash([1, 2, 3, 4])
                    self.assertEqual(
                        spy_sync.call_count,
                        0,
                        "probe_qhash must NEVER invoke synchronous sync_from_peers on hot path!",
                    )

                # Wait briefly for bank_a background binary flush + bank_b background CoW merge
                deadline = time.monotonic() + 3.0
                hit = None
                while time.monotonic() < deadline:
                    hit = bank_b.probe_qhash(prompt)
                    if hit is not None:
                        break
                    time.sleep(0.05)

                bin_file = Path(tmp) / "replicas" / "replica-a" / QHASH_BIN_FILENAME
                self.assertTrue(bin_file.is_file(), "Background daemon must write qhash_lru_v2.bin")
                self.assertIsNotNone(hit)
                assert hit is not None
                self.assertEqual(hit.continuation, tuple(output))
            finally:
                bank_a.close()
                bank_b.close()

    def test_p0_slot0_req_gen_fencing_blocks_delayed_snapshot_contamination(self) -> None:
        import patches.spark_ds41_trellismx.cross_session_copy_hook as csh

        # Test CPU req_gen fencing in _drain_and_update_cpu (works with OR without real torch!)
        cfg = csh.CrossSessionCopyConfig(
            enabled=True,
            qhash_enabled=True,
            ngram_size=8,
            min_continuation=6,
            lag_steps=0,
            single_tenant=True,
        )
        bank = csh.CrossSessionCopyBank(cfg)

        # Build a lightweight coordinator or real torch coordinator depending on environment
        torch_mod = sys.modules.get("torch")
        has_real_torch = torch_mod is not None
        if not has_real_torch:
            try:
                import torch as _t  # noqa: F401

                has_real_torch = True
            except ImportError:
                has_real_torch = False

        if has_real_torch:
            import torch

            coord = csh.ZeroSyncCrossSessionCoordinator(
                bank=bank, max_reqs=4, lookahead=16, device=torch.device("cpu")
            )
            # Request A occupies Slot 0 (prompt=64 tokens, then generates 14 tokens -> len=78)
            prompt_a = list(range(1000, 1064))
            coord.on_request_added(0, prompt_tokens=prompt_a)
            gen_a = coord._slot_gens[0]
            self.assertGreater(gen_a, 0)

            # Simulate delayed snapshot from Request A at len=78 still sitting in ring slot 0
            all_toks = torch.zeros((4, 128), dtype=torch.int32)
            req_a_full = prompt_a + list(range(9000, 9014))
            all_toks[0, :78] = torch.tensor(req_a_full, dtype=torch.int32)
            t_lens = torch.tensor([78, 0, 0, 0], dtype=torch.int32)
            pending_flag = [False]
            coord.ring._events[1] = SimpleNamespace(
                record=lambda: None, query=lambda: pending_flag[0]
            )
            coord._step_id = 1
            r_slot = coord.ring.enqueue(
                idx_mapping=torch.tensor([0], dtype=torch.int64),
                all_token_ids_gpu=all_toks,
                total_len_gpu=t_lens,
                step_id=1,
                slot_gen_gpu=coord._slot_gen_gpu,
            )
            self.assertEqual(r_slot, 1)

            # Request A finishes while snapshot event is STILL pending (query() == False)
            coord.on_request_finished(0)
            self.assertLess(coord._slot_gens[0], 0)

            # Request B immediately arrives in recycled Slot 0 with a 64-token prompt!
            prompt_b = list(range(2000, 2064))
            coord.on_request_added(0, prompt_tokens=prompt_b)
            gen_b = coord._slot_gens[0]
            self.assertGreater(gen_b, gen_a)
            self.assertEqual(len(coord._slots[0].tokens), 64)

            # Now delayed snapshot from Request A (len=78, gen=gen_a) becomes ready!
            pending_flag[0] = True
            coord._step_id = 2
            drained = coord._drain_and_update_cpu(lag_steps=0)
            self.assertEqual(drained, 1)
            # CRITICAL P0 ASSERTION: Request B's token history MUST stay 64 (never 78!)
            self.assertEqual(len(coord._slots[0].tokens), 64)
            self.assertEqual(coord._slots[0].tokens, prompt_b)
            self.assertGreaterEqual(bank.stats.stale_gen_drops, 1)
        else:
            # Pure-stdlib verification of _drain_and_update_cpu req_gen fence without torch
            coord = object.__new__(csh.ZeroSyncCrossSessionCoordinator)
            coord.bank = bank
            coord.cfg = cfg
            coord.max_reqs = 4
            coord._step_id = 2
            coord._slot_gens = [3, 0, 0, 0]  # Request B (gen=3) owns Slot 0
            prompt_b = list(range(2000, 2064))
            coord._slots = {
                0: csh._SlotState(
                    req_gen=3,
                    prompt_tokens=list(prompt_b),
                    prompt_len=64,
                    tokens=list(prompt_b),
                    last_harvested=64,
                )
            }
            stale_snap = csh.ReadySnapshot(
                step_id=1,
                slots=[0],
                total_lens=[78],
                tails=[list(range(9000, 9064))],
                gens=[1],  # Delayed Request A (gen=1 != 3)
            )
            coord.ring = SimpleNamespace(
                enqueued=1,
                drained=1,
                overruns=0,
                poll_ready=lambda **_kw: [stale_snap],
            )
            drained = coord._drain_and_update_cpu(lag_steps=0)
            self.assertEqual(drained, 1)
            self.assertEqual(len(coord._slots[0].tokens), 64)
            self.assertEqual(coord._slots[0].tokens, prompt_b)
            self.assertEqual(bank.stats.stale_gen_drops, 1)

    def test_p0_device_merge_temperature_none_fail_closed_and_gpu_gen_fence(self) -> None:
        import patches.spark_ds41_trellismx.cross_session_copy_hook as csh

        # Run against real torch when installed, or _MiniTensor when torch is blocked
        use_mini = sys.modules.get("torch") is None
        if use_mini:
            try:
                import torch as _real_t  # noqa: F401

                use_mini = False
            except ImportError:
                use_mini = True

        ctx = (
            mock.patch.dict(sys.modules, {"torch": _build_mini_torch_module()})
            if use_mini
            else mock.MagicMock()
        )
        with ctx:
            import torch

            win = [10, 11, 12, 13, 14, 15, 16, 17]
            if use_mini:
                plan = _MiniTensor([[5, len(win)] + win, [5, len(win)] + win], dtype="int64")
                tlen = _MiniTensor([5, 5], dtype="int32")
                last = _MiniTensor([10, 10], dtype="int32")
                drafts = torch.full((2, 8), -1, dtype="int64")
                conf = torch.zeros((2, 8), dtype="float32")
                planned = torch.zeros((2, 8), dtype="float32")
                p_gen = _MiniTensor([1, 2], dtype="int64")
                l_gen = _MiniTensor([2, 2], dtype="int64")
            else:
                plan = torch.tensor([[5, len(win)] + win, [5, len(win)] + win], dtype=torch.int64)
                tlen = torch.tensor([5, 5], dtype=torch.int32)
                last = torch.tensor([10, 10], dtype=torch.int32)
                drafts = torch.full((2, 8), -1, dtype=torch.int64)
                conf = torch.zeros((2, 8), dtype=torch.float32)
                planned = torch.zeros((2, 8), dtype=torch.float32)
                p_gen = torch.tensor([1, 2], dtype=torch.int64)
                l_gen = torch.tensor([2, 2], dtype=torch.int64)

            # 1. allow_nongreedy=False + temperature_gpu=None MUST fail closed ([False, False])
            _, _, _, mask_ng_off = csh.device_merge(
                plan_gpu=plan,
                total_len_gpu=tlen,
                last_sampled_gpu=last,
                draft_tokens=drafts,
                confidences=conf,
                planned=planned,
                num_draft_steps=5,
                min_continuation=6,
                temperature_gpu=None,
                allow_nongreedy=False,
                has_draft_logits=False,
            )
            self.assertEqual(mask_ng_off.tolist(), [False, False])

            # 2. has_draft_logits=True + temperature_gpu=None MUST fail closed ([False, False])
            _, _, _, mask_dl = csh.device_merge(
                plan_gpu=plan,
                total_len_gpu=tlen,
                last_sampled_gpu=last,
                draft_tokens=drafts,
                confidences=conf,
                planned=planned,
                num_draft_steps=5,
                min_continuation=6,
                temperature_gpu=None,
                allow_nongreedy=True,
                has_draft_logits=True,
            )
            self.assertEqual(mask_dl.tolist(), [False, False])

            # 3. GPU generation mismatch on row 0 (plan_gen=1 != live_gen=2) rejected, row 1 accepted
            _, _, _, mask_gen = csh.device_merge(
                plan_gpu=plan,
                total_len_gpu=tlen,
                last_sampled_gpu=last,
                draft_tokens=drafts,
                confidences=conf,
                planned=planned,
                num_draft_steps=5,
                min_continuation=6,
                temperature_gpu=None,
                allow_nongreedy=True,
                has_draft_logits=False,
                plan_gen_gpu=p_gen,
                live_gen_gpu=l_gen,
            )
            self.assertEqual(mask_gen.tolist(), [False, True])

    def test_dual_window_prompt_dedup_4096_head_8192_tail_zero_cross_gap_ngrams(self) -> None:
        from patches.spark_ds41_trellismx.cross_session_copy_hook import (
            CrossSessionCopyBank,
            CrossSessionCopyConfig,
        )

        cfg = CrossSessionCopyConfig(
            enabled=True,
            ngram_size=8,
            min_continuation=6,
            max_drafts=16,
            index_prompt_head_tokens=4096,
            index_prompt_max_tokens=8192,
        )
        bank = CrossSessionCopyBank(cfg)
        # 16,000-token unique prompt: head=[0..4095], omitted_gap=[4096..7807], tail=[7808..15999]
        long_prompt = list(range(16_000))
        added = bank.ingest_prompt_dedup(long_prompt, stride=1)
        self.assertGreater(added, 12_000)

        # Head n-gram [100..107] -> [108..123] IS indexed
        self.assertEqual(bank.lookup_suffix(long_prompt[100:108], max_len=8), tuple(range(108, 116)))
        # Tail n-gram [15000..15007] -> [15008..15015] IS indexed
        self.assertEqual(
            bank.lookup_suffix(long_prompt[15000:15008], max_len=8),
            tuple(range(15008, 15016)),
        )
        # Middle omitted gap [6000..6007] is NOT indexed
        self.assertIsNone(bank.lookup_suffix(long_prompt[6000:6008]))
        # Cross-gap synthetic n-gram (last 4 of head + first 4 of tail) MUST NOT exist!
        cross_gap = long_prompt[4092:4096] + long_prompt[-8192:-8188]
        self.assertIsNone(bank.lookup_suffix(cross_gap))
        # Nor may the last n-gram near end of head continue into tail[0]!
        self.assertIsNone(bank.lookup_suffix(long_prompt[4088:4096]))

        # Second identical call hits dedup cache
        self.assertEqual(bank.ingest_prompt_dedup(long_prompt, stride=1), 0)
        self.assertEqual(bank.stats.prompt_dedup_skips, 1)

    def test_engram_early_prefetch_retry_segmented_gate_slru_batch_and_cudagraph_cap60(self) -> None:
        from patches.spark_ds41_trellismx.engram_prefetch_hook import (
            EngramSlruConfig,
            install_engram_early_prefetch_hook,
            split_engram_prefetch_by_layer,
        )
        from patches.spark_ds41_trellismx.engram_slru_patch import patch_row_plan_source
        from patches.spark_ds41_trellismx.sparse_cudagraph_hook import (
            SparseCudaGraphConfig,
            V062_CAP60_16_BUCKETS,
            compute_sparse_varlen_decode_shapes,
        )

        # 1. Default SLRU budget is 64 MiB + batched single-call C lookup in _row_plan.h
        old_budget = os.environ.pop("SPARK_ENGRAM_SLRU_BUDGET_MIB", None)
        try:
            self.assertEqual(EngramSlruConfig.from_env().budget_mib, 64.0)
        finally:
            if old_budget is not None:
                os.environ["SPARK_ENGRAM_SLRU_BUDGET_MIB"] = old_budget

        sample_hdr = (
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
            "void plan(ple_plan_t *reader) {\n"
            "    bool use_cache = reader->cache_sets > 0 && (count <= reader->max_lookups || dst_is_cached);\n"
            "    bool check_cache = use_cache && reader->cache_populated > 0;\n"
            "    bool fill_cache = use_cache;\n"
            "        uint32_t frag_miss = PLE_NO_MISS;\n"
            "        if (use_cache) {\n"
            "        }\n"
            "}\n"
        )
        patched_c = patch_row_plan_source(sample_hdr)
        self.assertIn("double total_mib = 64.0;", patched_c)
        self.assertIn("(const int64_t *)(const void *)ids", patched_c)
        self.assertIn("reader->weight_bytes == 256u", patched_c)
        self.assertIn("slru_batched", patched_c)

        # 1b. Strict C99 (`-std=c99 -Werror`) compiler check on both 1209 & 1221 `const char *ids` signatures!
        cc_bin = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc_bin is not None:
            c99_common_prefix = (
                "#define _POSIX_C_SOURCE 200809L\n"
                "#include <errno.h>\n"
                "#include <stdbool.h>\n"
                "#include <stddef.h>\n"
                "#include <stdint.h>\n"
                "#include <stdlib.h>\n"
                "#include <string.h>\n"
                "#include <time.h>\n"
                "#define PLE_CACHE_MAX_LOOKUPS 4096u\n"
                "#define PLE_STEP_DEDUP_SLOTS 64u\n"
                "#define PLE_NO_MISS 0xFFFFFFFFu\n"
                "static inline size_t ple_cache_set_index(int64_t id, size_t mask) {\n"
                "    return ((size_t)id) & mask;\n"
                "}\n"
                "typedef struct {\n"
                "    size_t max_lookups;\n"
                "    size_t max_owned_lookups;\n"
                "    size_t weight_bytes;\n"
                "    size_t scale_bytes;\n"
                "    size_t cache_sets;\n"
                "    size_t cache_populated;\n"
                "    size_t miss_count;\n"
                "    size_t job_count;\n"
                "    bool has_staged_misses;\n"
                "    bool miss_is_prefill;\n"
                "    const char *miss_src_weights;\n"
                "    const char *miss_src_scales;\n"
                "    void *miss_weights;\n"
                "    uint32_t *miss_lookups;\n"
                "    int64_t *miss_ids;\n"
                "    void *miss_scales;\n"
                "    uint64_t cache_hits, cache_misses;\n"
                "} ple_plan_t;\n"
                "static inline void ple_stash_job(ple_plan_t *reader, size_t j) { (void)reader; (void)j; }\n"
                "static inline void ple_plan_release(ple_plan_t *reader) {\n"
                "    free(reader->miss_scales);\n"
                "}\n"
                "static inline int ple_plan_init(ple_plan_t *reader, size_t max_lookups, size_t cache_rows) {\n"
                "    if (cache_rows > 0) {\n"
                "        (void)reader;\n"
                "    }\n"
                "    return 0;\n"
                "}\n"
                "static inline void ple_cache_commit(ple_plan_t *reader) {\n"
                "    if (!reader->miss_count) return;\n"
                "    const char *w_base = reader->miss_src_weights;\n"
                "    const char *s_base = reader->miss_src_scales;\n"
                "    bool is_prefill = reader->miss_is_prefill;\n"
                "    (void)w_base; (void)s_base; (void)is_prefill;\n"
                "}\n"
            )
            c99_1209 = (
                c99_common_prefix
                + "static inline void ple_plan_1209(ple_plan_t *reader, const char *ids, size_t count,\n"
                + "                                 char *dst_weights, char *dst_scales, bool dst_is_cached) {\n"
                + "    int64_t step_seen_id[PLE_STEP_DEDUP_SLOTS];\n"
                + "    memset(step_seen_id, 0xff, sizeof(step_seen_id));\n"
                + "    bool use_cache = reader->cache_sets > 0 && (count <= reader->max_lookups || dst_is_cached);\n"
                + "    bool check_cache = use_cache && reader->cache_populated > 0;\n"
                + "    bool fill_cache = use_cache;\n"
                + "    (void)check_cache;\n"
                + "    for (size_t i = 0; i < count; i++) {\n"
                + "        int64_t id = 0;\n"
                + "        memcpy(&id, ids + i * sizeof(int64_t), sizeof(id));\n"
                + "        uint32_t frag_miss = PLE_NO_MISS;\n"
                + "        if (use_cache) {\n"
                + "            (void)frag_miss;\n"
                + "        }\n"
                + "        (void)frag_miss;\n"
                + "    }\n"
                + "}\n"
            )
            c99_1221 = (
                c99_common_prefix
                + "static inline void ple_plan_1221(ple_plan_t *reader, const char *ids, size_t count,\n"
                + "                                 bool ids_compact, char *dst_weights, char *dst_scales,\n"
                + "                                 bool dst_is_cached) {\n"
                + "    int64_t step_seen_id[PLE_STEP_DEDUP_SLOTS];\n"
                + "    memset(step_seen_id, 0xff, sizeof(step_seen_id));\n"
                + "    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;\n"
                + "    bool use_cache = reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);\n"
                + "    bool check_cache = use_cache && reader->cache_populated > 0;\n"
                + "    bool fill_cache = use_cache;\n"
                + "    (void)check_cache;\n"
                + "    for (size_t slot = 0; slot < count; slot++) {\n"
                + "        int64_t id = 0;\n"
                + "        memcpy(&id, ids + slot * sizeof(int64_t), sizeof(id));\n"
                + "        uint32_t frag_miss = PLE_NO_MISS;\n"
                + "        if (use_cache) {\n"
                + "            (void)frag_miss;\n"
                + "        }\n"
                + "        (void)frag_miss;\n"
                + "    }\n"
                + "}\n"
            )
            with tempfile.TemporaryDirectory() as ctmp:
                for variant_name, raw_c, call_plan in (
                    ("1209", c99_1209, "ple_plan_1209(r, NULL, 0u, NULL, NULL, false);"),
                    ("1221", c99_1221, "ple_plan_1221(r, NULL, 0u, true, NULL, NULL, false);"),
                ):
                    patched_variant = patch_row_plan_source(raw_c)
                    c_file = Path(ctmp) / f"row_plan_{variant_name}.c"
                    c_file.write_text(
                        patched_variant
                        + f"\nint dummy_tu_anchor(ple_plan_t *r) {{ {call_plan} ple_cache_commit(r); ple_plan_release(r); return ple_plan_init(r, 16, 0); }}\n",
                        encoding="utf-8",
                    )
                    proc = subprocess.run(
                        [
                            cc_bin,
                            "-std=c99",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            "-fsyntax-only",
                            str(c_file),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"C99 -Werror check failed for {variant_name}:\n{proc.stderr}",
                    )

        # 2. C++ SLRU out-of-range positive row ID (> kMaxRowId) reported as miss (never false hit)
        so_path = REPO_ROOT / "csrc" / "build" / "libengram_lru_cache.so"
        if so_path.is_file():
            sys.path.insert(0, str(REPO_ROOT / "csrc"))
            from engram_lru_cache import EngramLruCache

            with EngramLruCache(capacity_rows=64, num_shards=1) as cache:
                huge_id = (1 << 58) + 9
                q = (ctypes.c_int64 * 2)(-1, huge_id)
                miss_idx = (ctypes.c_uint32 * 2)()
                miss_ids = (ctypes.c_int64 * 2)()
                n_miss = cache.lookup_batch(1, q, 2, None, None, miss_idx, miss_ids)
                self.assertEqual(n_miss, 1, "Out-of-range positive row ID must report as miss!")
                self.assertEqual(int(miss_idx[0]), 1)
                self.assertEqual(int(miss_ids[0]), huge_id)

        # 3. Post-submit fired=True: transient error on first call MUST retry cleanly on second call
        attempts = [0]
        prefetched_cols: list[Any] = []

        class _Fake2DIds:
            def __getitem__(self, key):
                _sl, col = key
                return f"col_{col}"

        def _flaky_compute():
            attempts[0] += 1
            if attempts[0] == 1:
                raise RuntimeError("transient hash error")
            return _Fake2DIds()

        e0 = SimpleNamespace(
            layer_hash_index=0,
            embed_tokens=SimpleNamespace(
                disk_rows=SimpleNamespace(prefetch=lambda ids: prefetched_cols.append(("L01", ids)))
            ),
            forward=lambda *a, **kw: "ok",
        )
        e1 = SimpleNamespace(
            layer_hash_index=1,
            embed_tokens=SimpleNamespace(
                disk_rows=SimpleNamespace(prefetch=lambda ids: prefetched_cols.append(("L14", ids)))
            ),
            forward=lambda *a, **kw: "ok",
        )
        closures = split_engram_prefetch_by_layer((e0, e1), _flaky_compute)
        with self.assertRaises(RuntimeError):
            closures[0]()
        # Retry at Layer 14 fallback succeeds!
        closures[0]()
        closures[1]()
        self.assertEqual(prefetched_cols, [("L01", "col_0"), ("L14", "col_1")])

        # Segmented prefill gate (`prefill_layer_segment is not None`) skips early L01 wrap
        base_fn_sentinel = lambda: "stock_l14"  # noqa: E731

        class _FakeModelState:
            def _make_engram_prefetch(self, model, input_batch):
                return base_fn_sentinel

        self.assertTrue(install_engram_early_prefetch_hook(model_state_cls=_FakeModelState))
        ms = _FakeModelState()
        seg_model = SimpleNamespace(
            prefill_layer_segment=(0, 20),
            layers=[SimpleNamespace(engram=e0), SimpleNamespace(engram=e1)],
        )
        self.assertIs(ms._make_engram_prefetch(seg_model, None), base_fn_sentinel)

        # 4. Sparse CUDA Graph 16-bucket cap=60 schedule (no 64/72/80/86 even if max_capture_tokens=86!)
        saved_env = {
            k: os.environ.get(k)
            for k in (
                "SPARK_SPARSE_CUDAGRAPH_BUCKETS",
                "CUDAGRAPH_CAPTURE_SIZES",
                "MAX_CUDAGRAPH_CAPTURE_SIZE",
            )
        }
        try:
            os.environ.pop("SPARK_SPARSE_CUDAGRAPH_BUCKETS", None)
            os.environ["CUDAGRAPH_CAPTURE_SIZES"] = ",".join(
                str(x) for x in V062_CAP60_16_BUCKETS
            )
            os.environ["MAX_CUDAGRAPH_CAPTURE_SIZE"] = "60"
            cfg60 = SparseCudaGraphConfig.from_env()
            self.assertTrue(cfg60.explicit_buckets)
            self.assertEqual(cfg60.max_capture_cap, 60)
            shapes60 = compute_sparse_varlen_decode_shapes(
                max_num_reqs=32,
                decode_query_len=32,
                max_capture_tokens=86,
                uniform_query_len=6,
                config=cfg60,
            )
            toks60 = tuple(nt for _, nt in shapes60)
            self.assertEqual(toks60, V062_CAP60_16_BUCKETS)
            self.assertEqual(len(toks60), 16)
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class TestV062Round3AstraAndLabRegressions(unittest.TestCase):
    def test_round3_p0_reset_re_add_stale_store_and_load_fencing(self) -> None:
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeOffloadingManager,
            offload_key_to_sha256,
        )

        with tempfile.TemporaryDirectory() as tmp:
            mgr = SparkNVMeOffloadingManager(ring_path=str(Path(tmp) / "ring.bin"))
            try:
                key = ("block", "same-key-across-reset")
                sha = offload_key_to_sha256(key, namespace=mgr.namespace)

                # 1. Exact P0-4 repro: store(K, g0) -> reset_cache() -> store(K, g1) -> stale complete_store(K, g0)
                out_g0 = mgr.prepare_store([key], None)
                spec_g0 = (
                    out_g0["store_spec"]
                    if isinstance(out_g0, dict)
                    else out_g0.store_spec
                )
                self.assertEqual(spec_g0.generation, 0)

                mgr.reset_cache()  # advances _cache_generation -> 1

                out_g1 = mgr.prepare_store([key], None)
                spec_g1 = (
                    out_g1["store_spec"]
                    if isinstance(out_g1, dict)
                    else out_g1.store_spec
                )
                self.assertEqual(spec_g1.generation, 1)
                self.assertIn(sha, mgr._storing)
                self.assertEqual(mgr._storing[sha][0], 1)

                # Stale explicit-generation complete_store MUST NOT pop g1's _storing or publish g0!
                mgr.complete_store(
                    [key],
                    None,
                    generation=spec_g0.generation,
                    op_id=spec_g0.op_id,
                )
                self.assertIn(sha, mgr._storing)
                self.assertNotIn(sha, mgr._present)
                self.assertEqual(mgr.snapshot_stats()["stale_store_drops_total"], 1)

                # Now g1's legitimate complete_store publishes cleanly
                mgr.complete_store(
                    [key],
                    None,
                    generation=spec_g1.generation,
                    op_id=spec_g1.op_id,
                )
                self.assertNotIn(sha, mgr._storing)
                self.assertIn(sha, mgr._present)
                self.assertEqual(mgr._present[sha][0], 1)

                # 2. Overlapping completely untagged stores across reset_cache() MUST fail closed on ambiguity,
                # whereas distinct req_context / scheduler job_id disambiguates cleanly!
                mgr.reset_cache()  # generation -> 2
                _ = mgr.prepare_store([key], None)  # untagged (2, op_a)
                mgr.reset_cache()  # generation -> 3
                _ = mgr.prepare_store([key], None)  # untagged (3, op_b)

                # Untagged colliding completions are ambiguous -> fail closed (never publish false hit, never wedge _storing)!
                mgr.complete_store([key], None)
                self.assertNotIn(sha, mgr._storing)
                self.assertNotIn(sha, mgr._present)
                mgr.complete_store([key], None)
                self.assertNotIn(sha, mgr._storing)
                self.assertNotIn(sha, mgr._present)

                # With distinct request contexts across reset, g3 is disambiguated cleanly!
                ctx_old = mgr.on_new_request(None)
                _ = mgr.prepare_store([key], ctx_old)
                mgr.reset_cache()  # generation -> 4
                ctx_new = mgr.on_new_request(None)
                _ = mgr.prepare_store([key], ctx_new)
                mgr.complete_store([key], ctx_old)
                self.assertIn(sha, mgr._storing)
                self.assertNotIn(sha, mgr._present)
                mgr.complete_store([key], ctx_new)
                self.assertNotIn(sha, mgr._storing)
                self.assertIn(sha, mgr._present)
                self.assertEqual(mgr._present[sha][0], 4)

                # 3. Stale failed load & stale worker evict_sha MUST NOT evict newer post-reset _present!
                mgr.reset_cache()  # generation -> 5
                _ = mgr.prepare_store([key], None)
                mgr.complete_store([key], None)
                load_spec_g4 = mgr.prepare_load([key], None)
                self.assertEqual(load_spec_g4.generation, 5)

                mgr.reset_cache()  # generation -> 6
                store_out_g5 = mgr.prepare_store([key], None)
                spec_g5 = (
                    store_out_g5["store_spec"]
                    if isinstance(store_out_g5, dict)
                    else store_out_g5.store_spec
                )
                mgr.complete_store([key], None)
                self.assertIn(sha, mgr._present)

                # Stale generation-less failed load from g5 pops single pending load (gen=5 != 6) -> no-op!
                mgr.complete_load([key], None, success=False)
                self.assertIn(sha, mgr._present)
                # Stale worker evict_sha from g5 or older op_id -> no-op!
                self.assertFalse(mgr.evict_sha(sha, expected_generation=5))
                self.assertFalse(
                    mgr.evict_sha(
                        sha,
                        expected_generation=6,
                        max_op_id=int(spec_g5.op_id) - 1,
                    )
                )
                self.assertIn(sha, mgr._present)
                # Current generation & op_id eviction succeeds
                self.assertTrue(
                    mgr.evict_sha(
                        sha,
                        expected_generation=6,
                        max_op_id=int(spec_g5.op_id),
                    )
                )
                self.assertNotIn(sha, mgr._present)
            finally:
                mgr.shutdown()

            # 4. SharedTierKVClient._tier_generation blocks stale in-flight peer probe cache repopulation
            client = SharedTierKVClient(peer_urls=["http://127.0.0.1:9"])
            try:
                sha_p = b"\x88" * 32

                def _clear_mid_probe(peer_idx: int, peer_url: str, chunk_hex: list[str]):
                    client.clear_peer_cache()
                    return peer_idx, set(chunk_hex), True

                with mock.patch.object(
                    client, "_probe_one_peer_has", side_effect=_clear_mid_probe
                ):
                    res = client.has_blocks_peer_batch([sha_p])
                self.assertEqual(res[sha_p], ((0,), True))
                self.assertNotIn(
                    sha_p.hex(),
                    client._peer_has_cache,
                    "In-flight probe across clear_peer_cache() must not repopulate _peer_has_cache!",
                )
            finally:
                client.close()

    def test_round3_kvpeer_backlog_relay_has_forwarding_and_unconfirmed_miss(self) -> None:
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            encode_skv3_block,
        )
        from scripts.kvpeer_v062 import (
            ZeroDictKVPeerStore,
            _KVPeerRequestHandler,
            _ThreadedKVPeerServer,
        )

        # #365 P1: listen backlog must be >= 256 for 32-thread burst probes
        self.assertGreaterEqual(_ThreadedKVPeerServer.request_queue_size, 256)

        with tempfile.TemporaryDirectory() as tmp:
            up_l3 = Path(tmp) / "upstream_l3"
            rel_l3 = Path(tmp) / "relay_l3"
            sha_up = (b"\x11" * 32).hex()
            sha_local = (b"\x22" * 32).hex()
            sha_miss = (b"\x33" * 32).hex()

            p_up = up_l3 / "blocks" / sha_up[:2] / f"{sha_up}.kv"
            p_up.parent.mkdir(parents=True, exist_ok=True)
            p_up.write_bytes(encode_skv3_block(b"UPSTREAM_BLOCK_DATA"))

            p_loc = rel_l3 / "blocks" / sha_local[:2] / f"{sha_local}.kv"
            p_loc.parent.mkdir(parents=True, exist_ok=True)
            p_loc.write_bytes(encode_skv3_block(b"RELAY_LOCAL_BLOCK_DATA"))

            up_store = ZeroDictKVPeerStore(
                ring_path=str(Path(tmp) / "up_none.bin"),
                shared_dir=str(up_l3),
            )
            up_srv = _ThreadedKVPeerServer(
                ("127.0.0.1", 0), _KVPeerRequestHandler, store=up_store
            )
            up_port = int(up_srv.server_address[1])
            up_th = threading.Thread(target=up_srv.serve_forever, daemon=True)
            up_th.start()

            rel_store = ZeroDictKVPeerStore(
                ring_path=str(Path(tmp) / "rel_none.bin"),
                shared_dir=str(rel_l3),
            )
            rel_srv = _ThreadedKVPeerServer(
                ("127.0.0.1", 0),
                _KVPeerRequestHandler,
                store=rel_store,
                relay_url=f"http://127.0.0.1:{up_port}",
            )
            rel_port = int(rel_srv.server_address[1])
            rel_th = threading.Thread(target=rel_srv.serve_forever, daemon=True)
            rel_th.start()

            client = SharedTierKVClient(peer_urls=[f"http://127.0.0.1:{rel_port}"])
            try:
                # 1. Healthy upstream: relay forwards unresolved `/has` keys and merges hits!
                res_ok = client.has_blocks_peer_batch(
                    [
                        bytes.fromhex(sha_local),
                        bytes.fromhex(sha_up),
                        bytes.fromhex(sha_miss),
                    ]
                )
                self.assertEqual(res_ok[bytes.fromhex(sha_local)], ((0,), True))
                self.assertEqual(res_ok[bytes.fromhex(sha_up)], ((0,), True))
                self.assertEqual(res_ok[bytes.fromhex(sha_miss)], ((), True))

                # 2. Stop upstream -> relay error must return 502 (no local hits) or unconfirmed=True (partial local hits)
                up_srv.shutdown()
                up_srv.server_close()
                up_store.close()
                client.clear_peer_cache()

                conn = http.client.HTTPConnection("127.0.0.1", rel_port, timeout=2.0)
                try:
                    conn.request(
                        "POST",
                        "/v1/kv/blocks/has",
                        body=json.dumps({"keys": [sha_up]}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    resp502 = conn.getresponse()
                    _ = resp502.read()
                    self.assertEqual(resp502.status, 502)

                    conn.request(
                        "POST",
                        "/v1/kv/blocks/has",
                        body=json.dumps({"keys": [sha_local, sha_up]}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    resp200 = conn.getresponse()
                    payload200 = json.loads(resp200.read().decode("utf-8"))
                    self.assertEqual(resp200.status, 200)
                    self.assertEqual(payload200["present"], [sha_local])
                    self.assertTrue(payload200.get("unconfirmed"))
                    self.assertTrue(payload200.get("relay_error"))
                finally:
                    conn.close()

                res_degraded = client.has_blocks_peer_batch(
                    [bytes.fromhex(sha_local), bytes.fromhex(sha_up)]
                )
                self.assertEqual(res_degraded[bytes.fromhex(sha_local)], ((0,), True))
                self.assertEqual(
                    res_degraded[bytes.fromhex(sha_up)],
                    ((), False),
                    "Unresolved key during relay failure must NEVER be marked confirmed miss!",
                )
            finally:
                client.close()
                rel_srv.shutdown()
                rel_srv.server_close()
                rel_store.close()

    def test_round3_mmap_idx_view_lease_single_copy_promotion_and_null_seg_guard(self) -> None:
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeOffloadingWorker,
            _RO_RING_CACHE,
            load_native_kv_nvme_store_cls,
            open_kv_nvme_store,
        )
        from scripts.kvpeer_v062 import build_synthetic_ds41_idx

        with tempfile.TemporaryDirectory() as tmp:
            # 1. _MmapBinaryIdxView ref-counted lease prevents close-under-reader on retire()
            leased_ring = Path(tmp) / "leased.bin"
            sampled = build_synthetic_ds41_idx(
                leased_ring,
                num_entries=64,
                live_blocks={0: b"LEASED_PAYLOAD_" + (b"L" * 4081)},
                sorted_flag=True,
            )
            sha_k = sampled[0]
            view = _RO_RING_CACHE._load_binary_idx(Path(f"{leased_ring}.idx"))
            self.assertIsNotNone(view)
            assert view is not None
            self.assertTrue(view.acquire())
            # Retire while reader still holds lease -> lookup MUST still succeed!
            view.retire()
            rec_lookup = view.lookup_raw_full(sha_k)
            self.assertIsNotNone(rec_lookup)
            assert rec_lookup is not None
            self.assertEqual(rec_lookup[1], 4096)
            self.assertFalse(view._closed)
            # Final release closes mmap cleanly and rejects subsequent acquire()/lookup
            view.release()
            self.assertTrue(view._closed)
            self.assertFalse(view.acquire())
            self.assertIsNone(view.lookup_raw_full(sha_k))

            # 2. Single-copy bytearray + from_buffer host promotion clears caller list refs immediately
            prom_shared = SharedTierKVClient(shared_dir=str(Path(tmp) / "prom_l3"))
            store = open_kv_nvme_store(
                str(Path(tmp) / "prom.bin"),
                8 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            wk = SparkNVMeOffloadingWorker(store=store, shared_tier=prom_shared)
            try:
                sha_prom = b"\x9a" * 32
                payload = b"SINGLE_COPY_PROMOTE_" * 200  # 4000 bytes
                caller_items = [(sha_prom, payload)]
                wk._submit_async_host_promotion(caller_items)
                self.assertEqual(
                    caller_items[0],
                    (b"", b""),
                    "_submit_async_host_promotion must release caller list item references immediately!",
                )
                wk.flush_promotions(timeout_s=3.0)
                self.assertEqual(store.read_block_bytes(sha_prom), payload)
            finally:
                wk.shutdown()
                prom_shared.close()

            # 3. Native C++ KVNVMeStore pre-enqueue null/zero segment rejection (#364 P1)
            native_cls = load_native_kv_nvme_store_cls()
            if native_cls is not None:
                try:
                    nstore = native_cls(
                        ring_path=str(Path(tmp) / "native_null.bin"),
                        capacity_bytes=8 * 1024 * 1024,
                        direct=False,
                        register_cuda=False,
                    )
                except (FileNotFoundError, OSError):
                    nstore = None
                if nstore is not None:
                    try:
                        with self.assertRaises((OSError, RuntimeError, ValueError)):
                            nstore.submit_write_batch([b"\xaa" * 32], [(0, 4096)])
                        with self.assertRaises((OSError, RuntimeError, ValueError)):
                            nstore.submit_write_vbatch([b"\xbb" * 32], [[(0, 4096)]])
                    finally:
                        nstore.close()

    def test_round3_recall_single_registration_tp_parity_fork_lock_and_live_cow_journal(self) -> None:
        import patches.spark_ds41_trellismx.cross_session_copy_hook as csh

        # 1. Post-fork qhash._lock reset prevents child deadlock when parent forked mid-lock!
        cfg_fork = csh.CrossSessionCopyConfig(enabled=True)
        bank_fork = csh.CrossSessionCopyBank(cfg_fork)
        bank_fork.qhash._lock.acquire()
        # Simulate child process post-fork handler (do NOT release old lock object)
        bank_fork._on_fork_in_child()
        acquired = bank_fork.qhash._lock.acquire(blocking=False)
        self.assertTrue(acquired, "_on_fork_in_child must reinitialize self.qhash._lock!")
        bank_fork.qhash._lock.release()

        # 2. Off-lock CoW live mutation journal preserves concurrent completions without in-lock rebuild
        with tempfile.TemporaryDirectory() as tmp:
            cfg_cow = csh.CrossSessionCopyConfig(
                enabled=True,
                persist_dir=tmp,
                replica_id="rep-cow",
                min_continuation=6,
            )
            bank_cow = csh.CrossSessionCopyBank(cfg_cow)
            try:
                disk_prompt = list(range(500, 540))
                disk_out = list(range(7000, 7012))
                bank_cow.record_qhash_completion(disk_prompt, disk_out, persist_now=True)

                bank_reader = csh.CrossSessionCopyBank(
                    csh.CrossSessionCopyConfig(
                        enabled=True,
                        persist_dir=tmp,
                        replica_id="rep-cow",
                        min_continuation=6,
                    )
                )
                try:
                    # Clear bank_reader and inject a live completion MID-CoW while _live_journal is active!
                    bank_reader.clear()
                    live_prompt = list(range(900, 940))
                    live_out = list(range(8100, 8112))
                    orig_apply = csh.QHashStore._apply_parsed_entries_to_maps
                    injected = [False]

                    def _inject_live_during_cow(*args, **kwargs):
                        res = orig_apply(*args, **kwargs)
                        if not injected[0]:
                            injected[0] = True
                            bank_reader.record_qhash_completion(
                                live_prompt, live_out, persist_now=False
                            )
                        return res

                    with mock.patch.object(
                        csh.QHashStore,
                        "_apply_parsed_entries_to_maps",
                        side_effect=_inject_live_during_cow,
                    ):
                        loaded = bank_reader.qhash.load_from_disk(force_update=True)
                    self.assertGreater(loaded, 0)
                    self.assertTrue(injected[0])
                    hit_disk = bank_reader.probe_qhash(disk_prompt)
                    hit_live = bank_reader.probe_qhash(live_prompt)
                    self.assertIsNotNone(hit_disk)
                    self.assertIsNotNone(hit_live)
                    assert hit_disk is not None and hit_live is not None
                    self.assertEqual(hit_disk.continuation, tuple(disk_out))
                    self.assertEqual(hit_live.continuation, tuple(live_out))
                finally:
                    bank_reader.close()
            finally:
                bank_cow.close()

        # 3. Single req_gen registration owner across both call orderings + TP empty-prompt parity
        use_mini = sys.modules.get("torch") is None
        if use_mini:
            try:
                import torch as _real_t  # noqa: F401

                use_mini = False
            except ImportError:
                use_mini = True

        ctx = (
            mock.patch.dict(sys.modules, {"torch": _build_mini_torch_module()})
            if use_mini
            else mock.MagicMock()
        )
        with ctx:
            cfg = csh.CrossSessionCopyConfig(
                enabled=True, min_continuation=6, single_tenant=True
            )
            bank0 = csh.CrossSessionCopyBank(cfg)
            bank1 = csh.CrossSessionCopyBank(cfg)
            known_prompt = list(range(300, 332))
            known_out = list(range(6000, 6012))
            bank0.record_qhash_completion(known_prompt, known_out, persist_now=False)

            class _FakeDrafter:
                lookahead = 8
                num_draft_steps = 5

                def __init__(self, req_states):
                    self.req_states = req_states
                    self.drafts = None

                def add_request(self, req_idx: int) -> None:
                    return None

                def prepare_alloc(self, *a, **kw):
                    return None

                def propose(self, _idx, d, c, *a, **kw):
                    return d, c, None

            nested_mode = [True]

            class _FakeRunner:
                def __init__(self, req_states, drafter):
                    self.req_states = req_states
                    self.copy_drafter = drafter
                    self.sampler = None
                    self.speculator = None
                    self.speculative_config = None

                def add_requests(self, sched_out):
                    if nested_mode[0]:
                        for nr in sched_out.scheduled_new_reqs:
                            slot = self.req_states.req_id_to_index[nr.req_id]
                            self.copy_drafter.add_request(slot)

                def _remove_request(self, req_id: str):
                    return None

            self.assertTrue(
                csh.install_cross_session_copy_hook(
                    copy_drafter_cls=_FakeDrafter,
                    model_runner_cls=_FakeRunner,
                    bank=bank0,
                )
            )

            # Build Rank 0 and Rank 1 drafter+runner pairs (simulating deferred .np -> None during add_request)
            rs0 = SimpleNamespace(max_num_reqs=4, req_id_to_index={"r0": 0, "r1": 1})
            rs1 = SimpleNamespace(max_num_reqs=4, req_id_to_index={"r0": 0, "r1": 1})
            dr0 = _FakeDrafter(rs0)
            dr1 = _FakeDrafter(rs1)
            dr0._ds41_xs_coordinator = csh.ZeroSyncCrossSessionCoordinator(
                bank=bank0, max_reqs=4, lookahead=8, device=None, tp_rank=0, tp_world_size=2
            )
            dr1._ds41_xs_coordinator = csh.ZeroSyncCrossSessionCoordinator(
                bank=bank1, max_reqs=4, lookahead=8, device=None, tp_rank=1, tp_world_size=2
            )
            run0 = _FakeRunner(rs0, dr0)
            run1 = _FakeRunner(rs1, dr1)

            # Order A: nested copy_drafter.add_request inside runner.add_requests -> req_gen advances ONCE!
            nested_mode[0] = True
            sched_a = SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(req_id="r0", prompt_token_ids=known_prompt)
                ]
            )
            run0.add_requests(sched_a)
            run1.add_requests(sched_a)
            self.assertEqual(dr0._ds41_xs_coordinator._slot_gens[0], 1)
            self.assertEqual(dr1._ds41_xs_coordinator._slot_gens[0], 1)
            self.assertEqual(dr0._ds41_xs_coordinator._next_req_gen, 2)
            self.assertEqual(dr1._ds41_xs_coordinator._next_req_gen, 2)
            self.assertEqual(
                dr0._ds41_xs_coordinator._slots[0].prompt_tokens, known_prompt
            )
            self.assertIsNotNone(dr0._ds41_xs_coordinator._slots[0].qhash_match)

            # Order B: runner.add_requests runs BEFORE copy_drafter.add_request -> req_gen STILL advances ONCE!
            nested_mode[0] = False
            sched_b = SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(req_id="r1", prompt_token_ids=known_prompt)
                ]
            )
            run0.add_requests(sched_b)
            run1.add_requests(sched_b)
            dr0.add_request(1)
            dr1.add_request(1)
            self.assertEqual(dr0._ds41_xs_coordinator._slot_gens[1], 2)
            self.assertEqual(dr1._ds41_xs_coordinator._slot_gens[1], 2)
            self.assertEqual(dr0._ds41_xs_coordinator._next_req_gen, 3)
            self.assertEqual(dr1._ds41_xs_coordinator._next_req_gen, 3)
            self.assertEqual(
                dr0._ds41_xs_coordinator._slots[1].prompt_tokens, known_prompt
            )
            self.assertIsNotNone(dr0._ds41_xs_coordinator._slots[1].qhash_match)

            # Fallback class without CopyDrafter.add_request: empty prompt advances Rank 0 & Rank 1 identically!
            class _NoAddDrafter:
                lookahead = 8
                num_draft_steps = 5

                def __init__(self, req_states):
                    self.req_states = req_states
                    self.drafts = None

                def prepare_alloc(self, *a, **kw):
                    return None

                def propose(self, _idx, d, c, *a, **kw):
                    return d, c, None

            class _NoAddRunner:
                def __init__(self, req_states, drafter):
                    self.req_states = req_states
                    self.copy_drafter = drafter
                    self.sampler = None
                    self.speculator = None
                    self.speculative_config = None

                def add_requests(self, sched_out):
                    return None

                def _remove_request(self, req_id: str):
                    return None

            self.assertTrue(
                csh.install_cross_session_copy_hook(
                    copy_drafter_cls=_NoAddDrafter,
                    model_runner_cls=_NoAddRunner,
                    bank=bank0,
                )
            )
            nd0 = _NoAddDrafter(rs0)
            nd1 = _NoAddDrafter(rs1)
            nd0._ds41_xs_coordinator = csh.ZeroSyncCrossSessionCoordinator(
                bank=bank0, max_reqs=4, lookahead=8, device=None, tp_rank=0, tp_world_size=2
            )
            nd1._ds41_xs_coordinator = csh.ZeroSyncCrossSessionCoordinator(
                bank=bank1, max_reqs=4, lookahead=8, device=None, tp_rank=1, tp_world_size=2
            )
            nr0 = _NoAddRunner(rs0, nd0)
            nr1 = _NoAddRunner(rs1, nd1)
            sched_empty = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="r0", prompt_token_ids=[])]
            )
            nr0.add_requests(sched_empty)
            nr1.add_requests(sched_empty)
            self.assertEqual(nd0._ds41_xs_coordinator._slot_gens[0], 1)
            self.assertEqual(nd1._ds41_xs_coordinator._slot_gens[0], 1)

    def test_round3_engram_active_prefill_segment_and_prewarm_priority(self) -> None:
        import asyncio

        from patches.spark_ds41_trellismx.engram_prefetch_hook import (
            _is_segmented_prefill_active,
            install_engram_early_prefetch_hook,
        )
        from patches.spark_ds41_trellismx.kv_prewarm_hook import execute_kv_prewarm

        # 1. _active_prefill_segment (v061_upstream/model.py attribute) & _paused_prefill_carry gate early L01 wrap
        self.assertFalse(_is_segmented_prefill_active(SimpleNamespace()))
        self.assertTrue(
            _is_segmented_prefill_active(
                SimpleNamespace(_active_prefill_segment=("req-1", (0, 20), False))
            )
        )
        self.assertTrue(
            _is_segmented_prefill_active(
                SimpleNamespace(_paused_prefill_carry={"req-1": object()})
            )
        )

        base_sentinel = lambda: "stock_l14"  # noqa: E731

        class _FakeMS2:
            def _make_engram_prefetch(self, model, input_batch):
                return base_sentinel

        e0 = SimpleNamespace(
            layer_hash_index=0,
            embed_tokens=SimpleNamespace(disk_rows=SimpleNamespace(prefetch=lambda _x: None)),
            forward=lambda *a, **kw: None,
        )
        e1 = SimpleNamespace(
            layer_hash_index=1,
            embed_tokens=SimpleNamespace(disk_rows=SimpleNamespace(prefetch=lambda _x: None)),
            forward=lambda *a, **kw: None,
        )
        self.assertTrue(install_engram_early_prefetch_hook(model_state_cls=_FakeMS2))
        ms2 = _FakeMS2()
        active_seg_model = SimpleNamespace(
            _active_prefill_segment=("req-1", (0, 20), False),
            layers=[SimpleNamespace(engram=e0), SimpleNamespace(engram=e1)],
        )
        self.assertIs(ms2._make_engram_prefetch(active_seg_model, None), base_sentinel)

        # 2. execute_kv_prewarm assigns background priority=+5 by default (#364 P2)
        captured_priorities: list[Any] = []

        class _MockChatReq:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.priority = kwargs.get("priority")

        class _MockChatServing:
            async def create_chat_completion(self, req_obj, raw_request):
                captured_priorities.append(("chat", req_obj.priority))
                return SimpleNamespace(
                    usage=SimpleNamespace(
                        prompt_tokens=64,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=48),
                    )
                )

            async def create_completion(self, req_obj, raw_request):
                captured_priorities.append(("comp", req_obj.priority))
                return SimpleNamespace(
                    usage=SimpleNamespace(
                        prompt_tokens=32,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=16),
                    )
                )

        srv_handler = _MockChatServing()
        status_chat, body_chat = asyncio.run(
            execute_kv_prewarm(
                {"messages": [{"role": "user", "content": "hello"}]},
                chat_handler=srv_handler,
                chat_request_cls=_MockChatReq,
            )
        )
        status_comp, body_comp = asyncio.run(
            execute_kv_prewarm(
                {"prompt": "hello raw"},
                completion_handler=srv_handler,
                completion_request_cls=_MockChatReq,
            )
        )
        self.assertEqual(status_chat, 200)
        self.assertEqual(body_chat["status"], "prewarmed")
        self.assertEqual(status_comp, 200)
        self.assertEqual(body_comp["status"], "prewarmed")
        self.assertEqual(captured_priorities, [("chat", 5), ("comp", 5)])


class TestV062Round4AstraAdversarialRegressions(unittest.TestCase):
    def test_round4_p0_4_reversed_untagged_on_step_end_scheduler_job_hook_and_unmatched_load(
        self,
    ) -> None:
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SparkNVMeOffloadingManager,
            install_offloading_scheduler_job_hook,
            offload_key_to_sha256,
        )

        with tempfile.TemporaryDirectory() as tmp:
            mgr = SparkNVMeOffloadingManager(ring_path=str(Path(tmp) / "r4.bin"))
            try:
                key = ("blk", "round4-p0-4")
                sha = offload_key_to_sha256(key, namespace=mgr.namespace)

                # 1. Exact Astra Round-4 reproduction via actual `on_step_end`:
                # store(K, g0) -> reset -> store(K, g1) -> complete(g1, FAIL) -> complete(g0, SUCCESS)
                # MUST NEVER publish a false hit into _present[K]!
                for ctx_factory in (
                    lambda: None,
                    lambda: SimpleNamespace(),  # anonymous object without req_id
                    lambda: SimpleNamespace(req_id="same-req"),
                ):
                    mgr.reset_cache()
                    _ = mgr.prepare_store([key], ctx_factory(), trigger="ON_COMPUTE")
                    mgr.reset_cache()
                    _ = mgr.prepare_store([key], ctx_factory(), trigger="ON_COMPUTE")
                    mgr.on_step_end(
                        SimpleNamespace(
                            transfers=[
                                SimpleNamespace(
                                    keys=[key],
                                    req_context=ctx_factory(),
                                    trigger="ON_COMPUTE",
                                    success=False,
                                ),
                                SimpleNamespace(
                                    keys=[key],
                                    req_context=ctx_factory(),
                                    trigger="ON_COMPUTE",
                                    success=True,
                                ),
                            ]
                        )
                    )
                    self.assertNotIn(
                        sha,
                        mgr._present,
                        "Reversed untagged complete(g1,FAIL)->complete(g0,SUCCESS) MUST NOT publish false hit!",
                    )
                    self.assertNotIn(sha, mgr._storing)

                # 1b. Real vLLM RequestOffloadingContext defines `__slots__ = ()` (no `__dict__`):
                # `on_new_request` must return an isinstance-compatible tagged context that disambiguates across reset!
                import patches.spark_ds41_trellismx.nvme_kv_connector as nvc_mod

                class _SlottedRequestOffloadingContext:
                    __slots__ = ()

                with mock.patch.object(nvc_mod, "_HAS_VLLM_OFFLOAD", True), mock.patch.object(
                    nvc_mod,
                    "_RequestOffloadingContext",
                    _SlottedRequestOffloadingContext,
                    create=True,
                ), mock.patch.object(
                    nvc_mod,
                    "_PrepareStoreOutput",
                    lambda **kw: SimpleNamespace(**kw),
                    create=True,
                ):
                    mgr.reset_cache()
                    slotted_old = mgr.on_new_request(None)
                    self.assertIsInstance(slotted_old, _SlottedRequestOffloadingContext)
                    _ = mgr.prepare_store([key], slotted_old, trigger="ON_COMPUTE")
                    mgr.reset_cache()
                    slotted_new = mgr.on_new_request(None)
                    self.assertIsInstance(slotted_new, _SlottedRequestOffloadingContext)
                    _ = mgr.prepare_store([key], slotted_new, trigger="ON_COMPUTE")
                    mgr.complete_store([key], slotted_old, trigger="ON_COMPUTE", success=True)
                    self.assertIn(sha, mgr._storing)
                    self.assertNotIn(sha, mgr._present)
                    mgr.complete_store([key], slotted_new, trigger="ON_COMPUTE", success=True)
                    self.assertNotIn(sha, mgr._storing)
                    self.assertIn(sha, mgr._present)

                # 2. Scheduler-owned job-to-operation hook (OffloadingConnectorScheduler in scheduler process):
                # Binds job_id in build_connector_meta and stages completed job_ids in update_connector_output
                # even when IOCompletion has NO job_id/generation/op_id fields!
                class _FakeOffloadScheduler:
                    def __init__(self, manager):
                        self.manager = manager
                        self._inflight: dict[int, tuple[list[Any], Any, Any]] = {}

                    def build_connector_meta(self, jobs_to_send):
                        # jobs_to_send: list of (job_id, spec, req_ctx, trigger)
                        transfers = []
                        for jid, spec, rctx, trig in jobs_to_send:
                            self._inflight[jid] = (list(spec.keys), rctx, trig)
                            transfers.append((jid, spec))
                        return SimpleNamespace(transfers=transfers)

                    def update_connector_output(self, connector_output):
                        io_comps = []
                        for tr in connector_output.finished_transfers:
                            keys_i, rctx_i, trig_i = self._inflight.pop(tr.job_id)
                            # Frozen-style untagged IOCompletion (no job_id, no generation, no op_id)
                            io_comps.append(
                                SimpleNamespace(
                                    keys=keys_i,
                                    req_context=rctx_i,
                                    trigger=trig_i,
                                    success=tr.success,
                                )
                            )
                        return self.manager.on_step_end(SimpleNamespace(transfers=io_comps))

                self.assertTrue(install_offloading_scheduler_job_hook(_FakeOffloadScheduler))
                sched = _FakeOffloadScheduler(mgr)

                # 2a. Out-of-order (g1=job 201 FAIL, then g0=job 200 SUCCESS) -> ZERO false hit!
                mgr.reset_cache()
                out0 = mgr.prepare_store([key], None, trigger="ON_COMPUTE")
                spec0 = out0["store_spec"] if isinstance(out0, dict) else out0.store_spec
                sched.build_connector_meta([(200, spec0, None, "ON_COMPUTE")])

                mgr.reset_cache()
                out1 = mgr.prepare_store([key], None, trigger="ON_COMPUTE")
                spec1 = out1["store_spec"] if isinstance(out1, dict) else out1.store_spec
                sched.build_connector_meta([(201, spec1, None, "ON_COMPUTE")])

                sched.update_connector_output(
                    SimpleNamespace(
                        finished_transfers=[
                            SimpleNamespace(job_id=201, success=False),
                            SimpleNamespace(job_id=200, success=True),
                        ]
                    )
                )
                self.assertNotIn(sha, mgr._present)
                self.assertNotIn(sha, mgr._storing)

                # 2b. Out-of-order (g0=job 300 FAIL, then g1=job 301 SUCCESS) -> g1 publishes cleanly!
                mgr.reset_cache()
                out0b = mgr.prepare_store([key], None, trigger="ON_COMPUTE")
                spec0b = out0b["store_spec"] if isinstance(out0b, dict) else out0b.store_spec
                sched.build_connector_meta([(300, spec0b, None, "ON_COMPUTE")])

                mgr.reset_cache()
                cur_g = mgr._cache_generation
                out1b = mgr.prepare_store([key], None, trigger="ON_COMPUTE")
                spec1b = out1b["store_spec"] if isinstance(out1b, dict) else out1b.store_spec
                sched.build_connector_meta([(301, spec1b, None, "ON_COMPUTE")])

                sched.update_connector_output(
                    SimpleNamespace(
                        finished_transfers=[
                            SimpleNamespace(job_id=300, success=False),
                            SimpleNamespace(job_id=301, success=True),
                        ]
                    )
                )
                self.assertIn(sha, mgr._present)
                self.assertEqual(mgr._present[sha], (cur_g, spec1b.op_id))

                # 3. Unmatched failed load & ambiguous overlapping failed load MUST NOT evict current state!
                mgr.on_step_end(
                    SimpleNamespace(
                        transfers=[
                            SimpleNamespace(
                                keys=[key],
                                req_context=SimpleNamespace(req_id="unmatched-load"),
                                trigger=None,
                                success=False,
                            )
                        ]
                    )
                )
                self.assertIn(
                    sha,
                    mgr._present,
                    "Unmatched failed load must NEVER evict current _present entry!",
                )
                self.assertGreaterEqual(
                    mgr.snapshot_stats()["unmatched_load_drops_total"], 1
                )

                # Overlapping untagged load across reset -> re-store -> load -> failed untagged load
                _ = mgr.prepare_load([key], None)  # pre-reset load
                mgr.reset_cache()
                _ = mgr.prepare_store([key], None, trigger="ON_COMPUTE")
                mgr.complete_store([key], None, trigger="ON_COMPUTE", success=True)
                self.assertIn(sha, mgr._present)
                _ = mgr.prepare_load([key], None)  # post-reset load (collides untagged with pre-reset load!)
                mgr.complete_load([key], None, success=False)
                self.assertIn(
                    sha,
                    mgr._present,
                    "Ambiguous overlapping untagged failed load must NEVER evict post-reset _present!",
                )
            finally:
                mgr.shutdown()

    def test_round4_p1_5_deferred_native_c_handle_close_and_single_fd_close(self) -> None:
        from patches.spark_ds41_trellismx.nvme_kv_connector import _RO_RING_CACHE
        from scripts.kvpeer_v062 import ZeroDictKVPeerStore, build_synthetic_ds41_idx

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Native C handle MUST NOT be closed while an active reader runs > 2.1s;
            # final reader's _release_c_ro() destroys it exactly once upon completion!
            ring_path = Path(tmp) / "c_deferred.bin"
            sampled = build_synthetic_ds41_idx(
                ring_path,
                num_entries=16,
                live_blocks={0: b"DEFERRED_CLOSE_" + (b"D" * 4081)},
                sorted_flag=True,
            )
            store = ZeroDictKVPeerStore(ring_path=str(ring_path), prefer_c_lib=False)

            entered_read = threading.Event()
            allow_finish_read = threading.Event()
            close_calls: list[int] = []
            read_while_closed_errors: list[str] = []

            def _mock_read_block(ro_ptr, key_ptr, dst_buf, dst_cap):
                val_ptr = int(ro_ptr.value or 0)
                if not dst_buf:
                    entered_read.set()
                    allow_finish_read.wait(timeout=5.0)
                    if close_calls:
                        read_while_closed_errors.append(
                            f"handle {val_ptr:#x} closed while read_block active!"
                        )
                    return 16
                if close_calls:
                    read_while_closed_errors.append(
                        f"handle {val_ptr:#x} closed before second read_block phase!"
                    )
                for i, b in enumerate(b"MOCK_NATIVE_DATA"):
                    dst_buf[i] = b
                return 16

            def _mock_close(ro_ptr):
                close_calls.append(int(ro_ptr.value or 0))

            fake_clib = SimpleNamespace(
                ds41_kv_ro_index_refresh=lambda _p: 0,
                ds41_kv_ro_index_count=lambda _p: 16,
                ds41_kv_ro_index_has_batch=lambda *a: 0,
                ds41_kv_ro_index_read_block=_mock_read_block,
                ds41_kv_ro_index_close=_mock_close,
            )
            store._c_lib = fake_clib
            store._c_ro = 0xCAFEBEEF

            read_result: list[bytes | None] = []
            reader_th = threading.Thread(
                target=lambda: read_result.append(store.read_one_block(sampled[0].hex())),
                daemon=True,
            )
            reader_th.start()
            self.assertTrue(entered_read.wait(timeout=2.0))

            # Call close() while reader is active and hold reader open for 2.15s (> old 2.0s timeout!)
            store.close(wait_timeout_s=0.05)
            time.sleep(0.15)
            self.assertEqual(
                close_calls,
                [],
                "Native C handle must NEVER be freed while an active reader holds a lease!",
            )
            # Also verify no new reader can acquire the retired handle
            self.assertIsNone(store._acquire_c_ro())

            # Let active reader finish -> final _release_c_ro() must destroy handle exactly once!
            allow_finish_read.set()
            reader_th.join(timeout=3.0)
            self.assertEqual(read_while_closed_errors, [])
            self.assertEqual(read_result, [b"MOCK_NATIVE_DATA"])
            self.assertEqual(close_calls, [0xCAFEBEEF])
            # Idempotent second close() must not double-free
            store.close()
            self.assertEqual(close_calls, [0xCAFEBEEF])

            # 2. _RO_RING_CACHE._load_binary_idx OSError on fstat MUST close fd strictly ONCE!
            idx_file = Path(f"{ring_path}.idx")
            real_close = os.close
            closed_fds: list[int] = []

            def _tracking_close(fd_num: int) -> None:
                closed_fds.append(fd_num)
                real_close(fd_num)

            with mock.patch("os.fstat", side_effect=OSError("injected fstat failure")), mock.patch(
                "os.close", side_effect=_tracking_close
            ):
                self.assertIsNone(_RO_RING_CACHE._load_binary_idx(idx_file))
            self.assertEqual(
                len(closed_fds),
                1,
                f"Expected os.close to be called exactly once on fstat error, got {closed_fds}",
            )

    def test_round4_p1_6_zero_copy_bytes_promotion_tracemalloc_peak_under_4mib_cap(
        self,
    ) -> None:
        import tracemalloc

        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeOffloadingWorker,
            open_kv_nvme_store,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cap_4mib = 4 * 1024 * 1024
            shared = SharedTierKVClient(shared_dir=str(Path(tmp) / "l3_p16"))
            store = open_kv_nvme_store(
                str(Path(tmp) / "ring_p16.bin"),
                16 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            wk = SparkNVMeOffloadingWorker(
                store=store,
                shared_tier=shared,
                max_pending_promotion_bytes=cap_4mib,
            )
            try:
                sha = b"\x61" * 32
                # Include embedded NUL bytes across exact 4 MiB payload!
                unit = b"AB\x00CD\x00EF" * 8  # 64 bytes
                tracemalloc.start()
                try:
                    tracemalloc.reset_peak()
                    base_cur, _ = tracemalloc.get_traced_memory()
                    payload_4m = unit * (cap_4mib // len(unit))
                    self.assertEqual(len(payload_4m), cap_4mib)
                    items = [(sha, payload_4m)]
                    del payload_4m
                    wk._submit_async_host_promotion(items)
                    self.assertEqual(items[0], (b"", b""))
                    wk.flush_promotions(timeout_s=5.0)
                    _end_cur, peak_traced = tracemalloc.get_traced_memory()
                    peak_delta = peak_traced - base_cur
                finally:
                    tracemalloc.stop()

                # Old bytearray(raw_bytes) path peaked at ~8.39 MB (2x 4 MiB);
                # zero-copy bytes retention keeps peak delta strictly ~4.0 MiB (< 4.5 MiB)!
                self.assertLess(
                    peak_delta,
                    int(4.5 * 1024 * 1024),
                    f"Promotion peak delta {peak_delta} B exceeded single-buffer 4.5 MiB bound!",
                )
                read_back = store.read_block_bytes(sha)
                self.assertIsNotNone(read_back)
                assert read_back is not None
                self.assertEqual(len(read_back), cap_4mib)
                self.assertEqual(read_back[:64], unit)
                self.assertEqual(read_back[-64:], unit)
            finally:
                wk.shutdown()
                shared.close()


if __name__ == "__main__":
    unittest.main()
