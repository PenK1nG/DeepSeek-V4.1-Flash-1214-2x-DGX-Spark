#!/usr/bin/env python3
"""Pure-stdlib CPU-only unit & [R] regression tests for v0.7.0 Track 4 (Architect):
- P0-7 [R] & P1-13 [R] & P2: SPARK_V070_L2_ONCE centralized persisting-L2 once-per-context
  lifecycle (mhc.py, l2_prefetch.py, tilelang_moe.py, model.py), module-level `import os`
  verification, zero-config (0 MiB) strict enforcement (prohibiting lazy 12 MiB mHC resize),
  and outer-scope inter-band exception window cleanup.
- P0-8 [R]: DirectMesh.lease_general_exchange unclaimed-lease protection (never discards or
  overwrites an unclaimed raw-tensor lease; model.py claims unreduced_parts inside activate()).
- P0-9 [R]: DirectMesh.allgather_many_leased & _alloc_ag_block span-aware non-overlapping
  ring allocator (refuses overwriting unretired raw views on wrap-around; multi-stream
  consumer completion events via record_consumer + release).
- P1-14 & P1-15: 1536/2048 MiB UMA watchdog/admission floors + allocation-aware projected
  admission headroom, and Dockerfile.v070 :v0.6.2 provenance + imported module hash checks.

Runs cleanly under stdlib-only Python (even when sys.modules['numpy'] = None and sys.modules['torch'] = None).
"""

from __future__ import annotations

import ast
import contextlib
import ctypes
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
_STDLIB_SAFE_IMPORTS = frozenset({"contextlib", "ctypes", "functools", "math", "os", "threading", "weakref"})


class _FakeCudart:
    """Deterministic in-memory mock of libcudart persisting-L2 & stream-attribute APIs."""

    def __init__(
        self,
        *,
        max_persist: int = 18 * 1024 * 1024,
        max_win: int = 32 * 1024 * 1024,
        initial_limit: int = 0,
    ) -> None:
        self.max_persist = int(max_persist)
        self.max_win = int(max_win)
        self.limit_bytes = int(initial_limit)
        self.set_limit_calls: list[tuple[int, int]] = []
        self.get_limit_calls: int = 0
        self.reset_l2_calls: int = 0
        self.stream_attr_calls: list[tuple[int, int, int, int, int, int]] = []

    def cudaDeviceGetAttribute(self, out_ptr, attr, dev_idx):  # noqa: N802
        _ = dev_idx
        a = int(getattr(attr, "value", attr))
        val = self.max_persist if a == 108 else (self.max_win if a == 109 else 0)
        ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_int))[0] = val
        return 0

    def cudaDeviceGetLimit(self, out_ptr, limit_id):  # noqa: N802
        self.get_limit_calls += 1
        lid = int(getattr(limit_id, "value", limit_id))
        assert lid == 6
        ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_size_t))[0] = self.limit_bytes
        return 0

    def cudaDeviceSetLimit(self, limit_id, value):  # noqa: N802
        lid = int(getattr(limit_id, "value", limit_id))
        v = int(getattr(value, "value", value))
        self.set_limit_calls.append((lid, v))
        self.limit_bytes = v
        return 0

    def cudaCtxResetPersistingL2Cache(self):  # noqa: N802
        self.reset_l2_calls += 1
        return 0

    def cudaStreamSetAttribute(self, stream_ptr, attr_id, val_ptr):  # noqa: N802
        sp = int(getattr(stream_ptr, "value", stream_ptr) or 0)
        aid = int(getattr(attr_id, "value", attr_id))
        win = val_ptr._obj.accessPolicyWindow
        base = int(win.base_ptr or 0)
        self.stream_attr_calls.append(
            (sp, aid, base, int(win.num_bytes), int(win.hitProp), int(win.missProp))
        )
        return 0


def _extract_functions_module(
    file_path: pathlib.Path,
    func_names: set[str],
    initial_globals: dict,
) -> types.ModuleType:
    """Compile selected top-level functions + actual top-level stdlib imports from ``file_path``.

    Crucially does NOT inject ``os`` unless ``file_path`` itself imports ``os`` at module scope
    (catching P0-7 missing-import NameErrors directly!).
    """
    src = file_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(file_path))
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            safe_aliases = [
                alias for alias in node.names if alias.name.split(".")[0] in _STDLIB_SAFE_IMPORTS
            ]
            if safe_aliases:
                selected.append(ast.Import(names=safe_aliases))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split(".")[0] in _STDLIB_SAFE_IMPORTS:
                selected.append(node)
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name in func_names
        ):
            selected.append(node)
    mod_ast = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    mod = types.ModuleType(file_path.stem)
    mod.__dict__.update(initial_globals)
    exec(compile(mod_ast, str(file_path), "exec"), mod.__dict__)  # noqa: S102
    return mod


class _FakeDType:
    def __init__(self, name: str, itemsize: int, floating: bool = True) -> None:
        self.name = name
        self.itemsize = itemsize
        self.floating = floating

    def __repr__(self) -> str:
        return f"torch.{self.name}"


class _FakeDevice:
    def __init__(self, dev_type: str = "cuda", index: int = 0) -> None:
        self.type = dev_type
        self.index = index

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDevice) and (self.type, self.index) == (other.type, other.index)

    def __hash__(self) -> int:
        return hash((self.type, self.index))


class _FakeStream:
    def __init__(self, stream_id: int) -> None:
        self.cuda_stream = stream_id
        self.waited_streams: list[_FakeStream] = []
        self.waited_events: list[_FakeEvent] = []

    def wait_stream(self, other: _FakeStream) -> None:
        self.waited_streams.append(other)

    def wait_event(self, ev: _FakeEvent) -> None:
        self.waited_events.append(ev)


class _FakeEvent:
    def __init__(self, enable_timing: bool = False) -> None:
        self.enable_timing = enable_timing
        self.recorded_on: _FakeStream | None = None
        self.completed: bool = False

    def record(self, stream: _FakeStream | None = None) -> None:
        self.recorded_on = stream

    def query(self) -> bool:
        return self.completed


class _FakeSlabTensor:
    """Pure-Python byte-backed tensor supporting slice, view, copy_, clone, data_ptr."""

    def __init__(
        self,
        buf: bytearray,
        base_addr: int,
        byte_offset: int,
        shape: tuple[int, ...],
        dtype: _FakeDType,
        device: _FakeDevice,
        contiguous: bool = True,
    ) -> None:
        self._buf = buf
        self._base_addr = int(base_addr)
        self._byte_offset = int(byte_offset)
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self.device = device
        self._contiguous = contiguous
        self.is_cuda = device.type == "cuda"
        self.copy_calls = 0

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def element_size(self) -> int:
        return self.dtype.itemsize

    def nbytes(self) -> int:
        return self.numel() * self.element_size()

    def data_ptr(self) -> int:
        return self._base_addr + self._byte_offset

    def is_contiguous(self) -> bool:
        return self._contiguous

    def is_floating_point(self) -> bool:
        return self.dtype.floating

    def contiguous(self) -> _FakeSlabTensor:
        if self._contiguous:
            return self
        return self.clone()

    def view(self, *args) -> _FakeSlabTensor:
        if len(args) == 1 and isinstance(args[0], _FakeDType):
            new_dt = args[0]
            assert self.nbytes() % new_dt.itemsize == 0
            return _FakeSlabTensor(
                self._buf,
                self._base_addr,
                self._byte_offset,
                (self.nbytes() // new_dt.itemsize,),
                new_dt,
                self.device,
            )
        new_shape = args[0] if (len(args) == 1 and isinstance(args[0], tuple)) else tuple(args)
        if -1 in new_shape:
            known = 1
            for d in new_shape:
                if d != -1:
                    known *= int(d)
            inferred = self.numel() // max(1, known)
            new_shape = tuple(inferred if d == -1 else int(d) for d in new_shape)
        assert self._prod(new_shape) == self.numel(), (new_shape, self.shape)
        return _FakeSlabTensor(
            self._buf,
            self._base_addr,
            self._byte_offset,
            tuple(int(d) for d in new_shape),
            self.dtype,
            self.device,
        )

    def reshape(self, *shape) -> _FakeSlabTensor:
        new_shape = shape[0] if (len(shape) == 1 and isinstance(shape[0], tuple)) else tuple(shape)
        return self.view(new_shape)

    @staticmethod
    def _prod(dims: tuple[int, ...]) -> int:
        p = 1
        for d in dims:
            p *= int(d)
        return p

    def __getitem__(self, idx) -> _FakeSlabTensor:
        row_elems = self.numel() // max(1, self.shape[0])
        row_bytes = row_elems * self.element_size()
        if isinstance(idx, int):
            i = idx if idx >= 0 else self.shape[0] + idx
            assert 0 <= i < self.shape[0]
            sub_shape = self.shape[1:] if len(self.shape) > 1 else (1,)
            return _FakeSlabTensor(
                self._buf,
                self._base_addr,
                self._byte_offset + i * row_bytes,
                sub_shape,
                self.dtype,
                self.device,
            )
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.shape[0])
            assert step == 1
            n = max(0, stop - start)
            return _FakeSlabTensor(
                self._buf,
                self._base_addr,
                self._byte_offset + start * row_bytes,
                (n, *self.shape[1:]),
                self.dtype,
                self.device,
            )
        raise TypeError(f"Unsupported index {idx!r}")

    def copy_(self, src: _FakeSlabTensor, non_blocking: bool = False) -> _FakeSlabTensor:
        _ = non_blocking
        nb = self.nbytes()
        assert nb == src.nbytes(), (nb, src.nbytes())
        data = bytes(src._buf[src._byte_offset : src._byte_offset + nb])
        self._buf[self._byte_offset : self._byte_offset + nb] = data
        self.copy_calls += 1
        return self

    def clone(self) -> _FakeSlabTensor:
        nb = self.nbytes()
        priv = bytearray(self._buf[self._byte_offset : self._byte_offset + nb])
        return _FakeSlabTensor(
            priv,
            0x9000_0000 + (id(priv) & 0x0FFF_F000),
            0,
            self.shape,
            self.dtype,
            self.device,
        )

    def raw_bytes(self) -> bytes:
        nb = self.nbytes()
        return bytes(self._buf[self._byte_offset : self._byte_offset + nb])


class TestV070L2OnceLifecycle(unittest.TestCase):
    """Verify SPARK_V070_L2_ONCE + P0-7 [R], P1-13 [R], and P2 fixes."""

    def _build_mhc_and_moe_harness(
        self,
        cudart: _FakeCudart,
        *,
        capturing: bool = False,
        central_l2_fn=None,
    ):
        fake_dev = _FakeDevice("cuda", 0)

        class _FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_current_stream_capturing() -> bool:
                return capturing

            @staticmethod
            def current_device() -> int:
                return 0

        fake_torch = types.SimpleNamespace(cuda=_FakeCuda, device=_FakeDevice)

        # Notice: do NOT pass "os" in initial_globals so module-level `import os` in
        # mhc.py and tilelang_moe.py MUST exist on its own (P0-7 [R] regression guard)!
        mhc_mod = _extract_functions_module(
            ROOT / "patches/v070_upstream/mhc.py",
            {
                "_AccessPolicyWindow",
                "_StreamAttrValue",
                "_l2_once_enabled",
                "_l2_persist_supported",
                "_query_central_l2_once_bytes",
                "_ensure_l2_persist_limit",
                "_restore_l2_persist_limit",
                "l2_persist_scope_active",
                "ensure_l2_persist_limit",
                "l2_persist_scope",
                "_set_l2_persist_window",
            },
            {
                "torch": fake_torch,
                "_L2_PERSIST_LIMIT_BYTES": 12 * 1024 * 1024,
                "_L2_PERSIST_SUPPORTED": {},
                "_L2_PERSIST_PREV_LIMIT": {},
                "_L2_PERSIST_SCOPE_DEPTH": {},
                "_L2_PERSIST_ONCE_READY": {},
                "_get_cudart": lambda: cudart,
                "_normalize_device": lambda d: d if isinstance(d, _FakeDevice) else fake_dev,
            },
        )
        if central_l2_fn is not None:
            mhc_mod._query_central_l2_once_bytes = central_l2_fn

        moe_src = (ROOT / "patches/v070_upstream/tilelang_moe.py").read_text(encoding="utf-8")
        moe_src_patched = moe_src.replace("from . import mhc as _tl_mhc", "_tl_mhc = _INJECTED_MHC")
        moe_tree = ast.parse(moe_src_patched, filename="tilelang_moe.py")
        moe_names = {
            "_CudaAccessPolicyWindow",
            "_CudaStreamAttrValue",
            "_l2_once_enabled",
            "_l2_persist_caps",
            "_set_l2_persist_window",
            "_L2_PERSIST_DEV_CAP_RESET",
            "_reset_l2_persist_window",
        }
        moe_nodes: list[ast.stmt] = []
        for n in moe_tree.body:
            if isinstance(n, ast.Import):
                safe = [a for a in n.names if a.name.split(".")[0] in _STDLIB_SAFE_IMPORTS]
                if safe:
                    moe_nodes.append(ast.Import(names=safe))
            elif isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in moe_names:
                moe_nodes.append(n)
        moe_ast = ast.Module(body=moe_nodes, type_ignores=[])
        ast.fix_missing_locations(moe_ast)
        moe_mod = types.ModuleType("tilelang_moe")
        moe_mod.__dict__.update(
            {
                "_W2_L2_PERSIST_CAP_BYTES": 12 * 1024 * 1024,
                "_L2_PERSIST_DEV_CAPS": {},
                "_L2_PERSIST_DEV_LIMIT": {},
                "_cudart": lambda: cudart,
                "_INJECTED_MHC": mhc_mod,
            }
        )
        exec(compile(moe_ast, "tilelang_moe.py", "exec"), moe_mod.__dict__)  # noqa: S102
        return mhc_mod, moe_mod, fake_dev

    def test_p0_7_default_off_imports_os_and_preserves_v062_set_and_restore_limit(self) -> None:
        # Static AST verification that mhc.py, tilelang_moe.py, and l2_prefetch.py all import `os` at top level
        for rel in (
            "patches/v070_upstream/mhc.py",
            "patches/v070_upstream/tilelang_moe.py",
            "patches/v070_upstream/l2_prefetch.py",
        ):
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
            top_imports = {
                alias.asname or alias.name
                for node in tree.body
                if isinstance(node, ast.Import)
                for alias in node.names
            }
            self.assertIn("os", top_imports, f"{rel} missing top-level `import os` (P0-7)!")

        with mock.patch.dict(os.environ, {"SPARK_V070_L2_ONCE": "0"}, clear=False):
            rt = _FakeCudart(initial_limit=4718592)  # 4.5 MiB GB10 driver default
            mhc_mod, moe_mod, dev = self._build_mhc_and_moe_harness(rt)
            self.assertFalse(mhc_mod._l2_once_enabled())
            self.assertFalse(moe_mod._l2_once_enabled())
            with mhc_mod.l2_persist_scope(dev):
                self.assertEqual(rt.limit_bytes, 12 * 1024 * 1024)
            self.assertEqual(
                rt.set_limit_calls,
                [(6, 12 * 1024 * 1024), (6, 4718592)],
            )
            self.assertEqual(rt.reset_l2_calls, 1)

            # Standalone tilelang_moe also restores 0 when SPARK_V070_L2_ONCE=0
            ok = moe_mod._set_l2_persist_window(0, 0x1234, 0x5000_0000, 8 * 1024 * 1024, True)
            self.assertTrue(ok)
            moe_mod._reset_l2_persist_window(0, 0x1234)
            self.assertEqual(rt.set_limit_calls[-1], (6, 0))

    def test_l2_once_eliminates_per_chunk_setlimit_shrink_and_preserves_finally_cleanup(self) -> None:
        with mock.patch.dict(os.environ, {"SPARK_V070_L2_ONCE": "1"}, clear=False):
            # Centralized pre-capture configuration holds 12 MiB -> ZERO cudaDeviceSetLimit across N chunks!
            rt_pre = _FakeCudart(initial_limit=12 * 1024 * 1024)
            mhc_mod, moe_mod, dev = self._build_mhc_and_moe_harness(
                rt_pre, central_l2_fn=lambda _d: 12 * 1024 * 1024
            )
            for chunk_idx in range(4):
                with mhc_mod.l2_persist_scope(dev):
                    mhc_mod._set_l2_persist_window(
                        0x77, 0x4000_0000 + chunk_idx * 4096, 4 * 1024 * 1024, True
                    )
                    mhc_mod._set_l2_persist_window(0x77, 0, 0, False)
            self.assertEqual(rt_pre.set_limit_calls, [])
            self.assertEqual(rt_pre.get_limit_calls, 0)
            self.assertEqual(rt_pre.reset_l2_calls, 4)

            # Standalone tilelang_moe call must NOT reset persisting L2 to 0 under L2_ONCE=1
            self.assertTrue(
                moe_mod._set_l2_persist_window(0, 0x88, 0x6000_0000, 8 * 1024 * 1024, False)
            )
            moe_mod._reset_l2_persist_window(0, 0x88)
            self.assertEqual(rt_pre.set_limit_calls, [])
            self.assertEqual(rt_pre.limit_bytes, 12 * 1024 * 1024)
            self.assertEqual(rt_pre.stream_attr_calls[-1], (0x88, 1, 0, 0, 0, 0))

            # Exception inside l2_persist_scope still flushes L2 without shrinking
            with self.assertRaises(RuntimeError):
                with mhc_mod.l2_persist_scope(dev):
                    raise RuntimeError("simulated error")
            self.assertEqual(rt_pre.set_limit_calls, [])
            self.assertEqual(rt_pre.reset_l2_calls, 6)
            self.assertEqual(rt_pre.limit_bytes, 12 * 1024 * 1024)

    def test_p1_13_configured_zero_prohibits_lazy_mhc_resize_and_p2_interband_cleanup(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"SPARK_V070_L2_ONCE": "1", "SPARK_V070_L2_PERSIST_MB": "0"},
            clear=False,
        ):
            # 1. Centralized config applied 0 bytes pre-capture -> mHC & tilelang_moe MUST NOT
            #    trigger a 12 MiB cudaDeviceSetLimit bypass!
            rt_zero = _FakeCudart(initial_limit=0)
            mhc_zero, moe_zero, dev = self._build_mhc_and_moe_harness(
                rt_zero, central_l2_fn=lambda _d: 0
            )
            with mhc_zero.l2_persist_scope(dev):
                self.assertEqual(mhc_zero.ensure_l2_persist_limit(0), 0)
                self.assertFalse(
                    moe_zero._set_l2_persist_window(0, 0x99, 0x7000_0000, 4 * 1024 * 1024, True)
                )
            self.assertEqual(rt_zero.set_limit_calls, [])
            self.assertEqual(rt_zero.limit_bytes, 0)

            # 2. Even without l2_prefetch loaded, standalone mhc under L2_ONCE=1 prohibits lazy SetLimit
            rt_standalone = _FakeCudart(initial_limit=0)
            mhc_st, _, dev_st = self._build_mhc_and_moe_harness(rt_standalone, central_l2_fn=None)
            with mhc_st.l2_persist_scope(dev_st):
                self.assertEqual(mhc_st.ensure_l2_persist_limit(0), 0)
            self.assertEqual(rt_standalone.set_limit_calls, [])

            # 3. Verify model.py calls configure_persisting_l2_once ONLY in _warm_model_runtime (not forward)
            model_src = (ROOT / "patches/v061_upstream/model.py").read_text(encoding="utf-8")
            self.assertEqual(model_src.count("configure_persisting_l2_once"), 1)

            # 4. P2: Verify tilelang_moe.py defines _cleanup_band_l2_persist and attaches
            #    _sp_on_banded_complete (invoked deterministically by sp_prefill.project_exchange_banded finally:)
            moe_src = (ROOT / "patches/v070_upstream/tilelang_moe.py").read_text(encoding="utf-8")
            self.assertIn("def _cleanup_band_l2_persist(", moe_src)
            self.assertIn("run_band._sp_on_banded_complete = _cleanup_band_l2_persist", moe_src)
            self.assertIn("weakref.finalize(run_band, _cleanup_band_l2_persist)", moe_src)

    def test_l2_prefetch_configure_persisting_l2_once_guards_capture_and_central_getter(self) -> None:
        calls: list[tuple[object, str | None]] = []
        capturing = {"active": False}

        class _FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def is_current_stream_capturing() -> bool:
                return capturing["active"]

            @staticmethod
            def current_device() -> int:
                return 0

        fake_torch = types.SimpleNamespace(
            cuda=_FakeCuda,
            device=lambda t, i=0: _FakeDevice(t, i),
        )
        fake_l2pf = types.SimpleNamespace(_persisting_l2_applied={})

        def _fake_configure(dev=None, request=None):
            calls.append((dev, request))
            return 0 if str(request).strip() == "0" else 12 * 1024 * 1024

        l2_mod = _extract_functions_module(
            ROOT / "patches/v070_upstream/l2_prefetch.py",
            {
                "_l2_once_enabled",
                "_persisting_l2_env",
                "_l2_once_request_raw",
                "get_configured_persisting_l2_once",
                "configure_persisting_l2_once",
            },
            {
                "torch": fake_torch,
                "_V070_L2_ONCE_DEFAULT_MB": "12",
                "_persisting_l2_once_applied": {},
                "_persisting_l2_applied": {},
                "_l2pf": fake_l2pf,
                "configure_persisting_l2": _fake_configure,
            },
        )

        with mock.patch.dict(os.environ, {"SPARK_V070_L2_ONCE": "0"}, clear=False):
            self.assertIsNone(l2_mod.get_configured_persisting_l2_once(0))
            self.assertEqual(l2_mod.configure_persisting_l2_once(_FakeDevice("cuda", 0)), 0)
            self.assertIsNone(l2_mod.get_configured_persisting_l2_once(0))
            self.assertEqual(calls, [])

        with mock.patch.dict(
            os.environ,
            {"SPARK_V070_L2_ONCE": "1", "SPARK_V070_L2_PERSIST_MB": "0"},
            clear=False,
        ):
            capturing["active"] = True
            self.assertEqual(l2_mod.configure_persisting_l2_once(_FakeDevice("cuda", 0)), 0)
            self.assertIsNone(l2_mod.get_configured_persisting_l2_once(0))

            capturing["active"] = False
            self.assertEqual(l2_mod.configure_persisting_l2_once(_FakeDevice("cuda", 0)), 0)
            self.assertEqual(l2_mod.get_configured_persisting_l2_once(0), 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1], "0")


class TestV070DirectMeshDisjointLeases(unittest.TestCase):
    """Verify DirectMesh.lease_general_exchange (P0-8 [R]) & allgather_many_leased (P0-9 [R])."""

    def _load_mesh_module_with_fake_torch(self):
        saved_modules: dict[str, object] = {}
        injected = [
            "torch",
            "torch.distributed",
            "sparknet",
            "sparknet.oneshot",
            "sparknet.oneshot._proxy",
            "sparknet.oneshot.runtime",
        ]
        for name in injected:
            if name in sys.modules:
                saved_modules[name] = sys.modules[name]

        u8 = _FakeDType("uint8", 1, floating=False)
        bf16 = _FakeDType("bfloat16", 2, floating=True)
        fp8 = _FakeDType("float8_e4m3fn", 1, floating=True)
        cur_stream = {"stream": _FakeStream(1)}
        capturing = {"active": False}

        @contextlib.contextmanager
        def _stream_ctx(st):
            prev = cur_stream["stream"]
            cur_stream["stream"] = st
            try:
                yield
            finally:
                cur_stream["stream"] = prev

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            is_current_stream_capturing=lambda: capturing["active"],
            current_device=lambda: 0,
            current_stream=lambda dev=None: cur_stream["stream"],
            stream=_stream_ctx,
            Stream=_FakeStream,
            Event=_FakeEvent,
            synchronize=lambda dev=None: None,
        )
        fake_torch = types.ModuleType("torch")
        fake_torch.uint8 = u8
        fake_torch.bfloat16 = bf16
        fake_torch.float8_e4m3fn = fp8
        fake_torch.float64 = _FakeDType("float64", 8, floating=True)
        fake_torch.dtype = _FakeDType
        fake_torch.device = _FakeDevice
        fake_torch.Tensor = _FakeSlabTensor
        fake_torch.cuda = fake_cuda

        fake_dist = types.ModuleType("torch.distributed")
        fake_dist.ProcessGroup = object
        fake_torch.distributed = fake_dist

        pkg_sparknet = types.ModuleType("sparknet")
        pkg_sparknet.__path__ = []
        pkg_oneshot = types.ModuleType("sparknet.oneshot")
        pkg_oneshot.__path__ = []
        mod_proxy = types.ModuleType("sparknet.oneshot._proxy")
        mod_proxy._traffic_class = lambda: 0
        mod_proxy.load = lambda: None
        mod_runtime = types.ModuleType("sparknet.oneshot.runtime")
        mod_runtime._gid_networks = lambda *a, **k: []
        mod_runtime._resolve_hca_topology = lambda *a, **k: ([], [], 1)
        mod_runtime._subnets_from_env = lambda *a, **k: {}

        sys.modules["torch"] = fake_torch
        sys.modules["torch.distributed"] = fake_dist
        sys.modules["sparknet"] = pkg_sparknet
        sys.modules["sparknet.oneshot"] = pkg_oneshot
        sys.modules["sparknet.oneshot._proxy"] = mod_proxy
        sys.modules["sparknet.oneshot.runtime"] = mod_runtime

        try:
            spec = importlib.util.spec_from_file_location(
                "sparknet.oneshot.mesh_v070_test",
                ROOT / "patches/v061_upstream/mesh.py",
            )
            assert spec is not None and spec.loader is not None
            mesh_mod = importlib.util.module_from_spec(spec)
            mesh_mod.__package__ = "sparknet.oneshot"
            spec.loader.exec_module(mesh_mod)
        finally:
            for name in injected:
                sys.modules.pop(name, None)
            sys.modules.update(saved_modules)

        return mesh_mod, fake_torch, cur_stream, capturing

    def _make_fake_direct_mesh(self, mesh_mod, fake_torch, *, usable_mib: int = 32):
        mesh = object.__new__(mesh_mod.DirectMesh)
        mesh.world_size = 2
        mesh.rank = 0
        mesh.device = _FakeDevice("cuda", 0)
        mesh.usable_bytes = usable_mib * 1024 * 1024
        raw_buf = bytearray(mesh.usable_bytes)
        base_addr = 0x1000_0000
        mesh._dev_ptr = ctypes.c_uint64(base_addr)
        mesh.slab_tensor = _FakeSlabTensor(
            raw_buf, base_addr, 0, (mesh.usable_bytes,), fake_torch.uint8, mesh.device
        )
        mesh._mesh = 1
        mesh._lib = types.SimpleNamespace(
            roce_mesh_worker_active=lambda m: 1,
            roce_mesh_failed=lambda m: 0,
        )
        mesh._ag_end = (mesh.usable_bytes // 2) & ~4095
        mesh._ag_cursor = 0
        mesh._ex_base = mesh._ag_end
        mesh._ex_bytes = mesh.usable_bytes - mesh._ex_base
        mesh._banded_carve_bytes, mesh._max_banded_bytes = mesh_mod._compute_exchange_carve(
            mesh._ex_bytes, mesh.world_size, 0
        )
        mesh._banded_lease_seq = 0
        mesh._active_banded_lease = None
        mesh._active_general_lease = None
        mesh._last_general_release_stream = None
        mesh._last_general_release_event = None
        mesh._active_ag_leases = []
        mesh._retired_ag_fences = []
        mesh._ex_parity = 0
        mesh._closed = False
        mesh.exchanged_ops = []
        mesh.allgathered_ops = []

        def _fake_exchange_async(s_off, r_off, p_bytes, p_stride, stream=None):
            mesh.exchanged_ops.append((s_off, r_off, p_bytes, p_stride, stream))
            dst1 = r_off + 1 * p_stride
            raw_buf[dst1 : dst1 + p_bytes] = b"\x05" * p_bytes
            return lambda wst=None: None

        def _fake_allgather_async(segs, stream=None):
            mesh.allgathered_ops.append((tuple(segs), stream))
            for _s_off, r_off, local_b, _stride in segs:
                raw_buf[r_off + local_b : r_off + 2 * local_b] = bytes(
                    raw_buf[r_off : r_off + local_b]
                )
            return lambda wst=None: None

        mesh.exchange_async = _fake_exchange_async
        mesh.allgather_async = _fake_allgather_async
        return mesh, raw_buf

    def test_p0_8_unclaimed_general_lease_never_overwritten_and_model_claims_in_activate(self) -> None:
        mesh_mod, fake_torch, cur_stream, _ = self._load_mesh_module_with_fake_torch()
        mesh, raw_buf = self._make_fake_direct_mesh(mesh_mod, fake_torch, usable_mib=32)

        banded = mesh.banded_exchange(4, 64, (128,), fake_torch.bfloat16)
        b_lo, b_hi = banded.byte_span

        st_main = cur_stream["stream"]
        leased = mesh.lease_general_exchange(
            [((2, 64, 128), fake_torch.float8_e4m3fn), ((2, 64, 128), fake_torch.float8_e4m3fn)],
            stream=st_main,
        )
        self.assertIsNotNone(leased)
        (send_v, recv_v), lease1 = leased
        g_lo, g_hi = lease1.byte_span
        self.assertGreaterEqual(g_lo, b_hi)
        self.assertFalse(lease1.claimed)

        # Populate recv_v with value 5 (0x05) via zero-copy exchange_into
        raw_buf[g_lo : g_lo + send_v.nbytes()] = b"\x05" * send_v.nbytes()
        mesh.exchange_into(send_v, recv_v, copy_self=False, stream=st_main)
        p_bytes = recv_v[1].nbytes()
        self.assertEqual(recv_v[1].raw_bytes(), b"\x05" * p_bytes)

        # P0-8 [R] Repro: while lease1 is UNCLAIMED (raw tensor recv_v held directly),
        # a second lease_general_exchange MUST refuse (return None) rather than detaching &
        # overwriting the slab with 9 while the consumer still holds raw recv_v!
        self.assertFalse(
            mesh.can_lease_general_exchange([((2, 64, 128), fake_torch.float8_e4m3fn)])
        )
        self.assertIsNone(
            mesh.lease_general_exchange([((2, 64, 128), fake_torch.float8_e4m3fn)], stream=st_main)
        )
        self.assertFalse(lease1.released)
        self.assertEqual(recv_v[1].raw_bytes(), b"\x05" * p_bytes)

        # Once claimed by a lease-bearing owner (RankOrderParts -> mark_claimed()), re-entrant
        # allocation detaches into lease1.detached_tensor (preserving 5) before slab reuse (9)!
        lease1.mark_claimed()
        self.assertTrue(lease1.claimed)
        st_side = _FakeStream(2)
        leased2 = mesh.lease_general_exchange(
            [((2, 64, 128), fake_torch.float8_e4m3fn)],
            stream=st_side,
        )
        self.assertIsNotNone(leased2)
        (v2,), lease2 = leased2
        self.assertTrue(lease1.released)
        self.assertIsNotNone(lease1.detached_tensor)
        raw_buf[v2.data_ptr() - mesh._dev_ptr.value : v2.data_ptr() - mesh._dev_ptr.value + v2.nbytes()] = (
            b"\x09" * v2.nbytes()
        )
        self.assertEqual(lease1.detached_tensor[1].raw_bytes(), b"\x05" * p_bytes)

        # Releasing lease2 on st_side records a release event; next lease on st_main waits on it
        lease2.release(st_side)
        _ = mesh.lease_general_exchange([((2, 32, 128), fake_torch.float8_e4m3fn)], stream=st_main)
        self.assertTrue(any(ev.recorded_on is st_side for ev in st_main.waited_events))

        # Static AST verification on patches/v061_upstream/model.py: every layer-forward
        # `with sp_prefill.activate(...)` block claims `sp_prefill.unreduced_parts(...)` INSIDE the `with` body!
        model_tree = ast.parse(
            (ROOT / "patches/v061_upstream/model.py").read_text(encoding="utf-8"),
            filename="model.py",
        )
        activate_withs_claiming_unreduced = 0
        for node in ast.walk(model_tree):
            if isinstance(node, ast.With):
                has_activate = any(
                    isinstance(item.context_expr, ast.Call)
                    and isinstance(item.context_expr.func, ast.Attribute)
                    and item.context_expr.func.attr == "activate"
                    for item in node.items
                )
                if has_activate:
                    body_calls = {
                        sub.func.attr
                        for stmt in node.body
                        for sub in ast.walk(stmt)
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                    }
                    self.assertIn("unreduced_parts", body_calls)
                    activate_withs_claiming_unreduced += 1
        self.assertEqual(activate_withs_claiming_unreduced, 3)

    def test_p0_9_ag_ring_wrap_refuses_live_overwrite_and_fences_all_consumer_streams(self) -> None:
        mesh_mod, fake_torch, cur_stream, _ = self._load_mesh_module_with_fake_torch()
        mesh, _raw_buf = self._make_fake_direct_mesh(mesh_mod, fake_torch, usable_mib=8)
        # _ag_end = 4 MiB; each gather of 2 ranks * 768 KiB = 1.5 MiB (<= _ag_end // 2 = 2.0 MiB)
        st_main = cur_stream["stream"]
        st_side = _FakeStream(2)
        st_prod = _FakeStream(3)

        inp6 = _FakeSlabTensor(
            bytearray(b"\x06" * (768 * 1024)), 0x8000_0000, 0, (768, 1024), fake_torch.uint8, mesh.device
        )
        inp7 = _FakeSlabTensor(
            bytearray(b"\x07" * (768 * 1024)), 0x8080_0000, 0, (768, 1024), fake_torch.uint8, mesh.device
        )
        inp11 = _FakeSlabTensor(
            bytearray(b"\x0B" * (768 * 1024)), 0x8100_0000, 0, (768, 1024), fake_torch.uint8, mesh.device
        )

        res1 = mesh.allgather_many_leased([inp6], stream=st_main)
        self.assertIsNotNone(res1)
        (out1,), lease1 = res1
        lease1.record_consumer(st_side)
        self.assertEqual(out1[:768].raw_bytes(), b"\x06" * (768 * 1024))

        res2 = mesh.allgather_many_leased([inp7], stream=st_main)
        self.assertIsNotNone(res2)
        (out2,), lease2 = res2
        self.assertEqual(out2[:768].raw_bytes(), b"\x07" * (768 * 1024))

        # P0-9 [R] Repro: both [0, 1.5 MiB) and [1.5 MiB, 3.0 MiB) are still held by unretired
        # raw tensor consumers (only 1.0 MiB remains at tail [3.0, 4.0 MiB)).
        # Wrap-around allocation of 1.5 MiB MUST refuse (return None / False) and NEVER overwrite
        # raw tensor `out1` (value 6) with `inp11` (value 11)!
        self.assertFalse(mesh.has_free_ag_span(1536 * 1024))
        self.assertFalse(mesh.can_allgather_many([inp11]))
        self.assertIsNone(mesh.allgather_many_leased([inp11], stream=st_prod))
        with self.assertRaises(RuntimeError):
            mesh._alloc_ag_block(1536 * 1024, stream=st_prod)
        self.assertFalse(lease1.released)
        self.assertEqual(out1[:768].raw_bytes(), b"\x06" * (768 * 1024))
        self.assertEqual(out2[:768].raw_bytes(), b"\x07" * (768 * 1024))

        # Explicit consumer retirement on st_main (+ registered st_side) releases [0, 1.5 MiB)
        # and records completion events on BOTH consumer streams!
        lease1.release(st_main)
        self.assertTrue(mesh.has_free_ag_span(1536 * 1024))
        self.assertTrue(mesh.can_allgather_many([inp11]))
        res3 = mesh.allgather_many_leased([inp11], stream=st_prod)
        self.assertIsNotNone(res3)
        (out3,), lease3 = res3
        self.assertEqual(lease3.byte_span[0], 0)
        self.assertEqual(out3[:768].raw_bytes(), b"\x0B" * (768 * 1024))
        # New producer stream waited on BOTH st_main and st_side completion events before writing [0, 1.5 MiB)!
        waited_recorders = {ev.recorded_on for ev in st_prod.waited_events}
        self.assertIn(st_main, waited_recorders)
        self.assertIn(st_side, waited_recorders)
        # Meanwhile unretired lease2 [1.5 MiB, 3.0 MiB) remains 100% intact!
        self.assertEqual(out2[:768].raw_bytes(), b"\x07" * (768 * 1024))
        lease2.release(st_main)
        lease3.release(st_prod)

    def test_p0_9_delta_no_count_eviction_over_16_fences_and_partial_overlap_remainder_preserved(self) -> None:
        mesh_mod, fake_torch, cur_stream, _ = self._load_mesh_module_with_fake_torch()
        mesh, _raw_buf = self._make_fake_direct_mesh(mesh_mod, fake_torch, usable_mib=8)
        # _ag_end = 4 MiB = 4096 KiB. Allocate 9 disjoint 128 KiB * 2 = 256 KiB gathers
        # (9 * 256 KiB = 2,304 KiB < 4,096 KiB), each consumed by 2 streams -> 18 incomplete fences (> 16)!
        st_c_main = cur_stream["stream"]
        st_c_side = _FakeStream(10)
        inp_128k = _FakeSlabTensor(
            bytearray(b"\x3C" * (128 * 1024)),
            0x8200_0000,
            0,
            (128, 1024),
            fake_torch.uint8,
            mesh.device,
        )
        retired_spans: list[tuple[int, int]] = []
        for _ in range(9):
            res_i = mesh.allgather_many_leased([inp_128k], stream=st_c_main)
            self.assertIsNotNone(res_i)
            (_outs_i, lease_i) = res_i
            lease_i.record_consumer(st_c_side)
            retired_spans.append(lease_i.byte_span)
            lease_i.release(st_c_main)

        # 9 disjoint spans x 2 streams (coalesced or uncoalesced, all 9 spans incl. span 0 [0, 256 KiB)
        # MUST remain protected while events are incomplete — ZERO 16-entry count truncation!).
        self.assertGreaterEqual(len(mesh._retired_ag_fences), 18)
        span0_lo, span0_hi = retired_spans[0]
        self.assertEqual((span0_lo, span0_hi), (0, 256 * 1024))

        # Now wrap cursor to 0 and partially reuse ONLY the first half [0, 128 KiB) of span 0 on st_prod_a!
        mesh._ag_cursor = 0
        st_prod_a = _FakeStream(21)
        inp_64k = _FakeSlabTensor(
            bytearray(b"\x4D" * (64 * 1024)),
            0x8300_0000,
            0,
            (64, 1024),
            fake_torch.uint8,
            mesh.device,
        )
        res_a = mesh.allgather_many_leased([inp_64k], stream=st_prod_a)
        self.assertIsNotNone(res_a)
        (_out_a, lease_a) = res_a
        self.assertEqual(lease_a.byte_span, (0, 128 * 1024))
        # st_prod_a MUST have waited on BOTH st_c_main and st_c_side from span 0 (not evicted at 16)!
        rec_a = {ev.recorded_on for ev in st_prod_a.waited_events}
        self.assertIn(st_c_main, rec_a)
        self.assertIn(st_c_side, rec_a)

        # Now a DIFFERENT producer stream `st_prod_b` allocates the UNCOVERED remainder [128 KiB, 256 KiB)
        # of span 0 while span 0's consumer events are STILL incomplete!
        st_prod_b = _FakeStream(22)
        res_b = mesh.allgather_many_leased([inp_64k], stream=st_prod_b)
        self.assertIsNotNone(res_b)
        (_out_b, lease_b) = res_b
        self.assertEqual(lease_b.byte_span, (128 * 1024, 256 * 1024))
        rec_b = {ev.recorded_on for ev in st_prod_b.waited_events}
        self.assertIn(st_c_main, rec_b)
        self.assertIn(st_c_side, rec_b)

        # Release lease_a & lease_b; a THIRD producer stream `st_prod_c` reusing [0, 128 KiB) while
        # original span-0 events are STILL incomplete must ALSO wait on original + new events!
        lease_a.release(st_prod_a)
        lease_b.release(st_prod_b)
        mesh._ag_cursor = 0
        st_prod_c = _FakeStream(23)
        res_c = mesh.allgather_many_leased([inp_64k], stream=st_prod_c)
        self.assertIsNotNone(res_c)
        (_out_c, lease_c) = res_c
        rec_c = {ev.recorded_on for ev in st_prod_c.waited_events}
        self.assertIn(st_c_main, rec_c)
        self.assertIn(st_c_side, rec_c)
        self.assertIn(st_prod_a, rec_c)
        lease_c.release(st_prod_c)

        # Also verify stream-only (fev=None) partial overlap preserves uncovered remainder [128 KiB, 256 KiB)
        for _flo, _fhi, _fst, fev in list(mesh._retired_ag_fences):
            if fev is not None:
                fev.completed = True
        mesh._prune_completed_ag_fences()
        self.assertEqual(mesh._retired_ag_fences, [])

        st_legacy_cons = _FakeStream(30)
        mesh._retired_ag_fences.append((0, 256 * 1024, st_legacy_cons, None))
        st_legacy_p1 = _FakeStream(31)
        mesh._fence_ag_span(0, 128 * 1024, stream=st_legacy_p1)
        self.assertIn(st_legacy_cons, st_legacy_p1.waited_streams)
        st_legacy_p2 = _FakeStream(32)
        mesh._fence_ag_span(128 * 1024, 256 * 1024, stream=st_legacy_p2)
        self.assertIn(st_legacy_cons, st_legacy_p2.waited_streams)

    def test_p1_14_uma_2048_allocation_aware_admission_and_p1_15_dockerfile_provenance(self) -> None:
        if str(ROOT / "patches") not in sys.path:
            sys.path.insert(0, str(ROOT / "patches"))
        from spark_ds41_trellismx import scheduler_priority_hook as sph

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_UMA_ADMISSION_FLOOR_MIB", None)
            cfg_def = sph.SchedulerPriorityConfig.from_env()
            self.assertEqual(cfg_def.uma_admission_floor_mib, 1536)
            self.assertAlmostEqual(cfg_def.uma_alloc_per_1k_tok_mib, 32.0)

        observed_pause: list[str] = []

        class _AllocAwareSched:
            def __init__(self) -> None:
                self.policy = types.SimpleNamespace(name="PRIORITY")
                self._pause_state = types.SimpleNamespace(name="UNPAUSED")
                self.max_num_batched_tokens = 8320
                self.running = [types.SimpleNamespace(request_id="dec-1", is_prefill_chunk=False)]
                self.waiting: list = []
                self.async_kv_waiting: list = []
                self.skipped_waiting: list = []
                self.kv_holding_waiting: list = []

            def schedule(self):
                observed_pause.append(self._pause_state.name)
                return self._pause_state.name

        cfg = sph.SchedulerPriorityConfig(
            enabled=True,
            uma_admission_floor_mib=2048,
            uma_alloc_per_1k_tok_mib=32.0,
            uma_probe_ttl_s=0.0,
        )
        self.assertTrue(sph.install_scheduler_priority_hook(_AllocAwareSched, config=cfg))
        sched = _AllocAwareSched()

        # MemAvailable = 2,150 MiB (> 2,048 MiB raw floor):
        # - Short 1,024-tok chat needs 2,048 + 32 = 2,080 MiB -> ADMITTED (UNPAUSED)!
        # - Long 8,192-tok prefill needs 2,048 + 256 = 2,304 MiB -> DEFERRED (PAUSED_NEW)!
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write(f"MemTotal:       127598592 kB\nMemAvailable:    {2150 * 1024} kB\n")
            mem_path = tf.name
        try:
            with mock.patch.dict(os.environ, {"SPARK_UMA_MEMINFO_PATH": mem_path}, clear=False):
                sched.waiting = [types.SimpleNamespace(request_id="short-1k", num_tokens=1024, num_computed_tokens=0)]
                sched.schedule()
                self.assertEqual(observed_pause[-1], "UNPAUSED")

                sched.waiting = [types.SimpleNamespace(request_id="long-8k", num_tokens=8192, num_computed_tokens=0)]
                sched.schedule()
                self.assertEqual(observed_pause[-1], "PAUSED_NEW")
                self.assertEqual(sched._pause_state.name, "UNPAUSED")
        finally:
            os.unlink(mem_path)

        # P1-15: Verify Dockerfile.v070 pins :v0.6.2, sets 1536 MiB max-speed admission floor,
        # executes _l2_once_enabled(), and verifies SHA-256 of imported b12x & flashinfer modules
        dockerfile = (ROOT / "docker/Dockerfile.v070").read_text(encoding="utf-8")
        for required_token in (
            "ARG BASE_IMAGE=deepseek-v41-1214-spark:v0.6.2",
            "SPARK_UMA_ADMISSION_FLOOR_MIB=1536",
            "mhc_mod._l2_once_enabled()",
            "tl_moe_mod._l2_once_enabled()",
            "b12x.moe._shared.p8.kernels.grouped_fc2_grid376",
            "flashinfer.experimental.b12x.moe._shared.p8.kernels.grouped_fc2_grid376",
            "b12x.moe._shared.p8.kernels.route_hoist_dynamic",
            "flashinfer.experimental.b12x.moe._shared.p8.kernels.route_hoist_dynamic",
        ):
            self.assertIn(required_token, dockerfile)


if __name__ == "__main__":
    unittest.main()
