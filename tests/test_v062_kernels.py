# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CPU CI unit tests for v0.6.2 kernel, loader, DirectMesh lease, and hook fixes.

Designed to execute cleanly both in standard Python environments and when third-party
packages (``torch``, ``numpy``) are explicitly blocked via ``sys.modules[...] = None``.
"""

from __future__ import annotations

import ast
import gc
import importlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock
import weakref

ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = ROOT / "patches"
UPSTREAM_DIR = PATCHES_DIR / "v061_upstream"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))


# ---------------------------------------------------------------------------
# Pure-stdlib fake Tensor / CUDA runtime helpers (works with torch/numpy=None)
# ---------------------------------------------------------------------------


class _FakeDType:
    def __init__(self, name: str, itemsize: int, is_float: bool = True) -> None:
        self.name = name
        self.itemsize = itemsize
        self.is_floating_point = is_float

    def __repr__(self) -> str:
        return f"fake_torch.{self.name}"


class _FakeDevice:
    def __init__(self, dev_type: str = "cuda", index: int = 0) -> None:
        self.type = dev_type
        self.index = index

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.type == other or f"{self.type}:{self.index}" == other
        return (
            isinstance(other, _FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )

    def __hash__(self) -> int:
        return hash((self.type, self.index))

    def __str__(self) -> str:
        return f"{self.type}:{self.index}" if self.type == "cuda" else self.type


class _FakeStorage:
    def __init__(self, buf: bytearray, ptr: int) -> None:
        self.buf = buf
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


class _FakeByteTensor:
    """Byte-backed fake tensor supporting slicing, memoryview(.numpy()), and async DMA simulation."""

    _next_ptr: int = 0x100000

    def __init__(
        self,
        buf: bytearray,
        *,
        offset: int = 0,
        length: int | None = None,
        dtype: _FakeDType | None = None,
        shape: tuple[int, ...] | None = None,
        device: _FakeDevice | None = None,
        ptr_base: int | None = None,
        pinned: bool = False,
        pending_dma_queue: list | None = None,
    ) -> None:
        self._buf = buf
        self._offset = int(offset)
        self._nbytes = (len(buf) - self._offset) if length is None else int(length)
        self.dtype = dtype or _FAKE_UINT8
        self.device = device or _FakeDevice("cpu", 0)
        self.pinned = pinned
        self._pending_dma_queue = pending_dma_queue
        if ptr_base is None:
            ptr_base = _FakeByteTensor._next_ptr
            _FakeByteTensor._next_ptr += max(4096, ((len(buf) + 4095) // 4096) * 4096)
        self._ptr_base = int(ptr_base)
        elem_sz = max(1, self.dtype.itemsize)
        self.shape = shape if shape is not None else (self._nbytes // elem_sz,)
        self._storage = _FakeStorage(self._buf, self._ptr_base)

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def element_size(self) -> int:
        return self.dtype.itemsize

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def data_ptr(self) -> int:
        return self._ptr_base + self._offset

    def untyped_storage(self) -> _FakeStorage:
        return self._storage

    def is_contiguous(self) -> bool:
        return True

    def contiguous(self) -> "_FakeByteTensor":
        return self

    def stride(self, dim: int | None = None):
        strides = [1] * len(self.shape)
        acc = 1
        for idx in range(len(self.shape) - 1, -1, -1):
            strides[idx] = acc
            acc *= max(1, int(self.shape[idx]))
        if dim is not None:
            return strides[dim]
        return tuple(strides)

    def numpy(self) -> memoryview:
        return memoryview(self._buf)[self._offset : self._offset + self._nbytes]

    def __getitem__(self, sl) -> "_FakeByteTensor":
        if isinstance(sl, slice):
            dim0 = int(self.shape[0]) if self.shape else (self._nbytes // self.dtype.itemsize)
            row_bytes = (self._nbytes // dim0) if dim0 > 0 else self.dtype.itemsize
            start, stop, step = sl.indices(dim0)
            if step != 1:
                raise ValueError("FakeByteTensor only supports unit-step slices")
            byte_off = self._offset + start * row_bytes
            byte_len = max(0, (stop - start) * row_bytes)
            new_shape = (stop - start, *self.shape[1:]) if self.shape else (0,)
            return _FakeByteTensor(
                self._buf,
                offset=byte_off,
                length=byte_len,
                dtype=self.dtype,
                shape=new_shape,
                device=self.device,
                ptr_base=self._ptr_base,
                pinned=self.pinned,
                pending_dma_queue=self._pending_dma_queue,
            )
        raise TypeError(f"Unsupported index {sl!r}")

    def copy_(self, src: "_FakeByteTensor", non_blocking: bool = False) -> "_FakeByteTensor":
        n = self._nbytes
        if non_blocking and self._pending_dma_queue is not None:
            # Simulate genuine asynchronous H2D DMA: do NOT read src._buf yet!
            # Instead, read src._buf only when the CUDA stream/event synchronizes,
            # exposing any bug that overwrites pinned host memory before DMA drains.
            def _execute_dma() -> None:
                data = bytes(
                    memoryview(src._buf)[src._offset : src._offset + n]
                )
                self._buf[self._offset : self._offset + n] = data

            self._pending_dma_queue.append(_execute_dma)
        else:
            self._buf[self._offset : self._offset + n] = memoryview(src._buf)[
                src._offset : src._offset + n
            ]
        return self

    def zero_(self) -> "_FakeByteTensor":
        self._buf[self._offset : self._offset + self._nbytes] = b"\x00" * self._nbytes
        return self

    def add_(self, other: "_FakeByteTensor") -> "_FakeByteTensor":
        for i in range(self._nbytes):
            self._buf[self._offset + i] = (
                self._buf[self._offset + i] + other._buf[other._offset + i]
            ) & 0xFF
        return self

    def to(self, dtype: _FakeDType) -> "_FakeByteTensor":
        if dtype == self.dtype:
            return self
        cp = bytearray(self._buf[self._offset : self._offset + self._nbytes])
        return _FakeByteTensor(
            cp,
            dtype=dtype,
            shape=self.shape,
            device=self.device,
            pending_dma_queue=self._pending_dma_queue,
        )

    def cpu(self) -> "_FakeByteTensor":
        cp = bytearray(self._buf[self._offset : self._offset + self._nbytes])
        return _FakeByteTensor(
            cp,
            dtype=self.dtype,
            shape=self.shape,
            device=_FakeDevice("cpu", 0),
        )

    def clone(self) -> "_FakeByteTensor":
        cp = bytearray(self._buf[self._offset : self._offset + self._nbytes])
        return _FakeByteTensor(
            cp,
            dtype=self.dtype,
            shape=self.shape,
            device=self.device,
        )

    def view(self, dtype: _FakeDType) -> "_FakeByteTensor":
        elem_sz = dtype.itemsize
        return _FakeByteTensor(
            self._buf,
            offset=self._offset,
            length=self._nbytes,
            dtype=dtype,
            shape=(self._nbytes // elem_sz,),
            device=self.device,
            ptr_base=self._ptr_base,
            pinned=self.pinned,
            pending_dma_queue=self._pending_dma_queue,
        )

    def reshape(self, shape: tuple[int, ...] | int, *rest: int) -> "_FakeByteTensor":
        target_shape = (shape, *rest) if isinstance(shape, int) else tuple(shape)
        return _FakeByteTensor(
            self._buf,
            offset=self._offset,
            length=self._nbytes,
            dtype=self.dtype,
            shape=target_shape,
            device=self.device,
            ptr_base=self._ptr_base,
            pinned=self.pinned,
            pending_dma_queue=self._pending_dma_queue,
        )


_FAKE_UINT8 = _FakeDType("uint8", 1, is_float=False)
_FAKE_INT8 = _FakeDType("int8", 1, is_float=False)
_FAKE_INT16 = _FakeDType("int16", 2, is_float=False)
_FAKE_UINT16 = _FakeDType("uint16", 2, is_float=False)
_FAKE_INT32 = _FakeDType("int32", 4, is_float=False)
_FAKE_UINT32 = _FakeDType("uint32", 4, is_float=False)
_FAKE_INT64 = _FakeDType("int64", 8, is_float=False)
_FAKE_FLOAT16 = _FakeDType("float16", 2, is_float=True)
_FAKE_BFLOAT16 = _FakeDType("bfloat16", 2, is_float=True)
_FAKE_FLOAT32 = _FakeDType("float32", 4, is_float=True)
_FAKE_FLOAT64 = _FakeDType("float64", 8, is_float=True)
_FAKE_FP8_E4M3 = _FakeDType("float8_e4m3fn", 1, is_float=True)
_FAKE_BOOL = _FakeDType("bool", 1, is_float=False)


def _make_fake_torch(*, corrupt_on_sync: bool = False):
    """Build a pure-stdlib fake ``torch`` module with deferred async H2D DMA queue."""
    dma_queue: list = []
    pinned_allocs: list[int] = []
    created_dsts: list[_FakeByteTensor] = []

    class FakeStream:
        def __init__(self, stream_id: int = 1) -> None:
            self.cuda_stream = stream_id
            self.waited_events: list = []
            self.waited_streams: list = []

        def wait_event(self, ev: object) -> None:
            self.waited_events.append(ev)

        def wait_stream(self, st: object) -> None:
            self.waited_streams.append(st)

    main_stream = FakeStream(0xABCD)

    class FakeEvent:
        def __init__(self, *args, **kwargs) -> None:
            self._captured: list = []

        def record(self, stream: object | None = None) -> None:
            self._captured = list(dma_queue)
            dma_queue.clear()

        def synchronize(self) -> None:
            pending = list(self._captured)
            self._captured.clear()
            for fn in pending:
                fn()

    def _sync_all(device: object | None = None) -> None:
        pending = list(dma_queue)
        dma_queue.clear()
        for fn in pending:
            fn()
        if corrupt_on_sync and created_dsts:
            created_dsts[-1]._buf[0] ^= 0xFF

    def _empty(
        shape: tuple[int, ...] | int,
        *,
        dtype: _FakeDType = _FAKE_FLOAT32,
        device: _FakeDevice | str | None = None,
        pin_memory: bool = False,
    ) -> _FakeByteTensor:
        dims = (shape,) if isinstance(shape, int) else tuple(int(d) for d in shape)
        numel = 1
        for d in dims:
            numel *= d
        nbytes = numel * dtype.itemsize
        if pin_memory:
            pinned_allocs.append(nbytes)
        dev = (
            _FakeDevice(device, 0)
            if isinstance(device, str)
            else (device or _FakeDevice("cpu", 0))
        )
        t = _FakeByteTensor(
            bytearray(nbytes),
            dtype=dtype,
            shape=dims,
            device=dev,
            pinned=pin_memory,
            pending_dma_queue=dma_queue if dev.type == "cuda" else None,
        )
        if dev.type == "cuda":
            created_dsts.append(t)
        return t

    fake_cuda = types.SimpleNamespace(
        Event=FakeEvent,
        Stream=FakeStream,
        synchronize=_sync_all,
        current_stream=lambda dev=None: main_stream,
        is_available=lambda: True,
        is_current_stream_capturing=lambda: False,
        current_device=lambda: 0,
        empty_cache=lambda: None,
    )

    fake_torch = types.SimpleNamespace(
        uint8=_FAKE_UINT8,
        int8=_FAKE_INT8,
        int16=_FAKE_INT16,
        uint16=_FAKE_UINT16,
        int32=_FAKE_INT32,
        uint32=_FAKE_UINT32,
        int64=_FAKE_INT64,
        float16=_FAKE_FLOAT16,
        bfloat16=_FAKE_BFLOAT16,
        float32=_FAKE_FLOAT32,
        float64=_FAKE_FLOAT64,
        float8_e4m3fn=_FAKE_FP8_E4M3,
        bool=_FAKE_BOOL,
        empty=_empty,
        cuda=fake_cuda,
        _pinned_allocs=pinned_allocs,
        _main_stream=main_stream,
    )
    return fake_torch


def _write_test_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, object] = {"__metadata__": {"format": "trellismx_p8_test"}}
    blobs: list[bytes] = []
    offset = 0
    for name, (dtype_str, shape, raw) in tensors.items():
        hdr[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)


def _load_mesh_helpers_stdlib() -> tuple[object, type]:
    """Compile and extract ``_compute_exchange_carve`` and ``ExchangeLease`` from
    ``patches/v061_upstream/mesh.py`` using stdlib ``ast`` so tests run even when
    ``torch`` is blocked in ``sys.modules``."""
    src = (UPSTREAM_DIR / "mesh.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(UPSTREAM_DIR / "mesh.py"))
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in ("_compute_exchange_carve", "ExchangeLease")
    ]
    mod_ast = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    fake_torch = _make_fake_torch()
    ns: dict[str, object] = {"torch": fake_torch}
    exec(compile(mod_ast, str(UPSTREAM_DIR / "mesh.py"), "exec"), ns)
    return ns["_compute_exchange_carve"], ns["ExchangeLease"]  # type: ignore[return-value]


class TestV062KernelsAndHooks(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Zero top-level third-party imports under blocked torch & numpy
    # ------------------------------------------------------------------
    def test_zero_top_level_third_party_imports_when_blocked(self) -> None:
        target_mods = (
            "spark_ds41_trellismx.hybrid_moe",
            "spark_ds41_trellismx.p8_direct_roce",
            "spark_ds41_trellismx.p8_prepack_input",
            "spark_ds41_trellismx.lm_head_fp8_hook",
            "spark_ds41_trellismx.short_indexer_skip_hook",
            "spark_ds41_trellismx.sink_request_error_hook",
        )
        saved = {k: sys.modules.get(k) for k in (*target_mods, "torch", "numpy")}
        try:
            for name in target_mods:
                sys.modules.pop(name, None)
            sys.modules["torch"] = None  # type: ignore[assignment]
            sys.modules["numpy"] = None  # type: ignore[assignment]
            for name in target_mods:
                mod = importlib.import_module(name)
                self.assertIsNotNone(mod)
        finally:
            for k, val in saved.items():
                if val is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = val

    # ------------------------------------------------------------------
    # 2. P0 Async Weight-Loading Race Fix + SPARK_TRELLISMX_VERIFY_LOAD
    # ------------------------------------------------------------------
    def test_double_buffered_pinned_loader_prevents_async_dma_overwrite(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm

        fake_torch = _make_fake_torch(corrupt_on_sync=False)
        expected_trellis = (
            b"AAAA" * 4 + b"BBBB" * 4 + b"CCCC" * 4 + b"DDDD" * 4 + b"EEEE" * 2
        )  # 72 bytes across 5 slots of 16 bytes (chunk_bytes=32 -> 2x16B slots)
        expected_scales = b"\x01\x02\x03\x04\x05\x06\x07\x08"

        with tempfile.TemporaryDirectory() as td:
            st_path = Path(td) / "layer_p8.safetensors"
            _write_test_safetensors(
                st_path,
                {
                    "w13_trellis": ("U8", [len(expected_trellis)], expected_trellis),
                    "w13_scale": ("U8", [len(expected_scales)], expected_scales),
                },
            )
            with (
                mock.patch.object(hm, "torch", fake_torch),
                mock.patch.dict(os.environ, {"SPARK_TRELLISMX_VERIFY_LOAD": "1"}),
            ):
                src_obj, loaded = hm._load_sidecar_direct_p8_source(
                    st_path,
                    device=_FakeDevice("cuda", 0),
                    p8_tensor_source_cls=lambda t, m: (t, m),
                    chunk_bytes=32,
                )

        self.assertEqual(fake_torch._pinned_allocs, [16, 16])
        self.assertEqual(bytes(loaded["w13_trellis"].numpy()), expected_trellis)
        self.assertEqual(bytes(loaded["w13_scale"].numpy()), expected_scales)
        self.assertEqual(src_obj[1].get("format"), "trellismx_p8_test")

    def test_verify_load_detects_corrupted_device_bytes(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm

        fake_torch = _make_fake_torch(corrupt_on_sync=True)
        payload = b"0123456789ABCDEF" * 3

        with tempfile.TemporaryDirectory() as td:
            st_path = Path(td) / "corrupt_p8.safetensors"
            _write_test_safetensors(
                st_path,
                {"w2_trellis": ("U8", [len(payload)], payload)},
            )
            with (
                mock.patch.object(hm, "torch", fake_torch),
                mock.patch.dict(os.environ, {"SPARK_TRELLISMX_VERIFY_LOAD": "1"}),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "sidecar load verification failed"
                ):
                    hm._load_sidecar_direct_p8_source(
                        st_path,
                        device=_FakeDevice("cuda", 0),
                        p8_tensor_source_cls=lambda t, m: (t, m),
                        chunk_bytes=32,
                    )

    # ------------------------------------------------------------------
    # 3. P0 Fail-Closed AB_FFN, Uninitialized SP Shell, & 8B shared_ptr
    # ------------------------------------------------------------------
    def test_sp_prefill_active_without_mxfp8_payload_fails_closed(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm

        fake_sp = types.ModuleType("spark_ds41.model.sp_prefill")
        fake_linear = types.ModuleType("spark_ds41.tilelang.linear")
        fake_model_pkg = types.ModuleType("spark_ds41.model")
        fake_tl_pkg = types.ModuleType("spark_ds41.tilelang")
        fake_root_pkg = types.ModuleType("spark_ds41")

        # Case A: SP inactive (current() is None) -> returns None cleanly (TP=1 prefill safe)
        fake_sp.current = lambda: None  # type: ignore[attr-defined]
        fake_linear.optional_provided_mxfp8 = lambda hs: None  # type: ignore[attr-defined]
        fake_model_pkg.sp_prefill = fake_sp  # type: ignore[attr-defined]
        fake_tl_pkg.linear = fake_linear  # type: ignore[attr-defined]

        with mock.patch.dict(
            sys.modules,
            {
                "spark_ds41": fake_root_pkg,
                "spark_ds41.model": fake_model_pkg,
                "spark_ds41.model.sp_prefill": fake_sp,
                "spark_ds41.tilelang": fake_tl_pkg,
                "spark_ds41.tilelang.linear": fake_linear,
            },
        ):
            self.assertIsNone(hm._get_sp_prefill_mxfp8_payload(object()))

            # Case B: SP active (current() is not None) with missing payload -> RuntimeError!
            fake_sp.current = lambda: object()  # type: ignore[attr-defined]
            with self.assertRaisesRegex(
                RuntimeError, "refusing to read uninitialized rows shell"
            ):
                hm._get_sp_prefill_mxfp8_payload(object())

    def test_ab_ffn_state_exception_fails_closed_and_active_blocks_alias(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm

        fake_torch = _make_fake_torch()
        dev = _FakeDevice("cuda", 0)
        m, hidden, topk = 8, 512, 2

        class _RecRuntime:
            def __init__(self) -> None:
                self.last_p8_out = None

            def scratch_specs(self, device, m_val, cfg):
                return (types.SimpleNamespace(nbytes=1024),)

            def __call__(self, x_bf16, weights_f32, ids_i32, p8_out, **kwargs):
                self.last_p8_out = p8_out

        def _build_adapter():
            rt = _RecRuntime()
            ad = object.__new__(hm.TrellisMXTileLangHybridExperts)
            ad.layer_idx = 5
            ad._runtime = rt
            ad._max_scratch_nbytes = 1024
            ad._launch_config = None
            ad._prepared_max_tokens = 4
            ad._workspace_pool = types.SimpleNamespace(
                ensure_arena=lambda d, b, ephemeral=False: fake_torch.empty(
                    (b,), dtype=_FAKE_UINT8, device=d
                ),
                ensure_bf16_in=lambda d, m_v, h_v, ephemeral=False: fake_torch.empty(
                    (m_v, h_v), dtype=_FAKE_BFLOAT16, device=d
                ),
                ensure_bf16_out=lambda d, m_v, h_v, ephemeral=False: fake_torch.empty(
                    (m_v, h_v), dtype=_FAKE_BFLOAT16, device=d
                ),
                ensure_i32_ids=lambda d, m_v, k_v, ephemeral=False: fake_torch.empty(
                    (m_v, k_v), dtype=_FAKE_INT32, device=d
                ),
                ensure_f32_weights=lambda d, m_v, k_v, ephemeral=False: fake_torch.empty(
                    (m_v, k_v), dtype=_FAKE_FLOAT32, device=d
                ),
            )
            ad._expert_budget_ctrl = None
            ad._num_experts = 384
            ad.fold_shared = True
            ad.defer_combine = True
            ad.deferred_combine = None
            return ad, rt

        fake_kernels = types.ModuleType("spark_ds41.model.kernels")
        fake_sp = types.ModuleType("spark_ds41.model.sp_prefill")
        fake_sp.current = lambda: None  # type: ignore[attr-defined]
        fake_model_pkg = types.ModuleType("spark_ds41.model")
        fake_model_pkg.kernels = fake_kernels  # type: ignore[attr-defined]
        fake_model_pkg.sp_prefill = fake_sp  # type: ignore[attr-defined]
        fake_root_pkg = types.ModuleType("spark_ds41")

        x = fake_torch.empty((m, hidden), dtype=_FAKE_BFLOAT16, device=dev)
        sh = fake_torch.empty((m, hidden), dtype=_FAKE_BFLOAT16, device=dev)
        w = fake_torch.empty((m, topk), dtype=_FAKE_FLOAT32, device=dev)
        ids = fake_torch.empty((m, topk), dtype=_FAKE_INT32, device=dev)

        with (
            mock.patch.object(hm, "torch", fake_torch),
            mock.patch.dict(
                sys.modules,
                {
                    "spark_ds41": fake_root_pkg,
                    "spark_ds41.model": fake_model_pkg,
                    "spark_ds41.model.kernels": fake_kernels,
                    "spark_ds41.model.sp_prefill": fake_sp,
                },
            ),
        ):
            # 1) Broken current_ab_ffn_state() must raise (fail-closed), never silently alias!
            def _boom():
                raise RuntimeError("corrupted ab_ffn contextvar")

            fake_kernels.current_ab_ffn_state = _boom  # type: ignore[attr-defined]
            ad1, _ = _build_adapter()
            ad1.combine_addend = sh
            with self.assertRaisesRegex(RuntimeError, "corrupted ab_ffn contextvar"):
                ad1.apply(None, x, topk_weights=w, topk_ids=ids)

            # 2) Active AB_FFN remap (_ab_q > 0) must disable eager_shared aliasing
            waited = [0]
            fake_kernels.current_ab_ffn_state = lambda: (  # type: ignore[attr-defined]
                4,
                lambda: waited.__setitem__(0, waited[0] + 1),
            )
            ad2, rt2 = _build_adapter()
            ad2.combine_addend = sh
            ad2.apply(None, x, topk_weights=w, topk_ids=ids)
            self.assertIsNot(rt2.last_p8_out, sh)
            self.assertEqual(waited[0], 1)

    # ------------------------------------------------------------------
    # 4. p8_direct_roce.py PDL ordering & 8B shared_ptr alignment guards
    # ------------------------------------------------------------------
    def test_p8_direct_roce_pdl_wait_and_shared_ptr_ordering(self) -> None:
        from spark_ds41_trellismx import p8_direct_roce as p8r

        src = p8r.render_p8_roce_cuda_source(
            topk=6,
            hidden=5120,
            experts=384,
            intermediate=1152,
            direct_roce_header="// stub roce header\n",
        )
        fn_start = src.index("void p8_compute_h512_bf16x4(")
        fn_end = src.index("#if ENABLE_DIRECT_ROCE", fn_start)
        compute_body = src[fn_start:fn_end]

        wait_pos = compute_body.index('asm volatile("griddepcontrol.wait;");')
        topk_pos = compute_body.index("topk_ids[row0 + k]")
        svh_pos = compute_body.index("p8_ld_global_nc_f16x4_to_f32x4")
        sh_load_pos = compute_body.index("p8_ld_global_bf16x4_to_f32x4(sh_ptr")

        self.assertLess(topk_pos, wait_pos)
        self.assertLess(svh_pos, wait_pos)
        self.assertGreater(
            sh_load_pos,
            wait_pos,
            "shared_ptr load must occur strictly BELOW griddepcontrol.wait;",
        )

        roce_start = src.index("void p8_roce_combine_impl(")
        banded_start = src.index("void p8_banded_combine_impl(")
        banded_end = src.index("#define DEFINE_P8_BANDED_ENTRY", banded_start)
        roce_body = src[roce_start:banded_start]
        banded_body = src[banded_start:banded_end]

        self.assertIn("SHARED_MODE, true>", roce_body)
        self.assertIn("SHARED_MODE, false>", banded_body)
        self.assertNotIn("SHARED_MODE, true>", banded_body)

        # Verify 8B alignment enforcement & forced use_pdl=False in launch_banded
        mod = object.__new__(p8r._CompiledP8RoceModule)
        launched: list[tuple[str, int, bool]] = []
        mod._launch = lambda fn, gx, args, st, use_pdl: launched.append(  # type: ignore[method-assign]
            (fn, gx, use_pdl)
        )
        ptr_ok = types.SimpleNamespace(data_ptr=lambda: 0x2000)
        ptr_bad = types.SimpleNamespace(data_ptr=lambda: 0x2002)

        with self.assertRaisesRegex(ValueError, "8-byte aligned"):
            mod.launch_banded(
                route_output=ptr_ok,
                fp16_routes=True,
                weights=ptr_ok,
                topk_ids=ptr_ok,
                scale_component_packed=ptr_ok,
                shared=ptr_bad,
                shared_mode=1,
                dst=ptr_ok,
                row_start=0,
                num_rows=4,
                col_block_start=0,
                num_col_blocks=10,
                dst_row_stride_elems=5120,
                stream_ptr=0,
                use_pdl=True,
            )

        mod.launch_banded(
            route_output=ptr_ok,
            fp16_routes=True,
            weights=ptr_ok,
            topk_ids=ptr_ok,
            scale_component_packed=ptr_ok,
            shared=ptr_ok,
            shared_mode=1,
            dst=ptr_ok,
            row_start=0,
            num_rows=4,
            col_block_start=0,
            num_col_blocks=10,
            dst_row_stride_elems=5120,
            stream_ptr=0,
            use_pdl=True,
        )
        self.assertEqual(launched, [("p8_banded_fp16_sh1", 40, False)])

    # ------------------------------------------------------------------
    # 5. Decoupled PREPACK_SP & strict scratch_views validation
    # ------------------------------------------------------------------
    def test_validate_p8_prepack_views_and_sp_inputs(self) -> None:
        from spark_ds41_trellismx.p8_prepack_input import (
            validate_p8_prepack_sp_inputs,
            validate_p8_prepack_views,
        )

        dev = _FakeDevice("cuda", 0)
        m, hidden = 16, 5120

        def _mk_view(ptr: int, nbytes: int, dtype: _FakeDType):
            return _FakeByteTensor(
                bytearray(nbytes),
                dtype=dtype,
                shape=(nbytes // dtype.itemsize,),
                device=dev,
                ptr_base=ptr,
            )

        valid_views = {
            "supports_prepacked_input": True,
            "p8_input_mode": "1plane",
            "packed_a": _mk_view(0x10000, m * hidden, _FAKE_UINT32),
            "scale_flat": _mk_view(0x30000, m * (hidden // 32), _FAKE_UINT32),
            "gate_up_suh": _mk_view(0x50000, hidden * 2, _FAKE_FLOAT16),
        }
        pa, sf, suh = validate_p8_prepack_views(
            valid_views, m=m, hidden=hidden, device=dev
        )
        self.assertIs(pa, valid_views["packed_a"])
        self.assertIs(sf, valid_views["scale_flat"])
        self.assertIs(suh, valid_views["gate_up_suh"])

        # Misaligned scale_flat (8B instead of 16B for st.global.v4.u32) -> ValueError
        bad_sf = dict(
            valid_views,
            scale_flat=_mk_view(0x30008, m * (hidden // 32), _FAKE_UINT32),
        )
        with self.assertRaisesRegex(ValueError, "scale_flat must be 16-byte aligned"):
            validate_p8_prepack_views(bad_sf, m=m, hidden=hidden, device=dev)

        # bfloat16 gate_up_suh instead of IEEE float16 -> ValueError
        bad_suh = dict(
            valid_views,
            gate_up_suh=_mk_view(0x50000, hidden * 2, _FAKE_BFLOAT16),
        )
        with self.assertRaisesRegex(ValueError, "IEEE float16"):
            validate_p8_prepack_views(bad_suh, m=m, hidden=hidden, device=dev)

        # Undersized packed_a -> ValueError
        bad_cap = dict(
            valid_views,
            packed_a=_mk_view(0x10000, m * hidden - 4, _FAKE_UINT32),
        )
        with self.assertRaisesRegex(ValueError, "packed_a capacity"):
            validate_p8_prepack_views(bad_cap, m=m, hidden=hidden, device=dev)

        # Valid SP MXFP8 inputs vs misaligned sp_values
        sp_v = _FakeByteTensor(
            bytearray(m * hidden),
            dtype=_FAKE_FP8_E4M3,
            shape=(m, hidden),
            device=dev,
            ptr_base=0x70000,
        )
        sp_s = _FakeByteTensor(
            bytearray(m * (hidden // 32)),
            dtype=_FAKE_UINT8,
            shape=(m, hidden // 32),
            device=dev,
            ptr_base=0x90000,
        )
        validate_p8_prepack_sp_inputs(sp_v, sp_s, m=m, hidden=hidden, device=dev)

        sp_v_unaligned = _FakeByteTensor(
            bytearray(m * hidden),
            dtype=_FAKE_FP8_E4M3,
            shape=(m, hidden),
            device=dev,
            ptr_base=0x70002,
        )
        with self.assertRaisesRegex(ValueError, "4-byte aligned"):
            validate_p8_prepack_sp_inputs(
                sp_v_unaligned, sp_s, m=m, hidden=hidden, device=dev
            )

    def test_decoupled_prepack_sp_runs_when_banded_sp_disabled(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm
        import spark_ds41_trellismx.p8_direct_roce as p8r
        import spark_ds41_trellismx.p8_prepack_input as p8p

        fake_torch = _make_fake_torch()
        dev = _FakeDevice("cuda", 0)
        m, hidden, topk = 7, 512, 2

        events: list[str] = []
        route_out = fake_torch.empty((m * topk, hidden), dtype=_FAKE_FLOAT16, device=dev)

        class _PrepackCapableRuntime:
            full_coupled = True
            deterministic_output = True
            experts = 384
            intermediate = 1152
            scale_component_packed = fake_torch.empty(
                (4096,), dtype=_FAKE_UINT16, device=dev
            )

            def scratch_specs(self, device, m_val, cfg):
                return (types.SimpleNamespace(nbytes=65536),)

            def scratch_views(self, m_val, arena, cfg):
                return {
                    "supports_prepacked_input": True,
                    "p8_input_mode": "1plane",
                    "packed_a": _FakeByteTensor(
                        bytearray(m_val * hidden),
                        dtype=_FAKE_UINT32,
                        shape=(m_val * (hidden // 4),),
                        device=dev,
                        ptr_base=0x100000,
                    ),
                    "scale_flat": _FakeByteTensor(
                        bytearray(m_val * (hidden // 32)),
                        dtype=_FAKE_UINT32,
                        shape=(m_val * (hidden // 128),),
                        device=dev,
                        ptr_base=0x200000,
                    ),
                    "gate_up_suh": _FakeByteTensor(
                        bytearray(hidden * 2),
                        dtype=_FAKE_FLOAT16,
                        shape=(hidden,),
                        device=dev,
                        ptr_base=0x300000,
                    ),
                }

            def run_routed_fc1_fc2(
                self, weights_f32, ids_i32, *, scratch, x, config, prepacked_input
            ):
                events.append(f"fc1_fc2(prepacked={prepacked_input},x_none={x is None})")
                return route_out, True

            def __call__(self, *args, **kwargs):
                raise AssertionError(
                    "Standard BF16 runtime.__call__ must NOT run when decoupled PREPACK_SP succeeds"
                )

        class _FakePrepackMod:
            def launch(self, **kwargs) -> None:
                events.append(f"prepack(m={kwargs['active_m']},h={kwargs['hidden']})")

        class _FakeReducerMod:
            def launch_banded(self, **kwargs) -> None:
                events.append(
                    f"reduce(rows={kwargs['num_rows']},blks={kwargs['num_col_blocks']},sh_mode={kwargs['shared_mode']},pdl={kwargs['use_pdl']})"
                )
                kwargs["dst"]._buf[: m * hidden * 2] = b"\x5a" * (m * hidden * 2)

        ad = object.__new__(hm.TrellisMXTileLangHybridExperts)
        ad.layer_idx = 0
        ad._runtime = _PrepackCapableRuntime()
        ad._max_scratch_nbytes = 65536
        ad._launch_config = None
        ad._prepared_max_tokens = 4
        ad._workspace_pool = types.SimpleNamespace(
            ensure_arena=lambda d, b, ephemeral=False: fake_torch.empty(
                (b,), dtype=_FAKE_UINT8, device=d
            ),
            ensure_bf16_out=lambda d, m_v, h_v, ephemeral=False: fake_torch.empty(
                (m_v, h_v), dtype=_FAKE_BFLOAT16, device=d
            ),
            ensure_i32_ids=lambda d, m_v, k_v, ephemeral=False: fake_torch.empty(
                (m_v, k_v), dtype=_FAKE_INT32, device=d
            ),
            ensure_f32_weights=lambda d, m_v, k_v, ephemeral=False: fake_torch.empty(
                (m_v, k_v), dtype=_FAKE_FLOAT32, device=d
            ),
        )
        ad._expert_budget_ctrl = None
        ad._num_experts = 384
        ad.fold_shared = True
        ad.defer_combine = True
        ad.deferred_combine = None
        ad.combine_addend = fake_torch.empty((m, hidden), dtype=_FAKE_BFLOAT16, device=dev)

        sp_q = types.SimpleNamespace(
            values=_FakeByteTensor(
                bytearray(m * hidden),
                dtype=_FAKE_FP8_E4M3,
                shape=(m, hidden),
                device=dev,
                ptr_base=0x400000,
            ),
            scales=_FakeByteTensor(
                bytearray(m * (hidden // 32)),
                dtype=_FAKE_UINT8,
                shape=(m, hidden // 32),
                device=dev,
                ptr_base=0x500000,
            ),
        )
        x_shell = fake_torch.empty((m, hidden), dtype=_FAKE_BFLOAT16, device=dev)
        w = fake_torch.empty((m, topk), dtype=_FAKE_FLOAT32, device=dev)
        ids = fake_torch.empty((m, topk), dtype=_FAKE_INT32, device=dev)

        with (
            mock.patch.object(hm, "torch", fake_torch),
            mock.patch.object(hm, "_get_sp_prefill_mxfp8_payload", return_value=sp_q),
            mock.patch.object(
                hm,
                "_dequant_mxfp8_to_bf16",
                side_effect=AssertionError("Must not dequantize to BF16"),
            ),
            mock.patch.object(p8p, "get_p8_prepack_module", return_value=_FakePrepackMod()),
            mock.patch.object(p8r, "get_p8_roce_module", return_value=_FakeReducerMod()),
            mock.patch.dict(
                os.environ,
                {
                    "SPARK_TRELLISMX_BANDED_SP": "0",
                    "SPARK_TRELLISMX_PREPACK_SP": "1",
                },
            ),
        ):
            ad.apply(None, x_shell, topk_weights=w, topk_ids=ids)

        self.assertEqual(
            events,
            [
                "prepack(m=7,h=512)",
                "fc1_fc2(prepacked=True,x_none=True)",
                "reduce(rows=7,blks=1,sh_mode=1,pdl=False)",
            ],
        )
        self.assertIsNotNone(ad.deferred_combine)
        self.assertFalse(hasattr(ad.deferred_combine, "_sp_banded_run"))
        rows_out = fake_torch.empty((4, hidden), dtype=_FAKE_BFLOAT16, device=dev)
        rows_out._buf[:] = b"\xff" * len(rows_out._buf)
        ad.deferred_combine(4, 8, rows_out)
        row_bytes = hidden * 2
        self.assertEqual(bytes(rows_out._buf[: 3 * row_bytes]), b"\x5a" * (3 * row_bytes))
        self.assertEqual(bytes(rows_out._buf[3 * row_bytes :]), b"\x00" * row_bytes)

    # ------------------------------------------------------------------
    # 6. DirectMesh Dynamic _ex_base Carving, ExchangeLease & Upstream Files
    # ------------------------------------------------------------------
    def test_direct_mesh_dynamic_carve_m8320_disjoint(self) -> None:
        compute_carve, _ = _load_mesh_helpers_stdlib()

        # M=8320, TP=2, local_rows=4160, 10 bands, band_h=512, BF16:
        # peer_bytes = 4,259,840 B, band_bytes = 8,519,680 B, total = 102,236,160 B (97.50 MiB)
        m8320_need = 12 * (2 * 4160 * 512 * 2)
        self.assertEqual(m8320_need, 102_236_160)

        # 1) 320 MiB DirectMesh slab (ex_bytes = 160 MiB)
        ex_320 = 160 << 20
        ex_base_320 = 160 << 20
        carve_320, max_320 = compute_carve(ex_320, 2, 0)
        self.assertGreaterEqual(carve_320, m8320_need)
        self.assertEqual(carve_320, 104 << 20)
        self.assertEqual(max_320, 144 << 20)
        banded_span = range(ex_base_320, ex_base_320 + carve_320)
        gen_span = range(ex_base_320 + carve_320, ex_base_320 + ex_320)
        self.assertEqual(banded_span.stop, gen_span.start)
        self.assertGreaterEqual(gen_span.stop - gen_span.start, 56 << 20)

        # Dynamic growth beyond 104 MiB (e.g. 120 MiB request)
        carve_dyn, _ = compute_carve(ex_320, 2, 120 << 20)
        self.assertEqual(carve_dyn, 120 << 20)
        self.assertEqual(ex_320 - carve_dyn, 40 << 20)

        # 2) Default 256 MiB DirectMesh slab (ex_bytes = 128 MiB) ALSO fits M=8320 >= 97.5 MiB!
        ex_256 = 128 << 20
        carve_256, max_256 = compute_carve(ex_256, 2, 0)
        self.assertGreaterEqual(carve_256, m8320_need)
        self.assertEqual(carve_256, 100 << 20)
        self.assertEqual(max_256, 112 << 20)
        self.assertEqual(ex_256 - carve_256, 28 << 20)

    def test_exchange_lease_detach_copy_and_preemption_safety(self) -> None:
        _, ExchangeLease = _load_mesh_helpers_stdlib()
        fake_torch = _make_fake_torch()
        slab_view = fake_torch.empty((64,), dtype=_FAKE_UINT8, device=_FakeDevice("cpu", 0))
        slab_view._buf[:] = b"L" * 64

        retired: list[int] = []
        finished: list[int] = []

        class _FakeMesh:
            def _retire_banded_lease(self, lease) -> None:
                retired.append(lease.lease_id)

        class _FakeSession:
            def finish(self, stream=None):
                finished.append(1)
                return slab_view

        lease = ExchangeLease(
            lease_id=7,
            mesh=_FakeMesh(),
            session=_FakeSession(),
            packed_view=slab_view,
            ready_bands=9,
            byte_span=(0, 64),
            device=_FakeDevice("cpu", 0),
        )
        self.assertFalse(lease.tail_finished)
        self.assertFalse(lease.released)

        private_copy = lease.detach_copy()
        self.assertTrue(lease.tail_finished)
        self.assertTrue(lease.released)
        self.assertEqual(finished, [1])
        self.assertEqual(retired, [7])

        # Overwriting the shared UMA slab view must NOT mutate the detached snapshot!
        slab_view._buf[:] = b"X" * 64
        self.assertEqual(bytes(private_copy.numpy()), b"L" * 64)
        self.assertIs(lease.detached_tensor, private_copy)

    def test_exchange_lease_breaks_session_cycle_without_gc_and_waits_before_flag(
        self,
    ) -> None:
        _, ExchangeLease = _load_mesh_helpers_stdlib()
        fake_torch = _make_fake_torch()
        slab_view = fake_torch.empty(
            (128,), dtype=_FAKE_UINT8, device=_FakeDevice("cpu", 0)
        )

        class _FakeMesh:
            def _retire_banded_lease(self, lease) -> None:
                pass

        should_fail = [True]

        class _CyclicSession:
            def __init__(self) -> None:
                self.lease = None

            def finish(self, stream=None):
                if should_fail[0]:
                    raise RuntimeError("cuStreamWaitValue64_v2 failed: 700")
                return slab_view

        mesh_obj = _FakeMesh()
        sess = _CyclicSession()
        lease = ExchangeLease(
            lease_id=19,
            mesh=mesh_obj,
            session=sess,
            packed_view=slab_view,
            ready_bands=9,
            byte_span=(0, 128),
            device=_FakeDevice("cpu", 0),
        )
        sess.lease = lease
        sess_ref = weakref.ref(sess)

        # 1) Failing wait MUST NOT latch tail_finished = True
        with self.assertRaisesRegex(RuntimeError, "cuStreamWaitValue64_v2 failed"):
            lease.finish_tail()
        self.assertFalse(
            lease.tail_finished,
            "tail_finished must stay False if session.finish() raises",
        )

        # 2) Once wait succeeds and detach_copy() retires lease, session <-> lease
        # cycle MUST be broken immediately even with cyclic GC disabled!
        should_fail[0] = False
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            _ = lease.detach_copy()
            self.assertIsNone(lease.session)
            self.assertIsNone(lease.mesh)
            self.assertIsNone(sess.lease)
            del sess
            self.assertIsNone(
                sess_ref(),
                "BandedExchange session must be collected by refcount=0 without cyclic GC",
            )
        finally:
            if gc_was_enabled:
                gc.enable()

        # 3) DirectMesh._enqueue_and_trigger wait() must set waited = True AFTER rc_r check
        mesh_src = (UPSTREAM_DIR / "mesh.py").read_text(encoding="utf-8")
        enq_start = mesh_src.index("    def _enqueue_and_trigger(")
        enq_end = mesh_src.index("    def allgather_async(", enq_start)
        enq_body = mesh_src[enq_start:enq_end]
        rc_check_pos = enq_body.index('raise RuntimeError(f"cuStreamWaitValue64_v2 failed:')
        waited_set_pos = enq_body.index("waited = True", enq_body.index("def wait("))
        self.assertGreater(
            waited_set_pos,
            rc_check_pos,
            "waited = True must only latch after cuStreamWaitValue64_v2 succeeds",
        )

    def test_tp_collective_negotiation_unanimity_and_post_launch_abort(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm
        import spark_ds41_trellismx.p8_direct_roce as p8r
        import spark_ds41_trellismx.p8_prepack_input as p8p

        # 1) P0-7: Unqualified SP optimizations MUST default to False ("0") when unset
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_TRELLISMX_BANDED_SP", None)
            os.environ.pop("SPARK_TRELLISMX_PREPACK_SP", None)
            self.assertFalse(hm._env_flag("SPARK_TRELLISMX_BANDED_SP", False))
            self.assertFalse(hm._env_flag("SPARK_TRELLISMX_PREPACK_SP", False))

        fake_torch = _make_fake_torch()
        dev = _FakeDevice("cuda", 0)
        m, hidden, topk = 8, 5120, 2

        class _CapRuntime:
            full_coupled = True
            deterministic_output = True
            experts = 384
            intermediate = 1152
            scale_component_packed = fake_torch.empty(
                (4096,), dtype=_FAKE_UINT16, device=dev
            )

            def scratch_specs(self, device, m_val, cfg):
                return (types.SimpleNamespace(nbytes=65536),)

            def scratch_views(self, m_val, arena, cfg):
                return {
                    "supports_prepacked_input": True,
                    "p8_input_mode": "1plane",
                    "packed_a": _FakeByteTensor(
                        bytearray(m_val * hidden),
                        dtype=_FAKE_UINT32,
                        shape=(m_val * (hidden // 4),),
                        device=dev,
                        ptr_base=0x100000,
                    ),
                    "scale_flat": _FakeByteTensor(
                        bytearray(m_val * (hidden // 32)),
                        dtype=_FAKE_UINT32,
                        shape=(m_val * (hidden // 128),),
                        device=dev,
                        ptr_base=0x200000,
                    ),
                    "gate_up_suh": _FakeByteTensor(
                        bytearray(hidden * 2),
                        dtype=_FAKE_FLOAT16,
                        shape=(hidden,),
                        device=dev,
                        ptr_base=0x300000,
                    ),
                }

            def run_routed_fc1_fc2(self, *args, **kwargs):
                raise RuntimeError("simulated post-launch FC1/FC2 error")

            def __call__(self, *args, **kwargs):
                raise AssertionError(
                    "Post-launch error must NOT fall back into standard BF16 runtime"
                )

        def _mk_adapter(rank: int = 0) -> Any:
            ad = object.__new__(hm.TrellisMXTileLangHybridExperts)
            ad.layer_idx = 3
            ad.tp_rank = rank
            ad.world_size = 2
            ad._runtime = _CapRuntime()
            ad._max_scratch_nbytes = 65536
            ad._launch_config = None
            ad._prepared_max_tokens = 4
            ad._workspace_pool = types.SimpleNamespace(
                ensure_arena=lambda d, b, ephemeral=False: fake_torch.empty(
                    (b,), dtype=_FAKE_UINT8, device=d
                ),
                ensure_bf16_in=lambda d, m_v, h_v, ephemeral=False: fake_torch.empty(
                    (m_v, h_v), dtype=_FAKE_BFLOAT16, device=d
                ),
                ensure_bf16_out=lambda d, m_v, h_v, ephemeral=False: fake_torch.empty(
                    (m_v, h_v), dtype=_FAKE_BFLOAT16, device=d
                ),
                ensure_i32_ids=lambda d, m_v, k_v, ephemeral=False: fake_torch.empty(
                    (m_v, k_v), dtype=_FAKE_INT32, device=d
                ),
                ensure_f32_weights=lambda d, m_v, k_v, ephemeral=False: fake_torch.empty(
                    (m_v, k_v), dtype=_FAKE_FLOAT32, device=d
                ),
            )
            ad._expert_budget_ctrl = None
            ad._num_experts = 384
            ad.fold_shared = True
            ad.defer_combine = True
            ad.deferred_combine = None
            ad.combine_addend = fake_torch.empty(
                (m, hidden), dtype=_FAKE_BFLOAT16, device=dev
            )
            return ad

        fake_mesh = types.SimpleNamespace(
            failed=False, max_banded_arena_bytes=104 << 20
        )
        fake_sp = types.ModuleType("spark_ds41.model.sp_prefill")
        fake_sp._tp_direct_mesh = lambda: fake_mesh  # type: ignore[attr-defined]
        fake_sp.current = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
            local_rows=4, world_size=2, unreduced=True
        )
        fake_sp.can_project_exchange_banded_current = (  # type: ignore[attr-defined]
            lambda b, h, dt: False
        )
        fake_roce_direct = types.ModuleType("spark_ds41.tilelang.roce_direct")
        fake_roce_direct.prepare_direct_roce = lambda nb: (None, None)  # type: ignore[attr-defined]
        fake_model_pkg = types.ModuleType("spark_ds41.model")
        fake_model_pkg.sp_prefill = fake_sp  # type: ignore[attr-defined]
        fake_tl_pkg = types.ModuleType("spark_ds41.tilelang")
        fake_tl_pkg.roce_direct = fake_roce_direct  # type: ignore[attr-defined]
        fake_root = types.ModuleType("spark_ds41")

        # 2) Asymmetric rank capability at init -> unanimously disables BandedSP on BOTH ranks!
        ad_asym = _mk_adapter(rank=0)
        with (
            mock.patch.object(hm, "torch", fake_torch),
            mock.patch.dict(
                sys.modules,
                {
                    "spark_ds41": fake_root,
                    "spark_ds41.model": fake_model_pkg,
                    "spark_ds41.model.sp_prefill": fake_sp,
                    "spark_ds41.tilelang": fake_tl_pkg,
                    "spark_ds41.tilelang.roce_direct": fake_roce_direct,
                },
            ),
            mock.patch.object(p8r, "get_p8_roce_module", return_value=object()),
            mock.patch.dict(
                os.environ,
                {
                    "SPARK_TRELLISMX_BANDED_SP": "1",
                    "SPARK_TRELLISMX_DIRECT_ROCE": "0",
                },
            ),
        ):
            # Peer rank 1 reports banded_ok=0 with matching env_mask=2 and pref_b=10
            with mock.patch.object(
                hm,
                "_gather_tp_collective_vectors",
                side_effect=lambda v, ws: [v, [0, 0, 0, v[3], v[4], v[5]]],
            ):
                plan_asym = ad_asym._negotiate_tp_collective_caps(
                    device=dev, topk=topk, hidden=hidden, runtime=ad_asym._runtime
                )
            self.assertTrue(plan_asym.negotiated)
            self.assertFalse(plan_asym.banded_sp_enabled)

            # Env mismatch across TP ranks -> fail closed at init!
            with mock.patch.object(
                hm,
                "_gather_tp_collective_vectors",
                side_effect=lambda v, ws: [v, [v[0], v[1], v[2], v[3], 5, v[5]]],
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "TP rank env mismatch on SPARK_TRELLISMX_BANDED_SP_BANDS"
                ):
                    ad_asym._negotiate_tp_collective_caps(
                        device=dev, topk=topk, hidden=hidden, runtime=ad_asym._runtime
                    )

            # 3) Post-negotiation local BandedSP failure MUST abort cleanly (never fall back on 1 rank)
            ad_div = _mk_adapter(rank=1)
            with mock.patch.object(
                hm,
                "_gather_tp_collective_vectors",
                side_effect=lambda v, ws: [v, list(v)],
            ):
                plan_ok = ad_div._negotiate_tp_collective_caps(
                    device=dev, topk=topk, hidden=hidden, runtime=ad_div._runtime
                )
            self.assertTrue(plan_ok.banded_sp_enabled)
            self.assertIn(10, plan_ok.candidate_bands)

            sp_q = types.SimpleNamespace(
                values=_FakeByteTensor(
                    bytearray(m * hidden),
                    dtype=_FAKE_FP8_E4M3,
                    shape=(m, hidden),
                    device=dev,
                    ptr_base=0x400000,
                ),
                scales=_FakeByteTensor(
                    bytearray(m * (hidden // 32)),
                    dtype=_FAKE_UINT8,
                    shape=(m, hidden // 32),
                    device=dev,
                    ptr_base=0x500000,
                ),
            )
            x_shell = fake_torch.empty((m, hidden), dtype=_FAKE_BFLOAT16, device=dev)
            w = fake_torch.empty((m, topk), dtype=_FAKE_FLOAT32, device=dev)
            ids = fake_torch.empty((m, topk), dtype=_FAKE_INT32, device=dev)
            with (
                mock.patch.object(hm, "_get_sp_prefill_mxfp8_payload", return_value=sp_q),
                self.assertRaisesRegex(
                    RuntimeError, "Fatal post-negotiation BandedSP collective divergence"
                ),
            ):
                ad_div.apply(None, x_shell, topk_weights=w, topk_ids=ids)

            # 4) Post-launch PREPACK_SP error must propagate (never double-launch BF16 fallback)
            ad_post = _mk_adapter(rank=0)
            ad_post._tp_collective_plan = hm._NegotiatedTPCollectivePlan(
                negotiated=True,
                direct_roce_enabled=False,
                banded_sp_enabled=False,
                max_banded_arena_bytes=0,
                candidate_bands=(),
            )
            launched_prepack = [0]

            class _PrepackMod:
                def launch(self, **kwargs) -> None:
                    launched_prepack[0] += 1

            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "SPARK_TRELLISMX_BANDED_SP": "0",
                        "SPARK_TRELLISMX_PREPACK_SP": "1",
                    },
                ),
                mock.patch.object(hm, "_get_sp_prefill_mxfp8_payload", return_value=sp_q),
                mock.patch.object(p8p, "get_p8_prepack_module", return_value=_PrepackMod()),
                self.assertRaisesRegex(RuntimeError, "simulated post-launch FC1/FC2 error"),
            ):
                ad_post.apply(None, x_shell, topk_weights=w, topk_ids=ids)
            self.assertEqual(launched_prepack[0], 1)

    def test_tp_negotiation_asymmetric_slot_bytes_canonical_bands_and_handle_divergence(
        self,
    ) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm
        import spark_ds41_trellismx.p8_direct_roce as p8r

        fake_torch = _make_fake_torch()
        dev = _FakeDevice("cuda", 0)
        hidden, topk = 5120, 2

        class _DecodeRuntime:
            full_coupled = True
            deterministic_output = True
            experts = 384
            intermediate = 1152
            scale_component_packed = fake_torch.empty(
                (4096,), dtype=_FAKE_UINT16, device=dev
            )

            def __init__(self) -> None:
                self.std_calls = 0

            def scratch_specs(self, device, m_val, cfg):
                return (types.SimpleNamespace(nbytes=65536),)

            def run_routed_fc1_fc2(self, *args, **kwargs):
                return (
                    fake_torch.empty((32, hidden), dtype=_FAKE_FLOAT16, device=dev),
                    True,
                )

            def __call__(self, x_bf16, weights_f32, ids_i32, p8_out, **kwargs):
                self.std_calls += 1

        def _mk_decode_adapter(rank: int) -> Any:
            ad = object.__new__(hm.TrellisMXTileLangHybridExperts)
            ad.layer_idx = 7
            ad.tp_rank = rank
            ad.world_size = 2
            ad._runtime = _DecodeRuntime()
            ad._max_scratch_nbytes = 65536
            ad._launch_config = None
            ad._prepared_max_tokens = 64
            ad._workspace_pool = types.SimpleNamespace(
                ensure_arena=lambda d, b, ephemeral=False: fake_torch.empty(
                    (b,), dtype=_FAKE_UINT8, device=d
                ),
                ensure_bf16_in=lambda d, m_v, h_v, ephemeral=False: fake_torch.empty(
                    (m_v, h_v), dtype=_FAKE_BFLOAT16, device=d
                ),
                ensure_bf16_out=lambda d, m_v, h_v, ephemeral=False: fake_torch.empty(
                    (m_v, h_v), dtype=_FAKE_BFLOAT16, device=d
                ),
                ensure_i32_ids=lambda d, m_v, k_v, ephemeral=False: fake_torch.empty(
                    (m_v, k_v), dtype=_FAKE_INT32, device=d
                ),
                ensure_f32_weights=lambda d, m_v, k_v, ephemeral=False: fake_torch.empty(
                    (m_v, k_v), dtype=_FAKE_FLOAT32, device=d
                ),
            )
            ad._expert_budget_ctrl = None
            ad._num_experts = 384
            ad.fold_shared = False
            ad.combine_addend = None
            ad.defer_combine = False
            ad.deferred_combine = None
            return ad

        class _FakeRoceMod:
            def __init__(self) -> None:
                self.calls = 0

            def launch_roce(self, **kwargs) -> None:
                self.calls += 1

        roce_mod0 = _FakeRoceMod()
        roce_mod1 = _FakeRoceMod()
        handle_64k = types.SimpleNamespace(slot_bytes=65536, spec="s0")
        handle_128k = types.SimpleNamespace(slot_bytes=131072, spec="s1")

        fake_mesh = types.SimpleNamespace(
            failed=False, max_banded_arena_bytes=104 << 20
        )
        fake_sp = types.ModuleType("spark_ds41.model.sp_prefill")
        fake_sp._tp_direct_mesh = lambda: fake_mesh  # type: ignore[attr-defined]
        fake_sp.current = lambda: None  # type: ignore[attr-defined]

        fake_roce_direct = types.ModuleType("spark_ds41.tilelang.roce_direct")
        fake_roce_direct.DIRECT_ROCE_MAX_ROWS = 192  # type: ignore[attr-defined]
        allow_flag = [True]
        fake_roce_direct.is_direct_roce_allowed = lambda: allow_flag[0]  # type: ignore[attr-defined]
        fake_roce_direct.direct_spec_from_handle = lambda h: getattr(h, "spec", "s")  # type: ignore[attr-defined]

        fake_moe_tl = types.ModuleType("spark_ds41.tilelang.moe")
        fake_model_pkg = types.ModuleType("spark_ds41.model")
        fake_model_pkg.sp_prefill = fake_sp  # type: ignore[attr-defined]
        fake_tl_pkg = types.ModuleType("spark_ds41.tilelang")
        fake_tl_pkg.roce_direct = fake_roce_direct  # type: ignore[attr-defined]
        fake_tl_pkg.moe = fake_moe_tl  # type: ignore[attr-defined]
        fake_root = types.ModuleType("spark_ds41")

        ad0 = _mk_decode_adapter(rank=0)
        ad1 = _mk_decode_adapter(rank=1)

        with (
            mock.patch.object(hm, "torch", fake_torch),
            mock.patch.dict(
                sys.modules,
                {
                    "spark_ds41": fake_root,
                    "spark_ds41.model": fake_model_pkg,
                    "spark_ds41.model.sp_prefill": fake_sp,
                    "spark_ds41.tilelang": fake_tl_pkg,
                    "spark_ds41.tilelang.roce_direct": fake_roce_direct,
                    "spark_ds41.tilelang.moe": fake_moe_tl,
                },
            ),
            mock.patch.dict(
                os.environ,
                {
                    "SPARK_TRELLISMX_DIRECT_ROCE": "1",
                    "SPARK_TRELLISMX_BANDED_SP": "1",
                },
            ),
        ):
            # Build Rank 0 local vector with 64 KiB slot & default_moe_bands=5,
            # and Rank 1 local vector with 128 KiB slot & default_moe_bands=10!
            vecs: list[list[int]] = []

            fake_moe_tl.default_moe_bands = lambda h: 5  # type: ignore[attr-defined]
            fake_roce_direct.prepare_direct_roce = lambda nb: ("c0", handle_64k)  # type: ignore[attr-defined]
            with (
                mock.patch.object(p8r, "get_p8_roce_module", return_value=roce_mod0),
                mock.patch.object(
                    hm,
                    "_gather_tp_collective_vectors",
                    side_effect=lambda v, ws: (vecs.append(list(v)) or None),
                ),
            ):
                ad0._negotiate_tp_collective_caps(
                    device=dev, topk=topk, hidden=hidden, runtime=ad0._runtime
                )

            fake_moe_tl.default_moe_bands = lambda h: 10  # type: ignore[attr-defined]
            fake_roce_direct.prepare_direct_roce = lambda nb: ("c1", handle_128k)  # type: ignore[attr-defined]
            with (
                mock.patch.object(p8r, "get_p8_roce_module", return_value=roce_mod1),
                mock.patch.object(
                    hm,
                    "_gather_tp_collective_vectors",
                    side_effect=lambda v, ws: (vecs.append(list(v)) or None),
                ),
            ):
                ad1._negotiate_tp_collective_caps(
                    device=dev, topk=topk, hidden=hidden, runtime=ad1._runtime
                )

            # Now negotiate across both ranks with the gathered [v0, v1]
            fake_moe_tl.default_moe_bands = lambda h: 5  # type: ignore[attr-defined]
            fake_roce_direct.prepare_direct_roce = lambda nb: ("c0", handle_64k)  # type: ignore[attr-defined]
            with (
                mock.patch.object(p8r, "get_p8_roce_module", return_value=roce_mod0),
                mock.patch.object(
                    hm, "_gather_tp_collective_vectors", return_value=vecs
                ),
            ):
                plan0 = ad0._negotiate_tp_collective_caps(
                    device=dev, topk=topk, hidden=hidden, runtime=ad0._runtime
                )

            fake_moe_tl.default_moe_bands = lambda h: 10  # type: ignore[attr-defined]
            fake_roce_direct.prepare_direct_roce = lambda nb: ("c1", handle_128k)  # type: ignore[attr-defined]
            with (
                mock.patch.object(p8r, "get_p8_roce_module", return_value=roce_mod1),
                mock.patch.object(
                    hm, "_gather_tp_collective_vectors", return_value=vecs
                ),
            ):
                plan1 = ad1._negotiate_tp_collective_caps(
                    device=dev, topk=topk, hidden=hidden, runtime=ad1._runtime
                )

            # Both plans MUST agree identically on min(slot_bytes)=64 KiB and canonical (10, 5, 2)
            self.assertEqual(plan0, plan1)
            self.assertEqual(plan0.direct_roce_slot_bytes, 65536)
            self.assertEqual(plan0.candidate_bands, (10, 5, 2))

            # At M=12, H=5120 (122,880 B > 65,536 B): BOTH Rank 0 (64K) and Rank 1 (128K)
            # MUST unanimously select use_direct_roce=False!
            m12 = 12
            x12 = fake_torch.empty((m12, hidden), dtype=_FAKE_BFLOAT16, device=dev)
            out12 = fake_torch.empty((m12, hidden), dtype=_FAKE_BFLOAT16, device=dev)
            w12 = fake_torch.empty((m12, topk), dtype=_FAKE_FLOAT32, device=dev)
            ids12 = fake_torch.empty((m12, topk), dtype=_FAKE_INT32, device=dev)
            ad0._direct_roce_handle = None
            ad1._direct_roce_handle = handle_128k
            ad0.apply(out12, x12, topk_weights=w12, topk_ids=ids12)
            ad1.apply(out12, x12, topk_weights=w12, topk_ids=ids12)
            self.assertFalse(ad0._direct_roce_fired)
            self.assertFalse(ad1._direct_roce_fired)
            self.assertEqual(roce_mod0.calls, 0)
            self.assertEqual(roce_mod1.calls, 0)

            # At M=6, H=5120 (61,440 B <= 65,536 B): BOTH Rank 0 and Rank 1 fire DirectRoCE,
            # and if one rank is unexpectedly missing _direct_roce_handle while
            # is_direct_roce_allowed()=True, it MUST abort cleanly with RuntimeError!
            m6 = 6
            x6 = fake_torch.empty((m6, hidden), dtype=_FAKE_BFLOAT16, device=dev)
            out6 = fake_torch.empty((m6, hidden), dtype=_FAKE_BFLOAT16, device=dev)
            w6 = fake_torch.empty((m6, topk), dtype=_FAKE_FLOAT32, device=dev)
            ids6 = fake_torch.empty((m6, topk), dtype=_FAKE_INT32, device=dev)
            ad0._direct_roce_handle = handle_64k
            ad1._direct_roce_handle = handle_128k
            ad0.apply(out6, x6, topk_weights=w6, topk_ids=ids6)
            ad1.apply(out6, x6, topk_weights=w6, topk_ids=ids6)
            self.assertTrue(ad0._direct_roce_fired)
            self.assertTrue(ad1._direct_roce_fired)

            ad0._direct_roce_handle = None
            with self.assertRaisesRegex(
                RuntimeError, "Fatal post-negotiation DirectMesh RoCE handle divergence"
            ):
                ad0.apply(out6, x6, topk_weights=w6, topk_ids=ids6)

    def test_v061_upstream_manifest_and_structural_contracts(self) -> None:
        manifest_path = UPSTREAM_DIR / "MANIFEST.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = manifest.get("files", [])
        self.assertEqual(len(entries), 8)

        dests = set()
        for item in entries:
            src_file = ROOT / item["source"]
            self.assertTrue(src_file.is_file(), f"Missing {src_file}")
            ast.parse(src_file.read_text(encoding="utf-8"), filename=str(src_file))
            dests.add(item["container_dest"])

        self.assertIn(
            "/usr/local/lib/python3.12/dist-packages/spark_ds41/model/model.py", dests
        )
        self.assertIn(
            "/usr/local/lib/python3.12/dist-packages/spark_ds41/model/sp_prefill.py",
            dests,
        )
        self.assertIn(
            "/usr/local/lib/python3.12/dist-packages/spark_ds41/model/engram.py", dests
        )
        self.assertIn(
            "/usr/local/lib/python3.12/dist-packages/spark_ds41/tilelang/collectives.py",
            dests,
        )
        self.assertIn(
            "/usr/local/lib/python3.12/dist-packages/sparknet/oneshot/mesh.py", dests
        )

        # Verify Engram.forward materializes RankOrderParts previous_output BEFORE interleaved_sp_rows
        engram_src = (UPSTREAM_DIR / "engram.py").read_text(encoding="utf-8")
        engram_cls_start = engram_src.index("class Engram(")
        fwd_start = engram_src.index("    def forward(", engram_cls_start)
        fwd_body = engram_src[fwd_start:]
        mat_pos = fwd_body.index("isinstance(previous_output, RankOrderParts)")
        a2a_pos = fwd_body.index("rows = interleaved_sp_rows(")
        self.assertLess(
            mat_pos,
            a2a_pos,
            "Engram.forward must materialize/retire RankOrderParts BEFORE interleaved_sp_rows",
        )

        # Verify model.py calls detach_packed() on segment pause (is_non_final_exit)
        model_src = (UPSTREAM_DIR / "model.py").read_text(encoding="utf-8")
        pause_pos = model_src.index("if is_non_final_exit:")
        self.assertIn("detach_packed", model_src[pause_pos : pause_pos + 1600])

    # ------------------------------------------------------------------
    # 7. P1 Hook Fixes: short_indexer_skip, sink_request_error, lm_head_fp8
    # ------------------------------------------------------------------
    def test_short_indexer_skip_uses_tensor_minus_one_and_never_double_issues_aux(
        self,
    ) -> None:
        import spark_ds41_trellismx.short_indexer_skip_hook as sih

        sih._IOTA_CACHE.clear()
        sih._NEG_ONE_CACHE.clear()

        class _StrictIdxTensor:
            def __init__(self, data: list[list[int]], dev: _FakeDevice) -> None:
                self.data = data
                self.device = dev

            def __getitem__(self, sl):
                return self

            def clamp(self, min: int, max: int) -> "_StrictIdxTensor":
                return _StrictIdxTensor(
                    [[ builtins_max(min, builtins_min(max, v)) for v in r] for r in self.data],
                    self.device,
                )

            def unsqueeze(self, dim: int) -> "_StrictIdxTensor":
                if dim == 1:
                    return _StrictIdxTensor([[r[0]] for r in self.data], self.device)
                return _StrictIdxTensor([list(self.data[0])], self.device)

            def copy_(self, other: "_StrictIdxTensor") -> "_StrictIdxTensor":
                self.data = [list(r) for r in other.data]
                return self

            def __add__(self, val: int) -> "_StrictIdxTensor":
                return _StrictIdxTensor(
                    [[v + val for v in r] for r in self.data], self.device
                )

            def __floordiv__(self, val: int) -> "_StrictIdxTensor":
                return _StrictIdxTensor(
                    [[v // val for v in r] for r in self.data], self.device
                )

            def __lt__(self, other: "_StrictIdxTensor") -> "_StrictIdxTensor":
                rows = len(other.data)
                cols = len(self.data[0])
                return _StrictIdxTensor(
                    [
                        [1 if self.data[0][c] < other.data[r][0] else 0 for c in range(cols)]
                        for r in range(rows)
                    ],
                    self.device,
                )

        builtins_min = min
        builtins_max = max
        dev = _FakeDevice("cuda", 0)

        def _strict_where(cond: _StrictIdxTensor, x: _StrictIdxTensor, y: object, *, out: _StrictIdxTensor):
            if isinstance(y, int):
                raise TypeError("Python int scalar disallowed with torch.where(..., out=...)")
            assert isinstance(y, _StrictIdxTensor)
            fill_val = y.data[0][0]
            out.data = [
                [
                    x.data[0][c] if cond.data[r][c] else fill_val
                    for c in range(len(cond.data[r]))
                ]
                for r in range(len(cond.data))
            ]
            return out

        strict_torch = types.SimpleNamespace(
            int32=_FAKE_INT32,
            arange=lambda w, dtype, device: _StrictIdxTensor([list(range(w))], device),
            full=lambda shape, val, dtype, device: _StrictIdxTensor([[val]], device),
            where=_strict_where,
            cuda=types.SimpleNamespace(
                is_current_stream_capturing=lambda: False,
                current_stream=lambda d=None: types.SimpleNamespace(
                    wait_stream=lambda s: None
                ),
            ),
        )

        with mock.patch.dict(sys.modules, {"torch": strict_torch}):
            lengths = _StrictIdxTensor([[3], [0]], dev)
            out_idx = _StrictIdxTensor([[99] * 8 for _ in range(2)], dev)
            cand_out = _StrictIdxTensor([[99] * 4 for _ in range(2)], dev)
            cand_lens = _StrictIdxTensor([[99], [99]], dev)
            sih.fill_short_iota_indices(
                lengths,
                out_idx,
                rows=2,
                topk=8,
                candidate_out=cand_out,
                candidate_lengths_out=cand_lens,
                candidate_blocks=4,
                candidate_block_size=2,
            )
            self.assertEqual(out_idx.data[0], [0, 1, 2, -1, -1, -1, -1, -1])
            self.assertEqual(out_idx.data[1], [-1, -1, -1, -1, -1, -1, -1, -1])
            self.assertEqual(cand_out.data[0], [0, 1, -1, -1])
            self.assertEqual(cand_out.data[1], [-1, -1, -1, -1])

            # Now simulate an error inside fill_short_iota_indices and verify
            # issue_pending_aux() is called AT MOST ONCE across bypass + fallback!
            aux_calls = [0]

            class _FakeAttn:
                compress_ratio = 1
                layer_id = 20
                candidate_source_layer = 20
                topk_indices_buffer = None  # triggers AttributeError inside fill_short_iota_indices
                _candidates = [None, None]
                _candidate_lens = [None, None]
                indexer = types.SimpleNamespace(
                    k_cache=types.SimpleNamespace(prefix="idx0")
                )

                def _query_metadata(self, m_entry):
                    return types.SimpleNamespace(
                        max_seq_len=16, cache_lengths=lengths
                    )

                def _run_indexer(
                    self,
                    mode,
                    rows,
                    decode_rows,
                    device,
                    metadata,
                    index_query,
                    pad_mask,
                    pending_aux,
                    issue_pending_aux,
                ):
                    issue_pending_aux()
                    return ("fallback_ok", None, None)

            self.assertTrue(sih.install_short_indexer_skip_hook(_FakeAttn))
            attn = _FakeAttn()
            res = attn._run_indexer(
                "extend",
                2,
                0,
                dev,
                {"idx0": object()},
                ("q", None, None),
                None,
                None,
                lambda: aux_calls.__setitem__(0, aux_calls[0] + 1),
            )
            self.assertEqual(res[0], "fallback_ok")
            self.assertEqual(
                aux_calls[0],
                1,
                "issue_pending_aux() must never be invoked twice when bypass falls back",
            )

            # Post-iota failure inside issue_pending_aux() MUST propagate directly
            # rather than falling back into orig_fn with a swallowed error / no-op!
            class _ValidAttn(_FakeAttn):
                topk_indices_buffer = out_idx
                _candidates = cand_out
                _candidate_lens = cand_lens

            self.assertTrue(sih.install_short_indexer_skip_hook(_ValidAttn))
            valid_attn = _ValidAttn()

            def _failing_aux():
                raise RuntimeError("aux projection launch failure")

            with self.assertRaisesRegex(RuntimeError, "aux projection launch failure"):
                valid_attn._run_indexer(
                    "extend",
                    2,
                    0,
                    dev,
                    {"idx0": object()},
                    ("q", None, None),
                    None,
                    None,
                    _failing_aux,
                )

    def test_sink_request_error_hook_preserves_preexisting_grammar_errors(self) -> None:
        import spark_ds41_trellismx.sink_request_error_hook as sre

        class _FakeRequestError(Exception):
            def __init__(
                self, message: str, code: str = "internal_error", retryable: bool = False
            ) -> None:
                super().__init__(message)
                self.message = message
                self.code = code
                self.retryable = retryable

        class _FakeSchedMixin:
            def __init__(self) -> None:
                self.grammar_compile_error_reqs: dict[str, object] = {
                    "req_bad_regex": "Invalid regex: missing closing bracket"
                }

            def _quarantine_corrupted_sink_outputs(self, sched_out, runner_out):
                self.grammar_compile_error_reqs["req_sink_nan"] = (
                    "Corrupted sink detector column on layer 42"
                )
                return ["req_sink_nan"]

        self.assertTrue(
            sre.install_sink_request_error_hook(
                _FakeSchedMixin, request_error_cls=_FakeRequestError
            )
        )
        sched = _FakeSchedMixin()
        runner_out = types.SimpleNamespace(
            prompt_logprobs_dict={
                "req_bad_regex": {"lp": 1},
                "req_sink_nan": {"lp": 2},
            }
        )
        sched._quarantine_corrupted_sink_outputs(None, runner_out)

        # Pre-existing grammar error MUST NOT be relabeled numerical_corruption!
        self.assertEqual(
            sched.grammar_compile_error_reqs["req_bad_regex"],
            "Invalid regex: missing closing bracket",
        )
        self.assertIn("req_bad_regex", runner_out.prompt_logprobs_dict)

        # Newly quarantined sink corruption MUST be typed numerical_corruption!
        sink_err = sched.grammar_compile_error_reqs["req_sink_nan"]
        self.assertIsInstance(sink_err, _FakeRequestError)
        self.assertEqual(sink_err.code, "numerical_corruption")
        self.assertNotIn("req_sink_nan", runner_out.prompt_logprobs_dict)

    def test_lm_head_fp8_default_off_and_transactional_rollback(self) -> None:
        import spark_ds41_trellismx.lm_head_fp8_hook as lmf

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_LM_HEAD_FP8", None)
            cfg_default = lmf.LMHeadFP8Config.from_env()
            self.assertEqual(cfg_default.mode, "off")
            self.assertFalse(cfg_default.enabled)

        with mock.patch.dict(os.environ, {"SPARK_LM_HEAD_FP8": "carveout_mxfp8"}):
            cfg_carve = lmf.LMHeadFP8Config.from_env()
            self.assertEqual(cfg_carve.mode, "carveout_mxfp8")
            self.assertTrue(cfg_carve.enabled)

        # Transactional rollback test: if FP8LMHeadRuntime initialization fails,
        # lm_head.weight and tilelang_vocab* attributes must remain 100% untouched!
        dev = _FakeDevice("cuda", 0)
        orig_weight = types.SimpleNamespace(
            is_meta=False,
            ndim=2,
            shape=(64, 64),
            dtype=_FAKE_BFLOAT16,
            numel=lambda: 4096,
            element_size=lambda: 2,
        )
        orig_weight.data = types.SimpleNamespace(device=dev)

        fake_head = types.SimpleNamespace(
            weight=orig_weight,
            tilelang_vocab="orig_vocab_kernel",
            tilelang_vocab_greedy="orig_greedy_kernel",
            tilelang_vocab_dtype=_FAKE_BFLOAT16,
        )
        fake_w_fp8 = types.SimpleNamespace(
            device=dev, numel=lambda: 4096, element_size=lambda: 1
        )
        fake_scales = types.SimpleNamespace(
            device=dev, numel=lambda: 4, element_size=lambda: 1
        )
        fake_torch = types.SimpleNamespace(
            bfloat16=_FAKE_BFLOAT16,
            float16=_FAKE_FLOAT16,
            float32=_FAKE_FLOAT32,
            nn=types.SimpleNamespace(
                Parameter=lambda t, requires_grad=False: t
            ),
            cuda=types.SimpleNamespace(
                is_available=lambda: True, empty_cache=lambda: None
            ),
        )

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(
                lmf,
                "quantize_lm_head_block32_mxfp8",
                return_value=(fake_w_fp8, fake_scales),
            ),
            mock.patch.object(
                lmf,
                "quantize_lm_head_rowwise_fp8",
                return_value=(fake_w_fp8, fake_scales),
            ),
            mock.patch.object(
                lmf.FP8LMHeadRuntime,
                "_prepare_tilelang_scratch",
                side_effect=RuntimeError("simulated TileLang JIT OOM"),
            ),
        ):
            # Force mxfp8 with non-empty tilelang_ops so _prepare_tilelang_scratch runs and raises
            fake_tl_pdl = types.ModuleType("spark_ds41.tilelang.pdl")
            fake_tl_gemm = types.ModuleType("spark_ds41.tilelang.gemm")
            fake_tl_gemm.mxfp8_gemm = lambda n, k: None  # type: ignore[attr-defined]
            fake_tl_gemm.mxfp8_gemm_decode = lambda n, k, tm: None  # type: ignore[attr-defined]
            fake_tl_gemm.pack_scale_words = lambda s: fake_scales  # type: ignore[attr-defined]
            fake_tl_gemm.scale_words = lambda k: 1  # type: ignore[attr-defined]
            fake_tl_pkg = types.ModuleType("spark_ds41.tilelang")
            fake_tl_pkg.pdl = fake_tl_pdl  # type: ignore[attr-defined]
            fake_root = types.ModuleType("spark_ds41")
            fake_scales.view = lambda dt: fake_scales  # type: ignore[attr-defined]
            fake_torch.float8_e8m0fnu = _FAKE_UINT8  # type: ignore[attr-defined]

            with mock.patch.dict(
                sys.modules,
                {
                    "spark_ds41": fake_root,
                    "spark_ds41.tilelang": fake_tl_pkg,
                    "spark_ds41.tilelang.pdl": fake_tl_pdl,
                    "spark_ds41.tilelang.gemm": fake_tl_gemm,
                },
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated TileLang JIT OOM"):
                    lmf.quantize_lm_head_module(
                        fake_head, config=lmf.LMHeadFP8Config(mode="mxfp8")
                    )

        self.assertIs(fake_head.weight, orig_weight)
        self.assertEqual(fake_head.tilelang_vocab, "orig_vocab_kernel")
        self.assertEqual(fake_head.tilelang_vocab_greedy, "orig_greedy_kernel")
        self.assertFalse(hasattr(fake_head, "_ds41_fp8_lm_head"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
