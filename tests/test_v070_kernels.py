# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CPU CI unit tests for v0.7.0 Kernel Track (Waves 1 & 2 + COPY_ELISION).

Executes cleanly both in standard Python environments and when third-party
packages (``torch``, ``numpy``) are explicitly blocked via ``sys.modules[...] = None``.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import ctypes
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PATCHES_DIR = ROOT / "patches"
V061_UPSTREAM_DIR = PATCHES_DIR / "v061_upstream"
V070_UPSTREAM_DIR = PATCHES_DIR / "v070_upstream"
if str(PATCHES_DIR) not in sys.path:
    sys.path.insert(0, str(PATCHES_DIR))


# ---------------------------------------------------------------------------
# Pure-stdlib Fake Torch / Slab / Safetensors Helpers (torch=None safe)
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


def _prod(shape: tuple[int, ...]) -> int:
    acc = 1
    for d in shape:
        acc *= int(d)
    return acc


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    out = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        out[i] = acc
        acc *= max(1, int(shape[i]))
    return tuple(out)


class _FakeTensor:
    """Byte-backed multi-dimensional strided fake tensor (supports 2D/3D slicing)."""

    _next_ptr: int = 0x2000_0000

    def __init__(
        self,
        buf: bytearray,
        *,
        base_ptr: int | None = None,
        byte_offset: int = 0,
        shape: tuple[int, ...] = (0,),
        strides: tuple[int, ...] | None = None,
        dtype: _FakeDType = _FAKE_UINT8,
        device: _FakeDevice | None = None,
        pinned: bool = False,
    ) -> None:
        self._buf = buf
        if base_ptr is None:
            base_ptr = _FakeTensor._next_ptr
            _FakeTensor._next_ptr += max(4096, ((len(buf) + 4095) // 4096) * 4096)
        self._base_ptr = int(base_ptr)
        self._byte_offset = int(byte_offset)
        self.shape = tuple(int(d) for d in shape)
        self._strides = (
            tuple(int(s) for s in strides)
            if strides is not None
            else _contiguous_strides(self.shape)
        )
        self.dtype = dtype
        self.device = device or _FakeDevice("cpu", 0)
        self.pinned = pinned
        self.recorded_streams: list[object] = []

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def data(self) -> "_FakeTensor":
        return self

    def detach(self) -> "_FakeTensor":
        return self

    def element_size(self) -> int:
        return self.dtype.itemsize

    def is_floating_point(self) -> bool:
        return self.dtype.is_floating_point

    def numel(self) -> int:
        return _prod(self.shape)

    def nbytes(self) -> int:
        return self.numel() * self.element_size()

    def data_ptr(self) -> int:
        return self._base_ptr + self._byte_offset

    def stride(self, dim: int | None = None):
        if dim is not None:
            return self._strides[dim]
        return self._strides

    def is_contiguous(self) -> bool:
        if self.numel() <= 1:
            return True
        expected = _contiguous_strides(self.shape)
        for d, s, e in zip(self.shape, self._strides, expected):
            if d > 1 and s != e:
                return False
        return True

    def record_stream(self, stream: object) -> None:
        self.recorded_streams.append(stream)

    def _iter_elem_byte_offsets(self):
        es = self.element_size()
        if not self.shape:
            yield self._byte_offset
            return
        if any(d == 0 for d in self.shape):
            return

        def _rec(dim: int, base: int):
            if dim == len(self.shape) - 1:
                st = self._strides[dim] * es
                for i in range(self.shape[dim]):
                    yield base + i * st
            else:
                st = self._strides[dim] * es
                for i in range(self.shape[dim]):
                    yield from _rec(dim + 1, base + i * st)

        yield from _rec(0, self._byte_offset)

    def raw_bytes(self) -> bytes:
        es = self.element_size()
        if self.is_contiguous():
            n = self.nbytes()
            return bytes(self._buf[self._byte_offset : self._byte_offset + n])
        out = bytearray(self.nbytes())
        pos = 0
        for off in self._iter_elem_byte_offsets():
            out[pos : pos + es] = self._buf[off : off + es]
            pos += es
        return bytes(out)

    def numpy(self) -> memoryview:
        if not self.is_contiguous():
            raise RuntimeError("non-contiguous tensor cannot expose direct memoryview")
        n = self.nbytes()
        return memoryview(self._buf)[self._byte_offset : self._byte_offset + n]

    def contiguous(self) -> "_FakeTensor":
        if self.is_contiguous():
            return self
        return self.clone()

    def clone(self) -> "_FakeTensor":
        cp = bytearray(self.raw_bytes())
        return _FakeTensor(
            cp,
            shape=self.shape,
            dtype=self.dtype,
            device=self.device,
        )

    def cpu(self) -> "_FakeTensor":
        cp = bytearray(self.raw_bytes())
        return _FakeTensor(
            cp,
            shape=self.shape,
            dtype=self.dtype,
            device=_FakeDevice("cpu", 0),
        )

    def zero_(self) -> "_FakeTensor":
        es = self.element_size()
        if self.is_contiguous():
            n = self.nbytes()
            self._buf[self._byte_offset : self._byte_offset + n] = b"\x00" * n
        else:
            z = b"\x00" * es
            for off in self._iter_elem_byte_offsets():
                self._buf[off : off + es] = z
        return self

    def fill_byte_(self, val: int) -> "_FakeTensor":
        b = bytes([val & 0xFF]) * self.element_size()
        for off in self._iter_elem_byte_offsets():
            self._buf[off : off + len(b)] = b
        return self

    def copy_(self, src: "_FakeTensor", non_blocking: bool = False) -> "_FakeTensor":
        _ = non_blocking
        data = src.raw_bytes()
        assert len(data) == self.nbytes(), f"size mismatch {len(data)} != {self.nbytes()}"
        if self.is_contiguous():
            self._buf[self._byte_offset : self._byte_offset + len(data)] = data
        else:
            es = self.element_size()
            pos = 0
            for off in self._iter_elem_byte_offsets():
                self._buf[off : off + es] = data[pos : pos + es]
                pos += es
        return self

    def view(self, *args) -> "_FakeTensor":
        if len(args) == 1 and isinstance(args[0], _FakeDType):
            new_dt = args[0]
            if not self.is_contiguous():
                raise RuntimeError("view(dtype) requires contiguous tensor")
            total_b = self.nbytes()
            assert total_b % new_dt.itemsize == 0
            if not self.shape:
                new_shape = ()
            else:
                last_b = self.shape[-1] * self.element_size()
                if last_b % new_dt.itemsize == 0:
                    new_shape = (*self.shape[:-1], last_b // new_dt.itemsize)
                else:
                    new_shape = (total_b // new_dt.itemsize,)
            return _FakeTensor(
                self._buf,
                base_ptr=self._base_ptr,
                byte_offset=self._byte_offset,
                shape=new_shape,
                dtype=new_dt,
                device=self.device,
                pinned=self.pinned,
            )
        target = args[0] if (len(args) == 1 and isinstance(args[0], (tuple, list))) else args
        dims = list(int(d) for d in target)
        if -1 in dims:
            neg_idx = dims.index(-1)
            known = 1
            for i, d in enumerate(dims):
                if i != neg_idx:
                    known *= d
            dims[neg_idx] = self.numel() // max(1, known)
        new_shape = tuple(dims)
        assert _prod(new_shape) == self.numel(), f"cannot view {self.shape} as {new_shape}"
        if not self.is_contiguous():
            raise RuntimeError("view(shape) on non-contiguous tensor")
        return _FakeTensor(
            self._buf,
            base_ptr=self._base_ptr,
            byte_offset=self._byte_offset,
            shape=new_shape,
            dtype=self.dtype,
            device=self.device,
            pinned=self.pinned,
        )

    def reshape(self, *args) -> "_FakeTensor":
        if self.is_contiguous():
            return self.view(*args)
        return self.clone().view(*args)

    def new_empty(self, shape: tuple[int, ...]) -> "_FakeTensor":
        dims = tuple(int(d) for d in shape)
        return _FakeTensor(
            bytearray(_prod(dims) * self.element_size()),
            shape=dims,
            dtype=self.dtype,
            device=self.device,
        )

    def new_zeros(self, shape: tuple[int, ...]) -> "_FakeTensor":
        return self.new_empty(shape)

    def __getitem__(self, idx) -> "_FakeTensor":
        specs = idx if isinstance(idx, tuple) else (idx,)
        byte_off = self._byte_offset
        new_shape: list[int] = []
        new_strides: list[int] = []
        es = self.element_size()
        dim = 0
        for item in specs:
            if isinstance(item, int):
                d_len = self.shape[dim]
                pos = item if item >= 0 else d_len + item
                if not 0 <= pos < d_len:
                    raise IndexError(pos)
                byte_off += pos * self._strides[dim] * es
                dim += 1
            elif isinstance(item, slice):
                d_len = self.shape[dim]
                start, stop, step = item.indices(d_len)
                if step != 1:
                    raise ValueError("only step=1 slices supported in _FakeTensor")
                cnt = max(0, stop - start)
                byte_off += start * self._strides[dim] * es
                new_shape.append(cnt)
                new_strides.append(self._strides[dim])
                dim += 1
            else:
                raise TypeError(f"unsupported index {item!r}")
        while dim < len(self.shape):
            new_shape.append(self.shape[dim])
            new_strides.append(self._strides[dim])
            dim += 1
        return _FakeTensor(
            self._buf,
            base_ptr=self._base_ptr,
            byte_offset=byte_off,
            shape=tuple(new_shape),
            strides=tuple(new_strides),
            dtype=self.dtype,
            device=self.device,
            pinned=self.pinned,
        )


class _FakeStream:
    def __init__(self, stream_id: int = 1, device: _FakeDevice | None = None) -> None:
        self.cuda_stream = stream_id
        self.device = device or _FakeDevice("cuda", 0)
        self.waited_events: list[object] = []
        self.waited_event_streams: list[object] = []
        self.waited_streams: list[object] = []

    def wait_event(self, ev: object) -> None:
        self.waited_events.append(ev)
        self.waited_event_streams.append(getattr(ev, "recorded_on", None))

    def wait_stream(self, st: object) -> None:
        self.waited_streams.append(st)


class _FakeEvent:
    def __init__(self, enable_timing: bool = False) -> None:
        self.enable_timing = enable_timing
        self.recorded_on: object | None = None
        self.completed: bool = False

    def record(self, stream: object | None = None) -> None:
        self.recorded_on = stream

    def query(self) -> bool:
        return self.completed

    def synchronize(self) -> None:
        self.completed = True


class _FakeParameter:
    def __init__(self, data: _FakeTensor, requires_grad: bool = False) -> None:
        self.data = data
        self.requires_grad = requires_grad

    def data_ptr(self) -> int:
        return self.data.data_ptr()

    def numel(self) -> int:
        return self.data.numel()

    def element_size(self) -> int:
        return self.data.element_size()


def _make_fake_torch():
    state = {
        "capturing": False,
        "stream": _FakeStream(0x1001),
        "alloc_count": 0,
        "clone_count": 0,
    }

    def _empty(
        shape: tuple[int, ...] | int,
        *,
        dtype: _FakeDType = _FAKE_FLOAT32,
        device: _FakeDevice | str | None = None,
        pin_memory: bool = False,
        memory_format: object | None = None,
    ) -> _FakeTensor:
        _ = memory_format
        state["alloc_count"] += 1
        dims = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
        dev = (
            _FakeDevice(device.split(":")[0], int(device.split(":")[1]) if ":" in device else 0)
            if isinstance(device, str)
            else (device or _FakeDevice("cpu", 0))
        )
        return _FakeTensor(
            bytearray(_prod(dims) * dtype.itemsize),
            shape=dims,
            dtype=dtype,
            device=dev,
            pinned=pin_memory,
        )

    def _empty_like(t: _FakeTensor, *, memory_format: object | None = None) -> _FakeTensor:
        return _empty(t.shape, dtype=t.dtype, device=t.device, memory_format=memory_format)

    @contextmanager
    def _stream_ctx(st: _FakeStream | None):
        prev = state["stream"]
        if st is not None:
            state["stream"] = st
        try:
            yield st
        finally:
            state["stream"] = prev

    @contextmanager
    def _device_ctx(dev: object):
        yield dev

    class _BoundFakeStream(_FakeStream):
        def __init__(self, device: object = None, **_kw: object) -> None:
            state["alloc_count"] += 1
            super().__init__(
                0x2000 + state["alloc_count"],
                device=device if isinstance(device, _FakeDevice) else None,
            )

    fake_cuda = types.SimpleNamespace(
        Event=_FakeEvent,
        Stream=_BoundFakeStream,
        is_available=lambda: True,
        is_initialized=lambda: True,
        is_current_stream_capturing=lambda: bool(state["capturing"]),
        current_stream=lambda dev=None: state["stream"],
        current_device=lambda: 0,
        synchronize=lambda dev=None: None,
        empty_cache=lambda: None,
        stream=_stream_ctx,
        device=_device_ctx,
    )

    fake_nn = types.SimpleNamespace(Parameter=_FakeParameter, Module=object)
    fake_dist = types.SimpleNamespace(
        ProcessGroup=object,
        get_world_size=lambda g=None: 2,
        get_rank=lambda g=None: 0,
    )

    fake_torch = types.SimpleNamespace(
        Tensor=_FakeTensor,
        dtype=_FakeDType,
        device=_FakeDevice,
        contiguous_format="contiguous_format",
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
        empty_like=_empty_like,
        cuda=fake_cuda,
        nn=fake_nn,
        distributed=fake_dist,
        _state=state,
    )
    return fake_torch


def _write_test_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    hdr: dict[str, object] = {"__metadata__": metadata or {"format": "trellismx_p8_v070"}}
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


def _extract_ast_func(file_path: Path, func_name: str, extra_ns: dict[str, object] | None = None):
    src = file_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(file_path))
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == func_name
    ]
    assert selected, f"function {func_name!r} not found in {file_path}"
    mod_ast = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns: dict[str, object] = {"os": os}
    if extra_ns:
        ns.update(extra_ns)
    exec(compile(mod_ast, str(file_path), "exec"), ns)
    return ns[func_name]


# ---------------------------------------------------------------------------
# Bit-Accurate Reference Simulators for RP2 Histogram & Indexer Strip TopK
# ---------------------------------------------------------------------------


def _sim_rp2_v062_quadratic(
    topk_ids: list[int],
    expert_rates: list[int],
    num_experts: int = 384,
) -> tuple[int, list[int], list[int]]:
    """Exact reference simulator of :v0.6.2 quadratic P8DecodePrologueRP2Kernel."""
    num_routes = len(topk_ids)
    assert 33 <= num_routes <= 128
    route_eids = [
        eid if (0 <= eid < num_experts) else -1
        for eid in topk_ids
    ]
    route_rank = [0] * num_routes
    route_ecount = [0] * num_routes
    for r in range(num_routes):
        my_eid = route_eids[r]
        if my_eid >= 0:
            rk = 0
            ec = 0
            for j in range(num_routes):
                if route_eids[j] == my_eid:
                    if j < r:
                        rk += 1
                    ec += 1
            route_rank[r] = rk
            route_ecount[r] = ec

    bucket_tiles = [0, 0, 0, 0]
    route_b_off = [0] * num_routes
    for r in range(num_routes):
        my_eid = route_eids[r]
        if my_eid >= 0 and route_rank[r] == 0:
            rb = expert_rates[my_eid]
            nt = (route_ecount[r] + 7) >> 3
            # In :v0.6.2 lane 0 scans j in ascending order 0..num_routes-1
            route_b_off[r] = bucket_tiles[rb]
            bucket_tiles[rb] += nt

    b_base = [
        0,
        bucket_tiles[0],
        bucket_tiles[0] + bucket_tiles[1],
        bucket_tiles[0] + bucket_tiles[1] + bucket_tiles[2],
    ]
    total_tiles = b_base[3] + bucket_tiles[3]

    # Leader routes write task_expert[t] and record s_expert_base[my_eid] = base_t
    expert_base: dict[int, int] = {}
    task_expert = [-1] * (total_tiles + 1)
    for r in range(num_routes):
        my_eid = route_eids[r]
        if my_eid >= 0 and route_rank[r] == 0:
            rb = expert_rates[my_eid]
            base_t = b_base[rb] + route_b_off[r]
            expert_base[my_eid] = base_t
            nt = (route_ecount[r] + 7) >> 3
            for ti in range(nt):
                task_expert[base_t + ti] = my_eid

    token_map = [-1] * (total_tiles * 8)
    for r in range(num_routes):
        my_eid = route_eids[r]
        if my_eid >= 0:
            rk = route_rank[r]
            tile_idx = expert_base[my_eid] + (rk >> 3)
            row_in_tile = rk & 7
            token_map[tile_idx * 8 + row_in_tile] = r

    return total_tiles, task_expert, token_map


def _sim_rp2_v070_match_hist(
    topk_ids: list[int],
    expert_rates: list[int],
    num_experts: int = 384,
    *,
    reverse_warp_atomics: bool = False,
) -> tuple[int, list[int], list[int]]:
    """Exact bit-level simulator of v0.7.0 4-warp match.any.sync.b32 + packed s_wcnt[388]."""
    num_routes = len(topk_ids)
    assert 33 <= num_routes <= 128

    # SMEM arrays: s_wcnt[388] (packed 4x uint8 per expert), s_ebase[388], s_occ[128]
    s_wcnt = [0] * 388
    s_ebase = [0] * 388
    s_occ: list[int] = []

    my_eid = [-1] * 128
    warp_rank = [0] * 128

    # Phase 1: 4 warps run match.any.sync.b32 independently!
    warp_order = [3, 2, 1, 0] if reverse_warp_atomics else [0, 1, 2, 3]
    for w_id in warp_order:
        w_eids = []
        for lane in range(32):
            tid = w_id * 32 + lane
            raw = topk_ids[tid] if tid < num_routes else -1
            eid = raw if (0 <= raw < num_experts) else -1
            my_eid[tid] = eid
            w_eids.append(eid)
        for lane in range(32):
            tid = w_id * 32 + lane
            eid = w_eids[lane]
            if eid >= 0:
                peer_mask = 0
                for p_lane in range(32):
                    if w_eids[p_lane] == eid:
                        peer_mask |= 1 << p_lane
                w_leader = (peer_mask & -peer_mask).bit_length() - 1
                lower_mask = peer_mask & ((1 << lane) - 1)
                warp_rank[tid] = lower_mask.bit_count()
                if lane == w_leader:
                    w_cnt = peer_mask.bit_count()
                    prev = s_wcnt[eid]
                    s_wcnt[eid] = (prev + (w_cnt << (w_id * 8))) & 0xFFFFFFFF
                    if prev == 0:
                        # Simulate scrambled atomic occupancy insertion order
                        s_occ.append(eid)

    # Phase 2: Lane 0 walks j = 0..num_routes-1 using s_ebase seen-marker (bit 31)
    # so tile indices are assigned in exact (bucket, ascending first-appearance j)!
    bucket_tiles = [0, 0, 0, 0]
    route_b_off = [0] * 128
    route_nt = [0] * 128
    is_global_leader = [False] * 128

    for j in range(num_routes):
        eid_j = my_eid[j]
        if eid_j >= 0 and (s_ebase[eid_j] & 0x80000000) == 0:
            packed = s_wcnt[eid_j]
            tot = (
                (packed & 0xFF)
                + ((packed >> 8) & 0xFF)
                + ((packed >> 16) & 0xFF)
                + ((packed >> 24) & 0xFF)
            )
            nt = (tot + 7) >> 3
            rb = expert_rates[eid_j]
            route_b_off[j] = bucket_tiles[rb]
            route_nt[j] = nt
            is_global_leader[j] = True
            bucket_tiles[rb] += nt
            s_ebase[eid_j] = 0x80000000

    b_base = [
        0,
        bucket_tiles[0],
        bucket_tiles[0] + bucket_tiles[1],
        bucket_tiles[0] + bucket_tiles[1] + bucket_tiles[2],
    ]
    total_tiles = b_base[3] + bucket_tiles[3]

    task_expert = [-1] * (total_tiles + 1)
    for tid in range(num_routes):
        if is_global_leader[tid]:
            eid = my_eid[tid]
            rb = expert_rates[eid]
            base_t = b_base[rb] + route_b_off[tid]
            s_ebase[eid] = base_t
            for ti in range(route_nt[tid]):
                task_expert[base_t + ti] = eid

    # Phase 3: Every valid route computes exact rk from packed lower-warp bytes + warp_rank
    token_map = [-1] * (total_tiles * 8)
    for tid in range(num_routes):
        eid = my_eid[tid]
        if eid >= 0:
            w_id = tid >> 5
            packed = s_wcnt[eid]
            c0 = packed & 0xFF
            c1 = (packed >> 8) & 0xFF
            c2 = (packed >> 16) & 0xFF
            w_pref = 0
            if w_id >= 1:
                w_pref += c0
            if w_id >= 2:
                w_pref += c1
            if w_id >= 3:
                w_pref += c2
            rk = w_pref + warp_rank[tid]
            base_t = s_ebase[eid]
            tile_idx = base_t + (rk >> 3)
            row_in_tile = rk & 7
            token_map[tile_idx * 8 + row_in_tile] = tid

    # Phase 4: Sparse O(num_unique <= 128) cleanup of s_wcnt and s_ebase
    for occ_e in s_occ:
        s_wcnt[occ_e] = 0
        s_ebase[occ_e] = 0
    assert all(x == 0 for x in s_wcnt)
    assert all(x == 0 for x in s_ebase)

    return total_tiles, task_expert, token_map


def _bf16_to_ordered_u16(raw_bf16: int) -> int:
    u = raw_bf16 & 0xFFFF
    return (u ^ 0xFFFF) if (u >= 0x8000) else (u | 0x8000)


def _ordered_u16_to_bf16(ok: int) -> int:
    u = ok & 0xFFFF
    return (u & 0x7FFF) if (u >= 0x8000) else (u ^ 0xFFFF)


def _radix_topk_exact(
    ordered_keys: list[int],
    item_ids: list[int],
    topk: int,
) -> list[tuple[int, int]]:
    """Exact replica of TileLang IndexerTopK 2-pass 8-bit radix threshold + ascending-id tie compaction."""
    assert len(ordered_keys) == len(item_ids)
    n = len(ordered_keys)
    if n <= topk:
        out = [(ordered_keys[i], item_ids[i]) for i in range(n)]
        while len(out) < topk:
            out.append((0, -1))
        return out

    # Pass 1: 8-bit high byte histogram
    hist_hi = [0] * 256
    for k in ordered_keys:
        hist_hi[(k >> 8) & 0xFF] += 1
    rem = topk
    th_hi = 0
    for b in range(255, -1, -1):
        if hist_hi[b] >= rem:
            th_hi = b
            break
        rem -= hist_hi[b]

    # Pass 2: 8-bit low byte histogram within th_hi
    hist_lo = [0] * 256
    for k in ordered_keys:
        if ((k >> 8) & 0xFF) == th_hi:
            hist_lo[k & 0xFF] += 1
    th_lo = 0
    for b in range(255, -1, -1):
        if hist_lo[b] >= rem:
            th_lo = b
            break
        rem -= hist_lo[b]

    threshold = (th_hi << 8) | th_lo
    above: list[tuple[int, int]] = []
    ties: list[tuple[int, int]] = []
    for k, idx in zip(ordered_keys, item_ids):
        if k > threshold:
            above.append((k, idx))
        elif k == threshold:
            ties.append((k, idx))
    # Ties broken deterministically in ascending scan / item_id order
    ties.sort(key=lambda pair: pair[1])
    need_ties = topk - len(above)
    selected = above + ties[:need_ties]
    assert len(selected) == topk
    return selected


def _sim_indexer_monolithic_blockmax(
    bf16_scores: list[int],
    extent: int,
    *,
    width: int,
    topk: int = 512,
    candidate_blocks: bool = False,
) -> tuple[list[int], list[int] | None, int | None]:
    """Exact bit-level simulator of :v0.6.2 monolithic BlockMax + Gather32 (+ L20 candidate re-select)."""
    g_ext = max(0, min(extent, width))
    if g_ext == 0:
        return [-1] * topk, ([-1] * 2048 if candidate_blocks else None), (0 if candidate_blocks else None)

    n_sb = (g_ext + 31) // 32
    bm_topk = 2048 if candidate_blocks else topk
    last_sb = (g_ext - 1) // 32

    sb_keys: list[int] = []
    sb_ids: list[int] = []
    for sb in range(n_sb):
        p0 = sb * 32
        p1 = min(g_ext, p0 + 32)
        mx = max(_bf16_to_ordered_u16(bf16_scores[p]) for p in range(p0, p1))
        if candidate_blocks and sb == last_sb:
            mx = max(mx, 0xFF80)
        sb_keys.append(mx)
        sb_ids.append(sb)

    top_sbs = [sb_id for (_k, sb_id) in _radix_topk_exact(sb_keys, sb_ids, bm_topk) if sb_id >= 0]
    top_sbs.sort()

    if not candidate_blocks:
        pos_keys: list[int] = []
        pos_ids: list[int] = []
        for sb in top_sbs:
            p0 = sb * 32
            p1 = min(g_ext, p0 + 32)
            for p in range(p0, p1):
                pos_keys.append(_bf16_to_ordered_u16(bf16_scores[p]))
                pos_ids.append(p)
        sel = _radix_topk_exact(pos_keys, pos_ids, topk)
        out_ids = sorted(idx for (_k, idx) in sel if idx >= 0)
        while len(out_ids) < topk:
            out_ids.append(-1)
        return out_ids, None, None

    # L20 candidate_blocks (group=8, CANDIDATE_BLOCKS=2048)
    last_blk = (g_ext - 1) // 8
    blk_keys: list[int] = []
    blk_ids: list[int] = []
    for sb in top_sbs:
        for sub_b in range(4):
            blk = sb * 4 + sub_b
            p0 = blk * 8
            if p0 >= g_ext:
                continue
            p1 = min(g_ext, p0 + 8)
            b_mx = max(_bf16_to_ordered_u16(bf16_scores[p]) for p in range(p0, p1))
            if blk == last_blk:
                b_mx = max(b_mx, 0xFF80)
            blk_keys.append(b_mx)
            blk_ids.append(blk)

    sel_blks = sorted(idx for (_k, idx) in _radix_topk_exact(blk_keys, blk_ids, 2048) if idx >= 0)
    cand_len = 0
    cand_pos_keys: list[int] = []
    cand_pos_ids: list[int] = []
    for blk in sel_blks:
        p0 = blk * 8
        p1 = min(g_ext, p0 + 8)
        cand_len += p1 - p0
        for p in range(p0, p1):
            cand_pos_keys.append(_bf16_to_ordered_u16(bf16_scores[p]))
            cand_pos_ids.append(p)
    while len(sel_blks) < 2048:
        sel_blks.append(-1)

    sel_pos = _radix_topk_exact(cand_pos_keys, cand_pos_ids, topk)
    out_ids = sorted(idx for (_k, idx) in sel_pos if idx >= 0)
    while len(out_ids) < topk:
        out_ids.append(-1)
    return out_ids, sel_blks, cand_len


def _sim_indexer_v070_strip(
    bf16_scores: list[int],
    extent: int,
    *,
    width: int,
    strip_width: int = 32768,
    topk: int = 512,
    candidate_blocks: bool = False,
) -> tuple[list[int], list[int] | None, int | None]:
    """Exact bit-level simulator of v0.7.0 SPARK_V070_INDEX_STRIP=1 (32K strips + merge tree)."""
    g_ext = max(0, min(extent, width))
    if g_ext == 0:
        return [-1] * topk, ([-1] * 2048 if candidate_blocks else None), (0 if candidate_blocks else None)

    num_strips = width // strip_width
    bm_topk = 2048 if candidate_blocks else topk
    global_last_sb = (g_ext - 1) // 32
    global_last_blk = (g_ext - 1) // 8

    strip_entries: list[list[tuple[int, int]]] = []
    for s_idx in range(num_strips):
        s_start = s_idx * strip_width
        local_ext = max(0, min(strip_width, g_ext - s_start))
        if local_ext == 0:
            strip_entries.append([(0, -1)] * bm_topk)
            continue

        if not candidate_blocks:
            # group=1: 1,024 local superblocks -> top 512 -> gather32 -> top 512 global positions
            n_local_sb = (local_ext + 31) // 32
            sb_keys = []
            sb_ids = []
            for l_sb in range(n_local_sb):
                p0 = s_start + l_sb * 32
                p1 = s_start + min(local_ext, (l_sb + 1) * 32)
                mx = max(_bf16_to_ordered_u16(bf16_scores[p]) for p in range(p0, p1))
                sb_keys.append(mx)
                sb_ids.append(l_sb)
            sel_sbs = sorted(
                idx for (_k, idx) in _radix_topk_exact(sb_keys, sb_ids, bm_topk) if idx >= 0
            )
            pos_keys = []
            pos_ids = []
            for l_sb in sel_sbs:
                p0 = s_start + l_sb * 32
                p1 = s_start + min(local_ext, (l_sb + 1) * 32)
                for g_p in range(p0, p1):
                    pos_keys.append(_bf16_to_ordered_u16(bf16_scores[g_p]))
                    pos_ids.append(g_p)
            sel_pos = _radix_topk_exact(pos_keys, pos_ids, bm_topk)
            # Strip select writes valid selections in ascending global id order, padded with -1
            valid_pos = sorted(
                [(k, idx) for (k, idx) in sel_pos if idx >= 0], key=lambda x: x[1]
            )
            while len(valid_pos) < bm_topk:
                valid_pos.append((0, -1))
            strip_entries.append(valid_pos)
        else:
            # group=8: 4,096 local 8-token blocks in one 32K strip (fits directly in 1 CTA!)
            # Note: global last_blk boost applies ONLY when g_blk == global_last_blk!
            _ = global_last_sb
            n_local_blk = (local_ext + 7) // 8
            blk_keys = []
            blk_ids = []
            for l_blk in range(n_local_blk):
                g_blk = (s_start // 8) + l_blk
                p0 = g_blk * 8
                p1 = min(g_ext, p0 + 8)
                mx = max(_bf16_to_ordered_u16(bf16_scores[p]) for p in range(p0, p1))
                if g_blk == global_last_blk:
                    mx = max(mx, 0xFF80)
                blk_keys.append(mx)
                blk_ids.append(g_blk)
            sel_blks = _radix_topk_exact(blk_keys, blk_ids, bm_topk)
            valid_blks = sorted(
                [(k, idx) for (k, idx) in sel_blks if idx >= 0], key=lambda x: x[1]
            )
            while len(valid_blks) < bm_topk:
                valid_blks.append((0, -1))
            strip_entries.append(valid_blks)

    # Hierarchical 4-to-1 merge tree (matching _strip_merge_routes)
    cur_lists = strip_entries
    while len(cur_lists) > 1:
        fan_in = 4 if (len(cur_lists) % 4 == 0) else len(cur_lists)
        nxt_lists: list[list[tuple[int, int]]] = []
        for g0 in range(0, len(cur_lists), fan_in):
            merged_keys: list[int] = []
            merged_ids: list[int] = []
            for sub in cur_lists[g0 : g0 + fan_in]:
                for k, idx in sub:
                    if idx >= 0:
                        merged_keys.append(k)
                        merged_ids.append(idx)
            sel = _radix_topk_exact(merged_keys, merged_ids, bm_topk)
            valid = sorted(
                [(k, idx) for (k, idx) in sel if idx >= 0], key=lambda x: x[1]
            )
            while len(valid) < bm_topk:
                valid.append((0, -1))
            nxt_lists.append(valid)
        cur_lists = nxt_lists

    final_merged = [idx for (_k, idx) in cur_lists[0] if idx >= 0]
    final_merged.sort()

    if not candidate_blocks:
        while len(final_merged) < topk:
            final_merged.append(-1)
        return final_merged, None, None

    # L20: re-score the exact <= 2,048 candidate blocks (<= 16,384 positions) -> topk=512
    cand_blks = list(final_merged)
    cand_len = 0
    cand_pos_keys = []
    cand_pos_ids = []
    for blk in cand_blks:
        p0 = blk * 8
        p1 = min(g_ext, p0 + 8)
        cand_len += p1 - p0
        for p in range(p0, p1):
            cand_pos_keys.append(_bf16_to_ordered_u16(bf16_scores[p]))
            cand_pos_ids.append(p)
    while len(cand_blks) < 2048:
        cand_blks.append(-1)
    sel_pos = _radix_topk_exact(cand_pos_keys, cand_pos_ids, topk)
    out_ids = sorted(idx for (_k, idx) in sel_pos if idx >= 0)
    while len(out_ids) < topk:
        out_ids.append(-1)
    return out_ids, cand_blks, cand_len


# ---------------------------------------------------------------------------
# Main Test Suite
# ---------------------------------------------------------------------------


class TestV070Kernels(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Default-Off Invariants & Pure-Stdlib Blocked-Import Hygiene
    # ------------------------------------------------------------------
    def test_default_off_invariants_and_blocked_imports(self) -> None:
        target_mods = (
            "spark_ds41_trellismx.hybrid_moe",
            "spark_ds41_trellismx.p8_direct_roce",
            "spark_ds41_trellismx.p8_prepack_input",
            "spark_ds41_trellismx.mtp_carveout",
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
                    if k.startswith("spark_ds41_trellismx.") and "spark_ds41_trellismx" in sys.modules:
                        setattr(sys.modules["spark_ds41_trellismx"], k.split(".", 1)[1], val)

        from spark_ds41_trellismx import hybrid_moe as hm

        copy_elision_fn = _extract_ast_func(
            V061_UPSTREAM_DIR / "sp_prefill.py", "_v070_copy_elision_enabled"
        )
        index_strip_fn = _extract_ast_func(
            V070_UPSTREAM_DIR / "indexer.py", "_v070_index_strip_enabled"
        )
        wqa_mesh_fn = _extract_ast_func(
            V070_UPSTREAM_DIR / "fused_wqa_wkv.py", "_v070_wqa_mesh_enabled"
        )

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SPARK_V070_")
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertFalse(hm._v070_prefill_pool_enabled())
            self.assertEqual(hm._v070_prefill_pool_max_tokens(), 8320)
            self.assertFalse(hm._v070_mtp_frm_enabled())
            self.assertFalse(hm._v070_rp2_hist_enabled())
            self.assertEqual(hm._resolve_v070_reserve_sms(), 0)
            self.assertFalse(hm._v070_fc2_strip_enabled())
            self.assertFalse(copy_elision_fn())
            self.assertFalse(index_strip_fn())
            self.assertFalse(wqa_mesh_fn())

        with mock.patch.dict(
            os.environ,
            {
                "SPARK_V070_PREFILL_POOL": "1",
                "SPARK_V070_MTP_FRM": "true",
                "SPARK_V070_RP2_HIST": "1",
                "SPARK_V070_RESERVE_SMS": "4",
                "SPARK_V070_FC2_STRIP": "on",
                "SPARK_V070_COPY_ELISION": "1",
                "SPARK_V070_INDEX_STRIP": "yes",
                "SPARK_V070_WQA_MESH": "1",
            },
        ):
            self.assertTrue(hm._v070_prefill_pool_enabled())
            self.assertTrue(hm._v070_mtp_frm_enabled())
            self.assertTrue(hm._v070_rp2_hist_enabled())
            self.assertEqual(hm._resolve_v070_reserve_sms(), 4)
            self.assertTrue(hm._v070_fc2_strip_enabled())
            self.assertTrue(copy_elision_fn())
            self.assertTrue(index_strip_fn())
            self.assertTrue(wqa_mesh_fn())

        for valid_sms in (0, 2, 4):
            with mock.patch.dict(os.environ, {"SPARK_V070_RESERVE_SMS": str(valid_sms)}):
                self.assertEqual(hm._resolve_v070_reserve_sms(), valid_sms)
        for bad_sms in ("1", "3", "6", "-2", "abc"):
            with mock.patch.dict(os.environ, {"SPARK_V070_RESERVE_SMS": bad_sms}):
                with self.assertRaises(ValueError):
                    hm._resolve_v070_reserve_sms()

    # ------------------------------------------------------------------
    # 2. Wave 1: SPARK_V070_PREFILL_POOL Graph Isolation & Stream Fences
    # ------------------------------------------------------------------
    def test_prefill_pool_graph_isolation_stream_fences_and_growth(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm

        fake_torch = _make_fake_torch()
        dev = _FakeDevice("cuda", 0)
        pool = hm._SharedP8WorkspacePool()

        with mock.patch.object(hm, "torch", fake_torch):
            # 1) Default OFF: ephemeral=True returns distinct transient buffers each call
            with mock.patch.dict(os.environ, {"SPARK_V070_PREFILL_POOL": "0"}):
                t1 = pool.ensure_bf16_in(dev, 4096, 128, ephemeral=True)
                t2 = pool.ensure_bf16_in(dev, 4096, 128, ephemeral=True)
                self.assertNotEqual(t1.data_ptr(), t2.data_ptr())
                self.assertEqual(len(pool._prefill_leases), 0)

            # 2) Capture graph-owned decode workspace first
            dec_arena = pool.ensure_arena(dev, 65536, ephemeral=False)
            dec_in = pool.ensure_bf16_in(dev, 128, 128, ephemeral=False)

            # 3) Enabled: persistent prefill pool reuses 8320-token buffers without touching decode ptrs
            with mock.patch.dict(
                os.environ,
                {"SPARK_V070_PREFILL_POOL": "1", "SPARK_V070_PREFILL_POOL_TOKENS": "8320"},
            ):
                st_a = _FakeStream(0xA001, dev)
                fake_torch._state["stream"] = st_a
                with pool.prefill_scope(dev):
                    pf_arena_1 = pool.ensure_arena(dev, 262144, ephemeral=True)
                    pf_in_1 = pool.ensure_bf16_in(dev, 4096, 128, ephemeral=True)
                    pf_strip_1 = pool.ensure_fc2_strip(dev, 131072, ephemeral=True)
                    self.assertEqual(pf_in_1.shape, (8320, 128))
                    self.assertNotEqual(pf_arena_1.data_ptr(), dec_arena.data_ptr())
                    self.assertNotEqual(pf_in_1.data_ptr(), dec_in.data_ptr())

                allocs_before = fake_torch._state["alloc_count"]
                with pool.prefill_scope(dev):
                    pf_arena_2 = pool.ensure_arena(dev, 262144, ephemeral=True)
                    pf_in_2 = pool.ensure_bf16_in(dev, 8320, 128, ephemeral=True)
                    pf_strip_2 = pool.ensure_fc2_strip(dev, 131072, ephemeral=True)
                self.assertEqual(fake_torch._state["alloc_count"], allocs_before)
                self.assertEqual(pf_arena_1.data_ptr(), pf_arena_2.data_ptr())
                self.assertEqual(pf_in_1.data_ptr(), pf_in_2.data_ptr())
                self.assertEqual(pf_strip_1.data_ptr(), pf_strip_2.data_ptr())

                # Register side-stream fence (e.g. AB_FFN / segment pause)
                st_side = _FakeStream(0xB002, dev)
                pool.record_prefill_side_stream_fence(dev, st_side)

                # Switch active stream -> must wait on both st_a's post-consumption ready_event and st_side's fence!
                st_b = _FakeStream(0xC003, dev)
                fake_torch._state["stream"] = st_b
                with pool.prefill_scope(dev):
                    pf_in_3 = pool.ensure_bf16_in(dev, 2048, 128, ephemeral=True)
                    self.assertEqual(pf_in_3.data_ptr(), pf_in_1.data_ptr())
                    self.assertIn(st_a, st_b.waited_event_streams)
                    self.assertIn(st_side, st_b.waited_event_streams)

                    # Monotonic growth past 8320 -> calls record_stream(st_b) on old buffer
                    pf_in_grown = pool.ensure_bf16_in(dev, 9000, 128, ephemeral=True)
                    self.assertEqual(pf_in_grown.shape, (9000, 128))
                    self.assertIn(st_b, pf_in_1.recorded_streams)

                # CUDA Graph capture guard: ephemeral=True during capture MUST bypass _prefill_leases!
                fake_torch._state["capturing"] = True
                cap_buf = pool.ensure_bf16_in(dev, 256, 128, ephemeral=True)
                self.assertNotEqual(cap_buf.data_ptr(), pf_in_grown.data_ptr())
                fake_torch._state["capturing"] = False

    # ------------------------------------------------------------------
    # 3. Wave 1: SPARK_V070_MTP_FRM Carveout Direct-Streaming & Ownership
    # ------------------------------------------------------------------
    def test_mtp_frm_direct_stream_uniform_and_ownership(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm
        from spark_ds41_trellismx import mtp_carveout as mc

        mc.reset_mtp_carveout_ledger_for_tests()
        fake_torch = _make_fake_torch()
        dev = _FakeDevice("cuda", 0)

        w13_bytes = b"\x13" * 64
        w2_bytes = b"\x42" * 96
        scale_bytes = b"\x07" * 16

        # Build a fake display_carveout runtime mimicking 0ACUM018 (2,032 MiB reserve, 1,349 MiB used)
        granule = mc.DEFAULT_GRANULE_BYTES
        carveout_backing = bytearray(4 * granule)
        carveout_base_ptr = 0x4000_0000  # 2 MiB aligned
        state = {"used": 1349 * 1024 * 1024, "held_ptrs": set(), "alloc_calls": 0}

        def _fake_dc_allocate(shape, dtype, device, *, optional=True, cacheable=False):
            _ = (optional, cacheable)
            state["alloc_calls"] += 1
            nb = int(shape[0]) * int(dtype.itemsize)
            rounded = ((nb + granule - 1) // granule) * granule
            ptr = carveout_base_ptr + (state["alloc_calls"] - 1) * granule
            t = _FakeTensor(
                carveout_backing,
                base_ptr=ptr,
                byte_offset=0,
                shape=(nb,),
                dtype=dtype,
                device=device,
            )
            state["used"] += rounded
            state["held_ptrs"].add(ptr)
            return t

        fake_dc = types.SimpleNamespace(
            required=lambda: True,
            _probe_carveout_capacity=lambda dev_idx=0: 1968 * 1024 * 1024,
            _GRANULE=granule,
            _MAX_TOTAL_BYTES=1968 * 1024 * 1024,
            _CONSOLE_HEADROOM_BYTES=64 * 1024 * 1024,
            _best_effort_carveout=False,
            _reserve_over_reserved=True,
            _prefill_context_kv_only=False,
            status=lambda: {
                "best_effort": False,
                "prefill_context_kv_only": False,
                "over_reserved": 2032 * 1024 * 1024,
                "granule": granule,
            },
            total_bytes=lambda: state["used"],
            allocate=_fake_dc_allocate,
            holds=lambda t: int(t.data_ptr()) in state["held_ptrs"],
            _carveouts=[],
        )

        with tempfile.TemporaryDirectory() as td:
            st_path = Path(td) / "mtp40_p8.safetensors"
            _write_test_safetensors(
                st_path,
                {
                    "w13_trellis": ("U8", [len(w13_bytes)], w13_bytes),
                    "w2_trellis": ("U8", [len(w2_bytes)], w2_bytes),
                    "w2_scale": ("U8", [len(scale_bytes)], scale_bytes),
                },
            )
            with (
                mock.patch.object(hm, "torch", fake_torch),
                mock.patch.object(
                    mc, "validate_scanout_state", return_value=(True, 0, "headless_ok")
                ),
                mock.patch.dict(
                    sys.modules,
                    {
                        "torch": fake_torch,
                        "spark_ds41.worker.display_carveout": fake_dc,
                    },
                ),
            ):
                # A) Default OFF: layer 40 must NOT touch display_carveout
                with mock.patch.dict(os.environ, {"SPARK_V070_MTP_FRM": "0"}):
                    src_off, _ = hm._load_sidecar_direct_p8_source(
                        st_path,
                        dev,
                        lambda t, m: types.SimpleNamespace(tensors=t, meta=m),
                        chunk_bytes=32,
                        layer_idx=40,
                    )
                    self.assertEqual(state["alloc_calls"], 0)
                    self.assertFalse(hasattr(src_off, "_v070_mtp_carveout_records"))

                # B) Enabled on backbone layer 39: must NOT touch display_carveout
                with mock.patch.dict(os.environ, {"SPARK_V070_MTP_FRM": "1"}):
                    src_39, _ = hm._load_sidecar_direct_p8_source(
                        st_path,
                        dev,
                        lambda t, m: types.SimpleNamespace(tensors=t, meta=m),
                        chunk_bytes=32,
                        layer_idx=39,
                    )
                    self.assertEqual(state["alloc_calls"], 0)
                    self.assertFalse(hasattr(src_39, "_v070_mtp_carveout_records"))

                # C) Enabled on MTP layer 40: streams w2_trellis directly into DISPLAY_FRM!
                with mock.patch.dict(
                    os.environ,
                    {
                        "SPARK_V070_MTP_FRM": "1",
                        "SPARK_TRELLISMX_VERIFY_LOAD": "1",
                        "SPARK_V070_MTP_FRM_CHECKSUM": "0",
                    },
                ):
                    src_40, loaded_40 = hm._load_sidecar_direct_p8_source(
                        st_path,
                        dev,
                        lambda t, m: types.SimpleNamespace(tensors=t, meta=m),
                        chunk_bytes=32,
                        layer_idx=40,
                    )
                    self.assertEqual(state["alloc_calls"], 1)
                    self.assertEqual(loaded_40["w2_trellis"].data_ptr(), carveout_base_ptr)
                    self.assertNotEqual(loaded_40["w13_trellis"].data_ptr(), carveout_base_ptr)
                    self.assertEqual(loaded_40["w2_trellis"].raw_bytes(), w2_bytes)
                    self.assertEqual(loaded_40["w13_trellis"].raw_bytes(), w13_bytes)
                    recs = getattr(src_40, "_v070_mtp_carveout_records", [])
                    self.assertEqual(len(recs), 1)
                    t_name, c_buf, c_meta = recs[0]
                    self.assertEqual(t_name, "w2_trellis")

                    class _FakeLayer:
                        def __init__(self) -> None:
                            self.params: dict[str, object] = {}

                        def register_parameter(self, name: str, param: object) -> None:
                            self.params[name] = param
                            setattr(self, name, param)

                    fake_layer = _FakeLayer()
                    reg_ok = mc.register_mtp_w2_ownership(
                        fake_layer,
                        loaded_40["w2_trellis"],
                        c_meta,
                        _dc_mod=fake_dc,
                        _torch_mod=fake_torch,
                    )
                    self.assertTrue(reg_ok)
                    self.assertIn(mc.ownership_param_prefix, fake_layer.params)
                    self.assertEqual(
                        fake_layer.params[mc.ownership_param_prefix].data_ptr(),
                        carveout_base_ptr,
                    )

        mc.reset_mtp_carveout_ledger_for_tests()

    # ------------------------------------------------------------------
    # 4. Wave 1: SPARK_V070_RP2_HIST 0-ULP Bit-Equivalence vs :v0.6.2
    # ------------------------------------------------------------------
    def test_rp2_histogram_prologue_0ulp_equivalence_against_v062_quadratic(self) -> None:
        prologue_src = (V070_UPSTREAM_DIR / "p8_decode_prologue.py").read_text(encoding="utf-8")
        ast.parse(prologue_src)
        self.assertIn("match.any.sync.b32", prologue_src)
        self.assertIn("atom.shared.add.u32", prologue_src)
        self.assertIn("use_rp2_hist", prologue_src)
        self.assertIn("(skip_zero_scatter & Int32(32))", prologue_src)
        self.assertIn("(skip_zero_scatter & Int32(8))", prologue_src)
        self.assertIn("(skip_zero_scatter & Int32(16))", prologue_src)
        self.assertIn("if tid < Int32(32) and tid < te_len:", prologue_src)

        rng = random.Random(20261225)
        expert_rates = [rng.randint(0, 3) for _ in range(384)]

        test_cases: list[list[int]] = []
        # 1) Adversarial deterministic edge cases
        test_cases.append([17] * 128)  # 128 hits on 1 expert -> 16 tiles!
        test_cases.append([383] * 33)  # minimum RP2 route count, max expert id
        test_cases.append(list(range(128)))  # 128 distinct experts
        test_cases.append([i % 4 for i in range(128)])  # 32 hits x 4 experts
        # Stride-8 boundary counts (7, 8, 9, 15, 16, 17) + invalid ids (-1, 384, 999)
        boundary = (
            [10] * 7
            + [20] * 8
            + [30] * 9
            + [40] * 15
            + [50] * 16
            + [60] * 17
            + [-1, 384, 999, -5]
        )
        rng.shuffle(boundary)
        test_cases.append(boundary)

        # 2) 600 randomized multi-sequence decode / speculative verify route vectors (33..128)
        for _ in range(600):
            n_routes = rng.randint(33, 128)
            skew = rng.choice(["uniform", "hot_pool", "zipf", "with_invalids"])
            if skew == "uniform":
                ids = [rng.randint(0, 383) for _ in range(n_routes)]
            elif skew == "hot_pool":
                pool = [rng.randint(0, 383) for _ in range(rng.randint(2, 12))]
                ids = [rng.choice(pool) for _ in range(n_routes)]
            elif skew == "zipf":
                ids = [min(383, int(rng.paretovariate(1.5)) - 1) for _ in range(n_routes)]
            else:
                ids = [
                    rng.choice([-1, 384, 512, rng.randint(0, 383), rng.randint(0, 383)])
                    for _ in range(n_routes)
                ]
            test_cases.append(ids)

        for idx, topk_ids in enumerate(test_cases):
            ref = _sim_rp2_v062_quadratic(topk_ids, expert_rates)
            got_fwd = _sim_rp2_v070_match_hist(
                topk_ids, expert_rates, reverse_warp_atomics=False
            )
            got_rev = _sim_rp2_v070_match_hist(
                topk_ids, expert_rates, reverse_warp_atomics=True
            )
            self.assertEqual(got_fwd, ref, f"RP2 forward warp mismatch on case {idx}")
            self.assertEqual(got_rev, ref, f"RP2 reverse warp mismatch on case {idx}")

    # ------------------------------------------------------------------
    # 5. Wave 1 (#422): SPARK_V070_COPY_ELISION Zero-Copy AG & Strided Exchange
    # ------------------------------------------------------------------
    def test_copy_elision_sp_prefill_leased_ag_and_strided_general_exchange(self) -> None:
        fake_torch = _make_fake_torch()
        dev = _FakeDevice("cuda", 0)

        class _FakeRankOrderParts:
            def __init__(self, parts, *, addend=None, ready_bands=0, finish_tail=None, lease=None):
                self.parts = parts
                self.addend = addend
                self.ready_bands = ready_bands
                self.finish_tail = finish_tail
                self.lease = lease

            def sum(self):
                return self.parts[0]

        def _fake_zero_(t: _FakeTensor) -> None:
            t.zero_()

        # Build a lightweight DirectMesh simulator matching mesh.py's lease contracts
        usable = 4 * 1024 * 1024  # 4 MiB total -> 2 MiB AG arena, 2 MiB Exchange arena
        slab_buf = bytearray(usable)
        slab_base = 0x5000_0000

        class _SimLease:
            def __init__(self, lid: int, kind: str, span: tuple[int, int], packed_view: _FakeTensor, views):
                self.lease_id = lid
                self.arena_kind = kind
                self.byte_span = span
                self.packed_view = packed_view
                self.views = views
                self.device = dev
                self.ready_bands = 0
                self.released = False
                self.claimed = False
                self.detached_calls = 0
                self.detached_tensor: _FakeTensor | None = None
                self.consumer_streams: list[object] = []
                self.release_events: list[_FakeEvent] = []
                self.finish_tail = None

            def mark_claimed(self) -> None:
                self.claimed = True

            def record_consumer(self, stream: object) -> None:
                if stream is not None and stream not in self.consumer_streams:
                    self.consumer_streams.append(stream)

            def release(self, stream=None) -> None:
                if self.released:
                    return
                self.released = True
                streams = list(self.consumer_streams)
                if stream is not None and stream not in streams:
                    streams.append(stream)
                for st_c in streams:
                    ev = _FakeEvent()
                    ev.record(st_c)
                    self.release_events.append(ev)
                    if self.arena_kind == "allgather":
                        sim_mesh._retired_ag_fences.append(
                            (self.byte_span[0], self.byte_span[1], st_c, ev)
                        )
                if self.arena_kind == "allgather" and self in sim_mesh._active_ag:
                    sim_mesh._active_ag.remove(self)
                elif self.arena_kind == "general_exchange":
                    if sim_mesh._active_gen is self:
                        sim_mesh._active_gen = None

            def detach_copy(self, stream=None):
                self.detached_calls += 1
                cp = self.packed_view.clone()
                self.detached_tensor = cp
                self.release(stream)
                return cp

        class _SimDirectMesh:
            def __init__(self) -> None:
                self.world_size = 2
                self.rank = 0
                self._dev_ptr = ctypes.c_uint64(slab_base)
                self._ag_end = 2 * 1024 * 1024
                self._ag_cursor = 0
                self._gen_base = 2 * 1024 * 1024
                self._seq = 0
                self._active_ag: list[_SimLease] = []
                self._retired_ag_fences: list[tuple[int, int, object, _FakeEvent]] = []
                self._active_gen: _SimLease | None = None
                self.ag_leased_calls = 0
                self.ag_async_calls = 0
                self.exchange_into_fast_calls = 0
                self.exchange_async_strided_calls: list[tuple[int, int, int, int]] = []

            def view(self, off: int, shape: tuple[int, ...], dtype: _FakeDType) -> _FakeTensor:
                n = _prod(shape) * dtype.itemsize
                return _FakeTensor(
                    slab_buf,
                    base_ptr=slab_base,
                    byte_offset=off,
                    shape=shape,
                    dtype=dtype,
                    device=dev,
                )

            def can_allgather_many(self, tensors, padded_rows=()):
                _ = (tensors, padded_rows)
                return True

            def allgather_many_async(self, tensors, *, out_rows=()):
                self.ag_async_calls += 1
                outs = []
                for idx, t in enumerate(tensors):
                    rows = out_rows[idx] if idx < len(out_rows) else 2 * t.shape[0]
                    o = fake_torch.empty((rows, *t.shape[1:]), dtype=t.dtype, device=dev)
                    o[: t.shape[0]].copy_(t)
                    o[t.shape[0] : 2 * t.shape[0]].fill_byte_(0xAA)
                    outs.append(o)
                return tuple(outs), (lambda: None)

            def allgather_many_leased(self, tensors, *, out_rows=()):
                st = fake_torch.cuda.current_stream(dev)
                # Each call carves 512 KiB in the 2 MiB cyclic AG ring (4 slots total).
                # Per P0-9: refuse overlapping an unreleased _active_ag span (return None)
                # rather than calling detach_copy() on live raw views!
                block = 512 * 1024
                found_lo = None
                for _ in range(self._ag_end // block):
                    if self._ag_cursor + block > self._ag_end:
                        self._ag_cursor = 0
                    cand_lo = self._ag_cursor
                    cand_hi = cand_lo + block
                    self._ag_cursor = cand_hi
                    overlaps_live = any(
                        not act.released
                        and cand_lo < act.byte_span[1]
                        and act.byte_span[0] < cand_hi
                        for act in self._active_ag
                    )
                    if not overlaps_live:
                        found_lo = cand_lo
                        break
                if found_lo is None:
                    return None
                self.ag_leased_calls += 1
                lo = found_lo
                hi = lo + block
                kept = []
                for flo, fhi, fst, fev in self._retired_ag_fences:
                    if lo < fhi and flo < hi:
                        if fst is not st:
                            st.wait_event(fev)
                    else:
                        kept.append((flo, fhi, fst, fev))
                self._retired_ag_fences = kept

                outs = []
                cur = lo
                for idx, t in enumerate(tensors):
                    l_rows = t.shape[0]
                    want_rows = out_rows[idx] if idx < len(out_rows) else 2 * l_rows
                    alloc_rows = max(2 * l_rows, want_rows)
                    full = self.view(cur, (alloc_rows, *t.shape[1:]), t.dtype)
                    full[:l_rows].copy_(t)
                    full[l_rows : 2 * l_rows].fill_byte_(0xBB)
                    outs.append(full[:want_rows])
                    cur += ((alloc_rows * (t.numel() // l_rows) * t.element_size()) + 4095) & ~4095
                self._seq += 1
                lease = _SimLease(self._seq, "allgather", (lo, hi), outs[-1], tuple(outs))
                self._active_ag.append(lease)
                return tuple(outs), lease

            def lease_general_exchange(self, specs, *, stream=None):
                if self._active_gen is not None and not self._active_gen.released:
                    if not self._active_gen.claimed:
                        return None
                    self._active_gen.detach_copy(stream)
                cur = self._gen_base
                views = []
                for shape, dtype in specs:
                    v = self.view(cur, shape, dtype)
                    views.append(v)
                    cur += (_prod(shape) * dtype.itemsize + 4095) & ~4095
                self._seq += 1
                lease = _SimLease(
                    self._seq, "general_exchange", (self._gen_base, cur), views[-1], tuple(views)
                )
                self._active_gen = lease
                return tuple(views), lease

            def exchange_into(self, send: _FakeTensor, recv: _FakeTensor, **kwargs) -> None:
                _ = kwargs
                # Verify send & recv are contiguous slab views (no non-contiguous detach bug!)
                assert send.is_contiguous() and recv.is_contiguous()
                s_off = send.data_ptr() - slab_base
                r_off = recv.data_ptr() - slab_base
                assert s_off >= self._gen_base and r_off >= self._gen_base
                self.exchange_into_fast_calls += 1
                recv[1].fill_byte_(0x77)

            def exchange_async(
                self, s_off: int, r_off: int, p_bytes: int, p_stride: int, stream=None
            ):
                _ = stream
                assert s_off >= self._gen_base and r_off >= self._gen_base
                self.exchange_async_strided_calls.append((s_off, r_off, p_bytes, p_stride))
                # Peer 1 RDMA-writes p_bytes into recv[1] slice at r_off + 1 * p_stride
                dst1 = r_off + 1 * p_stride
                slab_buf[dst1 : dst1 + p_bytes] = b"\x88" * p_bytes
                return lambda wst=None: None

        sim_mesh = _SimDirectMesh()
        fake_roce_comm = types.SimpleNamespace(
            disabled=False,
            direct_mesh=sim_mesh,
            _direct_mesh=sim_mesh,
            should_exchange=lambda s, r=None: True,
            exchange_into=sim_mesh.exchange_into,
        )
        fake_tp_group = types.SimpleNamespace(
            world_size=2,
            rank_in_group=0,
            device_communicator=types.SimpleNamespace(
                pynccl_comm=None,
                roce_ar_comm=fake_roce_comm,
                rank_order_reduce_scatter=True,
                all_reduce_capacity_bytes=4 * 1024 * 1024,
            ),
        )

        # Load patches/v061_upstream/sp_prefill.py under fake modules
        fake_mods = {
            "torch": fake_torch,
            "vllm": types.ModuleType("vllm"),
            "vllm.distributed": types.SimpleNamespace(
                get_tp_group=lambda: fake_tp_group,
                model_parallel_is_initialized=lambda: True,
                tensor_model_parallel_all_gather=lambda x, dim=0: x,
                tensor_model_parallel_all_to_all_rows=lambda x, l: x,
                tensor_model_parallel_reduce_scatter=lambda x, dim=0: x,
            ),
            "vllm.logger": types.SimpleNamespace(
                init_logger=lambda name: types.SimpleNamespace(
                    info=lambda *a, **k: None,
                    warning=lambda *a, **k: None,
                    debug=lambda *a, **k: None,
                )
            ),
            "spark_ds41": types.ModuleType("spark_ds41"),
            "spark_ds41.model": types.ModuleType("spark_ds41.model"),
            "spark_ds41.model.kernels": types.SimpleNamespace(
                current_ab_ffn_state=lambda: (0, None)
            ),
            "spark_ds41.tilelang": types.ModuleType("spark_ds41.tilelang"),
            "spark_ds41.tilelang.columns": types.SimpleNamespace(zero_=_fake_zero_),
            "spark_ds41.tilelang.collectives": types.SimpleNamespace(
                RankOrderParts=_FakeRankOrderParts,
                exchange_into=lambda *a, **k: None,
            ),
        }
        fake_mods["spark_ds41"].model = fake_mods["spark_ds41.model"]  # type: ignore[attr-defined]
        fake_mods["spark_ds41.model"].kernels = fake_mods["spark_ds41.model.kernels"]  # type: ignore[attr-defined]
        fake_mods["spark_ds41"].tilelang = fake_mods["spark_ds41.tilelang"]  # type: ignore[attr-defined]
        fake_mods["spark_ds41.tilelang"].columns = fake_mods["spark_ds41.tilelang.columns"]  # type: ignore[attr-defined]
        fake_mods["spark_ds41.tilelang"].collectives = fake_mods["spark_ds41.tilelang.collectives"]  # type: ignore[attr-defined]

        saved_mods = {k: sys.modules.get(k) for k in (*fake_mods.keys(), "spark_ds41.model.sp_prefill")}
        try:
            sys.modules.update(fake_mods)
            spec = importlib.util.spec_from_file_location(
                "spark_ds41.model.sp_prefill", V061_UPSTREAM_DIR / "sp_prefill.py"
            )
            assert spec is not None and spec.loader is not None
            sp_mod = importlib.util.module_from_spec(spec)
            sys.modules["spark_ds41.model.sp_prefill"] = sp_mod
            spec.loader.exec_module(sp_mod)

            sp_rows = sp_mod.SPRows(num_tokens=64, world_size=2, rank=0, unreduced=True)
            inp_a = fake_torch.empty((32, 64), dtype=_FAKE_UINT8, device=dev)
            inp_a.fill_byte_(0x21)

            # 5a) Default OFF: uses allgather_many_async + clone (outside slab)
            with mock.patch.dict(os.environ, {"SPARK_V070_COPY_ELISION": "0"}):
                (out_off,) = sp_rows.gather_many(inp_a)
                self.assertEqual(sim_mesh.ag_async_calls, 1)
                self.assertEqual(sim_mesh.ag_leased_calls, 0)
                self.assertFalse(
                    slab_base <= out_off.data_ptr() < slab_base + usable
                )

            # 5b) Enabled inside activate() scopes: leases retire on activate() exit
            # and cross-stream reuse waits on retired span events; overflow inside a single
            # scope (>4 x 512 KiB in 2 MiB AG ring) falls back to private storage without
            # detaching/corrupting earlier live raw views (P0-9)!
            with mock.patch.dict(os.environ, {"SPARK_V070_COPY_ELISION": "1"}):
                with sp_mod.activate(sp_rows):
                    live_views: list[_FakeTensor] = []
                    for step in range(4):
                        in_step = fake_torch.empty((32, 64), dtype=_FAKE_UINT8, device=dev)
                        in_step.fill_byte_(0x30 + step)
                        (v_step,) = sp_rows.gather_many(in_step)
                        self.assertTrue(
                            slab_base <= v_step.data_ptr() < slab_base + sim_mesh._ag_end
                        )
                        live_views.append(v_step)
                    # 5th gather_many while all 4 spans are still live inside activate():
                    # must NOT overwrite any of live_views[0..3]; returns private storage!
                    in_wrap = fake_torch.empty((32, 64), dtype=_FAKE_UINT8, device=dev)
                    in_wrap.fill_byte_(0x99)
                    (v_wrap,) = sp_rows.gather_many(in_wrap)
                    self.assertFalse(
                        slab_base <= v_wrap.data_ptr() < slab_base + usable
                    )
                    for step, lv in enumerate(live_views):
                        self.assertEqual(
                            lv[:32].raw_bytes(), bytes([0x30 + step]) * (32 * 64)
                        )
                # Exiting activate() retired all 4 AG leases!
                self.assertEqual(len(sp_mod._ACTIVE_SP_AG_LEASES), 0)

                # Next activate() on a new stream reuses the slab and fences against retired events!
                fake_torch._state["stream"] = _FakeStream(0x3333, dev)
                with sp_mod.activate(sp_rows):
                    (out_next,) = sp_rows.gather_many(inp_a)
                    self.assertTrue(
                        slab_base <= out_next.data_ptr() < slab_base + sim_mesh._ag_end
                    )
                self.assertGreaterEqual(len(fake_torch._state["stream"].waited_events), 1)

                # 5c) P0-8: _project_exchange inside activate(), unreduced_parts(parts) AFTER activate() exit!
                def _proj_single(start: int, stop: int, dst: _FakeTensor) -> None:
                    _ = (start, stop)
                    dst.fill_byte_(0x44)

                with sp_mod.activate(sp_rows):
                    parts_1 = sp_rows.project_reduce_scatter(
                        _proj_single, (64,), _FAKE_BFLOAT16, dev, slices=1
                    )
                self.assertEqual(sim_mesh.exchange_into_fast_calls, 1)
                # Pending general lease survived normal activate() exit for post-activate claim!
                self.assertIsNotNone(sp_mod._PENDING_GENERAL_LEASE)
                gen_l1 = sp_mod._PENDING_GENERAL_LEASE
                self.assertEqual(gen_l1.detached_calls, 0)
                rop_1 = sp_mod.unreduced_parts(parts_1)
                self.assertIs(rop_1.lease, gen_l1)
                self.assertTrue(gen_l1.claimed)
                self.assertIsNone(sp_mod._PENDING_GENERAL_LEASE)
                self.assertEqual(parts_1[0].raw_bytes(), b"\x44" * parts_1[0].nbytes())
                self.assertEqual(parts_1[1].raw_bytes(), b"\x77" * parts_1[1].nbytes())

                # 5d) Multi-slice _project_exchange (slices=2) detaches claimed gen_l1 safely before reusing slab!
                def _proj_sliced(start: int, stop: int, dst: _FakeTensor) -> None:
                    val = 0x51 if start < 32 else 0x52
                    _ = stop
                    dst.fill_byte_(val)

                with sp_mod.activate(sp_rows):
                    parts_2 = sp_rows.project_reduce_scatter(
                        _proj_sliced, (64,), _FAKE_BFLOAT16, dev, slices=2
                    )
                    rop_2 = sp_mod.unreduced_parts(parts_2)
                self.assertEqual(gen_l1.detached_calls, 1)
                assert gen_l1.detached_tensor is not None
                self.assertEqual(
                    gen_l1.detached_tensor[0].raw_bytes(),
                    b"\x44" * parts_1[0].nbytes(),
                )
                self.assertEqual(len(sim_mesh.exchange_async_strided_calls), 2)
                self.assertIsNotNone(rop_2.lease)
                self.assertTrue(rop_2.lease.claimed)
                self.assertEqual(rop_2.lease.detached_calls, 0)
                self.assertEqual(parts_2[0].raw_bytes(), b"\x51" * parts_2[0].nbytes())
                self.assertEqual(parts_2[1].raw_bytes(), b"\x88" * parts_2[1].nbytes())
        finally:
            for k, val in saved_mods.items():
                if val is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = val

    # ------------------------------------------------------------------
    # 6. Wave 2: SPARK_V070_INDEX_STRIP 0-ULP Equivalence & Scratch Savings
    # ------------------------------------------------------------------
    def test_index_strip_0ulp_equivalence_last_block_boost_and_scratch_savings(self) -> None:
        idx_src = (V070_UPSTREAM_DIR / "indexer.py").read_text(encoding="utf-8")
        idx_tree = ast.parse(idx_src)
        self.assertIn("def indexer_score_blockmax_strip_v41(", idx_src)
        self.assertIn("def indexer_strip_select_v41(", idx_src)
        self.assertIn("def indexer_topk_merge_v41(", idx_src)
        self.assertIn("tl_store_and_bmax_u16", idx_src)

        # 6a) Verify bit-exact 0-ULP match across L2/8/14 (group=1) and L20 (group=8)
        # across 4 strips (width = 131,072 = 4 * 32,768) including strip-boundary extents,
        # score ties, and negative scores at the true global last block vs intermediate strip ends!
        rng = random.Random(20260700)
        width = 131072
        # Include exact ties, negative BF16 values (0xBF80 = -1.0, 0xC200 = -32.0), and positives
        palette = [
            0x0000,
            0x3F80,
            0x4000,
            0x4040,
            0x4120,
            0xBF80,
            0xC000,
            0xC200,
            0x3E80,
            0x4248,
        ]
        scores = [
            palette[i % len(palette)] if (i % 7 == 0) else rng.choice([0xBF80, 0xC100, rng.randint(0x3800, 0x4400)])
            for i in range(width)
        ]
        # Force strongly negative BF16 scores (-64.0 = 0xC280) around strip boundaries
        # (32760..32775, 65528..65543) AND around extent=65540 so any false 0xFF80 boost
        # on an intermediate strip end or missing 0xFF80 boost on global last_blk fails immediately!
        for boundary_center in (32767, 65535, 65539, 98304):
            for p in range(max(0, boundary_center - 16), min(width, boundary_center + 16)):
                scores[p] = 0xC280  # -64.0 in BF16 (ordered key < positive scores unless boosted!)

        for extent in (1, 7, 8, 31, 32, 513, 32767, 32768, 32769, 65536, 65540, 98305, 131072):
            ref_dense, _, _ = _sim_indexer_monolithic_blockmax(
                scores, extent, width=width, topk=512, candidate_blocks=False
            )
            got_dense, _, _ = _sim_indexer_v070_strip(
                scores, extent, width=width, strip_width=32768, topk=512, candidate_blocks=False
            )
            self.assertEqual(
                got_dense, ref_dense, f"L2/8/14 dense strip mismatch at extent={extent}"
            )

            ref_cand_out, ref_cblks, ref_clen = _sim_indexer_monolithic_blockmax(
                scores, extent, width=width, topk=512, candidate_blocks=True
            )
            got_cand_out, got_cblks, got_clen = _sim_indexer_v070_strip(
                scores, extent, width=width, strip_width=32768, topk=512, candidate_blocks=True
            )
            self.assertEqual(
                got_cblks, ref_cblks, f"L20 candidate_out blocks mismatch at extent={extent}"
            )
            self.assertEqual(
                got_clen, ref_clen, f"L20 candidate_out_lengths mismatch at extent={extent}"
            )
            self.assertEqual(
                got_cand_out, ref_cand_out, f"L20 final top-512 out mismatch at extent={extent}"
            )
            # Explicitly confirm global last_blk IS in candidate_out at extent=65540 while
            # intermediate strip-0 end block (32767 // 8 = 4095, all -64.0) was NOT boosted!
            if extent == 65540:
                assert got_cblks is not None
                self.assertIn((65540 - 1) // 8, got_cblks)
                self.assertNotIn(32767 // 8, got_cblks)

        # 6b) AST-extract IndexerV41Plan.scratch_specs & peak_scratch_specs and verify >245 MiB/rank savings at 524K
        plan_cls_node = next(
            node
            for node in idx_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "IndexerV41Plan"
        )
        methods = [
            node
            for node in plan_cls_node.body
            if isinstance(node, ast.FunctionDef)
            and node.name in ("_should_use_blockmax", "scratch_specs", "peak_scratch_specs")
        ]
        cls_shell = ast.ClassDef(
            name="PlanShell",
            bases=[],
            keywords=[],
            body=methods,
            decorator_list=[],
            type_params=[],
        )
        mod_ast = ast.Module(body=[cls_shell], type_ignores=[])
        ast.fix_missing_locations(mod_ast)
        fake_torch = _make_fake_torch()
        ns: dict[str, object] = {
            "torch": fake_torch,
            "_V070_STRIP_WIDTH": 32768,
            "_BLOCKMAX_BLOCK": 32,
            "_BLOCKMAX_MIN_ROWS": 97,
            "_BLOCKMAX_DECODE_MIN_ROWS": 6,
            "_BLOCKMAX_DECODE_MIN_CELLS": 4_194_304,
            "_DECODE_SCORE_MAX_ROWS": 96,
            "CANDIDATE_BLOCKS": 2048,
            "CANDIDATE_BLOCK": 8,
        }
        exec(compile(mod_ast, str(V070_UPSTREAM_DIR / "indexer.py"), "exec"), ns)
        PlanShell = ns["PlanShell"]

        def _spec_bytes(specs) -> int:
            return sum(_prod(shape) * dt.itemsize for shape, dt in specs)

        class _StubTopK:
            def __init__(self, scratch_b: int = 256 * 1024) -> None:
                self._b = scratch_b

            def scratch_specs(self, rows: int):
                _ = rows
                return (((self._b,), _FAKE_UINT8),)

        for is_l20 in (False, True):
            bm_topk = 2048 if is_l20 else 512
            p_mono = PlanShell()
            p_mono.width = 524288
            p_mono.topk = 512
            p_mono._blockmax = True
            p_mono._index_strip = False
            p_mono._bm_topk = bm_topk
            p_mono._bm_select = _StubTopK()
            p_mono.select = _StubTopK()
            p_mono.select_blocks = _StubTopK() if is_l20 else None
            p_mono._fast_prefill_score = None

            p_strip = PlanShell()
            p_strip.width = 524288
            p_strip.topk = 512
            p_strip._blockmax = True
            p_strip._index_strip = True
            p_strip._num_strips = 16
            p_strip._strip_sub_rows = 64 if is_l20 else 128
            p_strip._bm_topk = bm_topk
            p_strip._strip_merge_levels = [(None, 16, 4), (None, 4, 1)]
            p_strip.select_blocks = _StubTopK() if is_l20 else None
            p_strip._strip_cand_select = _StubTopK() if is_l20 else None
            p_strip.select = _StubTopK()
            p_strip._fast_prefill_score = None

            mono_peak = max(_spec_bytes(sp) for sp in p_mono.peak_scratch_specs(256))
            strip_peak = max(_spec_bytes(sp) for sp in p_strip.peak_scratch_specs(256))
            saved_mib = (mono_peak - strip_peak) / (1024.0 * 1024.0)
            self.assertGreater(mono_peak, 260 * 1024 * 1024)
            self.assertLess(strip_peak, 23 * 1024 * 1024)
            self.assertGreater(saved_mib, 245.0)

    # ------------------------------------------------------------------
    # 7. Wave 2: SPARK_V070_FC2_STRIP Geometry, Banded Direct & Cold M16
    # ------------------------------------------------------------------
    def test_fc2_strip_geometry_banded_direct_cold_m16_and_tp_negotiation(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm
        from spark_ds41_trellismx import p8_direct_roce as p8r

        # 7a) Adaptive 512-col (M<=2560) / 1024-col (M>2560) geometry & -390 MiB/rank UMA savings
        for m_small in (256, 1024, 2560):
            tps, cols, n_strips, bps, nbytes = hm.compute_fc2_strip_geometry(m_small)
            self.assertEqual((tps, cols, n_strips, bps), (4, 512, 10, 1))
            self.assertEqual(nbytes, 8320 * 6 * 1024 * 2)  # 97.50 MiB
        for m_large in (2561, 4096, 8320):
            tps, cols, n_strips, bps, nbytes = hm.compute_fc2_strip_geometry(m_large)
            self.assertEqual((tps, cols, n_strips, bps), (8, 1024, 5, 2))
            self.assertEqual(nbytes, 8320 * 6 * 1024 * 2)  # 97.50 MiB
            full_route_bytes = 8320 * 6 * 5120 * 2  # 487.50 MiB
            self.assertEqual((full_route_bytes - nbytes) // (1024 * 1024), 390)

        # 7b) Verify CUDA source invariants for p8_banded_direct_impl & launch_banded_direct
        cu_src = p8r.render_p8_roce_cuda_source(
            topk=6, hidden=5120, experts=384, intermediate=512
        )
        for dt in ("fp32", "fp16"):
            for sh in (0, 1, 2):
                self.assertIn(f"p8_banded_direct_{dt}_sh{sh}", cu_src)
        # USE_PDL_WAIT must remain false on BOTH banded kernels; shared_ptr load stays after griddepcontrol.wait
        pdl_wait_pos = cu_src.index("griddepcontrol.wait;")
        sh_load_pos = cu_src.index("p8_ld_global_bf16x4_to_f32x4(sh_ptr")
        self.assertLess(pdl_wait_pos, sh_load_pos)
        direct_body = cu_src[
            cu_src.index("void p8_banded_direct_impl(") : cu_src.index("#define DEFINE_P8_BANDED_DIRECT_ENTRY")
        ]
        self.assertIn("SHARED_MODE, false>", direct_body)
        self.assertNotIn("SHARED_MODE, true>", direct_body)

        mod = object.__new__(p8r._CompiledP8RoceModule)
        launched: list[tuple[str, int, bool]] = []
        mod._launch = lambda fn, gx, args, st, use_pdl: launched.append(  # type: ignore[method-assign]
            (fn, gx, use_pdl)
        )
        ptr_ok = types.SimpleNamespace(data_ptr=lambda: 0x8000)
        mod.launch_banded_direct(
            route_output=ptr_ok,
            fp16_routes=True,
            weights=ptr_ok,
            topk_ids=ptr_ok,
            scale_component_packed=ptr_ok,
            shared=ptr_ok,
            shared_mode=2,
            send_buf=ptr_ok,
            recv_self_buf=ptr_ok,
            num_tokens_m=4095,
            self_rank=0,
            world_size=2,
            local_rows=2048,
            ab_remap=1024,
            col_block_start=4,
            num_col_blocks=1,
            stream_ptr=0,
            route_row_stride_elems=1024,
            route_col_offset_elems=512,
        )
        self.assertEqual(launched, [("p8_banded_direct_fp16_sh2", 4096, False)])

        # 7c) Verify 0-ULP equivalence of p8_banded_direct AB_FFN row remapping + strip sub-band offset
        # against full [M, topk, 5120] route_output + owner-by-owner combine across odd M=13, world=2!
        world, self_rank, num_tokens_m, local_rows, qa = 2, 0, 13, 7, 3
        qb = local_rows - qa  # 4
        ma = world * qa  # 6
        full_routes = [
            [(tok * 100 + col_blk) for col_blk in range(10)]
            for tok in range(world * local_rows)
        ]
        # Strip width = 2 bands (1024 cols): 5 strips x 2 wire bands
        for strip_idx in range(5):
            strip_routes = [
                [full_routes[tok][strip_idx * 2 + sub] for sub in range(2)]
                for tok in range(world * local_rows)
            ]
            for sub_b in range(2):
                wire_b = strip_idx * 2 + sub_b
                # Reference: sp_prefill._combine_owner reading full_routes[:, wire_b]
                ref_send = [[0] for _ in range(world)]
                ref_self = [0] * local_rows
                for owner in range(world):
                    dst = ref_self if owner == self_rank else ([0] * local_rows)
                    orig_a = owner * local_rows
                    real_a = max(0, min(orig_a + qa, num_tokens_m) - orig_a)
                    for i in range(real_a):
                        dst[i] = full_routes[owner * qa + i][wire_b]
                    orig_b = owner * local_rows + qa
                    real_b = max(0, min(orig_b + qb, num_tokens_m) - orig_b)
                    for i in range(real_b):
                        dst[qa + i] = full_routes[ma + owner * qb + i][wire_b]
                    if owner != self_rank:
                        ref_send[owner] = dst

                # Kernel: p8_banded_direct_impl reading strip_routes[:, sub_b]
                got_send = [[0] * local_rows for _ in range(world)]
                got_self = [0] * local_rows
                for padded_row in range(world * local_rows):
                    owner = padded_row // local_rows
                    local_r = padded_row - owner * local_rows
                    orig_pos = owner * local_rows + local_r
                    dst_arr = got_self if owner == self_rank else got_send[owner]
                    if orig_pos >= num_tokens_m:
                        dst_arr[local_r] = 0
                    else:
                        token_id = (
                            (owner * qa + local_r)
                            if local_r < qa
                            else (ma + owner * qb + (local_r - qa))
                        )
                        dst_arr[local_r] = strip_routes[token_id][sub_b]
                self.assertEqual(got_self, ref_self)
                self.assertEqual(got_send[1], ref_send[1])

        # 7d) Verify grouped_fc2_grid376.py AST contains Cold M16 strip kernel & generalized coupled launch_strip
        fc2_src = (V070_UPSTREAM_DIR / "grouped_fc2_grid376.py").read_text(encoding="utf-8")
        fc2_tree = ast.parse(fc2_src)
        cold_cls = next(
            n
            for n in ast.walk(fc2_tree)
            if isinstance(n, ast.ClassDef) and n.name == "_P8ColdM16FromM64FC2Kernel"
        )
        cold_methods = {n.name for n in cold_cls.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("launch_strip", cold_methods)
        self.assertIn("kernel_strip", cold_methods)
        self.assertIn("tiles_per_strip", fc2_src)
        self.assertIn("tile_begin >> Int32(2)", fc2_src)

        # 7e) Verify _negotiate_tp_collective_caps enables standalone SPARK_V070_FC2_STRIP=1 (with BANDED_SP=0)
        # AND aborts on asymmetric SPARK_V070_FC2_STRIP env across TP ranks!
        fake_runtime = types.SimpleNamespace(
            run_routed_fc1_fc2=lambda *a, **k: None,
            full_coupled=True,
            deterministic_output=True,
            experts=384,
            intermediate=512,
        )
        fake_runner = types.SimpleNamespace(
            layer_idx=3,
            tp_rank=0,
            world_size=2,
            _tp_collective_plan=None,
            _negotiated_roce_mod=None,
            _negotiated_roce_spec=None,
            _negotiated_banded_mod=None,
        )
        fake_sp_mod = types.SimpleNamespace(
            _tp_direct_mesh=lambda: types.SimpleNamespace(
                failed=False,
                max_banded_arena_bytes=109051904,
            )
        )
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SPARK_V070_FC2_STRIP": "1",
                    "SPARK_TRELLISMX_BANDED_SP": "0",
                    "SPARK_TRELLISMX_DIRECT_ROCE": "0",
                },
            ),
            mock.patch.dict(
                sys.modules,
                {
                    "spark_ds41": types.ModuleType("spark_ds41"),
                    "spark_ds41.model": types.SimpleNamespace(sp_prefill=fake_sp_mod),
                    "spark_ds41.model.sp_prefill": fake_sp_mod,
                },
            ),
            mock.patch(
                "spark_ds41_trellismx.p8_direct_roce.get_p8_roce_module",
                return_value=object(),
            ),
        ):
            # Unanimous ranks (both compile M64 arm from min_m=256) -> fc2_strip_enabled=True, fc2_strip_min_m=256!
            with (
                mock.patch.object(
                    hm, "_probe_p8_fc2_strip_arm_min_m", return_value=256
                ),
                mock.patch.object(
                    hm,
                    "_gather_tp_collective_vectors",
                    side_effect=lambda vec, ws: [list(vec), list(vec)],
                ),
            ):
                plan_ok = hm.TrellisMXTileLangHybridExperts._negotiate_tp_collective_caps(
                    fake_runner,
                    device=_FakeDevice("cuda", 0),
                    topk=6,
                    hidden=5120,
                    runtime=fake_runtime,
                )
                self.assertTrue(plan_ok.negotiated)
                self.assertTrue(plan_ok.banded_sp_enabled)
                self.assertTrue(plan_ok.fc2_strip_enabled)
                self.assertEqual(plan_ok.fc2_strip_min_m, 256)

            # Asymmetric env (rank 0 has FC2_STRIP=1 -> env_mask|=4, rank 1 has FC2_STRIP=0 -> env_mask&=~4) -> RuntimeError!
            def _asymmetric_gather(vec, ws):
                _ = ws
                peer = list(vec)
                peer[5] = int(peer[5]) & ~4
                peer[7] = 0
                return [list(vec), peer]

            with mock.patch.object(
                hm, "_gather_tp_collective_vectors", side_effect=_asymmetric_gather
            ):
                with self.assertRaisesRegex(RuntimeError, "SPARK_V070_FC2_STRIP"):
                    hm.TrellisMXTileLangHybridExperts._negotiate_tp_collective_caps(
                        fake_runner,
                        device=_FakeDevice("cuda", 0),
                        topk=6,
                        hidden=5120,
                        runtime=fake_runtime,
                    )

    # ------------------------------------------------------------------
    # 8. Wave 2: SPARK_V070_WQA_MESH Byte Addressing & Fallback Guards
    # ------------------------------------------------------------------
    def test_wqa_mesh_roce_addressing_and_fallback_guards(self) -> None:
        wqa_src = (V070_UPSTREAM_DIR / "fused_wqa_wkv.py").read_text(encoding="utf-8")
        ast.parse(wqa_src)
        self.assertIn("def _build_attention_front_roce_ag_kernel(", wqa_src)
        self.assertIn("roce_wait_peers_anygrid", wqa_src)
        self.assertIn("tl_wqa_load_bf16x8", wqa_src)
        self.assertIn("roce_tail_anygrid", wqa_src)
        self.assertIn("def _project_local_roce(", wqa_src)
        self.assertIn("def _can_use_wqa_mesh_roce(", wqa_src)

        # Simulate tl_wqa_load_bf16x8 across TP=2 (part_n=896) and TP=4 (part_n=448)
        for world, part_n in ((2, 896), (4, 448)):
            num_slots = 2
            m_rows = 5
            slot_bytes = 65536
            send_off = 4096
            recv_off = send_off + num_slots * slot_bytes
            region_size = recv_off + world * num_slots * slot_bytes

            # True [M, 1792] logical BF16 matrix (each element encoded as unique uint16)
            expected_full = [
                [((tok * 2048 + col) & 0xFFFF) for col in range(world * part_n)]
                for tok in range(m_rows)
            ]

            for seq in (0, 1, 2, 3):
                slot = seq & 1
                send_slot_off = send_off + slot * slot_bytes
                # Populate each rank's SparkNet region after Stage-A RDMA write completion
                rank_regions = [bytearray(region_size) for _ in range(world)]
                for src_rank in range(world):
                    shard_bytes = bytearray()
                    for tok in range(m_rows):
                        for l_col in range(part_n):
                            val = expected_full[tok][src_rank * part_n + l_col]
                            shard_bytes.extend(struct.pack("<H", val))
                    # Self writes to its own send[slot]
                    rank_regions[src_rank][
                        send_slot_off : send_slot_off + len(shard_bytes)
                    ] = shard_bytes
                    # RDMA writes src_rank's shard to every peer's recv[src_rank * num_slots + slot]
                    for dst_rank in range(world):
                        if dst_rank != src_rank:
                            peer_off = (
                                recv_off + (src_rank * num_slots + slot) * slot_bytes
                            )
                            rank_regions[dst_rank][
                                peer_off : peer_off + len(shard_bytes)
                            ] = shard_bytes

                # Reconstruct [M, 1792] on EVERY rank via exact tl_wqa_load_bf16x8 address formula
                for self_rank in range(world):
                    reg = rank_regions[self_rank]
                    reconstructed = [[0] * (world * part_n) for _ in range(m_rows)]
                    for tok in range(m_rows):
                        for logical_col in range(0, world * part_n, 8):
                            owner = logical_col // part_n
                            local_col = logical_col - owner * part_n
                            elem_off = (tok * part_n + local_col) * 2
                            if owner == self_rank:
                                addr = send_slot_off + elem_off
                            else:
                                addr = (
                                    recv_off
                                    + (owner * num_slots + slot) * slot_bytes
                                    + elem_off
                                )
                            vec8 = struct.unpack("<8H", reg[addr : addr + 16])
                            reconstructed[tok][logical_col : logical_col + 8] = list(vec8)
                    self.assertEqual(reconstructed, expected_full)

    # ------------------------------------------------------------------
    # 9. MANIFEST.kernels.json Provenance & Dockerfile.v070 Contract
    # ------------------------------------------------------------------
    def test_manifest_kernels_provenance_and_dockerfile_contract(self) -> None:
        manifest_path = V070_UPSTREAM_DIR / "MANIFEST.kernels.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("version"), "v0.7.0")
        self.assertEqual(manifest.get("track"), "kernels")
        files = manifest.get("files") or []
        self.assertEqual(len(files), 4)

        seen_sources: set[str] = set()
        seen_dests: set[str] = set()
        expected_sources = {
            "patches/v070_upstream/grouped_fc2_grid376.py",
            "patches/v070_upstream/p8_decode_prologue.py",
            "patches/v070_upstream/indexer.py",
            "patches/v070_upstream/fused_wqa_wkv.py",
        }
        for entry in files:
            rel_src = entry["source"]
            dest = entry["container_dest"]
            base_sha = entry["base_v062_sha256"]
            flags = entry["feature_flags"]
            self.assertNotIn(rel_src, seen_sources)
            self.assertNotIn(dest, seen_dests)
            seen_sources.add(rel_src)
            seen_dests.add(dest)

            src_file = ROOT / rel_src
            self.assertTrue(src_file.is_file(), f"missing {src_file}")
            raw = src_file.read_bytes()
            ast.parse(raw.decode("utf-8"), filename=str(src_file))
            new_sha = hashlib.sha256(raw).hexdigest()
            self.assertEqual(len(base_sha), 64)
            int(base_sha, 16)  # valid hex
            self.assertNotEqual(base_sha, new_sha)
            self.assertTrue(dest.startswith("/usr/local/lib/python3.12/dist-packages/"))
            self.assertTrue(flags and all(f.startswith("SPARK_V070_") for f in flags))

        self.assertEqual(seen_sources, expected_sources)

    # ------------------------------------------------------------------
    # 10. Astra #433 [R] Regression: P0-1 FC2_STRIP Asymmetric Compile Failure
    # ------------------------------------------------------------------
    def test_p0_1_fc2_strip_asymmetric_compile_disables_unanimously_and_runtime_aborts(
        self,
    ) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm

        def _make_runtime(*, fail_on_m: int | None = None):
            def _compile(spec, materialized, *, small_m, expected_m):
                _ = (spec, materialized)
                if fail_on_m is not None and int(expected_m) >= fail_on_m:
                    raise RuntimeError(f"injected _compile failure at m={expected_m}")
                return types.SimpleNamespace(
                    tile_m=16 if small_m else 64,
                    fp16_route_output=not small_m,
                    kernel=types.SimpleNamespace(
                        materialized_phase2_kernel=types.SimpleNamespace(
                            launch_strip=lambda *a, **k: None
                        )
                    ),
                )

            return types.SimpleNamespace(
                run_routed_fc1_fc2=lambda *a, **k: None,
                full_coupled=True,
                deterministic_output=True,
                experts=384,
                intermediate=512,
                launch_spec=lambda cfg=None: "spec_m64",
                _compile=_compile,
                _arm_capabilities=lambda *, small_m, materialized, tile_m: (
                    small_m,
                    materialized,
                    bool(materialized and not small_m and tile_m == 64),
                ),
            )

        fake_internals = (
            object(),  # cutlass
            lambda spec, tok: types.SimpleNamespace(
                region=lambda r: types.SimpleNamespace(offset=4096)
            ),
            lambda spec, tok: (tok >= 256, tok < 256),  # select_arm: M64 for tok >= 256
            None,
            "INTERMEDIATE",
            "ROUTE_OUTPUT",
            None,
            None,
            None,
            None,
            None,
        )
        fake_sp_mod = types.SimpleNamespace(
            _tp_direct_mesh=lambda: types.SimpleNamespace(
                failed=False, max_banded_arena_bytes=109051904
            )
        )
        rt_rank0 = _make_runtime(fail_on_m=None)
        rt_rank1 = _make_runtime(fail_on_m=2561)  # fails on 5x1024-col regime!

        with (
            mock.patch.object(hm, "_import_b12x_p8_internals", return_value=fake_internals),
            mock.patch.dict(
                os.environ,
                {
                    "SPARK_V070_FC2_STRIP": "1",
                    "SPARK_TRELLISMX_BANDED_SP": "0",
                    "SPARK_TRELLISMX_DIRECT_ROCE": "0",
                },
            ),
            mock.patch.dict(
                sys.modules,
                {
                    "spark_ds41": types.ModuleType("spark_ds41"),
                    "spark_ds41.model": types.SimpleNamespace(sp_prefill=fake_sp_mod),
                    "spark_ds41.model.sp_prefill": fake_sp_mod,
                },
            ),
            mock.patch(
                "spark_ds41_trellismx.p8_direct_roce.get_p8_roce_module",
                return_value=object(),
            ),
        ):
            self.assertEqual(hm._probe_p8_fc2_strip_arm_min_m(rt_rank0), 256)
            self.assertEqual(hm._probe_p8_fc2_strip_arm_min_m(rt_rank1), 0)

            # Simulate 2-rank all_gather_object where Rank 0 probe succeeded (256) and Rank 1 failed (0)
            vecs: list[list[int]] = []
            for r_idx, rt in enumerate((rt_rank0, rt_rank1)):
                min_m = hm._probe_p8_fc2_strip_arm_min_m(rt)
                vecs.append([0, 1, 109051904, 1 << 10, 0, 4, 0, int(min_m > 0), min_m])

            plans = []
            for r_idx, rt in enumerate((rt_rank0, rt_rank1)):
                runner = types.SimpleNamespace(
                    layer_idx=3,
                    tp_rank=r_idx,
                    world_size=2,
                    _launch_config=None,
                    _tp_collective_plan=None,
                    _negotiated_roce_mod=None,
                    _negotiated_roce_spec=None,
                    _negotiated_banded_mod=None,
                )
                with mock.patch.object(
                    hm, "_gather_tp_collective_vectors", return_value=vecs
                ):
                    p = hm.TrellisMXTileLangHybridExperts._negotiate_tp_collective_caps(
                        runner,
                        device=_FakeDevice("cuda", r_idx),
                        topk=6,
                        hidden=5120,
                        runtime=rt,
                    )
                    plans.append(p.fc2_strip_enabled)
            # BOTH ranks unanimously disable FC2_STRIP ([False, False], never [True, False]!)
            self.assertEqual(plans, [False, False])

            # Post-negotiation compile failure MUST raise RuntimeError (fail-closed)
            with self.assertRaisesRegex(
                RuntimeError, "Fatal post-negotiation FC2_STRIP"
            ):
                hm._verify_p8_fc2_strip_arm_or_raise(
                    rt_rank1, 4096, None, layer_idx=3, tp_rank=1
                )

    # ------------------------------------------------------------------
    # 11. Astra #433 [S] Regression: P0-2 WQA_MESH Negotiation & No-JIT Guards
    # ------------------------------------------------------------------
    def test_p0_2_wqa_mesh_tp_negotiation_no_runtime_jit_and_handle_mismatch_abort(
        self,
    ) -> None:
        wqa_path = V070_UPSTREAM_DIR / "fused_wqa_wkv.py"
        src = wqa_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(wqa_path))

        # Extract _NegotiatedWqaMeshPlan, _get_front_roce_ag_kernel, and DeepseekV4Attention WQA methods
        top_nodes = [
            n
            for n in tree.body
            if (isinstance(n, ast.ClassDef) and n.name == "_NegotiatedWqaMeshPlan")
            or (
                isinstance(n, ast.FunctionDef)
                and n.name in ("_v070_wqa_mesh_enabled", "_get_front_roce_ag_kernel")
            )
        ]
        attn_cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4Attention"
        )
        attn_methods = [
            n
            for n in attn_cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("_can_use_wqa_mesh_roce", "_prepare_verified_wqa_mesh_roce")
        ]
        shell_cls = ast.ClassDef(
            name="AttnShell",
            bases=[],
            keywords=[],
            body=attn_methods,
            decorator_list=[],
            type_params=[],
        )
        mod_ast = ast.Module(body=[*top_nodes, shell_cls], type_ignores=[])
        ast.fix_missing_locations(mod_ast)

        from dataclasses import dataclass as _dc

        fake_torch = _make_fake_torch()
        ns: dict[str, object] = {
            "os": os,
            "dataclass": _dc,
            "torch": fake_torch,
            "_FRONT_ROCE_AG_CACHE": {},
            "_build_attention_front_roce_ag_kernel": lambda *a, **k: "compiled_front_kern",
            "is_breakable_cudagraph_enabled": lambda: False,
        }
        exec(compile(mod_ast, str(wqa_path), "exec"), ns)
        PlanCls = ns["_NegotiatedWqaMeshPlan"]
        get_front = ns["_get_front_roce_ag_kernel"]
        AttnShell = ns["AttnShell"]

        # 1) Runtime cache miss with allow_compile=False MUST raise RuntimeError (no runtime JIT!)
        with self.assertRaisesRegex(RuntimeError, "JIT forbidden"):
            get_front(1e-6, 64, "int32", 896, "spec_v1", allow_compile=False)

        # Precompile Stage-B into cache
        self.assertEqual(
            get_front(1e-6, 64, "int32", 896, "spec_ok", allow_compile=True),
            "compiled_front_kern",
        )

        # 2) _can_use_wqa_mesh_roce depends strictly on negotiated plan + TP-invariant step geometry
        attn = AttnShell()
        attn.layer_id = 5
        attn._dsv41_lora_active = False
        attn._lora_adapted = False
        attn.q_norm = types.SimpleNamespace(variance_epsilon=1e-6)
        attn.swa_cache_layer = types.SimpleNamespace(
            block_size=64,
            kv_cache=fake_torch.empty((4, 64), dtype=_FAKE_UINT8, device=_FakeDevice("cuda", 0)),
        )
        stage_a_calls: list[bool] = []
        attn.fused_wqa_wkv = types.SimpleNamespace(
            part_output_size=896,
            _roce_shard_decode_kernel=lambda h, r, *, allow_compile=False: stage_a_calls.append(
                allow_compile
            ),
        )
        attn._wqa_mesh_plan = PlanCls(
            negotiated=True,
            enabled=True,
            max_rows=128,
            min_slot_bytes=262144,
            part_n=896,
            expected_world=2,
            expected_slots=2,
            expected_lanes=2,
            expected_neighbor_lanes=2,
            expected_flag_stride=64,
            expected_ring4=False,
            expected_single_lane_max_bytes=65536,
            slot_dtypes=("int32",),
        )

        with mock.patch.dict(os.environ, {"SPARK_V070_WQA_MESH": "1"}):
            self.assertFalse(attn._can_use_wqa_mesh_roce(None, None, 8))  # memory profiling
            self.assertFalse(attn._can_use_wqa_mesh_roce({}, None, 129))  # exceeds max_rows=128
            self.assertTrue(attn._can_use_wqa_mesh_roce({}, None, 8))

            # Inject runtime handle mismatch -> MUST raise RuntimeError BEFORE Stage-A producer launch!
            bad_handle = types.SimpleNamespace(slot_bytes=4096)  # < min_slot_bytes=262144
            fake_rd = types.SimpleNamespace(
                prepare_direct_roce=lambda nb: ("comm", bad_handle),
                direct_spec_from_handle=lambda h: "spec_ok",
            )
            fake_hs = fake_torch.empty((8, 5120), dtype=_FAKE_BFLOAT16, device=_FakeDevice("cuda", 0))
            fake_swa = types.SimpleNamespace(
                slot_mapping=types.SimpleNamespace(dtype="torch.int32")
            )
            with mock.patch.dict(
                sys.modules,
                {
                    "spark_ds41": types.ModuleType("spark_ds41"),
                    "spark_ds41.tilelang": types.SimpleNamespace(roce_direct=fake_rd),
                    "spark_ds41.tilelang.roce_direct": fake_rd,
                },
            ):
                with self.assertRaisesRegex(RuntimeError, "handle/spec mismatch"):
                    attn._prepare_verified_wqa_mesh_roce(fake_swa, 8, fake_hs)
                self.assertEqual(stage_a_calls, [])

    # ------------------------------------------------------------------
    # 12. Astra #433 [R] Regression: P0-3 PREFILL_POOL Post-Consumption Timestamp
    # ------------------------------------------------------------------
    def test_p0_3_prefill_pool_post_consumption_timestamp_and_reacquire_guard(
        self,
    ) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm

        fake_torch = _make_fake_torch()
        gpu_clock = {"t": 0}

        class _TimedEvent(_FakeEvent):
            def __init__(self, enable_timing: bool = False) -> None:
                super().__init__(enable_timing=enable_timing)
                self.timestamp: int = -1

            def record(self, stream: object | None = None) -> None:
                super().record(stream)
                self.timestamp = gpu_clock["t"]

        class _TimedStream(_FakeStream):
            def __init__(self, sid: int, dev: _FakeDevice) -> None:
                super().__init__(sid, dev)
                self.waited_timestamps: list[int] = []

            def wait_event(self, ev: object) -> None:
                super().wait_event(ev)
                self.waited_timestamps.append(int(getattr(ev, "timestamp", -1)))

        fake_torch.cuda.Event = _TimedEvent
        dev = _FakeDevice("cuda", 0)
        pool = hm._SharedP8WorkspacePool()

        with (
            mock.patch.object(hm, "torch", fake_torch),
            mock.patch.dict(os.environ, {"SPARK_V070_PREFILL_POOL": "1"}),
        ):
            st_a = _TimedStream(0xA1, dev)
            st_b = _TimedStream(0xB2, dev)

            # Stream A acquires at t=0
            gpu_clock["t"] = 0
            fake_torch._state["stream"] = st_a
            scope_a = pool.begin_prefill_scope(dev)
            buf_a = pool.ensure_bf16_in(dev, 4096, 128, ephemeral=True)
            scope_a.detach_active_context()  # simulates apply() handing off to deferred_combine

            # Attempted reacquisition BEFORE Stream A publishes completion MUST NOT alias buf_a!
            fake_torch._state["stream"] = st_b
            scope_early = pool.begin_prefill_scope(dev)
            buf_early = pool.ensure_bf16_in(dev, 4096, 128, ephemeral=True)
            self.assertNotEqual(buf_early.data_ptr(), buf_a.data_ptr())
            scope_early.release(st_b)

            # Stream A finishes GPU execution + deferred_combine at t=1 and releases scope_a
            gpu_clock["t"] = 1
            scope_a.release(st_a)

            # Now Stream B acquires at t=2 -> reuses buf_a AND waits through timestamp t=1 (not t=0)!
            gpu_clock["t"] = 2
            fake_torch._state["stream"] = st_b
            with pool.prefill_scope(dev):
                buf_b = pool.ensure_bf16_in(dev, 4096, 128, ephemeral=True)
            self.assertEqual(buf_b.data_ptr(), buf_a.data_ptr())
            self.assertIn(1, st_b.waited_timestamps)
            self.assertNotIn(0, st_b.waited_timestamps)

    # ------------------------------------------------------------------
    # 13. Astra #433 [R]+[S] Regression: P0-4 Floor Refusal & P1-7 Direct Per-Rate Pack
    # ------------------------------------------------------------------
    def test_p0_4_and_p1_7_mtp_frm_floor_refusal_and_direct_per_rate_pack(self) -> None:
        from spark_ds41_trellismx import hybrid_moe as hm

        fake_torch = _make_fake_torch()
        dev = _FakeDevice("cuda", 0)
        cuda_allocs: list[int] = []
        orig_empty = fake_torch.empty

        def _tracking_empty(shape, *, dtype=_FAKE_FLOAT32, device=None, **kw):
            t = orig_empty(shape, dtype=dtype, device=device, **kw)
            if t.is_cuda:
                cuda_allocs.append(t.nbytes())
            return t

        fake_torch.empty = _tracking_empty

        with tempfile.TemporaryDirectory() as td:
            # 13a) P0-4 [R]: MemAvailable=1600 MiB, fallback_permitted=False -> MUST raise RuntimeError
            # BEFORE allocating any CUDA tensor!
            st_uniform = Path(td) / "mtp40_uniform.safetensors"
            _write_test_safetensors(
                st_uniform,
                {"w2_trellis": ("U8", [128], b"\x55" * 128)},
            )
            reject_mtp_mod = types.SimpleNamespace(
                maybe_allocate_mtp_w2=lambda lid, name, nb, d: (
                    None,
                    {
                        "status": "rejected_bios_reserve",
                        "fallback_permitted": False,
                        "mem_available_mib": 1600.0,
                    },
                )
            )
            cuda_allocs.clear()
            with (
                mock.patch.object(hm, "torch", fake_torch),
                mock.patch.object(hm, "_resolve_mtp_carveout_module", return_value=reject_mtp_mod),
                mock.patch.dict(os.environ, {"SPARK_V070_MTP_FRM": "1"}),
            ):
                with self.assertRaisesRegex(RuntimeError, "Refusing unsafe UMA fallback"):
                    hm._load_sidecar_direct_p8_source(
                        st_uniform,
                        dev,
                        lambda t, m: types.SimpleNamespace(tensors=t, meta=m),
                        chunk_bytes=32,
                        layer_idx=40,
                    )
            self.assertEqual(cuda_allocs, [])

            # 13b) P1-7 [S]: Per-rate MTP sidecar streams w2_trellis_* to CPU (0 temp CUDA bytes)
            # and packs directly into DISPLAY_FRM carveout with runtime.w2_stream == param ptr!
            st_per_rate = Path(td) / "mtp41_per_rate.safetensors"
            b_k2 = b"\x11" * 32
            b_k3 = b"\x22" * 48
            _write_test_safetensors(
                st_per_rate,
                {
                    "w13_trellis_k2": ("U8", [32], b"\xAA" * 32),
                    "w2_trellis_k2": ("U8", [len(b_k2)], b_k2),
                    "w2_trellis_k3": ("U8", [len(b_k3)], b_k3),
                },
            )
            carveout_raw = bytearray(256)
            carveout_ptr = 0x6000_0000
            carveout_buf = _FakeTensor(
                carveout_raw,
                base_ptr=carveout_ptr,
                byte_offset=0,
                shape=(len(b_k2) + len(b_k3),),
                dtype=_FAKE_UINT8,
                device=dev,
            )
            ok_mtp_mod = types.SimpleNamespace(
                ownership_param_prefix="_trellismx_carveout_w2_stream",
                maybe_allocate_mtp_w2=lambda lid, name, nb, d: (
                    carveout_buf,
                    {"status": "allocated", "data_ptr": carveout_ptr, "nbytes": nb},
                ),
            )
            cuda_allocs.clear()
            with (
                mock.patch.object(hm, "torch", fake_torch),
                mock.patch.object(hm, "_resolve_mtp_carveout_module", return_value=ok_mtp_mod),
                mock.patch.dict(os.environ, {"SPARK_V070_MTP_FRM": "1"}),
            ):
                src_pr, loaded_pr = hm._load_sidecar_direct_p8_source(
                    st_per_rate,
                    dev,
                    lambda t, m: types.SimpleNamespace(_tensors=t, _meta=m),
                    chunk_bytes=32,
                    layer_idx=41,
                )
            # Only w13_trellis_k2 (32 B) was allocated on ordinary CUDA; w2_trellis_k2/k3 stayed on CPU!
            self.assertEqual(cuda_allocs, [32])
            self.assertFalse(loaded_pr["w2_trellis_k2"].is_cuda)
            self.assertFalse(loaded_pr["w2_trellis_k3"].is_cuda)
            self.assertTrue(hasattr(src_pr, "_v070_mtp_per_rate_carveout"))

    # ------------------------------------------------------------------
    # 14. Astra #433 [R]+[S] Regression: P1-1 Zero Undefined Names, P1-2 Odd T, P1-3 Half-B
    # ------------------------------------------------------------------
    def test_p1_1_p1_2_p1_3_zero_undefined_names_odd_t_padding_and_half_b_order(
        self,
    ) -> None:
        import builtins

        # 14a) P1-1 [R]: AST lexical undefined-name gate across ALL 8 kernel Python files!
        builtin_names = set(dir(builtins)) | {
            "__file__",
            "__name__",
            "__package__",
            "__doc__",
            "__spec__",
            "__all__",
            "__annotations__",
        }

        def _collect_defs(node: ast.AST) -> set[str]:
            defs: set[str] = set()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                    defs.add(a.arg)
                if node.args.vararg:
                    defs.add(node.args.vararg.arg)
                if node.args.kwarg:
                    defs.add(node.args.kwarg.arg)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defs.add(child.name)
                    continue
                for sub in ast.walk(child):
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if sub is not child:
                            defs.add(sub.name)
                            continue
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                        defs.add(sub.id)
                    elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                        for alias in sub.names:
                            defs.add(alias.asname or alias.name.split(".")[0])
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        defs.add(sub.name)
                    elif isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                        defs.add(sub.target.id)
            return defs

        target_files = (
            "patches/spark_ds41_trellismx/hybrid_moe.py",
            "patches/spark_ds41_trellismx/p8_direct_roce.py",
            "patches/spark_ds41_trellismx/p8_prepack_input.py",
            "patches/v061_upstream/sp_prefill.py",
            "patches/v070_upstream/grouped_fc2_grid376.py",
            "patches/v070_upstream/p8_decode_prologue.py",
            "patches/v070_upstream/indexer.py",
            "patches/v070_upstream/fused_wqa_wkv.py",
        )
        for rel in target_files:
            fpath = ROOT / rel
            ftree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            undefs: list[tuple[int, str]] = []

            def _walk_scope(node: ast.AST, enclosing: set[str]) -> None:
                my_defs = enclosing | _collect_defs(node)
                for st in getattr(node, "body", []):
                    _check(st, my_defs)

            def _check(n: ast.AST, sdefs: set[str]) -> None:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for d in (
                        *n.args.defaults,
                        *(x for x in n.args.kw_defaults if x is not None),
                        *n.decorator_list,
                    ):
                        _check(d, sdefs)
                    _walk_scope(n, sdefs)
                    return
                if isinstance(n, ast.ClassDef):
                    for b in (*n.bases, *(k.value for k in n.keywords), *n.decorator_list):
                        _check(b, sdefs)
                    cdefs = _collect_defs(n)
                    for st in n.body:
                        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            _check(st, sdefs)
                        else:
                            _check(st, sdefs | cdefs)
                    return
                if isinstance(n, ast.Lambda):
                    ldefs = {
                        a.arg
                        for a in (*n.args.posonlyargs, *n.args.args, *n.args.kwonlyargs)
                    }
                    if n.args.vararg:
                        ldefs.add(n.args.vararg.arg)
                    if n.args.kwarg:
                        ldefs.add(n.args.kwarg.arg)
                    for d in (
                        *n.args.defaults,
                        *(x for x in n.args.kw_defaults if x is not None),
                    ):
                        _check(d, sdefs)
                    _check(n.body, sdefs | ldefs)
                    return
                if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                    cdefs = set(sdefs)
                    for gen in n.generators:
                        _check(gen.iter, cdefs)
                        for sub in ast.walk(gen.target):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                cdefs.add(sub.id)
                        for ifc in gen.ifs:
                            _check(ifc, cdefs)
                    if isinstance(n, ast.DictComp):
                        _check(n.key, cdefs)
                        _check(n.value, cdefs)
                    else:
                        _check(n.elt, cdefs)
                    return
                if isinstance(n, ast.AnnAssign):
                    if n.value is not None:
                        _check(n.value, sdefs)
                    return
                if isinstance(n, ast.arg):
                    return
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                    if n.id not in sdefs and n.id not in builtin_names:
                        undefs.append((n.lineno, n.id))
                    return
                for ch in ast.iter_child_nodes(n):
                    _check(ch, sdefs)

            _walk_scope(ftree, set())
            self.assertEqual(undefs, [], f"Undefined names in {rel}: {undefs}")

        # 14b) P1-2 [R] & P1-3 [S]: Odd T=15, padded M=16 + deferred Half-B shared conversion!
        from spark_ds41_trellismx import hybrid_moe as hm

        fake_torch = _make_fake_torch()
        dev = _FakeDevice("cuda", 0)
        events_order: list[str] = []

        # Create unaligned shared tensor (byte_offset=2 -> data_ptr & 7 != 0) whose Half-B bytes
        # are written ONLY when wait_sh_b() executes!
        raw_sh = bytearray(2 + 16 * 5120 * 2)
        unaligned_shared = _FakeTensor(
            raw_sh,
            base_ptr=0x7000_0000,
            byte_offset=2,
            shape=(16, 5120),
            dtype=_FAKE_BFLOAT16,
            device=dev,
        )
        unaligned_shared.fill_byte_(0x10)  # stale pre-wait Half-B bytes

        def _wait_sh_b() -> None:
            events_order.append("wait_sh_b")
            unaligned_shared[8:16].fill_byte_(0x7F)  # Half-B finishes now!

        direct_launches: list[tuple[int, int, bytes]] = []

        class _FakeBandedMod:
            def launch_banded_direct(self, **kw) -> None:
                sh_t = kw["shared"]
                if not direct_launches:
                    events_order.append("band0_combine")
                    direct_launches.append(
                        (
                            int(kw["num_tokens_m"]),
                            int(sh_t.data_ptr()) & 7,
                            sh_t[8].raw_bytes()[:16],
                        )
                    )

        fake_sp_cur = types.SimpleNamespace(
            num_tokens=15,  # odd T=15 while padded M=16!
            local_rows=8,
            padded_rows=16,
            world_size=2,
            rank=1,
            unreduced=True,
        )
        fake_sp_mod = types.SimpleNamespace(
            current=lambda: fake_sp_cur,
            can_project_exchange_banded_current=lambda b, h, dt: True,
        )
        fake_kernels_mod = types.SimpleNamespace(
            current_ab_ffn_state=lambda: (4, _wait_sh_b)
        )

        runner = object.__new__(hm.TrellisMXTileLangHybridExperts)
        runner.layer_idx = 3
        runner.tp_rank = 1
        runner.world_size = 2
        runner._prepared_max_tokens = 8
        runner._max_scratch_nbytes = 65536
        runner._workspace_pool = hm._SharedP8WorkspacePool()
        runner._expert_budget_ctrl = None
        runner._num_experts = 384
        runner._launch_config = None
        runner.fold_shared = True
        runner.defer_combine = True
        runner.combine_addend = unaligned_shared
        runner.deferred_combine = None
        runner._negotiated_banded_mod = _FakeBandedMod()
        runner._negotiated_roce_mod = None
        runner._negotiated_roce_spec = None
        runner._direct_roce_handle = None
        runner._tp_collective_plan = hm._NegotiatedTPCollectivePlan(
            negotiated=True,
            direct_roce_enabled=False,
            banded_sp_enabled=True,
            max_banded_arena_bytes=109051904,
            candidate_bands=(10,),
            direct_roce_slot_bytes=0,
            fc2_strip_enabled=True,
            fc2_strip_min_m=16,
        )
        runner._runtime = types.SimpleNamespace(
            run_routed_fc1_fc2=lambda *a, **k: None,
            full_coupled=True,
            deterministic_output=True,
            experts=384,
            intermediate=512,
            scale_component_packed=fake_torch.empty((64,), dtype=_FAKE_UINT16, device=dev),
        )

        hs = fake_torch.empty((16, 5120), dtype=_FAKE_BFLOAT16, device=dev)
        tw = fake_torch.empty((16, 6), dtype=_FAKE_FLOAT32, device=dev)
        ti = fake_torch.empty((16, 6), dtype=_FAKE_INT32, device=dev)
        strip_view = fake_torch.empty((16, 6, 1024), dtype=_FAKE_FLOAT16, device=dev)

        fake_linear_mod = types.SimpleNamespace(
            optional_provided_mxfp8=lambda t: types.SimpleNamespace(
                values=fake_torch.empty((16, 5120), dtype=_FAKE_FP8_E4M3, device=dev),
                scales=fake_torch.empty((16, 160), dtype=_FAKE_UINT8, device=dev),
            )
        )
        with (
            mock.patch.object(hm, "torch", fake_torch),
            mock.patch.object(
                hm,
                "_dequant_mxfp8_to_bf16",
                side_effect=lambda v, s, m, h, out_bf16=None: out_bf16 if out_bf16 is not None else hs,
            ),
            mock.patch.object(hm, "_verify_p8_fc2_strip_arm_or_raise", return_value=None),
            mock.patch.object(hm, "_compute_p8_non_route_scratch_nbytes", return_value=16384),
            mock.patch.object(hm, "_build_p8_fc2_strip_views", return_value={}),
            mock.patch.object(
                hm,
                "_launch_p8_fc1_and_make_strip_launcher",
                return_value=(lambda s_idx: events_order.append(f"strip_{s_idx}"), strip_view),
            ),
            mock.patch.dict(
                os.environ,
                {
                    "SPARK_V070_FC2_STRIP": "1",
                    "SPARK_V070_PREFILL_POOL": "1",
                    "SPARK_TRELLISMX_BANDED_SP": "0",
                },
            ),
            mock.patch.dict(
                sys.modules,
                {
                    "spark_ds41": types.SimpleNamespace(
                        model=types.SimpleNamespace(
                            sp_prefill=fake_sp_mod, kernels=fake_kernels_mod
                        ),
                        tilelang=types.SimpleNamespace(linear=fake_linear_mod),
                    ),
                    "spark_ds41.model": types.SimpleNamespace(
                        sp_prefill=fake_sp_mod, kernels=fake_kernels_mod
                    ),
                    "spark_ds41.model.sp_prefill": fake_sp_mod,
                    "spark_ds41.model.kernels": fake_kernels_mod,
                    "spark_ds41.tilelang": types.SimpleNamespace(linear=fake_linear_mod),
                    "spark_ds41.tilelang.linear": fake_linear_mod,
                },
            ),
        ):
            runner.apply(None, hs, topk_weights=tw, topk_ids=ti)
            # Before project_exchange_banded runs wait_sh_b(), Half-B shared MUST NOT have been copied!
            self.assertEqual(events_order, [])
            run_band_cb = runner.deferred_combine._sp_banded_run
            run_band_cb._sp_banded_pre_wait()
            self.assertEqual(events_order, ["strip_0"])
            _wait_sh_b()
            send_b = fake_torch.empty((2, 8, 512), dtype=_FAKE_BFLOAT16, device=dev)
            recv_self_b = fake_torch.empty((8, 512), dtype=_FAKE_BFLOAT16, device=dev)
            for b in range(10):
                run_band_cb._sp_banded_direct(b, send_b, recv_self_b, 1, 2, 8, 4)
            run_band_cb._sp_on_banded_complete(fake_torch.cuda.current_stream(dev))

        # Verify Strip 0 FC2 ran BEFORE wait_sh_b, and band0_combine ran AFTER wait_sh_b
        # reading the post-wait 0x7F Half-B shared values AND passing unpadded num_tokens_m=15!
        self.assertEqual(events_order[:3], ["strip_0", "wait_sh_b", "band0_combine"])
        self.assertEqual(len(direct_launches), 1)
        got_num_tokens, got_align_rem, got_half_b_sample = direct_launches[0]
        self.assertEqual(got_num_tokens, 15)
        self.assertEqual(got_align_rem, 0)
        self.assertEqual(got_half_b_sample, b"\x7F" * 16)

    # ------------------------------------------------------------------
    # 15. Silicon #465 [R] Regression: WQA_MESH Stage-B Declared Pre-Freeze
    # ------------------------------------------------------------------
    def test_wqa_mesh_stage_b_declared_pre_freeze_no_kernel_not_prepared_error(
        self,
    ) -> None:
        wqa_path = V070_UPSTREAM_DIR / "fused_wqa_wkv.py"
        src = wqa_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(wqa_path))

        top_nodes = [
            n
            for n in tree.body
            if (isinstance(n, ast.ClassDef) and n.name == "_NegotiatedWqaMeshPlan")
            or (
                isinstance(n, ast.FunctionDef)
                and n.name
                in (
                    "_v070_wqa_mesh_enabled",
                    "_get_front_roce_ag_jit_fn",
                    "_front_roce_ag_call",
                    "_get_front_roce_ag_kernel",
                )
            )
        ]
        attn_cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4Attention"
        )
        decl_method = next(
            n
            for n in attn_cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "declare_kernels"
        )
        shell_cls = ast.ClassDef(
            name="AttnDeclShell",
            bases=[],
            keywords=[],
            body=[decl_method],
            decorator_list=[],
            type_params=[],
        )
        mod_ast = ast.Module(body=[*top_nodes, shell_cls], type_ignores=[])
        ast.fix_missing_locations(mod_ast)

        # Simulate TileLang's frozen kernel cache: compiling any @tilelang.jit kernel
        # AFTER freeze=True raises KernelNotPreparedError unless pre-compiled during prepare!
        frozen_state = {"frozen": False}
        prepared_cache: dict[tuple, object] = {}
        declared_entries: list[tuple] = []

        class KernelNotPreparedError(RuntimeError):
            pass

        def _fake_tilelang_jit(*, pass_configs=None):
            _ = pass_configs

            def _decorator(fn):
                def _wrapped(*args, **kwargs):
                    key = (fn, args, tuple(sorted(kwargs.items())))
                    if key not in prepared_cache:
                        if frozen_state["frozen"]:
                            raise KernelNotPreparedError(
                                f"TileLang kernel {fn.__name__!r} was not prepared before freeze!"
                            )
                        prepared_cache[key] = ("JITKernel", fn.__name__, args)
                    return prepared_cache[key]

                return _wrapped

            return _decorator

        class _FakePrepare:
            @staticmethod
            def call(fn, *args, **kwargs):
                return (fn, args, kwargs)

            @staticmethod
            def declare(calls_fn, *, warm=None, bind=None):
                declared_entries.append((calls_fn, warm, bind))

            @staticmethod
            def launch(call_tuple):
                fn, args, kwargs = call_tuple
                return fn(*args, **kwargs)

        class _FakePaddedMergedCol:
            pass

        class _FakeTileLangFP8Method:
            pass

        from dataclasses import dataclass as _dc

        @_dc(frozen=True)
        class _FakeDirectSpec:
            world: int = 2
            rank: int = 0
            lanes: int = 2
            neighbor_lanes: int = 2
            slots: int = 2
            flag_stride: int = 64
            ring4: bool = False
            single_lane_max_bytes: int = 65536

        fake_spec = _FakeDirectSpec()
        fake_handle = types.SimpleNamespace(ring4=False, slot_bytes=262144)

        fake_torch = _make_fake_torch()
        front_cache: dict[tuple, object] = {}
        ns: dict[str, object] = {
            "os": os,
            "dataclass": _dc,
            "torch": fake_torch,
            "prepare": _FakePrepare,
            "SLOT_DTYPE": "torch.int32",
            "DECODE_ROWS": 128,
            "_PaddedMergedColumnParallelLinear": _FakePaddedMergedCol,
            "_FRONT_ROCE_AG_CACHE": front_cache,
            "_FRONT_ROCE_AG_JIT_FN": None,
            "_build_attention_front_roce_ag_prim_func": lambda *a, **k: "prim_ir",
            "_gather_wqa_mesh_tp_vectors": lambda vec, ws: [list(vec), list(vec)],
            "logger": types.SimpleNamespace(
                info=lambda *a, **k: None, warning=lambda *a, **k: None
            ),
        }
        exec(compile(mod_ast, str(wqa_path), "exec"), ns)
        AttnDeclShell = ns["AttnDeclShell"]

        fake_tilelang_mod = types.SimpleNamespace(
            jit=_fake_tilelang_jit,
            PassConfigKey=types.SimpleNamespace(TL_DISABLE_WARP_SPECIALIZED="no_ws"),
        )
        fake_gemm_mod = types.SimpleNamespace(
            DECODE_TILE_ROWS=(16, 32),
            fp8_decode_config=lambda n, k, bm, g: {"block_M": bm},
            mxfp8_gemm_decode_roce=_fake_tilelang_jit()(lambda *a, **kw: "stage_a_ir"),
        )
        fake_linear_mod = types.SimpleNamespace(
            _warm_casts=lambda r: None,
            TileLangFP8LinearMethod=_FakeTileLangFP8Method,
        )
        fake_roce_mod = types.SimpleNamespace(
            DIRECT_ROCE_MAX_ROWS=192,
            direct_spec_from_handle=lambda h: fake_spec,
            tp_direct_handle=lambda: fake_handle,
        )

        layers = []
        for lid in (0, 1):
            wqa = _FakePaddedMergedCol()
            wqa.tp_size = 2
            wqa.gather_output = True
            wqa.part_output_size = 896
            wqa.input_size = 5120
            wqa.tilelang_shards = 1
            wqa.quant_method = _FakeTileLangFP8Method()

            lyr = AttnDeclShell()
            lyr.layer_id = lid
            lyr.q_lora_rank = 1280
            lyr.DECODE_CHUNK = 128
            lyr.config = types.SimpleNamespace(lora_config=None)
            lyr._lora_adapted = False
            lyr._dsv41_lora_active = False
            lyr._wo_projection_weights = None
            lyr.fused_wqa_wkv = wqa
            lyr.q_norm = types.SimpleNamespace(variance_epsilon=1e-6)
            lyr.swa_cache_layer = types.SimpleNamespace(block_size=64)
            lyr._attention_geometry = lambda: None
            lyr._tilelang_calls = lambda: []
            lyr._sp_full_heads_count = lambda: 0
            layers.append(lyr)

        with (
            mock.patch.dict(os.environ, {"SPARK_V070_WQA_MESH": "1"}),
            mock.patch.dict(
                sys.modules,
                {
                    "tilelang": fake_tilelang_mod,
                    "spark_ds41": types.ModuleType("spark_ds41"),
                    "spark_ds41.tilelang": types.SimpleNamespace(
                        gemm=fake_gemm_mod,
                        linear=fake_linear_mod,
                        roce_direct=fake_roce_mod,
                    ),
                    "spark_ds41.tilelang.gemm": fake_gemm_mod,
                    "spark_ds41.tilelang.linear": fake_linear_mod,
                    "spark_ds41.tilelang.roce_direct": fake_roce_mod,
                },
            ),
        ):
            # Step 1: Model loader calls declare_kernels() on all layers BEFORE freeze
            for lyr in layers:
                lyr.declare_kernels()

            # Step 2: prepare compiles every declared call BEFORE freezing cache
            for calls_fn, warm_fn, _bind_fn in declared_entries:
                for fn, c_args, c_kwargs in calls_fn():
                    fn(*c_args, **c_kwargs)
                if warm_fn is not None:
                    warm_fn()

            # Verify singleton @tilelang.jit deduplicated Stage-B across both layers:
            # 2 Stage-A tiles (16, 32) + 2 Stage-B dtypes (int32, int64) = 4 unique kernels total!
            self.assertEqual(len(prepared_cache), 4)

            # Step 3: TileLang freezes kernel cache, THEN runs bind() callbacks!
            frozen_state["frozen"] = True
            for _calls_fn, _warm_fn, bind_fn in declared_entries:
                if bind_fn is not None:
                    bind_fn()

            # Both layers bound cleanly with ZERO KernelNotPreparedError and plan.enabled == True!
            for lyr in layers:
                self.assertIsNotNone(lyr._wqa_mesh_plan)
                self.assertTrue(lyr._wqa_mesh_plan.negotiated)
                self.assertTrue(lyr._wqa_mesh_plan.enabled)
                self.assertEqual(lyr._wqa_mesh_plan.max_rows, 128)
            self.assertEqual(len(front_cache), 2)


if __name__ == "__main__":
    unittest.main()
