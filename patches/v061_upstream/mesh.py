"""Zero-SM Direct-MR 4-node RoCE mesh collectives (``DirectMesh``).

Allocates a single GPU-visible mapped UMA slab (``cudaHostAllocMapped``),
registers it directly with ConnectX-7 HCAs via ``roce_mesh_t``, and drives
large all-gather and all-to-all collectives from a dedicated C worker thread
synchronized with CUDA streams via ``cuStreamWriteValue64_v2`` and
``cuStreamWaitValue64_v2`` — consuming zero GPU SMs and zero host copies.
"""

from __future__ import annotations

import ctypes
import ipaddress
import os
from typing import Callable, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ._proxy import _traffic_class, load as _load_proxy_library
from .runtime import (
    _gid_networks,
    _resolve_hca_topology,
    _subnets_from_env,
)

ROCE_MESH_MAX_SEGS = 4
ROCE_MESH_OP_ALLTOALL = 1
ROCE_MESH_OP_ALLGATHER_RING = 2


def _compute_exchange_carve(
    ex_bytes: int,
    world_size: int,
    requested_banded_bytes: int = 0,
) -> tuple[int, int]:
    """Partition ``ex_bytes`` into disjoint ``[0, banded_carve)`` and
    ``[banded_carve, ex_bytes)`` sub-arenas (4 KiB-aligned).

    Returns ``(banded_carve_bytes, max_banded_bytes)``. Guarantees at least
    ``97.5 MiB`` (``M=8320, TP=2, 10 bands``) for ``BandedExchange`` on both
    ``256 MiB`` and ``320 MiB`` DirectMesh slabs while keeping a strictly
    disjoint ping-pong sub-arena for ``exchange_into`` / ``reduce_scatter_into``.
    """
    ex_total = max(0, int(ex_bytes) & ~4095)
    min_chunk_arena = 4 * max(2, int(world_size)) * 4096
    if ex_total >= (64 << 20):
        min_gen_bytes = max(min_chunk_arena, 16 << 20)
    else:
        min_gen_bytes = max(min_chunk_arena, (ex_total // 4) & ~4095)
    max_banded_bytes = max(0, (ex_total - min_gen_bytes) & ~4095)
    if ex_total >= (144 << 20):
        default_banded = 104 << 20
    elif ex_total >= (120 << 20):
        default_banded = 100 << 20
    else:
        default_banded = ((max_banded_bytes * 3) // 4) & ~4095
    req_aligned = (max(0, int(requested_banded_bytes)) + 4095) & ~4095
    banded_carve = min(max_banded_bytes, max(default_banded, req_aligned))
    return banded_carve, max_banded_bytes


class ExchangeLease:
    """Generation-tracked lifetime lease over a ``DirectMesh`` slab view."""

    def __init__(
        self,
        *,
        lease_id: int,
        mesh: DirectMesh | None,
        session: BandedExchange | None,
        packed_view: torch.Tensor,
        ready_bands: int = 0,
        byte_span: tuple[int, int] = (0, 0),
        device: torch.device | None = None,
        arena_kind: str = "banded",
        views: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        self.lease_id = int(lease_id)
        self.mesh = mesh
        self.session = session
        self.packed_view = packed_view
        self.ready_bands = int(ready_bands)
        self.byte_span = (int(byte_span[0]), int(byte_span[1]))
        self.device = (
            device if device is not None else getattr(packed_view, "device", None)
        )
        self.arena_kind = str(arena_kind)
        self._views = tuple(views) if views is not None else None
        self._tail_finished = False
        self._released = False
        self._claimed = False
        self._detached_tensor: torch.Tensor | None = None
        self._detached_views: tuple[torch.Tensor, ...] | None = None
        self._consumer_stream: object | None = None
        self._extra_consumer_streams: list[object] = []
        self._release_stream: object | None = None
        self._release_event: object | None = None
        self._release_fences: list[tuple[object | None, object | None]] = []

    @property
    def tail_finished(self) -> bool:
        return self._tail_finished

    @property
    def released(self) -> bool:
        return self._released

    @property
    def claimed(self) -> bool:
        return self._claimed

    def mark_claimed(self) -> None:
        """Record that a lease-aware container (e.g. ``RankOrderParts``) owns this lease."""
        self._claimed = True

    def record_consumer(
        self, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Register an additional consumer stream that reads ``views`` before ``release``."""
        st = self._resolve_stream(stream)
        if st is not None and st not in self._extra_consumer_streams:
            self._extra_consumer_streams.append(st)

    @property
    def detached_tensor(self) -> torch.Tensor | None:
        return self._detached_tensor

    @property
    def views(self) -> tuple[torch.Tensor, ...]:
        if self._detached_views is not None:
            return self._detached_views
        if self._views is not None:
            return self._views
        return (self.packed_view,)

    def _resolve_stream(
        self, stream: torch.cuda.Stream | None = None
    ) -> torch.cuda.Stream | None:
        if stream is not None:
            return stream
        if (
            self.device is not None
            and getattr(self.device, "type", None) == "cuda"
            and torch.cuda.is_available()
        ):
            return torch.cuda.current_stream(self.device)
        return None

    def _mark_tail_finished(
        self, stream: torch.cuda.Stream | None = None
    ) -> None:
        self._tail_finished = True
        st = self._resolve_stream(stream)
        if st is not None:
            self._consumer_stream = st

    def finish_tail(self, stream: torch.cuda.Stream | None = None) -> None:
        """Idempotently await any remaining in-flight RDMA bands on ``stream``."""
        st = self._resolve_stream(stream)
        if not self._tail_finished:
            if self.session is not None:
                self.session.finish(st)
            self._tail_finished = True
        if st is not None:
            self._consumer_stream = st

    def detach_copy(
        self, stream: torch.cuda.Stream | None = None
    ) -> torch.Tensor:
        """Finish any in-flight RDMA tail, snapshot ``packed_view`` (and any
        multi-tensor ``views``) into private memory, and release this lease."""
        st = self._resolve_stream(stream)
        self.finish_tail(st)
        if self._detached_tensor is None:
            if st is not None and hasattr(torch.cuda, "stream"):
                with torch.cuda.stream(st):
                    if self._views is not None:
                        self._detached_views = tuple(v.clone() for v in self._views)
                        self._detached_tensor = self._detached_views[-1]
                    else:
                        self._detached_tensor = self.packed_view.clone()
            else:
                if self._views is not None:
                    self._detached_views = tuple(v.clone() for v in self._views)
                    self._detached_tensor = self._detached_views[-1]
                else:
                    self._detached_tensor = self.packed_view.clone()
        self.release(st)
        return self._detached_tensor

    def release(self, stream: torch.cuda.Stream | None = None) -> None:
        """Await any remaining RDMA tail, record a non-blocking stream fence,
        break session/mesh references for cyclic GC, and retire on ``DirectMesh``."""
        st = self._resolve_stream(stream)
        self.finish_tail(st)
        if not self._released:
            mesh_ref = self.mesh
            sess_ref = self.session
            streams_to_fence: list[object] = []
            if st is not None:
                streams_to_fence.append(st)
            for extra_st in self._extra_consumer_streams:
                if extra_st is not None and extra_st not in streams_to_fence:
                    streams_to_fence.append(extra_st)
            can_rec_ev = (
                hasattr(torch, "cuda")
                and torch.cuda.is_available()
                and hasattr(torch.cuda, "Event")
            )
            fences: list[tuple[object | None, object | None]] = []
            rec_ev = None
            for cand_st in streams_to_fence:
                cand_ev = None
                if can_rec_ev and hasattr(cand_st, "cuda_stream"):
                    try:
                        ev = torch.cuda.Event(enable_timing=False)
                        ev.record(cand_st)
                        cand_ev = ev
                    except Exception:
                        cand_ev = None
                if cand_st is st:
                    rec_ev = cand_ev
                fences.append((cand_st, cand_ev))
            if not fences and (st is not None or rec_ev is not None):
                fences.append((st, rec_ev))
            self._release_stream = st
            self._release_event = rec_ev
            self._release_fences = fences
            self._released = True
            self.session = None
            self.mesh = None
            self._consumer_stream = None
            self._extra_consumer_streams.clear()
            if self._detached_tensor is not None:
                self.packed_view = self._detached_tensor
            if self._detached_views is not None:
                self._views = self._detached_views
            if sess_ref is not None and getattr(sess_ref, "lease", None) is self:
                sess_ref.lease = None
            if mesh_ref is not None:
                if hasattr(mesh_ref, "_retire_lease"):
                    mesh_ref._retire_lease(self)
                elif hasattr(mesh_ref, "_retire_banded_lease"):
                    mesh_ref._retire_banded_lease(self)


class _RoceMeshSeg(ctypes.Structure):
    _fields_ = [
        ("send_off", ctypes.c_uint64),
        ("recv_off", ctypes.c_uint64),
        ("nbytes", ctypes.c_uint64),
        ("stride", ctypes.c_uint64),
    ]


class _CudaArrayView:
    """Minimal ``__cuda_array_interface__`` wrapper for a mapped UMA slab."""

    def __init__(self, dev_ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(dev_ptr), False),
            "version": 3,
        }


_BOUND = False
_LIBCUDA: ctypes.CDLL | None = None
_LIBCUDART: ctypes.CDLL | None = None
_LIBC: ctypes.CDLL | None = None


def _bind_mesh_symbols(lib: ctypes.CDLL) -> None:
    global _BOUND
    if _BOUND:
        return
    p = ctypes.c_void_p
    sz = ctypes.c_size_t
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int

    lib.roce_mesh_abi_version.restype = i32
    lib.roce_mesh_abi_version.argtypes = []
    lib.roce_mesh_blob_bytes.restype = u64
    lib.roce_mesh_blob_bytes.argtypes = []
    lib.roce_mesh_create.restype = p
    lib.roce_mesh_create.argtypes = [
        i32,
        i32,
        i32,
        p,
        sz,
        i32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(u32),
        ctypes.POINTER(i32),
        i32,
        ctypes.POINTER(i32),
        i32,
        p,
        ctypes.c_char_p,
        sz,
    ]
    lib.roce_mesh_connect.restype = i32
    lib.roce_mesh_connect.argtypes = [p, p, sz]
    lib.roce_mesh_start.restype = i32
    lib.roce_mesh_start.argtypes = [p]
    lib.roce_mesh_stop.restype = None
    lib.roce_mesh_stop.argtypes = [p]
    lib.roce_mesh_destroy.restype = None
    lib.roce_mesh_destroy.argtypes = [p]
    lib.roce_mesh_failed.restype = i32
    lib.roce_mesh_failed.argtypes = [p]
    lib.roce_mesh_error.restype = ctypes.c_char_p
    lib.roce_mesh_error.argtypes = [p]
    lib.roce_mesh_is_ring4.restype = i32
    lib.roce_mesh_is_ring4.argtypes = [p]
    lib.roce_mesh_stat.restype = u64
    lib.roce_mesh_stat.argtypes = [p, i32]

    lib.roce_mesh_exchange_alltoall.restype = i32
    lib.roce_mesh_exchange_alltoall.argtypes = [p, sz, sz, sz, sz, sz, u64, i32]
    lib.roce_mesh_allgather_ring.restype = i32
    lib.roce_mesh_allgather_ring.argtypes = [
        p,
        ctypes.POINTER(_RoceMeshSeg),
        i32,
        sz,
        u64,
        i32,
    ]

    lib.roce_mesh_worker_ctrl_bytes.restype = sz
    lib.roce_mesh_worker_ctrl_bytes.argtypes = []
    lib.roce_mesh_worker_doorbell_off.restype = sz
    lib.roce_mesh_worker_doorbell_off.argtypes = [sz, u32]
    lib.roce_mesh_worker_done_off.restype = sz
    lib.roce_mesh_worker_done_off.argtypes = [sz, u32]
    lib.roce_mesh_worker_start.restype = i32
    lib.roce_mesh_worker_start.argtypes = [p, sz, i32]
    lib.roce_mesh_worker_stop.restype = None
    lib.roce_mesh_worker_stop.argtypes = [p]
    lib.roce_mesh_worker_active.restype = i32
    lib.roce_mesh_worker_active.argtypes = [p]
    lib.roce_mesh_worker_enqueue.restype = i32
    lib.roce_mesh_worker_enqueue.argtypes = [
        p,
        i32,
        ctypes.POINTER(_RoceMeshSeg),
        i32,
        ctypes.POINTER(u32),
        ctypes.POINTER(u64),
    ]
    _BOUND = True


def _load_cuda_libs() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    global _LIBCUDA, _LIBCUDART
    if _LIBCUDA is None:
        libcuda = ctypes.CDLL("libcuda.so.1")
        libcuda.cuStreamWriteValue64_v2.restype = ctypes.c_int
        libcuda.cuStreamWriteValue64_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint,
        ]
        libcuda.cuStreamWaitValue64_v2.restype = ctypes.c_int
        libcuda.cuStreamWaitValue64_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint,
        ]
        _LIBCUDA = libcuda
    if _LIBCUDART is None:
        libcudart = ctypes.CDLL("libcudart.so")
        libcudart.cudaHostAlloc.restype = ctypes.c_int
        libcudart.cudaHostAlloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        libcudart.cudaHostGetDevicePointer.restype = ctypes.c_int
        libcudart.cudaHostGetDevicePointer.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        libcudart.cudaFreeHost.restype = ctypes.c_int
        libcudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
        libcudart.cudaHostRegister.restype = ctypes.c_int
        libcudart.cudaHostRegister.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        libcudart.cudaHostUnregister.restype = ctypes.c_int
        libcudart.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        _LIBCUDART = libcudart
    return _LIBCUDA, _LIBCUDART


def _load_libc() -> ctypes.CDLL | None:
    global _LIBC
    if _LIBC is None:
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.mmap.restype = ctypes.c_void_p
            libc.mmap.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_long,
            ]
            libc.munmap.restype = ctypes.c_int
            libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.memset.restype = ctypes.c_void_p
            libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
            _LIBC = libc
        except OSError:
            return None
    return _LIBC


class DirectMesh:
    """Zero-SM Direct-MR 4-node RoCE collective runtime on a GPU-visible UMA slab."""

    def __init__(
        self,
        group: ProcessGroup,
        *,
        slab_bytes: int = 256 * 1024 * 1024,
        timeout_ms: int = 10_000,
        device: torch.device | None = None,
    ) -> None:
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if not 2 <= self.world_size <= 8:
            raise ValueError(
                f"DirectMesh requires 2 <= world_size <= 8, got {self.world_size}"
            )

        self._lib = _load_proxy_library()
        _bind_mesh_symbols(self._lib)
        self._libcuda, self._libcudart = _load_cuda_libs()

        self.device = device or torch.device("cuda", torch.cuda.current_device())
        ctrl_bytes = int(self._lib.roce_mesh_worker_ctrl_bytes())
        total_bytes = ((int(slab_bytes) + ctrl_bytes + 65535) // 65536) * 65536
        self.usable_bytes = total_bytes - ctrl_bytes
        self.slab_bytes = total_bytes
        self._ctrl_off = self.usable_bytes
        self._timeout_ms = int(timeout_ms)
        self._mesh = None
        self._host_ptr = ctypes.c_void_p(0)
        self._dev_ptr = ctypes.c_uint64(0)
        self._mmap_bytes = 0
        self._libc = _load_libc()

        # Resolve fabric configuration identically to RoceAllReduce.
        topo = os.environ.get("SPARKNET_ROCE_TOPOLOGY", "").strip().lower()
        if not topo:
            topo = "direct"
        env_hcas = os.environ.get("SPARKNET_ROCE_HCA", "").strip()
        explicit_hcas = tuple(h.strip() for h in env_hcas.split(",") if h.strip()) if env_hcas else None
        hca_names, peer_routes, n_stripes = _resolve_hca_topology(
            world_size=self.world_size,
            rank=self.rank,
            hca_names=explicit_hcas,
            peer_hca_names=None,
            topology=topo,
        )
        ring4 = 1 if topo == "ring4" else 0
        hca_index = {name: i for i, name in enumerate(hca_names)}
        peer_indices = []
        for p in range(self.world_size):
            route = peer_routes[p]
            if not route:
                peer_indices.append(tuple(-1 for _ in range(n_stripes)))
            else:
                peer_indices.append(
                    tuple(
                        hca_index[route[i]] if i < len(route) else -1
                        for i in range(n_stripes)
                    )
                )

        subnets = _subnets_from_env()
        gid_nets = _gid_networks(hca_names, subnets)
        self.ring4 = bool(ring4)
        self.n_stripes = n_stripes

        # Allocate GPU-visible mapped UMA slab. Prefer anonymous mmap +
        # cudaHostRegister(cudaHostRegisterMapped): on coherent UMA platforms
        # (GB10 NVLink-C2C), cudaHostAllocMapped bypasses GPU L2 cache (2-3.5x
        # slower compute reads), whereas mmap + cudaHostRegister preserves full
        # GPU L2 caching while remaining hardware-coherent with ConnectX-7 RDMA.
        with torch.cuda.device(self.device):
            registered = False
            if self._libc is not None:
                # PROT_READ | PROT_WRITE = 3, MAP_PRIVATE | MAP_ANONYMOUS = 0x22
                addr = self._libc.mmap(None, total_bytes, 3, 0x22, -1, 0)
                if addr and addr != ctypes.c_void_p(-1).value:
                    self._libc.memset(ctypes.c_void_p(addr), 0, total_bytes)
                    rc = self._libcudart.cudaHostRegister(
                        ctypes.c_void_p(addr),
                        ctypes.c_size_t(total_bytes),
                        ctypes.c_uint(2),
                    )
                    if rc == 0:
                        self._host_ptr = ctypes.c_void_p(addr)
                        self._mmap_bytes = total_bytes
                        registered = True
                    else:
                        self._libc.munmap(ctypes.c_void_p(addr), total_bytes)
            if not registered:
                rc = self._libcudart.cudaHostAlloc(
                    ctypes.byref(self._host_ptr),
                    ctypes.c_size_t(total_bytes),
                    ctypes.c_uint(2),
                )
                if rc != 0:
                    raise RuntimeError(f"cudaHostAlloc({total_bytes} B) failed: {rc}")
            rc = self._libcudart.cudaHostGetDevicePointer(
                ctypes.byref(self._dev_ptr), self._host_ptr, ctypes.c_uint(0)
            )
            if rc != 0:
                if self._mmap_bytes:
                    self._libcudart.cudaHostUnregister(self._host_ptr)
                    assert self._libc is not None
                    self._libc.munmap(self._host_ptr, self._mmap_bytes)
                    self._mmap_bytes = 0
                else:
                    self._libcudart.cudaFreeHost(self._host_ptr)
                self._host_ptr = ctypes.c_void_p(0)
                raise RuntimeError(f"cudaHostGetDevicePointer failed: {rc}")
            self.slab_tensor = torch.as_tensor(
                _CudaArrayView(self._dev_ptr.value, self.usable_bytes),
                device=self.device,
            )

        blob_bytes = int(self._lib.roce_mesh_blob_bytes())
        local_blob = ctypes.create_string_buffer(blob_bytes)
        err = ctypes.create_string_buffer(512)
        c_names = (ctypes.c_char_p * len(hca_names))(*[n.encode() for n in hca_names])
        c_nets = (ctypes.c_uint32 * len(hca_names))(
            *[int(n.network_address) for n in gid_nets]
        )
        c_pref = (ctypes.c_int * len(hca_names))(*[n.prefixlen for n in gid_nets])
        flat_routes = [idx for row in peer_indices for idx in row]
        c_routes = (ctypes.c_int * len(flat_routes))(*flat_routes)

        mesh = self._lib.roce_mesh_create(
            self.rank,
            self.world_size,
            ring4,
            self._host_ptr,
            ctypes.c_size_t(total_bytes),
            len(hca_names),
            c_names,
            c_nets,
            c_pref,
            n_stripes,
            c_routes,
            _traffic_class(),
            local_blob,
            err,
            ctypes.c_size_t(len(err)),
        )
        if not mesh:
            self.close()
            raise RuntimeError(f"roce_mesh_create failed: {err.value.decode()}")
        self._mesh = mesh

        all_blobs: list[bytes | None] = [None] * self.world_size
        dist.all_gather_object(all_blobs, local_blob.raw, group=group)
        packed = b"".join(b for b in all_blobs if b is not None)
        packed_buf = ctypes.create_string_buffer(packed, len(packed))
        if self._lib.roce_mesh_connect(mesh, packed_buf, ctypes.c_size_t(len(packed))) != 0:
            msg = self._lib.roce_mesh_error(mesh).decode()
            self.close()
            raise RuntimeError(f"roce_mesh_connect failed: {msg}")
        if self._lib.roce_mesh_start(mesh) != 0:
            msg = self._lib.roce_mesh_error(mesh).decode()
            self.close()
            raise RuntimeError(f"roce_mesh_start failed: {msg}")
        if (
            self._lib.roce_mesh_worker_start(
                mesh, ctypes.c_size_t(self._ctrl_off), self._timeout_ms
            )
            != 0
        ):
            msg = self._lib.roce_mesh_error(mesh).decode()
            self.close()
            raise RuntimeError(f"roce_mesh_worker_start failed: {msg}")
        # Ensure every rank has zeroed its worker control region before any rank
        # can post seq=1 RDMA flags into a peer's control region.
        dist.barrier(group=group)

        # Precompute per-slot device pointers for cuStreamWriteValue64 / WaitValue64.
        self._db_dev = [
            int(
                self._dev_ptr.value
                + int(self._lib.roce_mesh_worker_doorbell_off(self._ctrl_off, s))
            )
            for s in range(16)
        ]
        self._done_dev = [
            int(
                self._dev_ptr.value
                + int(self._lib.roce_mesh_worker_done_off(self._ctrl_off, s))
            )
            for s in range(16)
        ]
        # Partition usable_bytes into:
        #   [0, _ag_end): cyclic bump arena for AllGather outputs (zero-copy views)
        #   [_ex_base, _ex_base + _banded_carve_bytes): BandedExchange sub-arena
        #   [_ex_base + _banded_carve_bytes, usable_bytes): general ping-pong / leased exchange sub-arena
        copy_elision_on = os.environ.get("SPARK_V070_COPY_ELISION", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if copy_elision_on and self.usable_bytes >= (300 << 20):
            # Preserve >=92 MiB for cyclic AllGather (>2.1x max 42.3 MiB M=8320 MXFP8 gather)
            # and >=104 MiB for BandedExchange while expanding general_exchange_arena to ~124 MiB
            # so full M=8320 _project_exchange slices and WO o_lora pairs fit zero-copy.
            self._ag_end = (92 << 20) & ~4095
        else:
            self._ag_end = (self.usable_bytes // 2) & ~4095
        self._ag_cursor = 0
        self._ex_base = self._ag_end
        self._ex_bytes = self.usable_bytes - self._ex_base
        self._banded_carve_bytes, self._max_banded_bytes = _compute_exchange_carve(
            self._ex_bytes, self.world_size, 0
        )
        self._banded_lease_seq = 0
        self._active_banded_lease: ExchangeLease | None = None
        self._active_general_lease: ExchangeLease | None = None
        self._last_general_release_stream: object | None = None
        self._last_general_release_event: object | None = None
        self._active_ag_leases: list[ExchangeLease] = []
        self._retired_ag_fences: list[tuple[int, int, object | None, object | None]] = []
        self._waited_ag_event_streams: dict[int, set[object]] = {}
        self._ex_parity = 0
        self._closed = False

    def view(
        self, offset: int, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Zero-copy GPU tensor view into the registered UMA slab at ``offset``."""
        numel = 1
        for d in shape:
            numel *= int(d)
        nbytes = numel * dtype.itemsize
        if offset < 0 or offset + nbytes > self.usable_bytes:
            raise ValueError(
                f"DirectMesh slab view [{offset}, {offset + nbytes}) exceeds {self.usable_bytes}"
            )
        return self.slab_tensor[offset : offset + nbytes].view(dtype).view(shape)

    def _enqueue_and_trigger(
        self,
        op_kind: int,
        segs: Sequence[tuple[int, int, int, int]],
        stream: torch.cuda.Stream | None,
    ) -> Callable[[torch.cuda.Stream | None], None]:
        n_segs = len(segs)
        if not 1 <= n_segs <= ROCE_MESH_MAX_SEGS:
            raise ValueError(f"DirectMesh expects 1..{ROCE_MESH_MAX_SEGS} segs, got {n_segs}")
        c_segs = (_RoceMeshSeg * n_segs)(
            *[_RoceMeshSeg(int(a), int(b), int(c), int(d)) for a, b, c, d in segs]
        )
        slot = ctypes.c_uint32(0)
        seq = ctypes.c_uint64(0)
        rc = self._lib.roce_mesh_worker_enqueue(
            self._mesh,
            op_kind,
            c_segs,
            n_segs,
            ctypes.byref(slot),
            ctypes.byref(seq),
        )
        if rc != 0:
            raise RuntimeError(
                f"roce_mesh_worker_enqueue failed: {self._lib.roce_mesh_error(self._mesh).decode()}"
            )
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        db_ptr = self._db_dev[slot.value]
        done_ptr = self._done_dev[slot.value]
        seq_val = seq.value
        rc_w = self._libcuda.cuStreamWriteValue64_v2(
            ctypes.c_void_p(st.cuda_stream),
            ctypes.c_uint64(db_ptr),
            ctypes.c_uint64(seq_val),
            ctypes.c_uint(0),
        )
        if rc_w != 0:
            raise RuntimeError(f"cuStreamWriteValue64_v2 failed: {rc_w}")

        waited = False

        def wait(wait_stream: torch.cuda.Stream | None = None) -> None:
            nonlocal waited
            if waited:
                return
            wst = (
                wait_stream
                if wait_stream is not None
                else torch.cuda.current_stream(self.device)
            )
            rc_r = self._libcuda.cuStreamWaitValue64_v2(
                ctypes.c_void_p(wst.cuda_stream),
                ctypes.c_uint64(done_ptr),
                ctypes.c_uint64(seq_val),
                ctypes.c_uint(0),  # CU_STREAM_WAIT_VALUE_GEQ
            )
            if rc_r != 0:
                raise RuntimeError(f"cuStreamWaitValue64_v2 failed: {rc_r}")
            waited = True

        return wait

    def allgather_async(
        self,
        segs: Sequence[tuple[int, int, int, int]],
        stream: torch.cuda.Stream | None = None,
    ) -> Callable[[torch.cuda.Stream | None], None]:
        """Launch a Zero-SM 3-hop 4-lane ring AllGather on ``stream``.

        Each segment is ``(send_off, recv_off, nbytes, stride)``.
        Returns ``wait(wait_stream=None)`` which blocks ``wait_stream`` in
        hardware (``cuStreamWaitValue64_v2``) with zero GPU SMs.
        """
        return self._enqueue_and_trigger(ROCE_MESH_OP_ALLGATHER_RING, segs, stream)

    def exchange_async(
        self,
        send_off: int,
        recv_off: int,
        peer_bytes: int,
        peer_stride: int,
        stream: torch.cuda.Stream | None = None,
    ) -> Callable[[torch.cuda.Stream | None], None]:
        """Launch a Zero-SM interleaved dual-rail AllToAll exchange on ``stream``."""
        return self._enqueue_and_trigger(
            ROCE_MESH_OP_ALLTOALL,
            ((send_off, recv_off, peer_bytes, peer_stride),),
            stream,
        )

    @property
    def allgather_arena_bytes(self) -> int:
        return self._ag_end

    @property
    def exchange_arena_base(self) -> int:
        return self._ex_base

    @property
    def exchange_arena_bytes(self) -> int:
        return self._ex_bytes

    @property
    def banded_arena_base(self) -> int:
        return self._ex_base

    @property
    def banded_arena_bytes(self) -> int:
        return self._banded_carve_bytes

    @property
    def max_banded_arena_bytes(self) -> int:
        return self._max_banded_bytes

    @property
    def general_exchange_arena_base(self) -> int:
        return self._ex_base + self._banded_carve_bytes

    @property
    def general_exchange_arena_bytes(self) -> int:
        return self._ex_bytes - self._banded_carve_bytes

    def _retire_banded_lease(self, lease: ExchangeLease) -> None:
        if self._active_banded_lease is lease or (
            self._active_banded_lease is not None
            and self._active_banded_lease.lease_id == lease.lease_id
        ):
            self._active_banded_lease = None

    def _retire_general_lease(self, lease: ExchangeLease) -> None:
        if self._active_general_lease is lease or (
            self._active_general_lease is not None
            and self._active_general_lease.lease_id == lease.lease_id
        ):
            self._last_general_release_stream = lease._release_stream
            self._last_general_release_event = lease._release_event
            self._active_general_lease = None

    @staticmethod
    def _is_fence_event_completed(fev: object | None) -> bool:
        if fev is None:
            return False
        query_fn = getattr(fev, "query", None)
        if not callable(query_fn):
            return False
        try:
            return bool(query_fn())
        except Exception:
            return False

    @staticmethod
    def _coalesce_ag_fences(
        entries: list[tuple[int, int, object | None, object | None]],
    ) -> list[tuple[int, int, object | None, object | None]]:
        out: list[tuple[int, int, object | None, object | None]] = []
        for flo, fhi, fst, fev in entries:
            if fhi <= flo:
                continue
            if (
                out
                and out[-1][1] == flo
                and out[-1][2] is fst
                and out[-1][3] is fev
            ):
                out[-1] = (out[-1][0], fhi, fst, fev)
            else:
                out.append((flo, fhi, fst, fev))
        return out

    def _prune_completed_ag_fences(self) -> None:
        waited_map: dict[int, set[object]] | None = getattr(
            self, "_waited_ag_event_streams", None
        )
        kept: list[tuple[int, int, object | None, object | None]] = []
        live_ev_ids: set[int] = set()
        for flo, fhi, fst, fev in self._retired_ag_fences:
            if fhi <= flo or self._is_fence_event_completed(fev):
                continue
            kept.append((int(flo), int(fhi), fst, fev))
            if fev is not None:
                live_ev_ids.add(id(fev))
        self._retired_ag_fences = self._coalesce_ag_fences(kept)
        if waited_map:
            for ev_id in list(waited_map.keys()):
                if ev_id not in live_ev_ids:
                    waited_map.pop(ev_id, None)

    def _retire_ag_lease(self, lease: ExchangeLease) -> None:
        self._active_ag_leases = [
            item
            for item in self._active_ag_leases
            if item is not lease and item.lease_id != lease.lease_id and not item.released
        ]
        self._prune_completed_ag_fences()
        lo, hi = int(lease.byte_span[0]), int(lease.byte_span[1])
        if hi > lo:
            fences = getattr(lease, "_release_fences", None) or []
            if fences:
                for fst, fev in fences:
                    if (fev is not None or fst is not None) and not self._is_fence_event_completed(fev):
                        self._retired_ag_fences.append((lo, hi, fst, fev))
            elif (
                lease._release_event is not None or lease._release_stream is not None
            ) and not self._is_fence_event_completed(lease._release_event):
                self._retired_ag_fences.append(
                    (lo, hi, lease._release_stream, lease._release_event)
                )

    def _retire_lease(self, lease: ExchangeLease) -> None:
        kind = getattr(lease, "arena_kind", "banded")
        if kind == "general_exchange":
            self._retire_general_lease(lease)
        elif kind == "allgather":
            self._retire_ag_lease(lease)
        else:
            self._retire_banded_lease(lease)

    @staticmethod
    def _fence_stream_against(
        st: torch.cuda.Stream | None,
        other_stream: object | None,
        other_event: object | None,
    ) -> None:
        if st is None:
            return
        if other_event is not None:
            query_fn = getattr(other_event, "query", None)
            if callable(query_fn):
                try:
                    if bool(query_fn()):
                        return
                except Exception:
                    pass
            if other_stream is not st and hasattr(st, "wait_event"):
                st.wait_event(other_event)
                return
        if (
            other_stream is not None
            and other_stream is not st
            and hasattr(st, "wait_stream")
        ):
            st.wait_stream(other_stream)

    def _prepare_general_exchange_arena(
        self, stream: torch.cuda.Stream | None = None
    ) -> None:
        st = (
            stream
            if stream is not None
            else (
                torch.cuda.current_stream(self.device)
                if getattr(self.device, "type", None) == "cuda"
                and torch.cuda.is_available()
                else None
            )
        )
        active = self._active_general_lease
        if active is not None and not active.released:
            if not getattr(active, "claimed", False):
                raise RuntimeError(
                    "Refusing to overwrite unclaimed DirectMesh general_exchange lease"
                )
            active.detach_copy(st)
        self._fence_stream_against(
            st,
            self._last_general_release_stream,
            self._last_general_release_event,
        )
        self._last_general_release_stream = st
        self._last_general_release_event = None

    def can_lease_general_exchange(
        self, specs: Sequence[tuple[tuple[int, ...], torch.dtype]]
    ) -> bool:
        """Whether ``specs`` fit inside the ``BandedExchange``-disjoint general
        exchange sub-arena ``[general_exchange_arena_base, usable_bytes)`` without
        overwriting an unclaimed live raw-tensor lease."""
        if (
            self._closed
            or self._mesh is None
            or not specs
            or self._lib.roce_mesh_worker_active(self._mesh) == 0
            or (
                torch.cuda.is_available()
                and torch.cuda.is_current_stream_capturing()
            )
        ):
            return False
        active = self._active_general_lease
        if (
            active is not None
            and not active.released
            and not getattr(active, "claimed", False)
        ):
            return False
        total = 0
        for shape, dtype in specs:
            numel = 1
            for d in shape:
                if int(d) < 0:
                    return False
                numel *= int(d)
            nbytes = numel * int(dtype.itemsize)
            if nbytes <= 0:
                return False
            total += (nbytes + 4095) & ~4095
        return total <= self.general_exchange_arena_bytes

    def lease_general_exchange(
        self,
        specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], ExchangeLease] | None:
        """Allocate generation-tracked zero-copy views ``(v_0, v_1, ...)`` inside
        the ``BandedExchange``-disjoint general exchange sub-arena.

        Views returned here lie strictly within ``[general_exchange_arena_base,
        usable_bytes)``, so passing them to ``DirectMesh.exchange_into`` takes the
        zero-copy hardware RDMA fast path with zero DtoH/HtoD staging bounces.
        Returns ``None`` when ``specs`` exceed ``general_exchange_arena_bytes`` or
        during CUDA graph capture.
        """
        if not self.can_lease_general_exchange(specs):
            return None
        st = (
            stream
            if stream is not None
            else (
                torch.cuda.current_stream(self.device)
                if getattr(self.device, "type", None) == "cuda"
                and torch.cuda.is_available()
                else None
            )
        )
        self._prepare_general_exchange_arena(st)
        base = self.general_exchange_arena_base
        cur = base
        views: list[torch.Tensor] = []
        for shape, dtype in specs:
            dims = tuple(int(d) for d in shape)
            numel = 1
            for d in dims:
                numel *= d
            nbytes = numel * int(dtype.itemsize)
            views.append(self.view(cur, dims, dtype))
            cur += (nbytes + 4095) & ~4095
        views_tuple = tuple(views)
        self._banded_lease_seq += 1
        lease = ExchangeLease(
            lease_id=self._banded_lease_seq,
            mesh=self,
            session=None,
            packed_view=views_tuple[-1],
            ready_bands=0,
            byte_span=(base, cur),
            device=self.device,
            arena_kind="general_exchange",
            views=views_tuple,
        )
        lease._mark_tail_finished(st)
        self._active_general_lease = lease
        return views_tuple, lease

    def _prepare_new_banded_session(
        self,
        total_need: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        active = self._active_banded_lease
        if active is not None and not active.released:
            if not active.tail_finished:
                active.detach_copy(stream)
            else:
                st = (
                    stream
                    if stream is not None
                    else (
                        torch.cuda.current_stream(self.device)
                        if getattr(self.device, "type", None) == "cuda"
                        and torch.cuda.is_available()
                        else None
                    )
                )
                cons = active._consumer_stream
                if (
                    st is not None
                    and cons is not None
                    and st != cons
                    and hasattr(st, "wait_stream")
                ):
                    st.wait_stream(cons)
                active.release(st)
        new_carve, max_banded = _compute_exchange_carve(
            self._ex_bytes, self.world_size, total_need
        )
        if total_need > max_banded:
            raise ValueError(
                f"DirectMesh banded_exchange need {total_need} B exceeds max "
                f"carveable banded arena {max_banded} B (total ex={self._ex_bytes} B)"
            )
        if new_carve > self._banded_carve_bytes:
            active_gen = self._active_general_lease
            if active_gen is not None and not active_gen.released:
                if not getattr(active_gen, "claimed", False):
                    raise RuntimeError(
                        "Cannot expand DirectMesh banded arena over unclaimed general_exchange lease"
                    )
                active_gen.detach_copy(stream)
            if (
                getattr(self.device, "type", None) == "cuda"
                and torch.cuda.is_available()
            ):
                torch.cuda.synchronize(self.device)
            self._banded_carve_bytes = new_carve

    def create_banded_lease(
        self,
        session: BandedExchange,
        *,
        ready_bands: int = 0,
        device: torch.device | None = None,
    ) -> ExchangeLease:
        self._banded_lease_seq += 1
        lease = ExchangeLease(
            lease_id=self._banded_lease_seq,
            mesh=self,
            session=session,
            packed_view=session.recv_buf,
            ready_bands=ready_bands,
            byte_span=session.byte_span,
            device=device if device is not None else self.device,
            arena_kind="banded",
        )
        session.lease = lease
        self._active_banded_lease = lease
        return lease

    def _prune_released_ag_leases(self) -> list[ExchangeLease]:
        live = [item for item in self._active_ag_leases if not item.released]
        self._active_ag_leases = live
        return live

    def _find_free_ag_offset(self, nbytes: int) -> int | None:
        """Find a 4 KiB-aligned interval ``[off, off + aligned)`` in ``[0, _ag_end)``
        strictly disjoint from all unretired ``_active_ag_leases`` spans, or ``None``."""
        aligned = (int(nbytes) + 4095) & ~4095
        if aligned <= 0 or aligned > self._ag_end:
            return None
        live = self._prune_released_ag_leases()
        if not live:
            if self._ag_cursor + aligned <= self._ag_end:
                return self._ag_cursor
            return 0
        spans = sorted(
            (int(item.byte_span[0]), int(item.byte_span[1]))
            for item in live
            if item.byte_span[1] > item.byte_span[0]
        )

        def _scan_from(start_off: int, limit_hi: int) -> int | None:
            cand = (int(start_off) + 4095) & ~4095
            while cand + aligned <= limit_hi:
                bumped = False
                for alo, ahi in spans:
                    if cand < ahi and alo < cand + aligned:
                        cand = (ahi + 4095) & ~4095
                        bumped = True
                        break
                if not bumped:
                    return cand
            return None

        hit = _scan_from(self._ag_cursor, self._ag_end)
        if hit is not None:
            return hit
        if self._ag_cursor > 0:
            return _scan_from(0, self._ag_end)
        return None

    def has_free_ag_span(self, nbytes: int) -> bool:
        """Return True iff ``nbytes`` can be allocated without overlapping any unretired AG lease."""
        return self._find_free_ag_offset(nbytes) is not None

    def _largest_free_ag_span(self) -> int:
        """Return the largest 4 KiB-aligned contiguous byte gap in ``[0, _ag_end)``
        disjoint from all unretired ``_active_ag_leases``."""
        live = self._prune_released_ag_leases()
        if not live:
            return self._ag_end
        spans = sorted(
            (max(0, int(item.byte_span[0])), min(self._ag_end, int(item.byte_span[1])))
            for item in live
            if item.byte_span[1] > item.byte_span[0]
        )
        best = 0
        cursor = 0
        for alo, ahi in spans:
            alo_aligned = alo & ~4095
            if alo_aligned > cursor:
                best = max(best, alo_aligned - cursor)
            cursor = max(cursor, (ahi + 4095) & ~4095)
        if self._ag_end > cursor:
            best = max(best, (self._ag_end - cursor) & ~4095)
        return best

    def _fence_ag_span(
        self,
        lo: int,
        hi: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if hi <= lo:
            return
        st = (
            stream
            if stream is not None
            else (
                torch.cuda.current_stream(self.device)
                if getattr(self.device, "type", None) == "cuda"
                and torch.cuda.is_available()
                else None
            )
        )
        for active in self._prune_released_ag_leases():
            alo, ahi = active.byte_span
            if lo < ahi and alo < hi:
                raise RuntimeError(
                    f"Refusing to overwrite active unretired DirectMesh AG lease "
                    f"[{alo}, {ahi}) with [{lo}, {hi})"
                )
        self._prune_completed_ag_fences()
        waited_map: dict[int, set[object]] | None = getattr(
            self, "_waited_ag_event_streams", None
        )
        if waited_map is None:
            waited_map = {}
            self._waited_ag_event_streams = waited_map
        st_key = getattr(st, "cuda_stream", id(st)) if st is not None else None
        remaining: list[tuple[int, int, object | None, object | None]] = []
        for flo, fhi, fst, fev in self._retired_ag_fences:
            if hi <= flo or lo >= fhi:
                remaining.append((flo, fhi, fst, fev))
                continue
            ov_lo = max(flo, lo)
            ov_hi = min(fhi, hi)
            if fev is not None:
                seen_streams = waited_map.setdefault(id(fev), set())
                fst_key = getattr(fst, "cuda_stream", id(fst)) if fst is not None else None
                if (
                    st is not None
                    and st is not fst
                    and st_key != fst_key
                    and st_key not in seen_streams
                ):
                    self._fence_stream_against(st, fst, fev)
                    seen_streams.add(st_key)
                if flo < lo:
                    remaining.append((flo, lo, fst, fev))
                # Retain incomplete event fence across [ov_lo, ov_hi) until fev.query() == True
                # so other producer streams touching [ov_lo, ov_hi) also wait on fev.
                remaining.append((ov_lo, ov_hi, fst, fev))
                if hi < fhi:
                    remaining.append((hi, fhi, fst, fev))
            else:
                self._fence_stream_against(st, fst, None)
                if flo < lo:
                    remaining.append((flo, lo, fst, None))
                if st is not None:
                    remaining.append((ov_lo, ov_hi, st, None))
                elif fst is not None:
                    remaining.append((ov_lo, ov_hi, fst, None))
                if hi < fhi:
                    remaining.append((hi, fhi, fst, None))
        self._retired_ag_fences = self._coalesce_ag_fences(remaining)

    def _alloc_ag_block(
        self,
        nbytes: int,
        stream: torch.cuda.Stream | None = None,
    ) -> int:
        aligned = (int(nbytes) + 4095) & ~4095
        if aligned > self._ag_end:
            raise ValueError(
                f"DirectMesh allgather request {aligned} B exceeds arena {self._ag_end} B"
            )
        off = self._find_free_ag_offset(aligned)
        if off is None:
            raise RuntimeError(
                f"DirectMesh allgather arena ({self._ag_end} B) has no free {aligned} B "
                f"span disjoint from {len(self._active_ag_leases)} unretired lease(s)"
            )
        self._ag_cursor = 0 if (off + aligned >= self._ag_end) else (off + aligned)
        if self._retired_ag_fences or self._active_ag_leases:
            self._fence_ag_span(off, off + aligned, stream)
        return off

    def can_allgather_many(
        self, tensors: Sequence[torch.Tensor], padded_rows: Sequence[int] = ()
    ) -> bool:
        if (
            self._closed
            or not tensors
            or len(tensors) > ROCE_MESH_MAX_SEGS
            or self._lib.roce_mesh_worker_active(self._mesh) == 0
        ):
            return False
        total = 0
        for idx, t in enumerate(tensors):
            if not t.is_cuda:
                return False
            local_rows = int(t.shape[0])
            row_bytes = (t.numel() // max(local_rows, 1)) * t.element_size()
            alloc_rows = max(
                self.world_size * local_rows,
                int(padded_rows[idx]) if idx < len(padded_rows) else 0,
            )
            total += (alloc_rows * row_bytes + 4095) & ~4095
        # Keep total <= half the cyclic arena and strictly disjoint from any unretired AG lease.
        return total <= self._ag_end // 2 and self._find_free_ag_offset(total) is not None

    def allgather_many_async(
        self,
        tensors: Sequence[torch.Tensor],
        *,
        out_rows: Sequence[int] = (),
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], Callable[[torch.cuda.Stream | None], None]]:
        """Stage ``tensors`` into the UMA slab and launch a Zero-SM ring AllGather.

        Returns ``(out_views, wait_fn)`` where each ``out_views[i]`` is a zero-copy
        CUDA tensor view in the UMA slab of shape ``(rows_i, *tensors[i].shape[1:])``.
        """
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        segs: list[tuple[int, int, int, int]] = []
        outs: list[torch.Tensor] = []
        total_alloc = 0
        specs = []
        for idx, t in enumerate(tensors):
            inp = t.contiguous()
            local_rows = int(inp.shape[0])
            tail = inp.shape[1:]
            elem_bytes = inp.element_size()
            row_elems = inp.numel() // max(local_rows, 1)
            local_bytes = local_rows * row_elems * elem_bytes
            world_rows = self.world_size * local_rows
            want_rows = int(out_rows[idx]) if idx < len(out_rows) else world_rows
            alloc_rows = max(world_rows, want_rows)
            alloc_bytes = (alloc_rows * row_elems * elem_bytes + 4095) & ~4095
            specs.append((inp, local_rows, tail, local_bytes, want_rows, alloc_rows, alloc_bytes))
            total_alloc += alloc_bytes
        min_reserve = min(4 * 1024 * 1024, max(4096, (self._ag_end // 8) & ~4095))
        active_bytes = sum(
            max(0, int(item.byte_span[1]) - int(item.byte_span[0]))
            for item in self._prune_released_ag_leases()
        )
        if (
            active_bytes + total_alloc + min_reserve > self._ag_end
            or self._find_free_ag_offset(total_alloc) is None
        ):
            return None
        base_off = self._alloc_ag_block(total_alloc, stream=st)
        cur = base_off
        with torch.cuda.stream(st):
            for inp, local_rows, tail, local_bytes, want_rows, alloc_rows, alloc_bytes in specs:
                full = self.view(cur, (alloc_rows, *tail), inp.dtype)
                if local_rows > 0:
                    r0 = self.rank * local_rows
                    dst_local = full[r0 : r0 + local_rows]
                    if dst_local.data_ptr() != inp.data_ptr():
                        dst_local.copy_(inp, non_blocking=True)
                segs.append((cur, cur, local_bytes, local_bytes))
                outs.append(full[:want_rows])
                cur += alloc_bytes
        wait = self.allgather_async(segs, stream=st)
        return tuple(outs), wait

    def allgather_many_leased(
        self,
        tensors: Sequence[torch.Tensor],
        *,
        out_rows: Sequence[int] = (),
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], ExchangeLease] | None:
        """AllGather ``tensors`` on ``stream``, await RDMA completion in hardware,
        and return ``(zero_copy_out_views, ExchangeLease)`` without ``o.clone()``.

        Any wrap-around reuse of ``[base_off, cur)`` in ``_alloc_ag_block``
        automatically detaches unretired leases or hardware-waits retired lease
        events, guaranteeing zero aliasing across streams or segment pauses.
        """
        if (
            torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        ) or not self.can_allgather_many(tensors, padded_rows=out_rows):
            return None
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        segs: list[tuple[int, int, int, int]] = []
        outs: list[torch.Tensor] = []
        total_alloc = 0
        specs = []
        for idx, t in enumerate(tensors):
            inp = t.contiguous()
            local_rows = int(inp.shape[0])
            tail = inp.shape[1:]
            elem_bytes = inp.element_size()
            row_elems = inp.numel() // max(local_rows, 1)
            local_bytes = local_rows * row_elems * elem_bytes
            world_rows = self.world_size * local_rows
            want_rows = int(out_rows[idx]) if idx < len(out_rows) else world_rows
            alloc_rows = max(world_rows, want_rows)
            alloc_bytes = (alloc_rows * row_elems * elem_bytes + 4095) & ~4095
            specs.append((inp, local_rows, tail, local_bytes, want_rows, alloc_rows, alloc_bytes))
            total_alloc += alloc_bytes
        min_reserve = min(4 * 1024 * 1024, max(4096, (self._ag_end // 8) & ~4095))
        active_bytes = sum(
            max(0, int(item.byte_span[1]) - int(item.byte_span[0]))
            for item in self._prune_released_ag_leases()
        )
        if (
            active_bytes + total_alloc + min_reserve > self._ag_end
            or self._find_free_ag_offset(total_alloc) is None
        ):
            return None
        base_off = self._alloc_ag_block(total_alloc, stream=st)
        cur = base_off
        with torch.cuda.stream(st):
            for inp, local_rows, tail, local_bytes, want_rows, alloc_rows, alloc_bytes in specs:
                full = self.view(cur, (alloc_rows, *tail), inp.dtype)
                if local_rows > 0:
                    r0 = self.rank * local_rows
                    dst_local = full[r0 : r0 + local_rows]
                    if dst_local.data_ptr() != inp.data_ptr():
                        dst_local.copy_(inp, non_blocking=True)
                segs.append((cur, cur, local_bytes, local_bytes))
                outs.append(full[:want_rows])
                cur += alloc_bytes
        wait = self.allgather_async(segs, stream=st)
        wait(st)
        outs_tuple = tuple(outs)
        self._banded_lease_seq += 1
        lease = ExchangeLease(
            lease_id=self._banded_lease_seq,
            mesh=self,
            session=None,
            packed_view=outs_tuple[-1],
            ready_bands=0,
            byte_span=(base_off, cur),
            device=self.device,
            arena_kind="allgather",
            views=outs_tuple,
        )
        lease._mark_tail_finished(st)
        self._active_ag_leases.append(lease)
        return outs_tuple, lease

    def all_gather_into(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Synchronous-on-stream Zero-SM AllGather from ``src`` into ``dst`` (any size)."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        src_c = src.contiguous()
        local_bytes = src_c.numel() * src_c.element_size()
        if local_bytes == 0:
            return
        free_span = self._largest_free_ag_span()
        max_chunk = min(self._ag_end // 2, free_span) // self.world_size
        max_chunk &= ~4095
        if max_chunk <= 0:
            raise RuntimeError(
                "DirectMesh all_gather_into has no free staging page disjoint from unretired AG leases"
            )
        src_u8 = src_c.view(torch.uint8).reshape(-1)
        dst_is_contig = dst.is_contiguous()
        dst_buf = dst if dst_is_contig else torch.empty_like(dst, memory_format=torch.contiguous_format)
        dst_u8 = dst_buf.view(torch.uint8).reshape(self.world_size, local_bytes)
        off = 0
        while off < local_bytes:
            cbytes = min(max_chunk, local_bytes - off)
            slab_off = self._alloc_ag_block(self.world_size * cbytes, stream=st)
            slab_u8 = self.view(slab_off, (self.world_size, cbytes), torch.uint8)
            with torch.cuda.stream(st):
                slab_u8[self.rank].copy_(src_u8[off : off + cbytes], non_blocking=True)
            wait = self.allgather_async(((slab_off, slab_off, cbytes, cbytes),), stream=st)
            wait(st)
            with torch.cuda.stream(st):
                dst_u8[:, off : off + cbytes].copy_(slab_u8, non_blocking=True)
            off += cbytes
        if not dst_is_contig:
            with torch.cuda.stream(st):
                dst.copy_(dst_buf, non_blocking=True)

    @property
    def failed(self) -> bool:
        return self._closed or self._mesh is None or bool(self._lib.roce_mesh_failed(self._mesh))

    def error(self) -> str:
        if self._mesh is None:
            return "DirectMesh closed"
        raw = self._lib.roce_mesh_error(self._mesh)
        return raw.decode() if raw else ""

    def reduce_scatter_into(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        dim: int = 0,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Rank-order FP32-accumulated Zero-SM ReduceScatter from ``src`` into ``dst``."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        ndim = src.ndim
        d = dim if dim >= 0 else ndim + dim
        if d != 0:
            src_m = src.movedim(d, 0).contiguous()
            dst_m = torch.empty(
                (src_m.shape[0] // self.world_size, *src_m.shape[1:]),
                dtype=dst.dtype,
                device=dst.device,
            )
            self.reduce_scatter_into(dst_m, src_m, dim=0, stream=st)
            with torch.cuda.stream(st):
                dst.copy_(dst_m.movedim(0, d), non_blocking=True)
            return
        src_c = src.contiguous()
        total_elems = src_c.numel()
        if total_elems == 0:
            return
        if total_elems % self.world_size != 0:
            raise ValueError(
                f"DirectMesh reduce_scatter requires numel divisible by world_size={self.world_size}"
            )
        per_rank_elems = total_elems // self.world_size
        elem_size = src_c.element_size()
        self._prepare_general_exchange_arena(st)
        gen_base = self.general_exchange_arena_base
        gen_bytes = self.general_exchange_arena_bytes
        half_bytes = (gen_bytes // 2) & ~4095
        max_chunk_bytes = (half_bytes // (2 * self.world_size)) & ~4095
        if max_chunk_bytes < 4096:
            raise ValueError("DirectMesh general exchange sub-arena too small")
        max_chunk_elems = max(1, max_chunk_bytes // elem_size)
        send_2d = src_c.reshape(self.world_size, per_rank_elems)
        dst_is_contig = dst.is_contiguous()
        dst_buf = dst if dst_is_contig else torch.empty_like(dst, memory_format=torch.contiguous_format)
        dst_1d = dst_buf.reshape(per_rank_elems)
        is_float = src_c.is_floating_point()
        off = 0
        while off < per_rank_elems:
            c = min(max_chunk_elems, per_rank_elems - off)
            cbytes = c * elem_size
            slot_base = gen_base + self._ex_parity * half_bytes
            self._ex_parity ^= 1
            s_off = slot_base
            r_off = slot_base + ((self.world_size * cbytes + 4095) & ~4095)
            s_view = self.view(s_off, (self.world_size, c), src_c.dtype)
            r_view = self.view(r_off, (self.world_size, c), src_c.dtype)
            with torch.cuda.stream(st):
                for p in range(self.world_size):
                    if p == self.rank:
                        r_view[self.rank].copy_(send_2d[p, off : off + c], non_blocking=True)
                    else:
                        s_view[p].copy_(send_2d[p, off : off + c], non_blocking=True)
            wait = self.exchange_async(s_off, r_off, cbytes, cbytes, stream=st)
            wait(st)
            with torch.cuda.stream(st):
                if is_float and src_c.dtype != torch.float64:
                    acc = r_view[0].to(torch.float32)
                    for p in range(1, self.world_size):
                        acc.add_(r_view[p].to(torch.float32))
                    dst_1d[off : off + c].copy_(acc.to(dst_buf.dtype), non_blocking=True)
                else:
                    acc = r_view[0].clone()
                    for p in range(1, self.world_size):
                        acc.add_(r_view[p])
                    dst_1d[off : off + c].copy_(acc, non_blocking=True)
            off += c
        if not dst_is_contig:
            with torch.cuda.stream(st):
                dst.copy_(dst_buf, non_blocking=True)

    def all_reduce_into(
        self,
        tensor: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """In-place rank-order FP32-accumulated Zero-SM AllReduce on ``tensor``."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        numel = tensor.numel()
        if numel == 0:
            return
        nbytes = numel * tensor.element_size()
        if numel % self.world_size == 0 and nbytes >= 65536:
            per_rank = numel // self.world_size
            t_c = tensor if tensor.is_contiguous() else tensor.contiguous()
            reduced = torch.empty((per_rank,), dtype=t_c.dtype, device=t_c.device)
            self.reduce_scatter_into(reduced, t_c.reshape(self.world_size, per_rank), dim=0, stream=st)
            self.all_gather_into(t_c.reshape(self.world_size, per_rank), reduced, stream=st)
            if not tensor.is_contiguous():
                with torch.cuda.stream(st):
                    tensor.copy_(t_c, non_blocking=True)
            return
        t_c = tensor if tensor.is_contiguous() else tensor.contiguous()
        gathered = torch.empty((self.world_size, *t_c.shape), dtype=t_c.dtype, device=t_c.device)
        self.all_gather_into(gathered, t_c, stream=st)
        with torch.cuda.stream(st):
            if t_c.is_floating_point() and t_c.dtype != torch.float64:
                acc = gathered[0].to(torch.float32)
                for p in range(1, self.world_size):
                    acc.add_(gathered[p].to(torch.float32))
                tensor.copy_(acc.to(tensor.dtype), non_blocking=True)
            else:
                acc = gathered[0].clone()
                for p in range(1, self.world_size):
                    acc.add_(gathered[p])
                tensor.copy_(acc, non_blocking=True)

    def broadcast_into(
        self,
        tensor: torch.Tensor,
        src: int = 0,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """In-place Zero-SM Broadcast from ``src`` rank into ``tensor`` on all ranks."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes == 0:
            return
        free_span = self._largest_free_ag_span()
        max_chunk = min(self._ag_end // 2, free_span) // self.world_size
        max_chunk &= ~4095
        if max_chunk <= 0:
            raise RuntimeError(
                "DirectMesh all_gather_into has no free staging page disjoint from unretired AG leases"
            )
        t_is_contig = tensor.is_contiguous()
        t_buf = tensor if t_is_contig else tensor.contiguous()
        t_u8 = t_buf.view(torch.uint8).reshape(-1)
        off = 0
        while off < nbytes:
            cbytes = min(max_chunk, nbytes - off)
            slab_off = self._alloc_ag_block(self.world_size * cbytes, stream=st)
            slab_u8 = self.view(slab_off, (self.world_size, cbytes), torch.uint8)
            if self.rank == src:
                with torch.cuda.stream(st):
                    slab_u8[self.rank].copy_(t_u8[off : off + cbytes], non_blocking=True)
            wait = self.allgather_async(((slab_off, slab_off, cbytes, cbytes),), stream=st)
            wait(st)
            if self.rank != src:
                with torch.cuda.stream(st):
                    t_u8[off : off + cbytes].copy_(slab_u8[src], non_blocking=True)
            off += cbytes
        if not t_is_contig and self.rank != src:
            with torch.cuda.stream(st):
                tensor.copy_(t_buf, non_blocking=True)

    def exchange_into(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        *,
        copy_self: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Synchronous-on-stream Zero-SM AllToAll exchange ``send[p] -> peer p's recv[rank]``."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        assert send.shape[0] == self.world_size and recv.shape[0] == self.world_size
        peer_bytes = (send.numel() // self.world_size) * send.element_size()
        if peer_bytes == 0:
            return
        send_u8 = send.contiguous().view(torch.uint8).reshape(self.world_size, peer_bytes)
        recv_is_contig = recv.is_contiguous()
        recv_buf = recv if recv_is_contig else torch.empty_like(recv, memory_format=torch.contiguous_format)
        recv_u8 = recv_buf.view(torch.uint8).reshape(self.world_size, peer_bytes)
        if copy_self:
            with torch.cuda.stream(st):
                recv_u8[self.rank].copy_(send_u8[self.rank], non_blocking=True)
        # Fast path: if send and recv already live inside our registered slab
        # and do not overlap an active BandedExchange lease, zero copies!
        slab_base = self._dev_ptr.value
        s_off = send_u8.data_ptr() - slab_base
        r_off = recv_u8.data_ptr() - slab_base
        total = self.world_size * peer_bytes
        active_lease = self._active_banded_lease
        overlaps_active_banded = False
        if active_lease is not None and not active_lease.released:
            b_lo, b_hi = active_lease.byte_span
            if (s_off < b_hi and b_lo < s_off + total) or (
                r_off < b_hi and b_lo < r_off + total
            ):
                overlaps_active_banded = True
        if (
            not overlaps_active_banded
            and 0 <= s_off
            and s_off + total <= self.usable_bytes
            and 0 <= r_off
            and r_off + total <= self.usable_bytes
        ):
            wait = self.exchange_async(s_off, r_off, peer_bytes, peer_bytes, stream=st)
            wait(st)
            if not recv_is_contig:
                with torch.cuda.stream(st):
                    for p in range(self.world_size):
                        if copy_self or p != self.rank:
                            recv[p].copy_(recv_buf[p], non_blocking=True)
            return
        # Chunked path for arbitrary device tensors; uses the dedicated general
        # exchange sub-arena [general_exchange_arena_base, usable_bytes), strictly
        # disjoint from BandedExchange [banded_arena_base, general_exchange_arena_base).
        self._prepare_general_exchange_arena(st)
        gen_base = self.general_exchange_arena_base
        gen_bytes = self.general_exchange_arena_bytes
        half_bytes = (gen_bytes // 2) & ~4095
        max_peer = (half_bytes // (2 * self.world_size)) & ~4095
        if max_peer < 4096:
            raise ValueError("DirectMesh general exchange sub-arena too small")
        off = 0
        while off < peer_bytes:
            cbytes = min(max_peer, peer_bytes - off)
            slot_base = gen_base + self._ex_parity * half_bytes
            self._ex_parity ^= 1
            s_slab_off = slot_base
            r_slab_off = slot_base + ((self.world_size * cbytes + 4095) & ~4095)
            s_view = self.view(s_slab_off, (self.world_size, cbytes), torch.uint8)
            r_view = self.view(r_slab_off, (self.world_size, cbytes), torch.uint8)
            with torch.cuda.stream(st):
                for p in range(self.world_size):
                    if p != self.rank:
                        s_view[p].copy_(send_u8[p, off : off + cbytes], non_blocking=True)
            wait = self.exchange_async(s_slab_off, r_slab_off, cbytes, cbytes, stream=st)
            wait(st)
            with torch.cuda.stream(st):
                for p in range(self.world_size):
                    if p != self.rank:
                        recv_u8[p, off : off + cbytes].copy_(r_view[p], non_blocking=True)
            off += cbytes
        if not recv_is_contig:
            with torch.cuda.stream(st):
                for p in range(self.world_size):
                    if copy_self or p != self.rank:
                        recv[p].copy_(recv_buf[p], non_blocking=True)

    def can_banded_exchange(
        self,
        bands: int,
        local_rows: int,
        row_shape: Sequence[int],
        dtype: torch.dtype,
    ) -> bool:
        """Whether a ``bands``-way ping-pong Zero-SM exchange fits the exchange arena."""
        if (
            self._closed
            or self._mesh is None
            or bands < 2
            or local_rows <= 0
            or self._lib.roce_mesh_worker_active(self._mesh) == 0
        ):
            return False
        elems = int(local_rows)
        for d in row_shape:
            elems *= int(d)
        peer_bytes = elems * dtype.itemsize
        if peer_bytes <= 0:
            return False
        band_bytes = self.world_size * peer_bytes
        send_stride = (band_bytes + 4095) & ~4095
        total_need = 2 * send_stride + bands * band_bytes
        return total_need <= self._max_banded_bytes

    def banded_exchange(
        self,
        bands: int,
        local_rows: int,
        row_shape: Sequence[int],
        dtype: torch.dtype,
    ) -> BandedExchange:
        """Allocate a reusable Zero-SM ping-pong banded exchange in the UMA slab.

        Each band ``b`` writes peer blocks into ``session.send_buf(b)``, launches
        RDMA via ``session.launch(b)``, and writes this rank's own block directly
        into ``session.recv_self_buf(b)``. ``session.finish()`` awaits the final
        bands in hardware (``cuStreamWaitValue64_v2``) and returns the contiguous
        zero-copy ``(bands, world, local_rows, *row_shape)`` slab view.
        """
        if not self.can_banded_exchange(bands, local_rows, row_shape, dtype):
            raise ValueError(
                f"DirectMesh banded_exchange(bands={bands}, local_rows={local_rows}, "
                f"row_shape={tuple(row_shape)}, dtype={dtype}) does not fit banded "
                f"exchange sub-arena ({self._max_banded_bytes} B)"
            )
        row_dims = tuple(int(d) for d in row_shape)
        elems = int(local_rows)
        for d in row_dims:
            elems *= d
        band_bytes = self.world_size * elems * dtype.itemsize
        send_stride = (band_bytes + 4095) & ~4095
        total_need = 2 * send_stride + int(bands) * band_bytes
        self._prepare_new_banded_session(total_need)
        session = BandedExchange(self, bands, local_rows, row_dims, dtype)
        self.create_banded_lease(session, ready_bands=0, device=self.device)
        return session

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        if self._mesh:
            self._lib.roce_mesh_destroy(self._mesh)
            self._mesh = None
        if self._host_ptr and self._host_ptr.value:
            if getattr(self, "_mmap_bytes", 0):
                self._libcudart.cudaHostUnregister(self._host_ptr)
                if self._libc is not None:
                    self._libc.munmap(self._host_ptr, self._mmap_bytes)
                self._mmap_bytes = 0
            else:
                self._libcudart.cudaFreeHost(self._host_ptr)
            self._host_ptr = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class BandedExchange:
    """Double-buffered ping-pong Zero-SM banded AllToAll session on ``DirectMesh``."""

    def __init__(
        self,
        mesh: DirectMesh,
        bands: int,
        local_rows: int,
        row_shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> None:
        self.mesh = mesh
        self.bands = int(bands)
        self.world_size = mesh.world_size
        self.rank = mesh.rank
        self.local_rows = int(local_rows)
        self.row_shape = row_shape
        self.dtype = dtype

        elems = self.local_rows
        for d in row_shape:
            elems *= d
        self.peer_bytes = elems * dtype.itemsize
        self.band_bytes = self.world_size * self.peer_bytes
        send_stride = (self.band_bytes + 4095) & ~4095
        ex_base = mesh.banded_arena_base
        self.total_bytes = 2 * send_stride + self.bands * self.band_bytes
        self.byte_span = (ex_base, ex_base + self.total_bytes)
        self.lease: ExchangeLease | None = None
        self._send_offs = (ex_base, ex_base + send_stride)
        self._recv_base = ex_base + 2 * send_stride
        self._send_bufs = (
            mesh.view(self._send_offs[0], (self.world_size, self.local_rows, *row_shape), dtype),
            mesh.view(self._send_offs[1], (self.world_size, self.local_rows, *row_shape), dtype),
        )
        self.recv_buf = mesh.view(
            self._recv_base, (self.bands, self.world_size, self.local_rows, *row_shape), dtype
        )
        self._waits: list[Callable[[torch.cuda.Stream | None], None] | None] = [None] * self.bands

    def send_buf(
        self, band_idx: int, stream: torch.cuda.Stream | None = None
    ) -> torch.Tensor:
        """Return the ``(world, local_rows, *row_shape)`` ping-pong send view for
        ``band_idx``, first awaiting ``band_idx - 2`` in hardware when reusing a slot."""
        if band_idx >= 2:
            prev = self._waits[band_idx - 2]
            if prev is not None:
                prev(stream)
                self._waits[band_idx - 2] = None
        return self._send_bufs[band_idx & 1]

    def recv_self_buf(self, band_idx: int) -> torch.Tensor:
        """Return this rank's ``(local_rows, *row_shape)`` receive slot for ``band_idx``."""
        return self.recv_buf[band_idx, self.rank]

    def launch(
        self, band_idx: int, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Trigger Zero-SM RoCE AllToAll exchange for ``band_idx`` on ``stream``."""
        self._waits[band_idx] = self.mesh.exchange_async(
            self._send_offs[band_idx & 1],
            self._recv_base + band_idx * self.band_bytes,
            self.peer_bytes,
            self.peer_bytes,
            stream=stream,
        )

    def finish(self, stream: torch.cuda.Stream | None = None) -> torch.Tensor:
        """Await any remaining in-flight bands in hardware and return ``recv_buf``."""
        for idx, wait in enumerate(self._waits):
            if wait is not None:
                wait(stream)
                self._waits[idx] = None
        if self.lease is not None:
            self.lease._mark_tail_finished(stream)
        return self.recv_buf

    def activate_tail_lease(
        self,
        *,
        ready_bands: int,
        device: torch.device | None = None,
    ) -> ExchangeLease:
        """Return this session's ``ExchangeLease`` configured for tail-band overlap."""
        lease = self.lease
        if lease is None:
            lease = self.mesh.create_banded_lease(
                self, ready_bands=ready_bands, device=device
            )
        else:
            lease.ready_bands = int(ready_bands)
            if device is not None:
                lease.device = device
        return lease

    def release(self, stream: torch.cuda.Stream | None = None) -> None:
        """Finish and retire this session's ``ExchangeLease`` immediately."""
        lease = self.lease
        if lease is not None:
            self.lease = None
            lease.release(stream)
        else:
            self.finish(stream)
