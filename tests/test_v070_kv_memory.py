# SPDX-License-Identifier: Apache-2.0
"""Offline stdlib-only + C/C++ verification suite for v0.7.0 UMA Carveout, Engram Rightsize & Streaming kvpeer."""

from __future__ import annotations

import ctypes
import errno
import http.client
import importlib
import json
import mmap
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCH_PKG_PARENT = REPO_ROOT / "patches"
for _p in (str(REPO_ROOT), str(PATCH_PKG_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _compile_csrc_targets() -> tuple[Path | None, Path | None]:
    """Compile ``libengram_lru_cache.so`` and ``libkv_nvme_store.so`` if C++17 toolchain exists."""
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    make_bin = shutil.which("make")
    if cxx is None or make_bin is None:
        return None, None
    csrc_dir = REPO_ROOT / "csrc"
    proc = subprocess.run(
        [make_bin, "-C", str(csrc_dir), "libengram_lru_cache.so", "libkv_nvme_store.so"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"csrc C++17 build failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    engram_so = csrc_dir / "build" / "libengram_lru_cache.so"
    kv_so = csrc_dir / "build" / "libkv_nvme_store.so"
    return (
        engram_so if engram_so.is_file() else None,
        kv_so if kv_so.is_file() else None,
    )


class _MockCarveoutTensor:
    """Pure-Python stand-in for a contiguous CUDA uint8/int32 carveout tensor view."""

    def __init__(
        self,
        backing: bytearray,
        base_ptr: int,
        *,
        offset: int = 0,
        nbytes: int | None = None,
        elem_size: int = 1,
        is_cuda: bool = True,
        contiguous: bool = True,
    ) -> None:
        self._backing = backing
        self._base_ptr = int(base_ptr)
        self._offset = int(offset)
        self._nbytes = len(backing) - self._offset if nbytes is None else int(nbytes)
        self._elem_size = int(elem_size)
        self.is_cuda = bool(is_cuda)
        self._contiguous = bool(contiguous)
        self.device = SimpleNamespace(type="cuda" if is_cuda else "cpu", index=0)

    def data_ptr(self) -> int:
        return self._base_ptr + self._offset

    def numel(self) -> int:
        return self._nbytes // self._elem_size

    def element_size(self) -> int:
        return self._elem_size

    def is_contiguous(self) -> bool:
        return self._contiguous

    def detach(self) -> "_MockCarveoutTensor":
        return self

    def view_int32(self) -> "_MockCarveoutTensor":
        return _MockCarveoutTensor(
            self._backing,
            self._base_ptr,
            offset=self._offset,
            nbytes=self._nbytes,
            elem_size=4,
            is_cuda=self.is_cuda,
            contiguous=self._contiguous,
        )

    def tobytes(self) -> bytes:
        return bytes(self._backing[self._offset : self._offset + self._nbytes])


class _MockParameter:
    def __init__(self, data: _MockCarveoutTensor, requires_grad: bool = False) -> None:
        self.data = data
        self.requires_grad = requires_grad
        self.is_cuda = data.is_cuda

    def data_ptr(self) -> int:
        return self.data.data_ptr()

    def is_contiguous(self) -> bool:
        return self.data.is_contiguous()

    def numel(self) -> int:
        return self.data.numel()

    def element_size(self) -> int:
        return self.data.element_size()


class _MockModule:
    def __init__(self) -> None:
        self._params: dict[str, _MockParameter] = {}
        self._children: dict[str, "_MockModule"] = {}

    def register_parameter(self, name: str, param: _MockParameter) -> None:
        self._params[name] = param
        setattr(self, name, param)

    def add_child(self, name: str, mod: "_MockModule") -> None:
        self._children[name] = mod

    def named_parameters(self, prefix: str = "") -> list[tuple[str, _MockParameter]]:
        out: list[tuple[str, _MockParameter]] = []
        for k, p in self._params.items():
            full = f"{prefix}.{k}" if prefix else k
            out.append((full, p))
        for ck, child in self._children.items():
            c_pref = f"{prefix}.{ck}" if prefix else ck
            out.extend(child.named_parameters(c_pref))
        return out


class _MockCarveoutEntry:
    def __init__(self, ptr: int, nbytes: int, cacheable: bool) -> None:
        self.pointer = SimpleNamespace(value=int(ptr))
        self.nbytes = int(nbytes)
        self.cacheable = bool(cacheable)
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _MockDisplayCarveoutModule:
    """Deterministic simulation of ``spark_ds41.worker.display_carveout``."""

    def __init__(
        self,
        *,
        usable_mib: int = 1968,
        preheld_mib: int = 1350,
        best_effort: bool = False,
        over_reserved: bool = True,
        is_required: bool = True,
        inject_overlap: bool = False,
        inject_unaligned: bool = False,
    ) -> None:
        self._GRANULE = 2 * 1024 * 1024
        self._CONSOLE_HEADROOM_BYTES = 64 * 1024 * 1024
        self._MAX_TOTAL_BYTES = 1968 * 1024 * 1024
        self._usable_bytes = int(usable_mib) * 1024 * 1024
        self._best_effort_carveout = bool(best_effort)
        self._reserve_over_reserved = over_reserved
        self._is_required = bool(is_required)
        self._inject_overlap = bool(inject_overlap)
        self._inject_unaligned = bool(inject_unaligned)
        self._next_ptr = 0x7000_0000_0000
        self._carveouts: list[_MockCarveoutEntry] = []
        self.alloc_calls: list[dict[str, object]] = []
        if preheld_mib > 0:
            pre_bytes = int(preheld_mib) * 1024 * 1024
            self._carveouts.append(_MockCarveoutEntry(self._next_ptr, pre_bytes, True))
            self._next_ptr += pre_bytes

    def required(self) -> bool:
        return self._is_required and self._reserve_over_reserved is not False

    def _probe_carveout_capacity(self, device_index: int) -> int:  # noqa: ARG002
        return self._usable_bytes

    def total_bytes(self) -> int:
        return sum(c.nbytes for c in self._carveouts if not c.closed)

    def holds(self, tensor: _MockCarveoutTensor) -> bool:
        if not getattr(tensor, "is_cuda", False):
            return False
        p = int(tensor.data_ptr())
        return any(
            (not c.closed) and (c.pointer.value <= p < c.pointer.value + c.nbytes)
            for c in self._carveouts
        )

    def allocate(
        self,
        shape: tuple[int, ...],
        dtype: object,  # noqa: ARG002
        device: object,  # noqa: ARG002
        *,
        optional: bool = False,
        cacheable: bool = True,
    ) -> _MockCarveoutTensor | None:
        nb = int(shape[0])
        rounded = ((nb + self._GRANULE - 1) // self._GRANULE) * self._GRANULE
        if self.total_bytes() + rounded > min(self._usable_bytes, self._MAX_TOTAL_BYTES):
            return None
        ptr = self._carveouts[0].pointer.value if (self._inject_overlap and self._carveouts) else self._next_ptr
        if self._inject_unaligned:
            ptr += 4096
        self._next_ptr += rounded
        entry = _MockCarveoutEntry(ptr, rounded, cacheable)
        self._carveouts.append(entry)
        self.alloc_calls.append({"nbytes": nb, "optional": optional, "cacheable": cacheable})
        # Use small backing bytearray for checksum tests when huge 270 MiB is simulated,
        # or exact backing when <= 8 MiB.
        backing_len = nb if nb <= 8 * 1024 * 1024 else 65536
        backing = bytearray((i * 17 + 3) & 0xFF for i in range(backing_len))
        t = _MockCarveoutTensor(backing, ptr, nbytes=nb, elem_size=1, is_cuda=True)
        return t


class TestV070KVMemoryOfflineAndNative(unittest.TestCase):
    engram_so: Path | None = None
    kv_so: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.engram_so, cls.kv_so = _compile_csrc_targets()

    def test_01_all_v070_flags_default_zero_and_stdlib_only_imports(self) -> None:
        """All v0.7.0 flags default to 0; zero eager numpy/torch imports; zero import threads."""
        env_keys = (
            "SPARK_V070_MTP_FRM",
            "SPARK_V070_MTP_FRM_CACHEABLE",
            "SPARK_V070_ENGRAM_RIGHTSIZE",
            "SPARK_V070_ENGRAM_PAR_QD",
            "SPARK_V070_KVPEER_STREAM",
            "SPARK_ENGRAM_SLRU_BUDGET_MIB",
        )
        saved_env = {k: os.environ.pop(k, None) for k in env_keys}
        mod_names = (
            "patches.spark_ds41_trellismx.mtp_carveout",
            "patches.spark_ds41_trellismx.engram_slru_patch",
            "patches.spark_ds41_trellismx.nvme_kv_connector",
            "scripts.kvpeer_v070",
        )
        saved_mods = {m: sys.modules.pop(m, None) for m in mod_names}
        try:
            with mock.patch.dict(sys.modules, {"numpy": None, "torch": None}):
                t_before = threading.active_count()
                mods = {m: importlib.import_module(m) for m in mod_names}
                t_after = threading.active_count()
                self.assertEqual(
                    t_after,
                    t_before,
                    "Importing v0.7.0 modules must spawn zero background threads!",
                )

                mtp = mods["patches.spark_ds41_trellismx.mtp_carveout"]
                esp = mods["patches.spark_ds41_trellismx.engram_slru_patch"]
                nvc = mods["patches.spark_ds41_trellismx.nvme_kv_connector"]
                kvp = mods["scripts.kvpeer_v070"]

                self.assertFalse(mtp.is_mtp_frm_enabled())
                self.assertFalse(mtp.is_mtp_frm_cacheable())
                self.assertFalse(nvc.is_v070_kvpeer_stream_enabled())
                self.assertFalse(kvp.is_kvpeer_stream_enabled())
                self.assertEqual(esp.resolve_engram_par_qd(None), 256)
                self.assertEqual(esp.resolve_engram_par_qd("0"), 256)

                # Verify `resolve_v070_engram_rightsize_config` in `patches/v061_upstream/engram.py`
                # via AST extraction under blocked numpy/torch!
                import ast

                engram_src = (REPO_ROOT / "patches" / "v061_upstream" / "engram.py").read_text(
                    encoding="utf-8"
                )
                tree = ast.parse(engram_src)
                ns: dict[str, object] = {
                    "os": os,
                    "_PLE_CACHE_MAX_LOOKUPS": 4096,
                    "_PLE_DEFAULT_PAR_QD": 256,
                }
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and node.name == "resolve_v070_engram_rightsize_config":
                        mod_ast = ast.Module(body=[node], type_ignores=[])
                        exec(compile(mod_ast, "engram.py", "exec"), ns)
                        break
                fn = ns["resolve_v070_engram_rightsize_config"]
                assert callable(fn)
                cfg_def = fn(8320, 12)
                self.assertEqual(cfg_def["rightsize_enabled"], False)
                self.assertEqual(cfg_def["par_qd_configured"], 0)
                self.assertEqual(cfg_def["par_qd_effective"], 256)
                self.assertEqual(cfg_def["effective_miss_cap"], 8320 * 24)
                self.assertEqual(cfg_def["omit_scales_slab"], False)

                os.environ["SPARK_V070_ENGRAM_RIGHTSIZE"] = "1"
                os.environ["SPARK_V070_ENGRAM_PAR_QD"] = "64"
                cfg_on = fn(8320, 12, packed=False, pin_scales=True)
                self.assertEqual(cfg_on["rightsize_enabled"], True)
                self.assertEqual(cfg_on["par_qd_effective"], 64)
                self.assertEqual(cfg_on["effective_miss_cap"], 8320 * 12)
                self.assertEqual(cfg_on["omit_scales_slab"], True)
                cfg_packed = fn(8320, 12, packed=True, pin_scales=True)
                self.assertEqual(cfg_packed["omit_scales_slab"], False)
        finally:
            for m, orig in saved_mods.items():
                parent_name, _, child_name = m.rpartition(".")
                parent_mod = sys.modules.get(parent_name) if parent_name else None
                if orig is not None:
                    sys.modules[m] = orig
                    if parent_mod is not None:
                        setattr(parent_mod, child_name, orig)
                else:
                    sys.modules.pop(m, None)
                    if parent_mod is not None and hasattr(parent_mod, child_name):
                        delattr(parent_mod, child_name)
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_02_mtp_carveout_eligibility_bios_reject_cacheable_ownership_and_checksum(self) -> None:
        from patches.spark_ds41_trellismx import mtp_carveout as mc

        mc.reset_mtp_carveout_ledger_for_tests()
        mock_torch = SimpleNamespace(
            uint8="uint8",
            nn=SimpleNamespace(Parameter=_MockParameter),
            cuda=SimpleNamespace(current_device=lambda: 0),
        )
        w2_bytes = 270 * 1024 * 1024  # Exact 270.00 MiB MTP w2_trellis

        # 1. Default SPARK_V070_MTP_FRM=0 -> strict no-op
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARK_V070_MTP_FRM", None)
            dc0 = _MockDisplayCarveoutModule()
            buf, meta = mc.maybe_allocate_mtp_w2(
                40, "w2_trellis", w2_bytes, "cuda:0", _dc_mod=dc0, _torch_mod=mock_torch
            )
            self.assertIsNone(buf)
            self.assertEqual(meta["status"], "disabled")
            self.assertEqual(len(dc0.alloc_calls), 0)

        # 2. Enabled SPARK_V070_MTP_FRM=1: ONLY layer_idx in (40, 41) + w2_trellis accepted!
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ,
            {
                "SPARK_V070_MTP_FRM": "1",
                "SPARK_V070_MTP_FRM_CACHEABLE": "0",
                "SPARK_V070_MTP_FRM_MIN_SPARE_MIB": "32",
            },
            clear=False,
        ):
            fb0_dir = Path(tmp) / "fb0_headless"
            fb0_dir.mkdir()
            (fb0_dir / "stride").write_text("7680\n", encoding="utf-8")
            (fb0_dir / "virtual_size").write_text("1920,1080\n", encoding="utf-8")  # 8.3 MiB <= 64 MiB

            dc = _MockDisplayCarveoutModule(usable_mib=1968, preheld_mib=1350)

            # Ineligible layers & tensor names rejected before allocating
            for bad_layer, bad_name, bad_dev in (
                (0, "w2_trellis", "cuda:0"),
                (39, "w2_trellis", "cuda:0"),
                (42, "w2_trellis", "cuda:0"),  # mtp_02 strictly excluded!
                (40, "w13_trellis", "cuda:0"),
                (40, "w2_trellis", "cpu"),
            ):
                b_out, m_out = mc.maybe_allocate_mtp_w2(
                    bad_layer,
                    bad_name,
                    w2_bytes,
                    bad_dev,
                    _dc_mod=dc,
                    _torch_mod=mock_torch,
                    _sysfs_fb0_dir=fb0_dir,
                )
                self.assertIsNone(b_out)
                self.assertTrue(m_out["status"].startswith("ineligible"))

            # Layer 40 (mtp_00) + Layer 41 (mtp_01) fit cleanly (1350 + 540 = 1890 <= 1968 - 32 = 1936 MiB!)
            b40, m40 = mc.maybe_allocate_mtp_w2(
                40,
                "w2_trellis",
                4 * 1024 * 1024,
                "cuda:0",
                _dc_mod=dc,
                _torch_mod=mock_torch,
                _sysfs_fb0_dir=fb0_dir,
            )
            self.assertIsNotNone(b40)
            self.assertEqual(m40["status"], "allocated")
            self.assertFalse(m40["cacheable"])  # GPU_CACHEABLE_NO default!

            # Toggle SPARK_V070_MTP_FRM_CACHEABLE=1 for A/B DSpark test
            os.environ["SPARK_V070_MTP_FRM_CACHEABLE"] = "1"
            b41, m41 = mc.maybe_allocate_mtp_w2(
                41,
                "w2_trellis",
                4 * 1024 * 1024,
                "cuda:0",
                _dc_mod=dc,
                _torch_mod=mock_torch,
                _sysfs_fb0_dir=fb0_dir,
            )
            self.assertIsNotNone(b41)
            self.assertTrue(m41["cacheable"])

            # Register real Parameter ownership (including zero-copy int32 w2_stream view!)
            drafter_root = _MockModule()
            moe_40 = _MockModule()
            moe_41 = _MockModule()
            drafter_root.add_child("layers.0.mlp.experts", moe_40)
            drafter_root.add_child("layers.1.mlp.experts", moe_41)

            assert b40 is not None and b41 is not None
            self.assertTrue(
                mc.register_mtp_w2_ownership(
                    moe_40, b40.view_int32(), m40, _dc_mod=dc, _torch_mod=mock_torch
                )
            )
            self.assertTrue(
                mc.register_mtp_w2_ownership(
                    moe_41, b41.view_int32(), m41, _dc_mod=dc, _torch_mod=mock_torch
                )
            )

            # Simulate display_carveout.confirm_streamed_weights orphan check:
            # EVERY non-preheld carveout buffer MUST be owned by a named_parameter!
            named = dict(drafter_root.named_parameters())
            self.assertEqual(len(named), 2)
            for c_entry in dc._carveouts[1:]:
                self.assertTrue(
                    any(
                        c_entry.pointer.value <= p.data_ptr() < c_entry.pointer.value + c_entry.nbytes
                        for p in named.values()
                    ),
                    "Allocated MTP carveout buffer was orphaned!",
                )

            # Checksum verification passes, then fails immediately on 1-bit flip!
            ok_cs, errs_cs = mc.verify_registered_mtp_checksums(_torch_mod=mock_torch)
            self.assertTrue(ok_cs, f"Unexpected checksum errors: {errs_cs}")
            b40._backing[17] ^= 0x01
            ok_tamper, errs_tamper = mc.verify_registered_mtp_checksums(_torch_mod=mock_torch)
            self.assertFalse(ok_tamper)
            self.assertEqual(len(errs_tamper), 1)

            # 3. Rejections (when MemAvailable=4096 MiB permits fallback -> clean (None, meta)):
            # small BIOS 0ACUM028 (432 MiB), active >64 MiB fb0 scanout,
            # insufficient headroom, overlap, and unaligned pointers!
            mem_ok_path = Path(tmp) / "meminfo_4096m"
            mem_ok_path.write_text("MemTotal: 127600000 kB\nMemAvailable: 4194304 kB\n", encoding="utf-8")

            dc_small_bios = _MockDisplayCarveoutModule(
                usable_mib=432, preheld_mib=0, best_effort=True, over_reserved=False
            )
            b_bios, m_bios = mc.maybe_allocate_mtp_w2(
                40,
                "w2_trellis",
                w2_bytes,
                "cuda:0",
                _dc_mod=dc_small_bios,
                _torch_mod=mock_torch,
                _sysfs_fb0_dir=fb0_dir,
                _meminfo_path=mem_ok_path,
            )
            self.assertIsNone(b_bios)
            self.assertIn("rejected", m_bios["status"])
            self.assertTrue(m_bios["fallback_permitted"])

            fb0_huge = Path(tmp) / "fb0_8k_gui"
            fb0_huge.mkdir()
            (fb0_huge / "stride").write_text("30720\n", encoding="utf-8")
            (fb0_huge / "virtual_size").write_text("7680,4320\n", encoding="utf-8")  # 126.6 MiB > 64 MiB
            dc_gui = _MockDisplayCarveoutModule(usable_mib=1968, preheld_mib=1350)
            b_gui, m_gui = mc.maybe_allocate_mtp_w2(
                40,
                "w2_trellis",
                w2_bytes,
                "cuda:0",
                _dc_mod=dc_gui,
                _torch_mod=mock_torch,
                _sysfs_fb0_dir=fb0_huge,
                _meminfo_path=mem_ok_path,
            )
            self.assertIsNone(b_gui)
            self.assertEqual(m_gui["status"], "rejected_active_display_scanout")

            dc_tight = _MockDisplayCarveoutModule(usable_mib=1968, preheld_mib=1720)
            b_tight, m_tight = mc.maybe_allocate_mtp_w2(
                40,
                "w2_trellis",
                w2_bytes,
                "cuda:0",
                _dc_mod=dc_tight,
                _torch_mod=mock_torch,
                _sysfs_fb0_dir=fb0_dir,
                _meminfo_path=mem_ok_path,
            )
            self.assertIsNone(b_tight)
            self.assertEqual(m_tight["status"], "rejected_insufficient_headroom")

            for bad_dc in (
                _MockDisplayCarveoutModule(usable_mib=1968, preheld_mib=1350, inject_overlap=True),
                _MockDisplayCarveoutModule(usable_mib=1968, preheld_mib=1350, inject_unaligned=True),
            ):
                b_bad, m_bad = mc.maybe_allocate_mtp_w2(
                    40,
                    "w2_trellis",
                    4 * 1024 * 1024,
                    "cuda:0",
                    _dc_mod=bad_dc,
                    _torch_mod=mock_torch,
                    _sysfs_fb0_dir=fb0_dir,
                    _meminfo_path=mem_ok_path,
                )
                self.assertIsNone(b_bad)
                self.assertEqual(m_bad["status"], "rejected_post_alloc_validation")
                self.assertEqual(len(bad_dc._carveouts), 1)  # Bad entry popped & closed!

    def test_03_engram_rightsize_miss_cap_par_qd_and_omit_scales_c99_and_cpp(self) -> None:
        from patches.spark_ds41_trellismx.engram_slru_patch import (
            READER_PATCH_MARKER,
            main as patch_cli_main,
            patch_reader_source,
            patch_row_plan_source,
            resolve_engram_par_qd,
        )

        # 1. Power-of-2 PAR_QD clamping
        self.assertEqual(resolve_engram_par_qd(None), 256)
        self.assertEqual(resolve_engram_par_qd("0"), 256)
        self.assertEqual(resolve_engram_par_qd("-5"), 256)
        self.assertEqual(resolve_engram_par_qd("64"), 64)
        self.assertEqual(resolve_engram_par_qd("100"), 64)
        self.assertEqual(resolve_engram_par_qd("8"), 16)
        self.assertEqual(resolve_engram_par_qd("512"), 256)

        cc_bin = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc_bin, "C99 compiler required for _row_plan.h / _reader.c verification")
        assert cc_bin is not None

        with tempfile.TemporaryDirectory() as tmp:
            # 2. Patch & compile realistic `_reader.c` under `-std=c99 -Wall -Wextra -Werror`
            reader_stub = """#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>

#define PLE_BLOCK 4096u
#define PLE_READ_MAX 65536u
#define PLE_PAR_QD 256u

struct io_uring { int dummy; };
struct io_uring_params { unsigned flags; };
typedef struct { char *buffer; size_t job; size_t done; } slot_t;
typedef struct { struct { size_t miss_count; const char *miss_src_weights; } plan; } reader_t;
typedef struct { char message[128]; } failure_t;

static inline int io_uring_queue_init_params(unsigned qd, struct io_uring *r, struct io_uring_params *p) {
    r->dummy = (int)(qd + p->flags);
    return 0;
}
static inline int io_uring_register_buffers(struct io_uring *r, const struct iovec *iov, unsigned nr) {
    (void)r; (void)iov;
    return (nr >= 16u && nr <= PLE_PAR_QD) ? 0 : -1;
}
static inline void io_uring_queue_exit(struct io_uring *r) { r->dummy = 0; }

typedef struct {
    struct io_uring ring;
    bool ring_ready;
    bool failed_init;
    char *buffers;
    slot_t slots[PLE_PAR_QD];
    struct iovec iovecs[PLE_PAR_QD];
    unsigned free_slots[PLE_PAR_QD];
    reader_t *reader;
    size_t job_begin;
    size_t job_end;
    failure_t failure;
} ple_lane_t;

static bool ple_lane_init(ple_lane_t *lane) {
    if (lane->ring_ready) return true;
    if (lane->failed_init) return false;
    if (posix_memalign((void **)&lane->buffers, PLE_BLOCK,
                       (size_t)PLE_PAR_QD * PLE_READ_MAX) != 0) {
        lane->failed_init = true;
        return false;
    }
    for (unsigned i = 0; i < PLE_PAR_QD; i++) {
        lane->slots[i].buffer = lane->buffers + (size_t)i * PLE_READ_MAX;
        lane->iovecs[i].iov_base = lane->slots[i].buffer;
        lane->iovecs[i].iov_len = PLE_READ_MAX;
    }
    static const unsigned flag_candidates[] = { 0u };
    int err = -EINVAL;
    for (size_t fi = 0; fi < sizeof(flag_candidates) / sizeof(flag_candidates[0]); fi++) {
        struct io_uring_params params;
        memset(&params, 0, sizeof(params));
        params.flags = flag_candidates[fi];
        err = io_uring_queue_init_params(PLE_PAR_QD, &lane->ring, &params);
        if (err == 0) break;
    }
    if (err < 0) {
        free(lane->buffers);
        lane->buffers = NULL;
        lane->failed_init = true;
        return false;
    }
    if (io_uring_register_buffers(&lane->ring, lane->iovecs, PLE_PAR_QD) < 0) {
        io_uring_queue_exit(&lane->ring);
        free(lane->buffers);
        lane->buffers = NULL;
        lane->failed_init = true;
        return false;
    }
    lane->ring_ready = true;
    return true;
}

static inline bool ple_lane_prep(ple_lane_t *l, unsigned s, bool f) { (void)l; (void)s; (void)f; return true; }

unsigned test_run_lane(ple_lane_t *lane) {
    if (!ple_lane_init(lane)) return 0u;
    size_t next = lane->job_begin;
    const size_t end = lane->job_end;
    unsigned prepared = 0;
    for (unsigned i = 0; i < PLE_PAR_QD; i++) lane->free_slots[i] = i;

    size_t rem = end - next;
    unsigned init_n = rem < PLE_PAR_QD ? (unsigned)rem : PLE_PAR_QD;
    for (unsigned i = 0; i < init_n; i++) {
        unsigned slot = lane->free_slots[i];
        lane->slots[slot].job = next++;
        lane->slots[slot].done = 0;
        if (!ple_lane_prep(lane, slot, true)) break;
        prepared++;
    }
    return prepared;
}
"""
            patched_reader = patch_reader_source(reader_stub)
            self.assertIn(READER_PATCH_MARKER, patched_reader)
            reader_c_path = Path(tmp) / "_reader.c"
            reader_c_path.write_text(reader_stub, encoding="utf-8")

            # Also create full 1221 `_row_plan.h` with `pinned_scales`, `fast_shard0`, `phys_id`
            row_plan_1221 = """#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PLE_CACHE_MAX_LOOKUPS 16u
#define PLE_STEP_DEDUP_SLOTS 64u
#define PLE_NO_MISS 0xFFFFFFFFu

typedef struct {
    int64_t shard;
    bool scale;
    char *pinned_scales;
} ple_source_t;

static inline int ple_source_compare(const void *lhs, const void *rhs) {
    const ple_source_t *a = (const ple_source_t *)lhs;
    const ple_source_t *b = (const ple_source_t *)rhs;
    if (a->shard != b->shard) return a->shard < b->shard ? -1 : 1;
    return (int)a->scale - (int)b->scale;
}

static inline size_t ple_cache_set_index(int64_t id, size_t mask) {
    return ((size_t)id) & mask;
}

typedef struct {
    int64_t shard_rows;
    size_t max_lookups;
    size_t max_owned_lookups;
    size_t weight_bytes;
    size_t scale_bytes;
    bool packed;
    bool pin_scales;
    ple_source_t *sources;
    size_t source_count;
    size_t cache_sets;
    size_t cache_populated;
    size_t miss_count;
    size_t job_count;
    bool has_staged_misses;
    bool miss_is_prefill;
    const char *miss_src_weights;
    const char *miss_src_scales;
    void *miss_weights;
    uint32_t *miss_lookups;
    int64_t *miss_ids;
    void *miss_scales;
    uint64_t cache_hits, cache_misses;
} ple_plan_t;

static inline void ple_stash_job(ple_plan_t *reader, size_t j) { (void)reader; (void)j; }

static inline void ple_plan_release(ple_plan_t *reader) {
    free(reader->miss_lookups);
    free(reader->miss_ids);
    free(reader->miss_weights);
    free(reader->miss_scales);
}

static inline int ple_plan_init(ple_plan_t *reader, size_t max_lookups, size_t cache_rows) {
    if (cache_rows > 0) {
        (void)reader;
    }
    return 0;
}

static inline void ple_cache_commit(ple_plan_t *reader) {
    if (!reader->miss_count) return;
    const char *w_base = reader->miss_src_weights;
    const char *s_base = reader->miss_src_scales;
    bool is_prefill = reader->miss_is_prefill;
    (void)w_base; (void)s_base; (void)is_prefill;
}

static inline void ple_plan_1221(
        ple_plan_t *reader, const char *ids, size_t count,
        bool ids_compact, char *dst_weights, char *dst_scales, bool dst_is_cached) {
    int64_t step_seen_id[PLE_STEP_DEDUP_SLOTS];
    memset(step_seen_id, 0xff, sizeof(step_seen_id));
    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;
    bool use_cache = reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_cache;
    (void)check_cache;
    int planes = reader->scale_bytes ? 2 : 1;
    bool fast_shard0 = reader->source_count >= (size_t)planes &&
                       reader->sources[0].shard == 0 && !reader->sources[0].scale &&
                       (planes == 1 || (reader->sources[1].shard == 0 && reader->sources[1].scale));
    for (size_t slot = 0; slot < count; slot++) {
        int64_t id = 0;
        memcpy(&id, ids + slot * sizeof(int64_t), sizeof(id));
        int64_t phys_id = id;
        uint32_t frag_miss = PLE_NO_MISS;
        if (use_cache) {
            (void)frag_miss;
        }
        /* Simulate disk + pinned_scales read on miss */
        if (dst_weights) {
            memset(dst_weights + slot * 256u, (int)(0x40 + (id & 0x3F)), 256u);
        }
        if (dst_scales && reader->scale_bytes == 8u && fast_shard0 && reader->sources[1].pinned_scales) {
            const char *sc = reader->sources[1].pinned_scales + (size_t)phys_id * 8u;
            memcpy(dst_scales + slot * 8u, sc, 8u);
            if (fill_cache && frag_miss != PLE_NO_MISS && !dst_is_cached) {
                memcpy((char *)reader->miss_scales + (size_t)frag_miss * 8u, sc, 8u);
            }
        }
        if (frag_miss != PLE_NO_MISS && dst_weights) {
            memcpy((char *)reader->miss_weights + (size_t)frag_miss * 256u, dst_weights + slot * 256u, 256u);
            reader->has_staged_misses = true;
        }
    }
}
"""
            row_plan_path = Path(tmp) / "_row_plan.h"
            row_plan_path.write_text(row_plan_1221, encoding="utf-8")

            # Verify CLI `main([_row_plan.h])` patches BOTH `_row_plan.h` AND sibling `_reader.c` idempotently!
            self.assertEqual(patch_cli_main([str(row_plan_path)]), 0)
            self.assertIn("SPARK_DS41_SLRU_PATCHED", row_plan_path.read_text(encoding="utf-8"))
            self.assertIn(READER_PATCH_MARKER, reader_c_path.read_text(encoding="utf-8"))
            self.assertEqual(patch_cli_main([str(row_plan_path)]), 0)

            # Compile patched `_reader.c` with `-std=c99 -Wall -Wextra -Werror`!
            proc_rd = subprocess.run(
                [cc_bin, "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(reader_c_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_rd.returncode, 0, f"_reader.c C99 -Werror failed:\n{proc_rd.stderr}")

            # 3. If C++ `libengram_lru_cache.so` is compiled, link & run a real C99 binary executing
            # `ple_plan_init` + `ple_plan_1221` + `ple_cache_commit` with `SPARK_V070_ENGRAM_RIGHTSIZE=1`!
            if self.engram_so is not None:
                lib = ctypes.CDLL(str(self.engram_so))

                class _CfgV2(ctypes.Structure):
                    _fields_ = [
                        ("capacity_rows", ctypes.c_uint64),
                        ("num_shards", ctypes.c_uint32),
                        ("protected_fraction", ctypes.c_float),
                        ("prefill_doorkeeper", ctypes.c_uint32),
                        ("omit_scales_slab", ctypes.c_uint32),
                        ("flags", ctypes.c_uint32),
                    ]

                class _Stats(ctypes.Structure):
                    _fields_ = [
                        ("capacity_rows", ctypes.c_uint64),
                        ("probationary_rows", ctypes.c_uint64),
                        ("protected_rows", ctypes.c_uint64),
                        ("resident_rows", ctypes.c_uint64),
                        ("num_shards", ctypes.c_uint32),
                        ("_pad", ctypes.c_uint32),
                        ("memory_bytes", ctypes.c_uint64),
                        ("lookups", ctypes.c_uint64),
                        ("hits", ctypes.c_uint64),
                        ("misses", ctypes.c_uint64),
                        ("probationary_hits", ctypes.c_uint64),
                        ("protected_hits", ctypes.c_uint64),
                        ("promotions", ctypes.c_uint64),
                        ("demotions", ctypes.c_uint64),
                        ("inserts", ctypes.c_uint64),
                        ("evictions", ctypes.c_uint64),
                        ("prefill_bypasses", ctypes.c_uint64),
                        ("skipped_invalid", ctypes.c_uint64),
                    ]

                lib.ds41_engram_cache_create_v2.argtypes = [ctypes.POINTER(_CfgV2)]
                lib.ds41_engram_cache_create_v2.restype = ctypes.c_void_p
                lib.ds41_engram_cache_destroy.argtypes = [ctypes.c_void_p]
                lib.ds41_engram_cache_destroy.restype = None
                lib.ds41_engram_cache_omits_scales.argtypes = [ctypes.c_void_p]
                lib.ds41_engram_cache_omits_scales.restype = ctypes.c_int
                lib.ds41_engram_cache_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Stats)]
                lib.ds41_engram_cache_get_stats.restype = ctypes.c_int

                c_with = lib.ds41_engram_cache_create_v2(
                    ctypes.byref(_CfgV2(1024, 1, 0.75, 1, 0, 0))
                )
                c_omit = lib.ds41_engram_cache_create_v2(
                    ctypes.byref(_CfgV2(1024, 1, 0.75, 1, 1, 0))
                )
                try:
                    self.assertEqual(lib.ds41_engram_cache_omits_scales(c_with), 0)
                    self.assertEqual(lib.ds41_engram_cache_omits_scales(c_omit), 1)
                    st_with = _Stats()
                    st_omit = _Stats()
                    lib.ds41_engram_cache_get_stats(c_with, ctypes.byref(st_with))
                    lib.ds41_engram_cache_get_stats(c_omit, ctypes.byref(st_omit))
                    self.assertEqual(
                        int(st_with.memory_bytes) - int(st_omit.memory_bytes),
                        1024 * 8,
                        "omit_scales_slab=1 must save exact capacity_rows * 8 bytes!",
                    )
                finally:
                    lib.ds41_engram_cache_destroy(c_with)
                    lib.ds41_engram_cache_destroy(c_omit)

                # Compile & run C99 harness proving right-sized miss_cap, pinned_scales restore on SLRU hit,
                # pathological skew safe bypass, and dynamic packed-mode upgrade!
                harness_c = Path(tmp) / "test_row_plan_exec.c"
                harness_c.write_text(
                    f'#include "{row_plan_path.name}"\n'
                    """
int main(void) {
    char pinned_sc[64 * 8];
    for (int r = 0; r < 64; r++) {
        for (int b = 0; b < 8; b++) {
            pinned_sc[r * 8 + b] = (char)(0xA0 + r + b);
        }
    }
    ple_source_t srcs[2];
    srcs[0] = (ple_source_t){.shard = 0, .scale = false, .pinned_scales = NULL};
    srcs[1] = (ple_source_t){.shard = 0, .scale = true, .pinned_scales = pinned_sc};

    ple_plan_t reader;
    memset(&reader, 0, sizeof(reader));
    reader.shard_rows = 64;
    reader.max_lookups = 48;
    reader.max_owned_lookups = 24;
    reader.weight_bytes = 256;
    reader.scale_bytes = 8;
    reader.packed = false;
    reader.pin_scales = true;
    reader.sources = srcs;
    reader.source_count = 2;

    if (ple_plan_init(&reader, 48, 0) != 0) return 10;
    if (!reader.slru_cache) return 11;
    if (reader.miss_cap != 24u) return 12; /* Right-sized to max_owned_lookups=24, NOT 48! */
    if (!reader.slru_omit_scales) return 13;

    int64_t ids[4] = {3, 7, 11, 15};
    char w_out[4 * 256];
    char s_out[4 * 8];
    memset(w_out, 0, sizeof(w_out));
    memset(s_out, 0, sizeof(s_out));

    /* Step 1: cold miss -> stages into SLRU */
    reader.miss_is_prefill = false;
    ple_plan_1221(&reader, (const char *)ids, 4, true, w_out, s_out, false);
    if (reader.cache_misses != 4u) return 14;
    ple_cache_commit(&reader);

    /* Step 2: zero out w_out and s_out -> warm SLRU hit MUST restore BOTH w_out AND s_out (from pinned_scales)! */
    memset(w_out, 0, sizeof(w_out));
    memset(s_out, 0, sizeof(s_out));
    ple_plan_1221(&reader, (const char *)ids, 4, true, w_out, s_out, false);
    if (reader.cache_hits != 4u) return 15;
    for (int k = 0; k < 4; k++) {
        int r = (int)ids[k];
        if ((unsigned char)w_out[k * 256] != (unsigned char)(0x40 + (r & 0x3F))) return 16;
        if (memcmp(s_out + k * 8, pinned_sc + r * 8, 8) != 0) return 17;
    }

    /* Step 3: Pathological skew (30 unique misses > miss_cap=24 with dst_is_cached=true) -> safe bypass! */
    int64_t skew_ids[30];
    char w_skew[30 * 256];
    char s_skew[30 * 8];
    for (int i = 0; i < 30; i++) skew_ids[i] = 20 + i;
    ple_plan_1221(&reader, (const char *)skew_ids, 30, true, w_skew, s_skew, true);
    if (reader.miss_count != 24u || reader.slru_skew_bypasses != 6u) return 18;
    ple_cache_commit(&reader);

    /* Step 4: Programmatic packed toggle -> auto-upgrades slru_cache to slru_omit_scales=false */
    reader.packed = true;
    ple_plan_1221(&reader, (const char *)ids, 4, true, w_out, s_out, false);
    if (reader.slru_omit_scales) return 19;

    ple_plan_release(&reader);
    return 0;
}
""",
                    encoding="utf-8",
                )
                exe_path = Path(tmp) / "test_row_plan_exec"
                proc_build = subprocess.run(
                    [
                        cc_bin,
                        "-std=c99",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-I",
                        str(tmp),
                        str(harness_c),
                        "-ldl",
                        "-o",
                        str(exe_path),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    proc_build.returncode,
                    0,
                    f"C99 harness build failed:\n{proc_build.stderr}",
                )
                env_exec = dict(os.environ)
                env_exec["DS41_ENGRAM_LRU_LIB"] = str(self.engram_so)
                env_exec["SPARK_V070_ENGRAM_RIGHTSIZE"] = "1"
                env_exec.pop("SPARK_DS41F_ENGRAM_PACKED_DIR", None)
                proc_run = subprocess.run([str(exe_path)], env=env_exec, capture_output=True, text=True)
                self.assertEqual(
                    proc_run.returncode,
                    0,
                    f"C99 rightsize/omit_scales execution failed with rc={proc_run.returncode}",
                )

    def test_04_kvpeer_v070_c_and_py_streaming_partial_writes_deadline_crc_single_fd_and_rss(
        self,
    ) -> None:
        from scripts.kvpeer_v070 import (
            SKVB_HEADER_STRUCT,
            SKVB_ITEM_STRUCT,
            SKVB_MAGIC,
            ZeroDictKVPeerStore,
            _CSkvStreamStats,
            _KVPeerRequestHandler,
            _ThreadedKVPeerServer,
            build_synthetic_ds41_idx,
            run_offline_self_test,
        )

        # 1. Offline 260,000-entry self-test (<10 MiB Python heap delta, /has + /fetch + /fetch-batch)
        selftest_res = run_offline_self_test(num_entries=260_000)
        self.assertEqual(selftest_res["status"], "ok")
        self.assertLess(selftest_res["py_heap_mib"], 10.0)

        with tempfile.TemporaryDirectory() as tmp:
            ring_path = Path(tmp) / "stream_ring.bin"
            # Build 36 live blocks (4 KiB each)
            live_blocks = {
                i: (f"BLK_{i:03d}_".encode("ascii") * 512)
                for i in range(36)
            }
            sampled = build_synthetic_ds41_idx(
                ring_path,
                num_entries=128,
                live_blocks=live_blocks,
                sorted_flag=True,
            )
            key_by_payload: dict[int, bytes] = {}
            for i in range(36):
                b0 = (i * 256) // 128
                key_by_payload[i] = struct.pack(">B3xI24s", b0 & 0xFF, i, b"\x5a" * 24)
            self.assertIn(key_by_payload[0], sampled)

            # Corrupt block #1 ON DISK after index creation to simulate concurrent ring wrap!
            with open(ring_path, "r+b") as rfh:
                rfh.seek(1 * 4096)
                rfh.write(b"CORRUPTED_RING_WRAP_BYTES!" * 100)

            for prefer_c in ([True, False] if self.kv_so is not None else [False]):
                store = ZeroDictKVPeerStore(ring_path=str(ring_path), prefer_c_lib=prefer_c)
                try:
                    # 2a. Batch > 256 keys rejected strictly!
                    s_a, s_b = socket.socketpair()
                    try:
                        with self.assertRaises(ValueError):
                            store.stream_skvb_batch_to_socket(
                                s_a, [key_by_payload[0].hex()] * 257
                            )
                        if prefer_c and store._c_ro and hasattr(
                            store._c_lib, "ds41_kv_ro_index_stream_skvb_to_fd"
                        ):
                            c_st = _CSkvStreamStats()
                            rc_257 = store._c_lib.ds41_kv_ro_index_stream_skvb_to_fd(
                                ctypes.c_void_p(store._c_ro),
                                ctypes.c_int(s_a.fileno()),
                                ctypes.c_char_p(b"\x00" * (32 * 257)),
                                ctypes.c_uint32(257),
                                ctypes.c_uint32(16 * 1024 * 1024),
                                ctypes.c_uint32(1000),
                                ctypes.c_uint32(0),
                                ctypes.byref(c_st),
                            )
                            self.assertEqual(rc_257, -errno.E2BIG)
                    finally:
                        s_a.close()
                        s_b.close()

                    # 2b. Partial writes (tiny SO_SNDBUF + nonblocking socketpair + 137-byte slow reader)
                    # AND pre-publish CRC verification (block #1 corrupt -> downgraded to found=0, ZERO corrupt bytes!)
                    w_sock, r_sock = socket.socketpair()
                    try:
                        w_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
                        w_sock.setblocking(False)
                        req_hex = [key_by_payload[i].hex() for i in range(32)]
                        received = bytearray()

                        def _slow_reader() -> None:
                            while True:
                                chunk = r_sock.recv(137)
                                if not chunk:
                                    break
                                received.extend(chunk)
                                if len(received) < 2048:
                                    time.sleep(0.0005)

                        r_th = threading.Thread(target=_slow_reader, daemon=True)
                        r_th.start()
                        rc_ok, summary = store.stream_skvb_batch_to_socket(
                            w_sock,
                            req_hex,
                            max_response_bytes=16 * 1024 * 1024,
                            timeout_ms=5000,
                            http_chunked=False,
                        )
                        self.assertEqual(rc_ok, 0)
                        self.assertEqual(summary["found"], 31)  # 32 - 1 corrupt
                        self.assertEqual(summary["missing"], 1)
                        self.assertEqual(summary["crc_failures"], 1)
                        # Single-owner FD check: w_sock MUST still be open after C/Py stream!
                        self.assertGreaterEqual(os.fstat(w_sock.fileno()).st_mode, 0)
                        w_sock.close()
                        r_th.join(timeout=3.0)

                        magic, cnt = SKVB_HEADER_STRUCT.unpack_from(received, 0)
                        self.assertEqual(magic, SKVB_MAGIC)
                        self.assertEqual(cnt, 32)
                        pos = SKVB_HEADER_STRUCT.size
                        for i in range(32):
                            s_raw, found, crc, plen = SKVB_ITEM_STRUCT.unpack_from(received, pos)
                            pos += SKVB_ITEM_STRUCT.size
                            self.assertEqual(s_raw, key_by_payload[i])
                            if i == 1:
                                self.assertEqual(
                                    (found, crc, plen),
                                    (0, 0, 0),
                                    "Corrupt disk block MUST be downgraded to found=0 BEFORE publish!",
                                )
                            else:
                                self.assertEqual(found, 1)
                                blob = bytes(received[pos : pos + plen])
                                pos += plen
                                self.assertEqual(zlib.crc32(blob) & 0xFFFFFFFF, crc)
                                self.assertEqual(blob, live_blocks[i])
                        self.assertEqual(pos, len(received))
                    finally:
                        try:
                            w_sock.close()
                        except Exception:
                            pass
                        r_sock.close()

                    # 2c. Hard deadline (`-ETIMEDOUT`) on stalled reader + Single-Owner FD stays open!
                    w_stall, r_stall = socket.socketpair()
                    try:
                        w_stall.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
                        w_stall.setblocking(False)
                        stall_hex = [key_by_payload[i].hex() for i in range(2, 34)]
                        t0 = time.monotonic()
                        rc_to, _ = store.stream_skvb_batch_to_socket(
                            w_stall,
                            stall_hex,
                            timeout_ms=120,
                            http_chunked=False,
                        )
                        elapsed = time.monotonic() - t0
                        self.assertEqual(rc_to, -errno.ETIMEDOUT)
                        self.assertLess(elapsed, 2.0)
                        # Borrowed FD MUST still be valid & open!
                        _ = os.fstat(w_stall.fileno())
                    finally:
                        w_stall.close()
                        r_stall.close()

                    # 2d. Abrupt peer disconnect (`-EPIPE` / `-ECONNRESET`) without SIGPIPE or double-close!
                    w_disc, r_disc = socket.socketpair()
                    try:
                        r_disc.close()
                        rc_disc, _ = store.stream_skvb_batch_to_socket(
                            w_disc,
                            [key_by_payload[0].hex()],
                            timeout_ms=500,
                            http_chunked=False,
                        )
                        self.assertLess(rc_disc, 0)
                        _ = os.fstat(w_disc.fileno())
                    finally:
                        w_disc.close()
                finally:
                    store.close()

            # 3. HTTP gate: SPARK_V070_KVPEER_STREAM=0 -> 404; =1 -> 200 (<=256 keys) & 400 (>256 keys)
            store_http = ZeroDictKVPeerStore(ring_path=str(ring_path), prefer_c_lib=True)
            srv_off = _ThreadedKVPeerServer(
                ("127.0.0.1", 0),
                _KVPeerRequestHandler,
                store=store_http,
                enable_stream_batch=False,
            )
            p_off = int(srv_off.server_address[1])
            threading.Thread(target=srv_off.serve_forever, daemon=True).start()
            try:
                c = http.client.HTTPConnection("127.0.0.1", p_off, timeout=3.0)
                c.request(
                    "POST",
                    "/v1/kv/blocks/fetch-batch",
                    body=json.dumps({"keys": [key_by_payload[0].hex()]}),
                    headers={"Content-Type": "application/json"},
                )
                r404 = c.getresponse()
                _ = r404.read()
                self.assertEqual(r404.status, 404)
                c.close()
            finally:
                srv_off.shutdown()
                srv_off.server_close()

            srv_on = _ThreadedKVPeerServer(
                ("127.0.0.1", 0),
                _KVPeerRequestHandler,
                store=store_http,
                enable_stream_batch=True,
            )
            p_on = int(srv_on.server_address[1])
            threading.Thread(target=srv_on.serve_forever, daemon=True).start()
            try:
                c = http.client.HTTPConnection("127.0.0.1", p_on, timeout=3.0)
                c.request(
                    "POST",
                    "/v1/kv/blocks/fetch-batch",
                    body=json.dumps({"keys": [key_by_payload[0].hex()] * 257}),
                    headers={"Content-Type": "application/json"},
                )
                r400 = c.getresponse()
                _ = r400.read()
                self.assertEqual(r400.status, 400)
                c.close()
            finally:
                srv_on.shutdown()
                srv_on.server_close()
                store_http.close()

    def test_05_worker_32mib_peer_staging_ring_fences_and_e2e_streaming_load(self) -> None:
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeLoadStoreSpec,
            SparkNVMeOffloadingManager,
            SparkNVMeOffloadingWorker,
            _BoundedPeerStagingRing,
            offload_key_to_sha256,
            open_kv_nvme_store,
        )
        from scripts.kvpeer_v070 import (
            ZeroDictKVPeerStore,
            _KVPeerRequestHandler,
            _ThreadedKVPeerServer,
            build_synthetic_ds41_idx,
        )

        # 1. Ring fencing invariants: pin_count, GPU event completion, CRC-before-publish, reset_cache() generation!
        ring = _BoundedPeerStagingRing(total_bytes=4 * 4096, slot_bytes=4096)
        try:
            l0 = ring.acquire_lease(4096, req_generation=1, store_generation=10, timeout_s=0.1)
            l1 = ring.acquire_lease(4096, req_generation=1, store_generation=10, timeout_s=0.1)
            l2 = ring.acquire_lease(4096, req_generation=1, store_generation=10, timeout_s=0.1)
            l3 = ring.acquire_lease(4096, req_generation=1, store_generation=10, timeout_s=0.1)
            assert l0 and l1 and l2 and l3

            # Before mark_crc_verified(), lease MUST NOT be publishable!
            self.assertFalse(l0.is_publishable(expected_req_generation=1, expected_store_generation=10))
            l0.mark_crc_verified(b"\x01" * 32)
            self.assertTrue(l0.is_publishable(expected_req_generation=1, expected_store_generation=10))
            self.assertFalse(l0.is_publishable(expected_req_generation=2, expected_store_generation=10))

            # All 4 slots pinned -> 5th lease returns None
            self.assertIsNone(
                ring.acquire_lease(
                    4096, req_generation=2, store_generation=10, timeout_s=0.03, wait_gpu=False
                )
            )

            # Attach an incomplete GPU event to l0 and release l0's CPU pin:
            # wait_gpu=False MUST refuse to overwrite l0 while gpu_done[0] is False!
            gpu_done = [False]
            sync_calls = [0]

            class _FakeCudaEvent:
                def query(self) -> bool:
                    return gpu_done[0]

                def synchronize(self) -> None:
                    sync_calls[0] += 1
                    gpu_done[0] = True

            l0.attach_gpu_event(_FakeCudaEvent())
            l0.release()
            self.assertIsNone(
                ring.acquire_lease(
                    4096, req_generation=2, store_generation=10, timeout_s=0.03, wait_gpu=False
                )
            )
            self.assertGreaterEqual(ring.gpu_fence_blocks, 1)

            # With wait_gpu=True, ring synchronizes the pending GPU event before reusing slot 0!
            l_reclaimed = ring.acquire_lease(
                4096, req_generation=2, store_generation=10, timeout_s=0.2, wait_gpu=True
            )
            self.assertIsNotNone(l_reclaimed)
            self.assertEqual(sync_calls[0], 1)
            assert l_reclaimed is not None

            # Store generation bump (reset_cache) immediately invalidates older store_generation leases!
            l1.mark_crc_verified(b"\x02" * 32)
            self.assertTrue(l1.is_publishable(expected_req_generation=1, expected_store_generation=10))
            ring.invalidate_store_generation(11)
            self.assertFalse(l1.is_publishable(expected_req_generation=1, expected_store_generation=10))

            l1.release()
            l2.release()
            l3.release()
            l_reclaimed.release()
        finally:
            ring.close()

        # 2. End-to-end Wave-2 `SPARK_V070_KVPEER_STREAM=1` worker load + zero-copy ring promotion!
        with tempfile.TemporaryDirectory() as tmp:
            peer_ring = Path(tmp) / "peer_ring.bin"
            k_a = ("v070_stream_blk", 0)
            k_b = ("v070_stream_blk", 1)
            sha_a = offload_key_to_sha256(k_a, namespace="ds41v2")
            sha_b = offload_key_to_sha256(k_b, namespace="ds41v2")
            pay_a = b"STREAM_SEG_A0_" * 128 + b"STREAM_SEG_A1_" * 164  # 4088 bytes
            pay_b = b"STREAM_SEG_B0_" * 128 + b"STREAM_SEG_B1_" * 164  # 4088 bytes

            # Write a real 2-entry DS41KVI1 ring on the remote peer with exact sha_a & sha_b keys!
            peer_store_writer = open_kv_nvme_store(
                str(peer_ring),
                8 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            buf_a = (ctypes.c_ubyte * len(pay_a)).from_buffer_copy(pay_a)
            buf_b = (ctypes.c_ubyte * len(pay_b)).from_buffer_copy(pay_b)
            jid_w = peer_store_writer.submit_write_batch(
                [sha_a, sha_b],
                [
                    (ctypes.addressof(buf_a), len(pay_a)),
                    (ctypes.addressof(buf_b), len(pay_b)),
                ],
            )
            ok_w, _ = peer_store_writer.wait(jid_w)
            self.assertTrue(ok_w)
            peer_store_writer.sync_index()
            peer_store_writer.close()

            peer_ro = ZeroDictKVPeerStore(ring_path=str(peer_ring), prefer_c_lib=True)
            peer_srv = _ThreadedKVPeerServer(
                ("127.0.0.1", 0),
                _KVPeerRequestHandler,
                store=peer_ro,
                api_key="v070-secret",
                enable_stream_batch=True,
            )
            peer_port = int(peer_srv.server_address[1])
            threading.Thread(target=peer_srv.serve_forever, daemon=True).start()

            local_ring = Path(tmp) / "local_worker_ring.bin"
            mgr_shared = SharedTierKVClient(
                peer_urls=[f"http://127.0.0.1:{peer_port}"],
                peer_api_key="v070-secret",
            )
            mgr = SparkNVMeOffloadingManager(
                ring_path=str(local_ring),
                shared_tier=mgr_shared,
            )
            local_store = open_kv_nvme_store(
                str(local_ring),
                8 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            shared_client = SharedTierKVClient(
                peer_urls=[f"http://127.0.0.1:{peer_port}"],
                peer_api_key="v070-secret",
            )
            worker = SparkNVMeOffloadingWorker(store=local_store, shared_tier=shared_client)
            try:
                with mock.patch.dict(
                    os.environ,
                    {
                        "SPARK_V070_KVPEER_STREAM": "1",
                        "SPARK_V070_KVPEER_RING_MIB": "4",
                    },
                    clear=False,
                ):
                    dst_a0 = (ctypes.c_ubyte * 1792)()
                    dst_a1 = (ctypes.c_ubyte * 2296)()
                    dst_b0 = (ctypes.c_ubyte * 1792)()
                    dst_b1 = (ctypes.c_ubyte * 2296)()
                    spec = SparkNVMeLoadStoreSpec(
                        [k_a, k_b],
                        peer_routes={sha_a: (0,), sha_b: (0,)},
                        generation=mgr._cache_generation,
                        op_id=1,
                    )
                    dev_ptrs = [
                        [(ctypes.addressof(dst_a0), 1792), (ctypes.addressof(dst_a1), 2296)],
                        [(ctypes.addressof(dst_b0), 1792), (ctypes.addressof(dst_b1), 2296)],
                    ]
                    self.assertTrue(worker.submit_load(77, spec, dev_ptrs))
                    worker.wait({77})
                    finished = worker.get_finished()
                    self.assertEqual(len(finished), 1)
                    res77 = finished[0]
                    ok77 = res77["success"] if isinstance(res77, dict) else res77.success
                    self.assertTrue(ok77)
                    self.assertEqual(bytes(dst_a0) + bytes(dst_a1), pay_a)
                    self.assertEqual(bytes(dst_b0) + bytes(dst_b1), pay_b)
                    self.assertGreaterEqual(peer_ro.fetch_batch_requests, 1)

                    # Verify zero-copy ring -> local NVMe promotion completed cleanly
                    worker.flush_promotions(timeout_s=5.0)
                    self.assertEqual(local_store.read_block_bytes(sha_a), pay_a)
                    self.assertEqual(local_store.read_block_bytes(sha_b), pay_b)

                    # Verify mgr.reset_cache() propagates generation fence into worker's staging ring
                    assert worker._peer_staging_ring is not None
                    mgr.reset_cache()
                    self.assertEqual(
                        worker._peer_staging_ring.snapshot_stats()["min_valid_store_gen"],
                        mgr._cache_generation,
                    )
            finally:
                worker.shutdown()
                mgr.shutdown()
                peer_srv.shutdown()
                peer_srv.server_close()
                peer_ro.close()

    def test_06_round1_p0_4_and_p1_7_mtp_carveout_fail_closed_fallback_and_pointer_equality(
        self,
    ) -> None:
        from patches.spark_ds41_trellismx import mtp_carveout as mc

        mc.reset_mtp_carveout_ledger_for_tests()
        mock_torch = SimpleNamespace(
            uint8="uint8",
            nn=SimpleNamespace(Parameter=_MockParameter),
            cuda=SimpleNamespace(current_device=lambda: 0),
        )
        w2_bytes = 270 * 1024 * 1024

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ,
            {
                "SPARK_V070_MTP_FRM": "1",
                "SPARK_UMA_ADMISSION_FLOOR_MIB": "1536",
            },
            clear=False,
        ):
            fb0_dir = Path(tmp) / "fb0_ok"
            fb0_dir.mkdir()
            (fb0_dir / "stride").write_text("7680\n", encoding="utf-8")
            (fb0_dir / "virtual_size").write_text("1920,1080\n", encoding="utf-8")

            # 1. Exact P0-4 repro: MemAvailable=1,600 MiB + 270 MiB fallback -> projected 1,330 MiB < 1,536 MiB!
            # MUST raise MtpCarveoutFallbackRefusedError BEFORE returning None to loader!
            mem_1600 = Path(tmp) / "meminfo_1600m"
            mem_1600.write_text("MemAvailable: 1638400 kB\n", encoding="utf-8")  # 1,600.0 MiB
            dc_reject = _MockDisplayCarveoutModule(
                usable_mib=432, preheld_mib=0, best_effort=True, over_reserved=False
            )
            with self.assertRaises(mc.MtpCarveoutFallbackRefusedError) as ctx_1600:
                mc.maybe_allocate_mtp_w2(
                    40,
                    "w2_trellis",
                    w2_bytes,
                    "cuda:0",
                    _dc_mod=dc_reject,
                    _torch_mod=mock_torch,
                    _sysfs_fb0_dir=fb0_dir,
                    _meminfo_path=mem_1600,
                )
            self.assertFalse(ctx_1600.exception.meta["fallback_permitted"])
            self.assertEqual(ctx_1600.exception.meta["projected_free_mib"], 1330.0)

            # 2. Exact P0-4 repro: Missing / unreadable MemAvailable -> fallback_permitted=False & raises!
            missing_mem = Path(tmp) / "nonexistent_meminfo"
            with self.assertRaises(mc.MtpCarveoutFallbackRefusedError) as ctx_missing:
                mc.maybe_allocate_mtp_w2(
                    40,
                    "w2_trellis",
                    w2_bytes,
                    "cuda:0",
                    _dc_mod=dc_reject,
                    _torch_mod=mock_torch,
                    _sysfs_fb0_dir=fb0_dir,
                    _meminfo_path=missing_mem,
                )
            self.assertFalse(ctx_missing.exception.meta["fallback_permitted"])
            self.assertIsNone(ctx_missing.exception.meta["mem_available_mib"])

            # 3. Exact P0-4 repro: Missing capacity/usage/required probes or missing scanout sysfs
            # MUST NOT assume optimistic 1,968/0 MiB defaults!
            mem_ok = Path(tmp) / "meminfo_4096m"
            mem_ok.write_text("MemAvailable: 4194304 kB\n", encoding="utf-8")
            incomplete_dc = SimpleNamespace(
                _GRANULE=2 * 1024 * 1024,
                _MAX_TOTAL_BYTES=1968 * 1024 * 1024,
                _reserve_over_reserved=True,
                _best_effort_carveout=False,
                allocate=lambda *a, **kw: None,
                holds=lambda _t: False,
                # Missing `required`, `_probe_carveout_capacity`, and `total_bytes`!
            )
            b_inc, m_inc = mc.maybe_allocate_mtp_w2(
                40,
                "w2_trellis",
                w2_bytes,
                "cuda:0",
                _dc_mod=incomplete_dc,
                _torch_mod=mock_torch,
                _sysfs_fb0_dir=fb0_dir,
                _meminfo_path=mem_ok,
            )
            self.assertIsNone(b_inc)
            self.assertEqual(m_inc["status"], "rejected_missing_carveout_probes")

            # Unparseable fb0 sysfs & missing both fb0+drm sysfs MUST reject!
            fb0_corrupt = Path(tmp) / "fb0_corrupt"
            fb0_corrupt.mkdir()
            (fb0_corrupt / "stride").write_text("not_an_int\n", encoding="utf-8")
            dc_good = _MockDisplayCarveoutModule(usable_mib=1968, preheld_mib=1350)
            b_cf, m_cf = mc.maybe_allocate_mtp_w2(
                40,
                "w2_trellis",
                4 * 1024 * 1024,
                "cuda:0",
                _dc_mod=dc_good,
                _torch_mod=mock_torch,
                _sysfs_fb0_dir=fb0_corrupt,
                _sysfs_drm_dir=Path(tmp) / "no_drm",
                _meminfo_path=mem_ok,
            )
            self.assertIsNone(b_cf)
            self.assertEqual(m_cf["status"], "rejected_active_display_scanout")

            b_nosys, m_nosys = mc.maybe_allocate_mtp_w2(
                40,
                "w2_trellis",
                4 * 1024 * 1024,
                "cuda:0",
                _dc_mod=dc_good,
                _torch_mod=mock_torch,
                _sysfs_fb0_dir=Path(tmp) / "no_fb0",
                _sysfs_drm_dir=Path(tmp) / "no_drm",
                _meminfo_path=mem_ok,
            )
            self.assertIsNone(b_nosys)
            self.assertEqual(m_nosys["status"], "rejected_active_display_scanout")

            # 4. P1-7: Direct `w2_stream` allocation for per-rate MTP packing + strict pointer equality!
            b_per_rate, m_per_rate = mc.maybe_allocate_mtp_w2(
                40,
                "w2_stream",
                4 * 1024 * 1024,
                "cuda:0",
                _dc_mod=dc_good,
                _torch_mod=mock_torch,
                _sysfs_fb0_dir=fb0_dir,
                _meminfo_path=mem_ok,
            )
            self.assertIsNotNone(b_per_rate)
            assert b_per_rate is not None
            rt_view = b_per_rate.view_int32()
            moe_mod = _MockModule()
            self.assertTrue(
                mc.register_mtp_w2_ownership(
                    moe_mod,
                    b_per_rate,
                    m_per_rate,
                    runtime_tensor=rt_view,
                    strict=True,
                    _dc_mod=dc_good,
                    _torch_mod=mock_torch,
                )
            )
            owned_p = mc.verify_mtp_w2_pointer_ownership(
                moe_mod, rt_view, m_per_rate, _dc_mod=dc_good
            )
            self.assertEqual(owned_p.data_ptr(), rt_view.data_ptr())

            # Divergent runtime tensor pointer MUST fail strict registration!
            divergent = _MockCarveoutTensor(bytearray(4096), b_per_rate.data_ptr() + 8192, nbytes=4096)
            with self.assertRaises(RuntimeError):
                mc.register_mtp_w2_ownership(
                    moe_mod,
                    b_per_rate,
                    m_per_rate,
                    runtime_tensor=divergent,
                    strict=True,
                    _dc_mod=dc_good,
                    _torch_mod=mock_torch,
                )

    def test_07_round1_p0_5_and_p1_12_engram_null_scales_miss_fallthrough_and_legacy_1209_c99(
        self,
    ) -> None:
        from patches.spark_ds41_trellismx.engram_slru_patch import patch_row_plan_source

        cc_bin = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc_bin)
        assert cc_bin is not None

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Exact P1-12 repro: Legacy 1209 `ple_plan_t` WITHOUT `max_owned_lookups` field
            # MUST compile cleanly under `-std=c99 -Wall -Wextra -Werror`!
            legacy_1209_no_owned = (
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
                "static inline size_t ple_cache_set_index(int64_t id, size_t mask) { return ((size_t)id) & mask; }\n"
                "typedef struct {\n"
                "    size_t max_lookups;\n"
                "    /* NOTE: NO max_owned_lookups field in legacy 1209! */\n"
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
                "static inline void ple_stash_job(ple_plan_t *r, size_t j) { (void)r; (void)j; }\n"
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
                "static inline void ple_plan_1209(ple_plan_t *reader, const char *ids, size_t count,\n"
                "                                 char *dst_weights, char *dst_scales, bool dst_is_cached) {\n"
                "    int64_t step_seen_id[PLE_STEP_DEDUP_SLOTS];\n"
                "    memset(step_seen_id, 0xff, sizeof(step_seen_id));\n"
                "    bool use_cache = reader->cache_sets > 0 && (count <= reader->max_lookups || dst_is_cached);\n"
                "    bool check_cache = use_cache && reader->cache_populated > 0;\n"
                "    bool fill_cache = use_cache;\n"
                "    (void)check_cache;\n"
                "    for (size_t i = 0; i < count; i++) {\n"
                "        int64_t id = 0;\n"
                "        memcpy(&id, ids + i * sizeof(int64_t), sizeof(id));\n"
                "        uint32_t frag_miss = PLE_NO_MISS;\n"
                "        if (use_cache) {\n"
                "            (void)frag_miss;\n"
                "        }\n"
                "        (void)frag_miss;\n"
                "    }\n"
                "}\n"
            )
            c1209_file = Path(tmp) / "legacy_1209_no_owned.c"
            c1209_file.write_text(
                patch_row_plan_source(legacy_1209_no_owned)
                + "\nint anchor(ple_plan_t *r) { ple_plan_1209(r, NULL, 0, NULL, NULL, false); ple_cache_commit(r); ple_plan_release(r); return ple_plan_init(r, 16, 0); }\n",
                encoding="utf-8",
            )
            p1209 = subprocess.run(
                [cc_bin, "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(c1209_file)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p1209.returncode, 0, f"P1-12 legacy 1209 C99 compile failed:\n{p1209.stderr}")

            # 2. Exact P0-5 repro: When `slru_omit_scales=true` and `pinned_scales` is NULL (or source lookup fails),
            # SLRU hit MUST be rejected (`cache_hits` unchanged, falls through to disk scale read) so fresh
            # weights are NEVER paired with stale `0xEE` scale bytes!
            if self.engram_so is not None:
                p05_hdr = """#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PLE_CACHE_MAX_LOOKUPS 16u
#define PLE_STEP_DEDUP_SLOTS 64u
#define PLE_NO_MISS 0xFFFFFFFFu

typedef struct { int64_t shard; bool scale; char *pinned_scales; } ple_source_t;
static inline int ple_source_compare(const void *lhs, const void *rhs) {
    const ple_source_t *a = (const ple_source_t *)lhs;
    const ple_source_t *b = (const ple_source_t *)rhs;
    if (a->shard != b->shard) return a->shard < b->shard ? -1 : 1;
    return (int)a->scale - (int)b->scale;
}
static inline size_t ple_cache_set_index(int64_t id, size_t mask) { return ((size_t)id) & mask; }

typedef struct {
    int64_t shard_rows;
    size_t max_lookups;
    size_t max_owned_lookups;
    size_t weight_bytes;
    size_t scale_bytes;
    bool packed;
    bool pin_scales;
    ple_source_t *sources;
    size_t source_count;
    size_t cache_sets;
    size_t cache_populated;
    size_t miss_count;
    size_t job_count;
    bool has_staged_misses;
    bool miss_is_prefill;
    const char *miss_src_weights;
    const char *miss_src_scales;
    void *miss_weights;
    uint32_t *miss_lookups;
    int64_t *miss_ids;
    void *miss_scales;
    uint64_t cache_hits, cache_misses;
} ple_plan_t;

static inline void ple_stash_job(ple_plan_t *r, size_t j) { (void)r; (void)j; }
static inline void ple_plan_release(ple_plan_t *reader) {
    free(reader->miss_lookups);
    free(reader->miss_ids);
    free(reader->miss_weights);
    free(reader->miss_scales);
}
static inline int ple_plan_init(ple_plan_t *reader, size_t max_lookups, size_t cache_rows) {
    if (cache_rows > 0) {
        (void)reader;
    }
    return 0;
}
static inline void ple_cache_commit(ple_plan_t *reader) {
    if (!reader->miss_count) return;
    const char *w_base = reader->miss_src_weights;
    const char *s_base = reader->miss_src_scales;
    bool is_prefill = reader->miss_is_prefill;
    (void)w_base; (void)s_base; (void)is_prefill;
}
static inline void ple_plan_1221(
        ple_plan_t *reader, const char *ids, size_t count,
        bool ids_compact, char *dst_weights, char *dst_scales, bool dst_is_cached) {
    int64_t step_seen_id[PLE_STEP_DEDUP_SLOTS];
    memset(step_seen_id, 0xff, sizeof(step_seen_id));
    size_t count_limit = ids_compact ? reader->max_owned_lookups : reader->max_lookups;
    bool use_cache = reader->cache_sets > 0 && (count <= count_limit || dst_is_cached);
    bool check_cache = use_cache && reader->cache_populated > 0;
    bool fill_cache = use_cache;
    (void)check_cache;
    int planes = reader->scale_bytes ? 2 : 1;
    bool fast_shard0 = reader->source_count >= (size_t)planes &&
                       reader->sources[0].shard == 0 && !reader->sources[0].scale &&
                       (planes == 1 || (reader->sources[1].shard == 0 && reader->sources[1].scale));
    for (size_t slot = 0; slot < count; slot++) {
        int64_t id = 0;
        memcpy(&id, ids + slot * sizeof(int64_t), sizeof(id));
        int64_t phys_id = id;
        uint32_t frag_miss = PLE_NO_MISS;
        if (use_cache) {
            (void)frag_miss;
        }
        (void)fast_shard0;
        (void)phys_id;
        /* Disk fallback read populates authoritative 0x77 scale bytes on miss */
        if (dst_weights) memset(dst_weights + slot * 256u, 0x55, 256u);
        if (dst_scales) memset(dst_scales + slot * 8u, 0x77, 8u);
        if (frag_miss != PLE_NO_MISS && dst_weights) {
            memcpy((char *)reader->miss_weights + (size_t)frag_miss * 256u, dst_weights + slot * 256u, 256u);
            reader->has_staged_misses = true;
        }
    }
}
"""
                hdr_p = Path(tmp) / "p05_plan.h"
                hdr_p.write_text(patch_row_plan_source(p05_hdr), encoding="utf-8")
                main_c = Path(tmp) / "p05_main.c"
                main_c.write_text(
                    '#include "p05_plan.h"\n'
                    """
int main(void) {
    char pinned_sc[8 * 8];
    memset(pinned_sc, 0x33, sizeof(pinned_sc));
    ple_source_t srcs[2];
    srcs[0] = (ple_source_t){.shard = 0, .scale = false, .pinned_scales = NULL};
    srcs[1] = (ple_source_t){.shard = 0, .scale = true, .pinned_scales = pinned_sc};

    ple_plan_t reader;
    memset(&reader, 0, sizeof(reader));
    reader.shard_rows = 8;
    reader.max_lookups = 16;
    reader.max_owned_lookups = 16;
    reader.weight_bytes = 256;
    reader.scale_bytes = 8;
    reader.packed = false;
    reader.pin_scales = true;
    reader.sources = srcs;
    reader.source_count = 2;

    if (ple_plan_init(&reader, 16, 0) != 0 || !reader.slru_omit_scales) return 21;
    int64_t id = 2;
    char w[256], s[8];
    ple_plan_1221(&reader, (const char *)&id, 1, true, w, s, false);
    ple_cache_commit(&reader);

    /* Now simulate NULL pinned_scales while s[] holds stale 0xEE poison bytes! */
    srcs[1].pinned_scales = NULL;
    memset(s, 0xEE, sizeof(s));
    uint64_t hits_before = reader.cache_hits;
    ple_plan_1221(&reader, (const char *)&id, 1, true, w, s, false);
    if (reader.cache_hits != hits_before) return 22; /* Hit MUST NOT be accepted! */
    for (int b = 0; b < 8; b++) {
        if ((unsigned char)s[b] != 0x77u) return 23; /* Full miss read restored 0x77! */
    }
    ple_plan_release(&reader);
    return 0;
}
""",
                    encoding="utf-8",
                )
                exe_p = Path(tmp) / "p05_exec"
                b_res = subprocess.run(
                    [cc_bin, "-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(tmp), str(main_c), "-ldl", "-o", str(exe_p)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(b_res.returncode, 0, b_res.stderr)
                env_p05 = dict(os.environ)
                env_p05["DS41_ENGRAM_LRU_LIB"] = str(self.engram_so)
                env_p05["SPARK_V070_ENGRAM_RIGHTSIZE"] = "1"
                env_p05.pop("SPARK_DS41F_ENGRAM_PACKED_DIR", None)
                r_res = subprocess.run([str(exe_p)], env=env_p05, capture_output=True, text=True)
                self.assertEqual(r_res.returncode, 0, f"P0-5 C99 test failed rc={r_res.returncode}")

    def test_08_round1_p0_6_and_p1_11_relay_corrupt_rejection_unconditional_stream_crc_and_native_hybrid(
        self,
    ) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer

        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            _BoundedPeerStagingRing,
            encode_skvb_batch,
        )
        from scripts.kvpeer_v070 import (
            SKVB_HEADER_STRUCT,
            SKVB_ITEM_STRUCT,
            ZeroDictKVPeerStore,
            _KVPeerRequestHandler,
            _ThreadedKVPeerServer,
            build_synthetic_ds41_idx,
        )

        sha_healthy = "11" * 32
        sha_corrupt = "22" * 32
        sha_wrong_key = "33" * 32
        healthy_bytes = b"HEALTHY_PAYLOAD!" * 64
        corrupt_bytes = b"CORRUPT_PAYLOAD!" * 64
        healthy_crc_hex = f"{zlib.crc32(healthy_bytes) & 0xFFFFFFFF:08x}"

        class _AdversarialUpstreamHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:  # noqa: ARG002
                return

            def do_GET(self) -> None:  # noqa: N802
                key = self.path.rsplit("/", 1)[-1].lower()
                if key == sha_healthy:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(healthy_bytes)))
                    self.send_header("X-Spark-KV-SHA256", sha_healthy)
                    self.send_header("X-Spark-KV-Bytes", str(len(healthy_bytes)))
                    self.send_header("X-Spark-KV-CRC32", healthy_crc_hex)
                    self.end_headers()
                    self.wfile.write(healthy_bytes)
                elif key == sha_corrupt:
                    # Exact P0-6 repro: upstream 200 sends CORRUPT bytes with HEALTHY's CRC!
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(corrupt_bytes)))
                    self.send_header("X-Spark-KV-SHA256", sha_corrupt)
                    self.send_header("X-Spark-KV-Bytes", str(len(corrupt_bytes)))
                    self.send_header("X-Spark-KV-CRC32", healthy_crc_hex)
                    self.end_headers()
                    self.wfile.write(corrupt_bytes)
                else:
                    # Wrong key header identity!
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(healthy_bytes)))
                    self.send_header("X-Spark-KV-SHA256", sha_healthy)
                    self.send_header("X-Spark-KV-Bytes", str(len(healthy_bytes)))
                    self.send_header("X-Spark-KV-CRC32", healthy_crc_hex)
                    self.end_headers()
                    self.wfile.write(healthy_bytes)

            def do_POST(self) -> None:  # noqa: N802
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                # Bad SKVB stream frame with corrupted payload byte after encoding
                valid_frame = bytearray(encode_skvb_batch([(bytes.fromhex(sha_corrupt), healthy_bytes)]))
                valid_frame[-1] ^= 0xFF
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(valid_frame)))
                self.end_headers()
                self.wfile.write(bytes(valid_frame))

        adv_srv = HTTPServer(("127.0.0.1", 0), _AdversarialUpstreamHandler)
        adv_port = int(adv_srv.server_address[1])
        threading.Thread(target=adv_srv.serve_forever, daemon=True).start()

        with tempfile.TemporaryDirectory() as tmp:
            ring_path = Path(tmp) / "hybrid_ring.bin"
            local_payload = b"NATIVE_LOCAL_RING_BLOCK_" * 170 + b"END_pad_"  # 4088 B
            sampled = build_synthetic_ds41_idx(
                ring_path,
                num_entries=32,
                live_blocks={0: local_payload},
                sorted_flag=True,
            )
            sha_local_hex = sampled[0].hex()

            # P1-11: prefer_c_lib=True WITH relay_url configured!
            rel_store = ZeroDictKVPeerStore(ring_path=str(ring_path), prefer_c_lib=True)
            rel_srv = _ThreadedKVPeerServer(
                ("127.0.0.1", 0),
                _KVPeerRequestHandler,
                store=rel_store,
                relay_url=f"http://127.0.0.1:{adv_port}",
                enable_stream_batch=True,
            )
            rel_port = int(rel_srv.server_address[1])
            threading.Thread(target=rel_srv.serve_forever, daemon=True).start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", rel_port, timeout=4.0)
                # 1. GET corrupt relay block -> MUST return 404 (rejected, NEVER certified!)
                conn.request("GET", f"/v1/kv/blocks/{sha_corrupt}")
                r_get = conn.getresponse()
                _ = r_get.read()
                self.assertEqual(r_get.status, 404)

                # 2. POST /v1/kv/blocks/fetch-batch with [local_native_key, healthy_relay, corrupt_relay, wrong_key_relay]
                batch_keys = [sha_local_hex, sha_healthy, sha_corrupt, sha_wrong_key]
                conn.request(
                    "POST",
                    "/v1/kv/blocks/fetch-batch",
                    body=json.dumps({"keys": batch_keys}),
                    headers={"Content-Type": "application/json"},
                )
                r_fb = conn.getresponse()
                raw_fb = r_fb.read()
                self.assertEqual(r_fb.status, 200)
                _m, cnt = SKVB_HEADER_STRUCT.unpack_from(raw_fb, 0)
                self.assertEqual(cnt, 4)
                pos = SKVB_HEADER_STRUCT.size
                got_hits: dict[str, bytes] = {}
                got_misses: set[str] = set()
                for _ in range(cnt):
                    k_raw, found, crc, plen = SKVB_ITEM_STRUCT.unpack_from(raw_fb, pos)
                    pos += SKVB_ITEM_STRUCT.size
                    if found:
                        b_pay = raw_fb[pos : pos + plen]
                        pos += plen
                        self.assertEqual(zlib.crc32(b_pay) & 0xFFFFFFFF, crc)
                        got_hits[k_raw.hex()] = b_pay
                    else:
                        got_misses.add(k_raw.hex())
                conn.close()

                # P1-11: Local native-indexed block resolved + healthy relay resolved!
                self.assertEqual(got_hits.get(sha_local_hex), local_payload)
                self.assertEqual(got_hits.get(sha_healthy), healthy_bytes)
                # P0-6: Corrupt & wrong-key upstream responses strictly rejected as misses!
                self.assertIn(sha_corrupt, got_misses)
                self.assertIn(sha_wrong_key, got_misses)
                self.assertGreaterEqual(rel_store.crc_failures, 3)

                # 3. P0-6 unconditional CRC enforcement on client streaming ring even with verify_crc=False!
                ring = _BoundedPeerStagingRing(total_bytes=4 * 65536, slot_bytes=65536)
                cli_noverify = SharedTierKVClient(
                    peer_urls=[f"http://127.0.0.1:{adv_port}"],
                    verify_crc=False,
                )
                try:
                    leases_bad, _ = cli_noverify.fetch_blocks_into_ring(
                        [bytes.fromhex(sha_corrupt)],
                        ring=ring,
                        req_generation=1,
                        store_generation=1,
                    )
                    self.assertEqual(leases_bad, {})
                    self.assertEqual(ring.snapshot_stats()["pinned_slots"], 0)
                    self.assertGreaterEqual(cli_noverify.crc_errors, 1)
                finally:
                    cli_noverify.close()
                    ring.close()
            finally:
                rel_srv.shutdown()
                rel_srv.server_close()
                rel_store.close()
                adv_srv.shutdown()
                adv_srv.server_close()

    def test_09_round1_p1_8_p1_9_p1_10_and_p2_ring_timeout_leak_129_wave_reset_quarantine(
        self,
    ) -> None:
        import gc
        import tracemalloc
        import patches.spark_ds41_trellismx.nvme_kv_connector as nvc_mod
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeLoadStoreSpec,
            SparkNVMeOffloadingWorker,
            _BoundedPeerStagingRing,
            _PeerHttpPool,
            _write_ring_reset_epoch,
            offload_key_to_sha256,
            open_kv_nvme_store,
        )
        from scripts.kvpeer_v070 import (
            ZeroDictKVPeerStore,
            _KVPeerRequestHandler,
            _ThreadedKVPeerServer,
        )

        # 1. Exact P1-8 repro: 3 injected socket read timeouts mid-payload MUST leak 0 pinned slots!
        ring_leak = _BoundedPeerStagingRing(total_bytes=8 * 65536, slot_bytes=65536)
        pool = _PeerHttpPool("http://127.0.0.1:9", timeout_s=0.5)
        try:
            hdr_and_item = (
                nvc_mod.SKVB_HEADER_STRUCT.pack(nvc_mod.SKVB_MAGIC, 1)
                + nvc_mod.SKVB_ITEM_STRUCT.pack(b"\x44" * 32, 1, 0x12345678, 4096)
            )

            class _TimeoutMidPayloadResp:
                status = 200
                version = 11
                will_close = True

                def __init__(self) -> None:
                    self._hdr_buf = memoryview(hdr_and_item)
                    self._pos = 0

                def getheader(self, _name: str) -> str | None:
                    return "close"

                def readinto(self, dst: memoryview) -> int:
                    rem = len(self._hdr_buf) - self._pos
                    if rem > 0:
                        take = min(len(dst), rem)
                        dst[:take] = self._hdr_buf[self._pos : self._pos + take]
                        self._pos += take
                        return take
                    raise socket.timeout("injected mid-payload read timeout")

                def read(self, _n: int = -1) -> bytes:
                    return b""

            class _FakeConn:
                sock = SimpleNamespace(settimeout=lambda _t: None)

                def connect(self) -> None:
                    return

                def request(self, *_a: object, **_kw: object) -> None:
                    return

                def getresponse(self) -> _TimeoutMidPayloadResp:
                    return _TimeoutMidPayloadResp()

                def close(self) -> None:
                    return

            with mock.patch.object(pool, "_new_conn", side_effect=lambda: _FakeConn()):
                for _ in range(3):
                    with self.assertRaises(socket.timeout):
                        pool.post_stream_skvb_into_ring(
                            "/v1/kv/blocks/fetch-batch",
                            b"{}",
                            {},
                            ring=ring_leak,
                            req_generation=1,
                            store_generation=1,
                        )
            self.assertEqual(
                ring_leak.snapshot_stats()["pinned_slots"],
                0,
                "P1-8: 3 injected read timeouts must leave ZERO pinned slots!",
            )
        finally:
            pool.close()
            ring_leak.close()

        # 2. Exact P1-9 repro: Healthy 129 x 256 KiB (32.25 MiB) fetch through a 32 MiB (128 x 256 KiB) ring!
        with tempfile.TemporaryDirectory() as tmp:
            peer_ring_129 = Path(tmp) / "peer_129.bin"
            n_blocks = 129
            blk_bytes = 256 * 1024
            keys_129 = [("wave_129_key", idx) for idx in range(n_blocks)]
            shas_129 = [offload_key_to_sha256(k, namespace="ds41v2") for k in keys_129]
            expected_tags: list[bytes] = []

            writer_129 = open_kv_nvme_store(
                str(peer_ring_129),
                64 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            scratch_blk = bytearray(blk_bytes)
            c_scratch = (ctypes.c_ubyte * blk_bytes).from_buffer(scratch_blk)
            for idx, sha in enumerate(shas_129):
                tag = f"WAVE129_BLK_{idx:03d}_".encode("ascii")  # 16 bytes
                expected_tags.append(tag)
                scratch_blk[:16] = tag
                scratch_blk[-16:] = tag
                struct.pack_into("<I", scratch_blk, 16, idx)
                jid = writer_129.submit_write_batch(
                    [sha], [(ctypes.addressof(c_scratch), blk_bytes)]
                )
                ok_i, _ = writer_129.wait(jid)
                self.assertTrue(ok_i)
            del c_scratch
            writer_129.sync_index()
            writer_129.close()

            peer_ro = ZeroDictKVPeerStore(ring_path=str(peer_ring_129), prefer_c_lib=True)
            peer_srv = _ThreadedKVPeerServer(
                ("127.0.0.1", 0),
                _KVPeerRequestHandler,
                store=peer_ro,
                enable_stream_batch=True,
            )
            peer_port = int(peer_srv.server_address[1])
            threading.Thread(target=peer_srv.serve_forever, daemon=True).start()

            local_ring = Path(tmp) / "local_129.bin"
            local_store = open_kv_nvme_store(
                str(local_ring),
                64 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            shared_129 = SharedTierKVClient(peer_urls=[f"http://127.0.0.1:{peer_port}"])
            worker = SparkNVMeOffloadingWorker(store=local_store, shared_tier=shared_129)
            try:
                with mock.patch.dict(
                    os.environ,
                    {
                        "SPARK_V070_KVPEER_STREAM": "1",
                        "SPARK_V070_KVPEER_RING_MIB": "32",  # Exact 128 x 256 KiB slots!
                    },
                    clear=False,
                ):
                    dst_arena = mmap.mmap(-1, n_blocks * blk_bytes, access=mmap.ACCESS_WRITE)
                    c_arena = (ctypes.c_ubyte * (n_blocks * blk_bytes)).from_buffer(dst_arena)
                    base_dst = ctypes.addressof(c_arena)
                    try:
                        dev_ptrs = [
                            [(base_dst + i * blk_bytes, blk_bytes)] for i in range(n_blocks)
                        ]
                        spec_129 = SparkNVMeLoadStoreSpec(
                            keys_129,
                            peer_routes={s: (0,) for s in shas_129},
                            generation=0,
                            op_id=1,
                        )
                        self.assertTrue(worker.submit_load(129, spec_129, dev_ptrs))
                        worker.wait({129})
                        fin = worker.get_finished()
                        self.assertEqual(len(fin), 1)
                        ok_129 = fin[0]["success"] if isinstance(fin[0], dict) else fin[0].success
                        self.assertTrue(ok_129, "P1-9: 129 x 256 KiB over 128-slot 32 MiB ring must succeed 129/129!")
                        mv_arena = memoryview(dst_arena)
                        try:
                            for idx in range(n_blocks):
                                off = idx * blk_bytes
                                self.assertEqual(bytes(mv_arena[off : off + 16]), expected_tags[idx])
                                self.assertEqual(bytes(mv_arena[off + blk_bytes - 16 : off + blk_bytes]), expected_tags[idx])
                        finally:
                            mv_arena.release()
                        worker.flush_promotions(timeout_s=5.0)
                        assert worker._peer_staging_ring is not None
                        self.assertEqual(worker._peer_staging_ring.num_slots, 128)
                        self.assertEqual(worker._peer_staging_ring.snapshot_stats()["pinned_slots"], 0)
                    finally:
                        del c_arena
                        dst_arena.close()

                    # 3. P1-10 Cross-process reset epoch file (`<ring_path>.epoch`) blocks stale promotion
                    # even with ZERO in-process `_ACTIVE_MANAGERS`!
                    ring = worker._get_or_create_peer_staging_ring()
                    stale_sha = b"\x7e" * 32
                    stale_lease = ring.acquire_lease(4096, req_generation=50, store_generation=0)
                    assert stale_lease is not None
                    stale_lease.mark_crc_verified(stale_sha)
                    # Simulate external Scheduler process advancing `<local_ring>.epoch` -> 5!
                    _write_ring_reset_epoch(str(local_ring), 5)
                    with mock.patch.object(nvc_mod, "_ACTIVE_MANAGERS", []):
                        worker._submit_async_ring_promotion(
                            [(stale_sha, stale_lease)],
                            expected_req_generation=50,
                            expected_store_generation=0,
                            mgr_generations=[],
                        )
                    worker.flush_promotions(timeout_s=2.0)
                    self.assertIsNone(
                        local_store.read_block_bytes(stale_sha),
                        "P1-10: Cross-process reset epoch must block stale pre-reset ring promotion!",
                    )
                    self.assertEqual(ring.snapshot_stats()["pinned_slots"], 0)

                    # 4. P2: Saturated `_promote_sem` accurately counts `promote_dropped_total`!
                    valid_lease_a = ring.acquire_lease(4096, req_generation=60, store_generation=5)
                    valid_lease_b = ring.acquire_lease(4096, req_generation=60, store_generation=5)
                    assert valid_lease_a is not None and valid_lease_b is not None
                    valid_lease_a.mark_crc_verified(b"\x81" * 32)
                    valid_lease_b.mark_crc_verified(b"\x82" * 32)
                    dropped_before = worker.snapshot_worker_stats()["promote_dropped_total"]
                    # Exhaust semaphore (default max_pending_promotions=32)
                    acquired_permits = 0
                    while worker._promote_sem.acquire(blocking=False):
                        acquired_permits += 1
                    try:
                        worker._submit_async_ring_promotion(
                            [(b"\x81" * 32, valid_lease_a), (b"\x82" * 32, valid_lease_b)],
                            expected_req_generation=60,
                            expected_store_generation=5,
                        )
                    finally:
                        for _ in range(acquired_permits):
                            worker._promote_sem.release()
                    dropped_after = worker.snapshot_worker_stats()["promote_dropped_total"]
                    self.assertEqual(dropped_after - dropped_before, 2)
                    self.assertEqual(ring.snapshot_stats()["pinned_slots"], 0)

                    # 5. P1-10 Failed CUDA post-H2D completion fence permanently quarantines touched slots!
                    q_dst = (ctypes.c_ubyte * blk_bytes)()
                    q_spec = SparkNVMeLoadStoreSpec(
                        [keys_129[0]],
                        peer_routes={shas_129[0]: (0,)},
                        generation=5,
                        op_id=99,
                    )
                    # Evict local promoted copy so worker takes the peer ring path
                    empty_ring = Path(tmp) / "quarantine_local.bin"
                    q_store = open_kv_nvme_store(
                        str(empty_ring), 8 * 1024 * 1024, prefer_native=False, register_cuda=False
                    )
                    q_worker = SparkNVMeOffloadingWorker(store=q_store, shared_tier=shared_129)
                    try:
                        call_idx = [0]

                        def _fail_second_event() -> object:
                            call_idx[0] += 1
                            if call_idx[0] == 1:
                                return None  # pre-dispatch ready_ev
                            raise RuntimeError("injected post-H2D cudaEventRecord failure")

                        with mock.patch.object(
                            q_worker, "_record_ready_event", side_effect=_fail_second_event
                        ), mock.patch.object(
                            nvc_mod, "_is_cuda_active_or_broken", return_value=True
                        ), mock.patch.object(
                            nvc_mod, "_copy_ptr_to_segments", return_value=True
                        ):
                            self.assertTrue(
                                q_worker.submit_load(
                                    501, q_spec, [[(ctypes.addressof(q_dst), blk_bytes)]]
                                )
                            )
                            q_worker.wait({501})
                            q_fin = q_worker.get_finished()[0]
                            q_ok = q_fin["success"] if isinstance(q_fin, dict) else q_fin.success
                            self.assertFalse(q_ok)
                            assert q_worker._peer_staging_ring is not None
                            q_stats = q_worker._peer_staging_ring.snapshot_stats()
                            self.assertEqual(q_stats["quarantined_slots"], 1)
                            self.assertEqual(q_stats["pinned_slots"], 0)
                            self.assertEqual(q_worker._peer_staging_ring.usable_slot_count(), 127)
                    finally:
                        q_worker.shutdown()
            finally:
                worker.shutdown()
                peer_srv.shutdown()
                peer_srv.server_close()
                peer_ro.close()

    def test_10_round2_p1_9_budgeted_per_wave_promotion_and_p1_10_restart_epoch_parity(self) -> None:
        """[R]/[S] Round-2 #441 closure:
        1. P1-9: Per-wave promotion reserves `_promote_inflight_bytes` & dedicated
           `_promote_pinned_ring_slots` BEFORE copying any host bytes (`0` unbudgeted
           `bytes(mv_p)` copies when budget is exhausted, `< 2 MiB` heap delta across
           a `129 x 256 KiB = 32.25 MiB` multi-wave load under a `4 MiB` promotion cap,
           and exact `8 MiB` ring-pin + `2 MiB` budgeted host spillover under a `10 MiB` cap).
        2. P1-10: `SparkNVMeOffloadingManager` and `SparkNVMeOffloadingWorker` both
           bootstrap monotonically from `<ring_path>.epoch` across restarts so fresh
           post-restart peer/local loads succeed, and `.epoch` publication or corruption
           `OSError`s propagate fail-closed instead of silently diverging.
        """
        import gc
        import tracemalloc
        import patches.spark_ds41_trellismx.nvme_kv_connector as nvc_mod
        from patches.spark_ds41_trellismx.nvme_kv_connector import (
            SharedTierKVClient,
            SparkNVMeLoadStoreSpec,
            SparkNVMeOffloadingManager,
            SparkNVMeOffloadingWorker,
            _read_ring_reset_epoch,
            offload_key_to_sha256,
            open_kv_nvme_store,
        )
        from scripts.kvpeer_v070 import (
            ZeroDictKVPeerStore,
            _KVPeerRequestHandler,
            _ThreadedKVPeerServer,
        )

        with tempfile.TemporaryDirectory() as tmp:
            peer_ring_path = Path(tmp) / "peer_r2_ring.bin"
            peer_store = open_kv_nvme_store(
                str(peer_ring_path),
                64 * 1024 * 1024,
                prefer_native=False,
                register_cuda=False,
            )
            n_blocks = 129
            blk_bytes = 256 * 1024
            keys_129 = [f"v070-r2-blk-{i}" for i in range(n_blocks)]
            shas_129 = [offload_key_to_sha256(k, namespace="ds41v2") for k in keys_129]
            payloads_129: list[bytes] = []
            c_srcs: list[ctypes.Array[ctypes.c_ubyte]] = []
            write_ops: list[tuple[int, int]] = []
            for i in range(n_blocks):
                pat = ((i + 17) & 0xFF).to_bytes(1, "little") * blk_bytes
                payloads_129.append(pat)
                cbuf = (ctypes.c_ubyte * blk_bytes).from_buffer_copy(pat)
                c_srcs.append(cbuf)
                write_ops.append((ctypes.addressof(cbuf), blk_bytes))

            wid = peer_store.submit_write_batch(shas_129, write_ops)
            ok_w, _ = peer_store.wait(wid)
            self.assertTrue(ok_w)
            peer_store.sync_index()
            peer_store.close()

            peer_ro = ZeroDictKVPeerStore(
                ring_path=str(peer_ring_path),
                prefer_c_lib=True,
            )
            peer_srv = _ThreadedKVPeerServer(
                ("127.0.0.1", 0),
                _KVPeerRequestHandler,
                store=peer_ro,
                api_key="r2-secret",
                enable_stream_batch=True,
            )
            peer_port = int(peer_srv.server_address[1])
            srv_thread = threading.Thread(target=peer_srv.serve_forever, daemon=True)
            srv_thread.start()

            try:
                peer_url = f"http://127.0.0.1:{peer_port}"
                with mock.patch.dict(
                    os.environ,
                    {
                        "SPARK_V070_KVPEER_STREAM": "1",
                        "SPARK_V070_KVPEER_RING_MIB": "32",
                    },
                    clear=False,
                ):
                    # --- Sub-case A: P1-9 4 MiB promotion cap (< 8 MiB ring-pin cap) ---
                    # Pause promotion disk writes so in-flight promotions stay held across
                    # all 3 waves [64, 64, 1]: 16 blocks (4.0 MiB) pin ring slots zero-copy,
                    # 113 blocks drop immediately with ZERO `bytes(mv_p)` host allocations!
                    loc_a_path = Path(tmp) / "loc_a_ring.bin"
                    store_a = open_kv_nvme_store(
                        str(loc_a_path),
                        64 * 1024 * 1024,
                        prefer_native=False,
                        register_cuda=False,
                    )
                    shared_a = SharedTierKVClient(
                        peer_urls=[peer_url],
                        peer_api_key="r2-secret",
                        verify_crc=True,
                    )
                    worker_a = SparkNVMeOffloadingWorker(
                        store=store_a,
                        shared_tier=shared_a,
                        max_pending_promotion_bytes=4 * 1024 * 1024,
                    )
                    try:
                        # Pre-allocate staging ring outside tracemalloc window so we measure
                        # purely per-load Python heap allocations across the 32.25 MiB fetch.
                        ring_a = worker_a._get_or_create_peer_staging_ring()
                        self.assertEqual(ring_a.num_slots, 128)

                        promo_gate_a = threading.Event()
                        orig_write_a = store_a.submit_write_batch

                        def _gated_write_a(keys_w: list[bytes], ops_w: list[tuple[int, int]]) -> int:
                            promo_gate_a.wait(timeout=5.0)
                            return orig_write_a(keys_w, ops_w)

                        dst_a = [(ctypes.c_ubyte * blk_bytes)() for _ in range(n_blocks)]
                        ptrs_a = [[(ctypes.addressof(b), blk_bytes)] for b in dst_a]
                        spec_a = SparkNVMeLoadStoreSpec(
                            keys_129,
                            peer_routes={s: (0,) for s in shas_129},
                            generation=0,
                            op_id=1,
                        )

                        with mock.patch.object(
                            store_a, "submit_write_batch", side_effect=_gated_write_a
                        ), mock.patch.object(
                            worker_a,
                            "_submit_async_host_promotion",
                            wraps=worker_a._submit_async_host_promotion,
                        ) as spy_host_promo_a:
                            gc.collect()
                            tracemalloc.start()
                            snap0_a = tracemalloc.take_snapshot()
                            base_cur_a, _ = tracemalloc.get_traced_memory()
                            try:
                                self.assertTrue(worker_a.submit_load(601, spec_a, ptrs_a))
                                worker_a.wait({601})
                                snap1_a = tracemalloc.take_snapshot()
                                _, peak_a = tracemalloc.get_traced_memory()
                            finally:
                                tracemalloc.stop()

                            fin_a = worker_a.get_finished()
                            self.assertEqual(len(fin_a), 1)
                            ok_a = fin_a[0]["success"] if isinstance(fin_a[0], dict) else fin_a[0].success
                            self.assertTrue(ok_a)

                            # While promotion write gate is STILL closed:
                            st_mid_a = worker_a.snapshot_worker_stats()
                            self.assertEqual(st_mid_a["promote_inflight_bytes"], 4 * 1024 * 1024)
                            self.assertEqual(st_mid_a["promote_pinned_ring_slots"], 16)
                            self.assertEqual(st_mid_a["promote_queued_total"], 16)
                            self.assertEqual(st_mid_a["promote_dropped_total"], 113)
                            self.assertEqual(spy_host_promo_a.call_count, 0)

                            nvc_filt = [tracemalloc.Filter(True, "*nvme_kv_connector.py")]
                            nvc_delta_a = sum(
                                st.size_diff
                                for st in snap1_a.filter_traces(nvc_filt).compare_to(
                                    snap0_a.filter_traces(nvc_filt), "filename"
                                )
                            )
                            self.assertLess(
                                nvc_delta_a,
                                256 * 1024,
                                f"Expected <256 KiB connector heap delta (0 host copies), got {nvc_delta_a} B",
                            )
                            heap_delta_a = max(0, peak_a - base_cur_a)
                            self.assertLess(
                                heap_delta_a,
                                6 * 1024 * 1024,
                                f"Expected <6 MiB total process peak (incl. mock peer 2x2 MiB pool), got {heap_delta_a} B",
                            )

                            promo_gate_a.set()
                            worker_a.flush_promotions(timeout_s=5.0)

                        for idx_b in range(n_blocks):
                            self.assertEqual(bytes(dst_a[idx_b]), payloads_129[idx_b])
                        st_end_a = worker_a.snapshot_worker_stats()
                        self.assertEqual(st_end_a["promote_inflight_bytes"], 0)
                        self.assertEqual(st_end_a["promote_pinned_ring_slots"], 0)
                        self.assertEqual(ring_a.snapshot_stats()["pinned_slots"], 0)
                    finally:
                        worker_a.shutdown()
                        shared_a.close()
                        store_a.close()

                    # --- Sub-case B: P1-9 10 MiB promotion cap (> 8 MiB 32-slot ring-pin cap) ---
                    # Verify 32 blocks (8.0 MiB) use zero-copy ring pins, ONLY 8 blocks (2.0 MiB)
                    # allocate budgeted `bytes(mv_p)` host copies, and remaining 89 blocks drop
                    # immediately without calling `bytes(mv_p)`!
                    loc_b_path = Path(tmp) / "loc_b_ring.bin"
                    store_b = open_kv_nvme_store(
                        str(loc_b_path),
                        64 * 1024 * 1024,
                        prefer_native=False,
                        register_cuda=False,
                    )
                    shared_b = SharedTierKVClient(
                        peer_urls=[peer_url],
                        peer_api_key="r2-secret",
                        verify_crc=True,
                    )
                    worker_b = SparkNVMeOffloadingWorker(
                        store=store_b,
                        shared_tier=shared_b,
                        max_pending_promotion_bytes=10 * 1024 * 1024,
                    )
                    try:
                        ring_b = worker_b._get_or_create_peer_staging_ring()
                        promo_gate_b = threading.Event()
                        orig_write_b = store_b.submit_write_batch

                        def _gated_write_b(keys_w: list[bytes], ops_w: list[tuple[int, int]]) -> int:
                            promo_gate_b.wait(timeout=5.0)
                            return orig_write_b(keys_w, ops_w)

                        dst_b = [(ctypes.c_ubyte * blk_bytes)() for _ in range(n_blocks)]
                        ptrs_b = [[(ctypes.addressof(b), blk_bytes)] for b in dst_b]
                        spec_b = SparkNVMeLoadStoreSpec(
                            keys_129,
                            peer_routes={s: (0,) for s in shas_129},
                            generation=0,
                            op_id=2,
                        )

                        with mock.patch.object(
                            store_b, "submit_write_batch", side_effect=_gated_write_b
                        ):
                            gc.collect()
                            tracemalloc.start()
                            snap0_b = tracemalloc.take_snapshot()
                            base_cur_b, _ = tracemalloc.get_traced_memory()
                            try:
                                self.assertTrue(worker_b.submit_load(602, spec_b, ptrs_b))
                                worker_b.wait({602})
                                snap1_b = tracemalloc.take_snapshot()
                                _, peak_b = tracemalloc.get_traced_memory()
                            finally:
                                tracemalloc.stop()

                            fin_b = worker_b.get_finished()
                            ok_b = fin_b[0]["success"] if isinstance(fin_b[0], dict) else fin_b[0].success
                            self.assertTrue(ok_b)

                            st_mid_b = worker_b.snapshot_worker_stats()
                            self.assertEqual(st_mid_b["promote_inflight_bytes"], 10 * 1024 * 1024)
                            self.assertEqual(st_mid_b["promote_pinned_ring_slots"], 32)
                            self.assertEqual(st_mid_b["promote_queued_total"], 40)
                            self.assertEqual(st_mid_b["promote_dropped_total"], 89)

                            nvc_filt_b = [tracemalloc.Filter(True, "*nvme_kv_connector.py")]
                            nvc_delta_b = sum(
                                st.size_diff
                                for st in snap1_b.filter_traces(nvc_filt_b).compare_to(
                                    snap0_b.filter_traces(nvc_filt_b), "filename"
                                )
                            )
                            self.assertLess(
                                nvc_delta_b,
                                2560 * 1024,
                                f"Expected <2.5 MiB connector heap delta for 2 MiB budgeted host spillover, got {nvc_delta_b} B",
                            )
                            heap_delta_b = max(0, peak_b - base_cur_b)
                            self.assertLess(
                                heap_delta_b,
                                8 * 1024 * 1024,
                                f"Expected <8 MiB total process peak (incl. mock peer pool + 2 MiB spillover), got {heap_delta_b} B",
                            )

                            promo_gate_b.set()
                            worker_b.flush_promotions(timeout_s=5.0)

                        st_end_b = worker_b.snapshot_worker_stats()
                        self.assertEqual(st_end_b["promote_inflight_bytes"], 0)
                        self.assertEqual(st_end_b["promote_pinned_ring_slots"], 0)
                        self.assertEqual(ring_b.snapshot_stats()["pinned_slots"], 0)
                    finally:
                        worker_b.shutdown()
                        shared_b.close()
                        store_b.close()

                    # --- Sub-case C: P1-10 Restart `.epoch` Parity & Publication Failure Propagation ---
                    restart_ring = Path(tmp) / "restart_epoch_ring.bin"
                    self.assertEqual(_read_ring_reset_epoch(str(restart_ring)), 0)

                    mgr1 = SparkNVMeOffloadingManager(
                        ring_path=str(restart_ring),
                        capacity_bytes=16 * 1024 * 1024,
                        async_peer_lookup=False,
                        shared_tier=SharedTierKVClient(
                            peer_urls=[peer_url], peer_api_key="r2-secret"
                        ),
                    )
                    try:
                        self.assertEqual(mgr1._cache_generation, 0)
                        for expected_g in range(1, 6):
                            mgr1.reset_cache()
                            self.assertEqual(mgr1._cache_generation, expected_g)
                        self.assertEqual(_read_ring_reset_epoch(str(restart_ring)), 5)
                    finally:
                        mgr1.shutdown()

                    # Simulate scheduler/engine restart against the same ring_path:
                    # BOTH new manager and new worker MUST bootstrap at generation 5,
                    # and fresh post-restart loads MUST succeed!
                    store_r = open_kv_nvme_store(
                        str(restart_ring),
                        16 * 1024 * 1024,
                        prefer_native=False,
                        register_cuda=False,
                    )
                    shared_r_mgr = SharedTierKVClient(
                        peer_urls=[peer_url], peer_api_key="r2-secret"
                    )
                    shared_r_wk = SharedTierKVClient(
                        peer_urls=[peer_url], peer_api_key="r2-secret", verify_crc=True
                    )
                    mgr2 = SparkNVMeOffloadingManager(
                        ring_path=str(restart_ring),
                        capacity_bytes=16 * 1024 * 1024,
                        async_peer_lookup=False,
                        shared_tier=shared_r_mgr,
                    )
                    worker_r = SparkNVMeOffloadingWorker(
                        store=store_r,
                        shared_tier=shared_r_wk,
                    )
                    try:
                        self.assertEqual(mgr2._cache_generation, 5)
                        self.assertEqual(worker_r._authoritative_store_gen, 5)

                        # Populate manager peer route via lookup and prepare_load -> spec.generation == 5
                        hit_r = mgr2.lookup(keys_129[0], None)
                        self.assertEqual(str(hit_r).split(".")[-1], "HIT")
                        spec_r = mgr2.prepare_load([keys_129[0]], req_context="req-post-restart")
                        self.assertEqual(spec_r.generation, 5)

                        dst_r = (ctypes.c_ubyte * blk_bytes)()
                        self.assertTrue(
                            worker_r.submit_load(
                                603, spec_r, [[(ctypes.addressof(dst_r), blk_bytes)]]
                            )
                        )
                        worker_r.wait({603})
                        fin_r = worker_r.get_finished()
                        ok_r = fin_r[0]["success"] if isinstance(fin_r[0], dict) else fin_r[0].success
                        self.assertTrue(ok_r)
                        self.assertEqual(bytes(dst_r), payloads_129[0])
                        worker_r.flush_promotions(timeout_s=5.0)

                        # Next reset advances monotonically 5 -> 6!
                        mgr2.reset_cache()
                        self.assertEqual(mgr2._cache_generation, 6)
                        self.assertEqual(_read_ring_reset_epoch(str(restart_ring)), 6)

                        # `.epoch` publication failure MUST propagate (never silently acknowledge reset)!
                        with mock.patch.object(
                            nvc_mod.os,
                            "replace",
                            side_effect=OSError("simulated .epoch disk write failure"),
                        ):
                            with self.assertRaises(OSError):
                                mgr2.reset_cache()
                        self.assertEqual(mgr2._cache_generation, 6)
                        self.assertEqual(_read_ring_reset_epoch(str(restart_ring)), 6)
                    finally:
                        worker_r.shutdown()
                        mgr2.shutdown()
                        shared_r_wk.close()
                        store_r.close()

                    # Corrupt `.epoch` on disk MUST fail closed on startup rather than silently resetting to 0!
                    Path(f"{restart_ring}.epoch").write_bytes(b"BAD_EPOCH_BYTES!!")
                    with self.assertRaises(OSError):
                        SparkNVMeOffloadingManager(
                            ring_path=str(restart_ring),
                            capacity_bytes=16 * 1024 * 1024,
                            async_peer_lookup=False,
                        )
            finally:
                peer_srv.shutdown()
                peer_srv.server_close()
                peer_ro.close()


if __name__ == "__main__":
    unittest.main()
