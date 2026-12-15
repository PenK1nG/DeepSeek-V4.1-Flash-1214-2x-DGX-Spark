"""Zero-dependency ctypes Python wrapper for `libe8m0_lut_unpack.so` (sm_121a Mode-2 E8M0 unpack)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

OFF_W13_SF2B = 0x870000
OFF_W2_SF2B = 0x886800
W13_SF2B_U32 = 23_040
W2_SF2B_U32 = 11_520
W13_SF_ELEMS = 368_640
W2_SF_ELEMS = 184_320
RECORD_BYTES = 8_990_720


def _find_lib(lib_path: Optional[str | Path] = None) -> Path:
    if lib_path is not None:
        return Path(lib_path)
    env_path = os.environ.get("DS41_E8M0_UNPACK_LIB")
    if env_path:
        return Path(env_path)
    here = Path(__file__).resolve().parent
    for candidate in (
        here / "build" / "libe8m0_lut_unpack.so",
        here / "libe8m0_lut_unpack.so",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find libe8m0_lut_unpack.so next to {here}. "
        f"Build it on DGX Spark with `make -C csrc build/libe8m0_lut_unpack.so` (or `make -C csrc libe8m0_lut_unpack.so`) "
        f"or set DS41_E8M0_UNPACK_LIB."
    )


class E8M0LutUnpacker:
    """Thin ctypes wrapper for sm_121a Mode-2 E8M0 SfAtom unpack CUDA kernels."""

    def __init__(self, lib_path: Optional[str | Path] = None):
        path = _find_lib(lib_path)
        self.lib = ctypes.CDLL(str(path))
        c_void_p = ctypes.c_void_p
        c_u32 = ctypes.c_uint32
        c_size = ctypes.c_size_t
        c_int = ctypes.c_int

        self.lib.ds41_unpack_e8m0_mode2_sfatom.argtypes = [
            c_void_p, c_void_p, c_u32, c_u32, c_u32, c_int, c_void_p, c_void_p, c_void_p
        ]
        self.lib.ds41_unpack_e8m0_mode2_sfatom.restype = c_int

        self.lib.ds41_unpack_e8m0_mode2_w13_w2.argtypes = [
            c_void_p, c_void_p, c_void_p, c_u32, c_void_p, c_void_p, c_void_p
        ]
        self.lib.ds41_unpack_e8m0_mode2_w13_w2.restype = c_int

        self.lib.ds41_unpack_e8m0_mode2_w13_w2_vec2.argtypes = [
            c_void_p, c_void_p, c_void_p, c_u32, c_void_p, c_void_p, c_void_p
        ]
        self.lib.ds41_unpack_e8m0_mode2_w13_w2_vec2.restype = c_int

        self.lib.ds41_unpack_e8m0_mode2_slots_w13_w2.argtypes = [
            c_void_p, c_size, c_void_p, c_void_p, c_void_p, c_u32, c_void_p, c_void_p, c_void_p
        ]
        self.lib.ds41_unpack_e8m0_mode2_slots_w13_w2.restype = c_int

    @staticmethod
    def _ptr(obj) -> int:
        if obj is None:
            return 0
        if isinstance(obj, int):
            return obj
        if hasattr(obj, "data_ptr"):
            return int(obj.data_ptr())
        raise TypeError(f"Expected int pointer or Tensor with .data_ptr(), got {type(obj)}")

    @staticmethod
    def _stream(stream) -> int:
        if stream is None:
            return 0
        if isinstance(stream, int):
            return stream
        if hasattr(stream, "cuda_stream"):
            return int(stream.cuda_stream)
        raise TypeError(f"Expected int stream handle or torch.cuda.Stream, got {type(stream)}")

    def unpack_single(
        self,
        record_ptrs,
        dst_scratch,
        num_active: int,
        is_w2: bool,
        overflow_exc_table=None,
        overflow_exc_offsets=None,
        stream=None,
    ) -> None:
        sf_off = OFF_W2_SF2B if is_w2 else OFF_W13_SF2B
        n_u32 = W2_SF2B_U32 if is_w2 else W13_SF2B_U32
        rc = self.lib.ds41_unpack_e8m0_mode2_sfatom(
            self._ptr(record_ptrs),
            self._ptr(dst_scratch),
            int(num_active),
            sf_off,
            n_u32,
            1 if is_w2 else 0,
            self._ptr(overflow_exc_table),
            self._ptr(overflow_exc_offsets),
            self._stream(stream),
        )
        if rc != 0:
            raise RuntimeError(f"ds41_unpack_e8m0_mode2_sfatom failed with CUDA error {rc}")

    def unpack_w13_w2(
        self,
        record_ptrs,
        dst_w13_scratch,
        dst_w2_scratch,
        num_active: int,
        overflow_exc_table=None,
        overflow_exc_offsets=None,
        stream=None,
        vec2: bool = False,
    ) -> None:
        fn = self.lib.ds41_unpack_e8m0_mode2_w13_w2_vec2 if vec2 else self.lib.ds41_unpack_e8m0_mode2_w13_w2
        rc = fn(
            self._ptr(record_ptrs),
            self._ptr(dst_w13_scratch),
            self._ptr(dst_w2_scratch),
            int(num_active),
            self._ptr(overflow_exc_table),
            self._ptr(overflow_exc_offsets),
            self._stream(stream),
        )
        if rc != 0:
            raise RuntimeError(f"ds41_unpack_e8m0_mode2_w13_w2 failed with CUDA error {rc}")

    def unpack_slots_w13_w2(
        self,
        slot_pool_base,
        active_slot_ids,
        dst_w13_scratch,
        dst_w2_scratch,
        num_active: int,
        slot_stride_bytes: int = RECORD_BYTES,
        overflow_exc_table=None,
        overflow_exc_offsets=None,
        stream=None,
    ) -> None:
        rc = self.lib.ds41_unpack_e8m0_mode2_slots_w13_w2(
            self._ptr(slot_pool_base),
            int(slot_stride_bytes),
            self._ptr(active_slot_ids),
            self._ptr(dst_w13_scratch),
            self._ptr(dst_w2_scratch),
            int(num_active),
            self._ptr(overflow_exc_table),
            self._ptr(overflow_exc_offsets),
            self._stream(stream),
        )
        if rc != 0:
            raise RuntimeError(f"ds41_unpack_e8m0_mode2_slots_w13_w2 failed with CUDA error {rc}")
