"""PyTorch CUDAExtension builder for sm_121a Mode-2 E8M0 unpack and Fused Hadamard+SwiGLU+MXFP8 kernels."""

import os
import subprocess
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.1a")
here = Path(__file__).resolve().parent


def build_cu_object(cu_src: Path, obj_dst: Path) -> str:
    """Compile a .cu file to a distinct .cu.o path to avoid ninja .cpp/.cu stem collisions."""
    obj_dst.parent.mkdir(parents=True, exist_ok=True)
    if not obj_dst.exists() or cu_src.stat().st_mtime > obj_dst.stat().st_mtime:
        nvcc = str(Path(CUDA_HOME) / "bin" / "nvcc") if CUDA_HOME else "nvcc"
        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            "-arch=sm_121a",
            "--use_fast_math",
            "-Xcompiler",
            "-fPIC",
            f"-I{here}",
            "-c",
            str(cu_src),
            "-o",
            str(obj_dst),
        ]
        subprocess.run(cmd, check=True)
    return str(obj_dst)


fused_cu_obj = build_cu_object(
    here / "fused_hadamard_mxfp8.cu",
    here / "build" / "fused_hadamard_mxfp8_cu.o",
)

setup(
    name="ds41_kernels",
    version="0.2.0",
    ext_modules=[
        CUDAExtension(
            name="ds41_e8m0_kernels",
            sources=[
                str(here / "e8m0_lut_unpack_torch.cpp"),
                str(here / "e8m0_lut_unpack.cu"),
            ],
            include_dirs=[str(here)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "-arch=sm_121a", "--use_fast_math"],
            },
        ),
        CUDAExtension(
            name="ds41_fused_hadamard_mxfp8",
            sources=[str(here / "fused_hadamard_mxfp8.cpp")],
            extra_objects=[fused_cu_obj],
            include_dirs=[str(here)],
            extra_compile_args={"cxx": ["-O3", "-std=c++17"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
