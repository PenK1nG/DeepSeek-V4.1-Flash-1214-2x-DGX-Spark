# SPDX-License-Identifier: Apache-2.0
"""CUDA < 13.4 ``ptxas`` compatibility guard for SM121a ``cp.async`` cache hints.

On NVIDIA GB10 (``sm_121a``) with CUDA 13.3 ``ptxas`` (e.g. PyTorch NGC 26.07
overlay images), compiling TileLang kernels that combine ``extern __shared__``
(allocated to uniform register ``UR0``) with inline PTX
``cp.async.{ca,cg}.shared.global.L2::cache_hint`` causes ``ptxas`` to emit an
illegal odd 64-bit descriptor register (``desc[UR1]``) on ``LDGSTS``, trapping
with ``CUDA_ERROR_ILLEGAL_INSTRUCTION`` (``Xid 13: Illegal Instruction Parameter``).

CUDA 13.5+ ``ptxas`` (used by canonical ``cu135-nightly`` builds) does not
exhibit this bug. This hook automatically detects ``CUDA < 13.4`` (or explicit
``SPARK_DS41_CP_ASYNC_CACHE_HINT=0``) and rewrites only the 5 ``cp.async``
``L2::cache_hint`` inline-PTX header constants in ``spark_ds41.tilelang``
(``gemm``, ``vocab``, ``mhc``, ``moe``) to standard ``cp.async`` (preserving
``.cg``/``.ca`` L1 policy, ``.L2::128B`` prefetch, and zero-fill ``src_size``),
while remaining a complete no-op on CUDA >= 13.4.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import subprocess
import sys
from typing import Any

logger = logging.getLogger(__name__)

_VERSION_RE = re.compile(r"(\d+)\.(\d+)")

# Target modules in spark_ds41-1221 (all str module attributes containing
# cp.async.*.shared.global.L2::cache_hint — including import-time concatenated
# _COMBINED_* headers — are sanitized automatically).
_TARGET_MODULES: frozenset[str] = frozenset(
    {
        "spark_ds41.tilelang.gemm",
        "spark_ds41.tilelang.vocab",
        "spark_ds41.tilelang.mhc",
        "spark_ds41.tilelang.moe",
    }
)

_PATCHED_ATTR = "_ds41_1214_cuda133_cp_async_patched"


def parse_cuda_version(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    m = _VERSION_RE.search(str(raw))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def detect_cuda_toolkit_version() -> tuple[int, int] | None:
    """Return ``(major, minor)`` of the active CUDA toolkit / nvcc, or None."""
    # Prefer nvcc --version (the actual ptxas compiler invoked by TileLang JIT)
    try:
        out = subprocess.check_output(
            ["nvcc", "--version"], text=True, stderr=subprocess.STDOUT, timeout=3
        )
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m:
            return (int(m.group(1)), int(m.group(2)))
    except Exception:
        pass
    # Fallback to torch.version.cuda if torch is already imported
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        ver = parse_cuda_version(getattr(getattr(torch_mod, "version", None), "cuda", None))
        if ver is not None:
            return ver
    return None


def needs_cuda133_cp_async_guard(
    cuda_version: tuple[int, int] | None = None,
) -> bool:
    """Return True when ``cp.async.*.L2::cache_hint`` should be stripped."""
    mode = os.environ.get("SPARK_DS41_CP_ASYNC_CACHE_HINT", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return True
    if mode in ("1", "true", "yes", "on"):
        return False
    ver = cuda_version if cuda_version is not None else detect_cuda_toolkit_version()
    if ver is None:
        return False
    return ver < (13, 4)


def sanitize_cp_async_cache_hint_header(src: str) -> str:
    """Strip ``.L2::cache_hint`` from ``cp.async.{ca,cg}.shared.global`` PTX.

    Leaves ``ld.global``, ``st.global``, and ``cp.async.bulk.prefetch``
    completely untouched. Idempotent.
    """
    if not src or "cp.async." not in src or "L2::cache_hint" not in src:
        return src

    # gemm._EVICT_FIRST_16B_HEADER and vocab._EVICT_FIRST_16B_HEADER exist solely
    # to alias tl::cp_async_gs -> dsv41_cp_async_evict_first. When standalone,
    # returning "" lets TileLang emit its built-in tl::cp_async_gs<N> (with .cg
    # and .L2::128B).
    if (
        "#define cp_async_gs dsv41_cp_async_evict_first" in src
        and src.count("#ifndef ") == 1
        and "VLLM_DS41_CP_ASYNC_EVICT_FIRST_H_" in src
    ):
        return ""

    out = src

    # 1. Zero-fill variant (tl_w2_cp_async_ef16_z): 4 operands -> 3 operands (drop policy %3)
    out = re.sub(
        r'asm\s+volatile\s*\(\s*"cp\.async\.(ca|cg)\.shared\.global\.L2::cache_hint(\.L2::128B)?\s*'
        r'\[%0\],\s*\[%1\],\s*(\d+),\s*%2,\s*%3;(\\n)?"'
        r'\s*::\s*"r"\(([^)]+)\),\s*"l"\(([^)]+)\),\s*"r"\(([^)]+)\),\s*"l"\(([^)]+)\)\s*\);',
        lambda m: (
            f'asm volatile("cp.async.{m.group(1)}.shared.global{m.group(2) or ""} '
            f'[%0], [%1], {m.group(3)}, %2;{m.group(4) or ""}" '
            f':: "r"({m.group(5)}), "l"({m.group(6)}), "r"({m.group(7)}));'
        ),
        out,
    )

    # 2. Standard 3-operand variant -> 2 operands (drop policy %2)
    out = re.sub(
        r'asm\s+volatile\s*\(\s*"cp\.async\.(ca|cg)\.shared\.global\.L2::cache_hint(\.L2::128B)?\s*'
        r'\[%0\],\s*\[%1\],\s*(\d+),\s*%2;(\\n)?"'
        r'\s*::\s*"r"\(([^)]+)\),\s*"l"\(([^)]+)\),\s*"l"\(([^)]+)\)\s*\);',
        lambda m: (
            f'asm volatile("cp.async.{m.group(1)}.shared.global{m.group(2) or ""} '
            f'[%0], [%1], {m.group(3)};{m.group(4) or ""}" '
            f':: "r"({m.group(5)}), "l"({m.group(6)}));'
        ),
        out,
    )

    # 3. Clean up now-unused local policy variable initializations inside the
    #    rewritten helper functions so nvcc emits no unused-variable warnings.
    out = re.sub(
        r"[ \t]*unsigned long long p = dsv41_(?:mhc|moe)_ef_policy\(\);\n",
        "",
        out,
    )
    out = re.sub(
        r'[ \t]*uint64_t pol;\n[ \t]*asm\("createpolicy\.fractional\.L2::evict_first\.b64 %0, 1\.0;" : "=l"\(pol\)\);\n',
        "",
        out,
    )
    return out


def patch_tilelang_module_headers(module: Any, module_name: str | None = None) -> int:
    """Sanitize all ``cp.async`` ``L2::cache_hint`` header strings on a module."""
    name = module_name or getattr(module, "__name__", "")
    if name not in _TARGET_MODULES:
        return 0
    if getattr(module, _PATCHED_ATTR, False):
        return 0
    changed = 0
    for attr, val in list(vars(module).items()):
        if (
            isinstance(val, str)
            and "cp.async." in val
            and "L2::cache_hint" in val
        ):
            new_val = sanitize_cp_async_cache_hint_header(val)
            if new_val != val:
                setattr(module, attr, new_val)
                changed += 1
    try:
        setattr(module, _PATCHED_ATTR, True)
    except Exception:
        pass
    if changed:
        logger.info(
            "[cuda133-compat] Stripped cp.async L2::cache_hint in %s (%d header(s)) "
            "to avoid CUDA 13.3 ptxas SM121a odd desc[UR1] codegen bug",
            name,
            changed,
        )
    return changed


class _Cuda133CpAsyncHeaderFinder:
    """Zero-overhead ``sys.meta_path`` hook sanitizing target headers on import."""

    def __init__(self) -> None:
        self._remaining = set(_TARGET_MODULES)

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in self._remaining:
            return None
        self._remaining.discard(fullname)
        if not self._remaining and self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        orig_loader = spec.loader
        orig_exec = getattr(orig_loader, "exec_module", None)
        if callable(orig_exec):

            class _WrappedLoader:
                def create_module(self, mod_spec: Any) -> Any:
                    creator = getattr(orig_loader, "create_module", None)
                    return creator(mod_spec) if callable(creator) else None

                def exec_module(self, module: Any) -> None:
                    orig_exec(module)
                    patch_tilelang_module_headers(module, fullname)

            spec.loader = _WrappedLoader()  # type: ignore[assignment]
        return spec


def install_cuda133_cp_async_compat_hook(
    *,
    modules: dict[str, Any] | None = None,
    force: bool = False,
) -> bool:
    """Install the CUDA < 13.4 ``cp.async`` ``L2::cache_hint`` compatibility guard.

    Returns True if the guard was activated (CUDA < 13.4 or ``force=True``),
    False if skipped (CUDA >= 13.4 or explicitly disabled via env).
    """
    if not force and not needs_cuda133_cp_async_guard():
        return False

    if modules is not None:
        for mod_name, mod_obj in modules.items():
            patch_tilelang_module_headers(mod_obj, mod_name)
        return True

    # Patch any target modules already in sys.modules
    remaining = False
    for mod_name in _TARGET_MODULES:
        mod_obj = sys.modules.get(mod_name)
        if mod_obj is not None:
            patch_tilelang_module_headers(mod_obj, mod_name)
        else:
            remaining = True

    if remaining and not any(
        isinstance(f, _Cuda133CpAsyncHeaderFinder) for f in sys.meta_path
    ):
        sys.meta_path.insert(0, _Cuda133CpAsyncHeaderFinder())
    return True


def _resolve_mesh_timeout_ms(default_ms: int) -> int:
    for key in ("SPARKNET_ROCE_MESH_TIMEOUT_MS", "SPARKNET_ROCE_TIMEOUT_MS"):
        raw = os.environ.get(key)
        if raw is not None and raw.strip():
            try:
                val = int(raw.strip())
                if val > 0:
                    return max(int(default_ms), val)
            except ValueError:
                pass
    return int(default_ms)


def patch_direct_mesh_module(module: Any) -> bool:
    """Propagate ``SPARKNET_ROCE_TIMEOUT_MS`` into ``sparknet.oneshot.mesh.DirectMesh``."""
    cls = getattr(module, "DirectMesh", None)
    if cls is None:
        return False
    orig_init = getattr(cls, "__init__", None)
    if not callable(orig_init) or getattr(orig_init, "_ds41_1214_timeout_patched", False):
        return True

    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        cur = kwargs.get("timeout_ms", 10_000)
        kwargs["timeout_ms"] = _resolve_mesh_timeout_ms(int(cur))
        orig_init(self, *args, **kwargs)

    _patched_init._ds41_1214_timeout_patched = True  # type: ignore[attr-defined]
    cls.__init__ = _patched_init
    logger.info(
        "[directmesh-sync] Patched DirectMesh.__init__ to honor SPARKNET_ROCE_TIMEOUT_MS"
    )
    return True


def patch_engram_gather_barrier(module: Any) -> bool:
    """Insert a CPU Gloo barrier before ``EngramKVProjection.gather_sp_shards``.

    Under TrellisMX P8 sidecar loading (~96 GiB/rank), NVMe speed skew between
    ranks can exceed DirectMesh's default 10s flag-wait timeout before rank 0/1
    both reach ``gather_sp_shards()`` during ``process_weights_after_loading``.
    Rendezvousing on the TP CPU group first avoids burning GPU wait budget.
    """
    patched_any = False
    for obj in vars(module).values():
        if not isinstance(obj, type):
            continue
        orig_fn = getattr(obj, "gather_sp_shards", None)
        if not callable(orig_fn):
            continue
        if getattr(orig_fn, "_ds41_1214_barrier_patched", False):
            patched_any = True
            continue

        def _make_wrapped(fn: Any):
            def _wrapped_gather_sp_shards(self: Any, *args: Any, **kwargs: Any) -> Any:
                try:
                    import torch.distributed as dist
                    from vllm.distributed import get_tp_group, model_parallel_is_initialized

                    if getattr(self, "tp_size", 1) > 1 and model_parallel_is_initialized():
                        tp_grp = get_tp_group()
                        cpu_grp = getattr(tp_grp, "cpu_group", None)
                        if cpu_grp is not None:
                            dist.barrier(group=cpu_grp)
                except Exception:
                    logger.debug("Optional Engram gather_sp_shards CPU barrier skipped", exc_info=True)
                return fn(self, *args, **kwargs)

            _wrapped_gather_sp_shards._ds41_1214_barrier_patched = True  # type: ignore[attr-defined]
            return _wrapped_gather_sp_shards

        obj.gather_sp_shards = _make_wrapped(orig_fn)
        patched_any = True
    return patched_any


def _resolve_workspace_floor_bytes() -> int:
    raw = os.environ.get("SPARK_WORKSPACE_FLOOR_MIB", "64").strip()
    try:
        mib = int(raw)
    except ValueError:
        mib = 64
    return max(0, mib) * 1024 * 1024


def patch_workspace_floor(module: Any) -> bool:
    """Pre-size unlocked vLLM ``WorkspaceManager`` slots before CUDA graph capture.

    With ``draft_quantization=true`` + CED (``replay_window=128``), DSpark's
    grouped context KV projection (``linear.py:_block32_split_mxfp8``) can
    request split-K partials for medium prompt lengths (e.g. ``87..128`` tokens)
    that exceed the workspace size touched by ``max_cudagraph_capture_size``
    while being smaller than the prefill GEMM cutoff. Raising ``required_bytes``
    to a safe pre-lock floor (default ``64 MiB``, override via
    ``SPARK_WORKSPACE_FLOOR_MIB``) ensures all captured graphs bind to the
    pre-sized workspace tensor and preserves the strict post-capture ``lock()``
    invariant.
    """
    cls = getattr(module, "WorkspaceManager", None)
    if cls is None:
        return False
    orig_ensure = getattr(cls, "_ensure_workspace_size", None)
    if not callable(orig_ensure) or getattr(
        orig_ensure, "_ds41_1214_floor_patched", False
    ):
        return True

    def _patched_ensure(
        self: Any, required_bytes: int, workspace_id: int | None = None
    ) -> Any:
        if not getattr(self, "_locked", False):
            floor = _resolve_workspace_floor_bytes()
            if floor > 0 and required_bytes < floor:
                required_bytes = floor
        return orig_ensure(self, required_bytes, workspace_id)

    _patched_ensure._ds41_1214_floor_patched = True  # type: ignore[attr-defined]
    cls._ensure_workspace_size = _patched_ensure
    logger.info(
        "[workspace-floor] Patched WorkspaceManager._ensure_workspace_size "
        "(pre-lock floor=%d MiB)",
        _resolve_workspace_floor_bytes() // (1024 * 1024),
    )
    return True


class _DirectMeshStartupSyncFinder:
    """Zero-overhead import hook for DirectMesh timeout, Engram barrier & workspace floor."""

    _TARGETS = frozenset(
        {
            "sparknet.oneshot.mesh",
            "spark_ds41.model.engram",
            "vllm.v1.worker.workspace",
        }
    )

    def __init__(self) -> None:
        self._remaining = set(self._TARGETS)

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in self._remaining:
            return None
        self._remaining.discard(fullname)
        if not self._remaining and self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        orig_loader = spec.loader
        orig_exec = getattr(orig_loader, "exec_module", None)
        if callable(orig_exec):

            class _WrappedLoader:
                def create_module(self, mod_spec: Any) -> Any:
                    creator = getattr(orig_loader, "create_module", None)
                    return creator(mod_spec) if callable(creator) else None

                def exec_module(self, module: Any) -> None:
                    orig_exec(module)
                    if fullname == "sparknet.oneshot.mesh":
                        patch_direct_mesh_module(module)
                    elif fullname == "spark_ds41.model.engram":
                        patch_engram_gather_barrier(module)
                    elif fullname == "vllm.v1.worker.workspace":
                        patch_workspace_floor(module)

            spec.loader = _WrappedLoader()  # type: ignore[assignment]
        return spec


def install_direct_mesh_startup_sync_hook() -> bool:
    """Ensure DirectMesh timeout, Engram startup barrier, and workspace floor are active."""
    remaining = False
    mesh_mod = sys.modules.get("sparknet.oneshot.mesh")
    if mesh_mod is not None:
        patch_direct_mesh_module(mesh_mod)
    else:
        remaining = True
    engram_mod = sys.modules.get("spark_ds41.model.engram")
    if engram_mod is not None:
        patch_engram_gather_barrier(engram_mod)
    else:
        remaining = True
    ws_mod = sys.modules.get("vllm.v1.worker.workspace")
    if ws_mod is not None:
        patch_workspace_floor(ws_mod)
    else:
        remaining = True
    if remaining and not any(
        isinstance(f, _DirectMeshStartupSyncFinder) for f in sys.meta_path
    ):
        sys.meta_path.insert(0, _DirectMeshStartupSyncFinder())
    return True

