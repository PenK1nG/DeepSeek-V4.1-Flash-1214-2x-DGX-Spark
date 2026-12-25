# SPDX-License-Identifier: Apache-2.0
"""Wave-1 ``SPARK_V070_MTP_FRM=1`` Direct-Stream MTP ``w2_trellis`` ``DISPLAY_FRM`` Carveout Helper.

On GB10 Spark nodes running BIOS ``0ACUM018`` (2,032 MiB physical ``DISPLAY_FRM``
scanout reserve outside Linux ``MemTotal``, 1,968 MiB usable above the 64 MiB
``/dev/fb0`` console reserve), ``v0.6.2`` streams 5 mandatory vocabulary and
Markov buffers totaling ``1,349.3 MiB``, leaving ``~608-618.7 MiB`` of high-speed
(251-257 GB/s) VMM carveout space unused.

When ``SPARK_V070_MTP_FRM=1`` (default ``0``), this module allows
``hybrid_moe._load_sidecar_direct_p8_source`` to direct-stream **only**
``mtp_00`` (``layer_idx == 40``) and ``mtp_01`` (``layer_idx == 41``)
``w2_trellis`` / ``w2_stream`` tensors (``2 x 270.00 MiB = 540.00 MiB/rank``)
straight into verified non-scanout ``DISPLAY_FRM`` during checkpoint load
(never post-load ``move()`` or D2D migration from temporary CUDA storage),
while registering real ``torch.nn.Parameter`` ownership on the draft ``FusedMoE``
module so ``display_carveout.confirm_streamed_weights(...)`` in
``U/model_runner.py:526-532`` sees all 7 buffers with zero orphan errors.

Fail-Closed Safety Contracts (#416 & #433 P0-4 / P1-7):
  - Requires positive BIOS over-reservation (``_reserve_over_reserved is True``),
    positive callable capacity probe (``_probe_carveout_capacity``), positive
    callable usage accounting (``total_bytes``), and positive headless/console
    scanout validation (``/sys/class/graphics/fb0`` and ``/sys/class/drm``) —
    never assuming optimistic 1,968/0 MiB defaults when probes are missing.
  - Whenever an eligible ``mtp_00..01`` ``w2`` carveout placement is rejected,
    verifies real ``MemAvailable`` from ``/proc/meminfo`` before allowing
    ordinary UMA fallback: missing ``MemAvailable`` or projected free memory
    below the UMA floor (``>= 1,536 MiB``, or ``SPARK_UMA_ADMISSION_FLOOR_MIB``)
    sets ``fallback_permitted=False`` and raises ``MtpCarveoutFallbackRefusedError``
    BEFORE any ordinary ``torch.empty`` allocation can occur.

Import Hygiene:
    Strictly pure Python stdlib at import time (zero top-level ``torch``,
    ``numpy``, or ``spark_ds41`` imports; zero background threads).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import threading
from typing import Any
import weakref

logger = logging.getLogger(__name__)

ELIGIBLE_MTP_LAYER_INDICES: tuple[int, int] = (40, 41)
ELIGIBLE_TENSOR_NAME: str = "w2_trellis"
ELIGIBLE_TENSOR_NAMES: tuple[str, str] = ("w2_trellis", "w2_stream")
DEFAULT_GRANULE_BYTES: int = 2 * 1024 * 1024  # 2 MiB VMM carveout granule
MIN_OVER_RESERVED_CARVEOUT_BYTES: int = 1536 * 1024 * 1024  # Rejects 432 MiB BIOS 0ACUM028
CONSOLE_FB0_FLOOR_BYTES: int = 64 * 1024 * 1024  # 64 MiB /dev/fb0 floor
DEFAULT_MIN_SPARE_MIB: int = 32  # Extra spare margin inside 1,968 MiB usable cap
MIN_WATCHDOG_UMA_FLOOR_MIB: int = 1536
DEFAULT_UMA_FALLBACK_FLOOR_MIB: int = 1536
_CHECKSUM_CHUNK_WORDS: int = 1 << 22  # 4M int32 words = 16 MiB/chunk (no 2x cast spike)
ownership_param_prefix: str = "_trellismx_carveout_w2_stream"


class MtpCarveoutFallbackRefusedError(RuntimeError):
    """Raised before ordinary CUDA allocation when carveout is rejected and UMA floor would be violated."""

    def __init__(self, message: str, *, meta: dict[str, Any]) -> None:
        super().__init__(message)
        self.meta = dict(meta)


_LEDGER_LOCK = threading.Lock()
_ALLOC_RECORDS: dict[int, dict[str, Any]] = {}
_REGISTERED_RECORDS: dict[int, dict[str, Any]] = {}
_STATS: dict[str, int] = {
    "attempts": 0,
    "disabled_skips": 0,
    "ineligible_skips": 0,
    "preflight_rejections": 0,
    "fallback_refusals": 0,
    "allocated_buffers": 0,
    "allocated_bytes": 0,
    "registered_owners": 0,
    "checksum_verifications": 0,
    "checksum_failures": 0,
}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, val))


def is_mtp_frm_enabled() -> bool:
    """Return True iff Wave-1 ``SPARK_V070_MTP_FRM=1`` is explicitly enabled (default ``0``)."""
    return _env_flag("SPARK_V070_MTP_FRM", False)


def is_mtp_frm_cacheable() -> bool:
    """Return ``cacheable`` setting for MTP ``w2_trellis`` carveout VMM mapping.

    Defaults to ``False`` (``SPARK_V070_MTP_FRM_CACHEABLE=0`` -> ``NVOS32_ATTR2_GPU_CACHEABLE_NO``)
    so single-pass MTP ``w2`` streaming does not pollute GB10's 24 MiB L2 cache, while
    allowing ``SPARK_V070_MTP_FRM_CACHEABLE=1`` for paired DSpark latency A/B on ``.198``.
    """
    return _env_flag("SPARK_V070_MTP_FRM_CACHEABLE", False)


def read_mem_available_mib(meminfo_path: str | Path = "/proc/meminfo") -> float | None:
    """Read current Linux ``MemAvailable`` in MiB (returns ``None`` if unreadable or absent)."""
    try:
        text = Path(meminfo_path).read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / 1024.0, 2)
    return None


def validate_scanout_state(
    sysfs_fb0_dir: str | Path = "/sys/class/graphics/fb0",
    sysfs_drm_dir: str | Path | None = "/sys/class/drm",
    *,
    console_floor_bytes: int = CONSOLE_FB0_FLOOR_BYTES,
) -> tuple[bool, int, str]:
    """Positively validate non-scanout / console-bounded display state.

    Fail-closed rules (#433 P0-4):
      - If ``sysfs_fb0_dir`` exists, both ``stride`` and ``virtual_size`` MUST be
        readable and valid positive integers with ``stride * virtual_height <= console_floor_bytes``.
        Unreadable or malformed ``fb0`` sysfs files fail closed rather than assuming 0!
      - If ``sysfs_drm_dir`` exists, any connector reporting BOTH ``status == 'connected'``
        and ``enabled == 'enabled'`` whose active mode exceeds ``console_floor_bytes`` (4Bpp)
        fails closed.
      - If neither ``fb0`` nor ``drm`` sysfs exists on a Linux host (unexpected container
        blindspot without sysfs), fails closed unless ``fb0``/``drm`` was explicitly verified.
    """
    fb_dir = Path(sysfs_fb0_dir)
    fb0_verified = False
    fb0_bytes = 0
    if fb_dir.exists():
        if not fb_dir.is_dir():
            return False, -1, f"fb0 path {fb_dir} is not a directory"
        try:
            stride_txt = (fb_dir / "stride").read_text(encoding="utf-8").strip()
            vsize_txt = (fb_dir / "virtual_size").read_text(encoding="utf-8").strip()
            stride = int(stride_txt, 10)
            parts = vsize_txt.replace("x", ",").split(",")
            if stride < 0 or len(parts) < 2:
                return False, -1, f"malformed fb0 stride/virtual_size ({stride_txt!r}, {vsize_txt!r})"
            width = int(parts[0], 10)
            height = int(parts[1], 10)
            if width < 0 or height < 0:
                return False, -1, f"negative fb0 virtual_size ({vsize_txt!r})"
            fb0_bytes = stride * height
            fb0_verified = True
        except (OSError, ValueError) as exc:
            return False, -1, f"failed to read/parse fb0 sysfs {fb_dir}: {exc}"
        if fb0_bytes > int(console_floor_bytes):
            return (
                False,
                fb0_bytes,
                f"fb0 scanout footprint {fb0_bytes} B exceeds {console_floor_bytes} B console reserve",
            )

    drm_verified = False
    max_drm_bytes = 0
    if sysfs_drm_dir is not None:
        drm_root = Path(sysfs_drm_dir)
        if drm_root.exists():
            if not drm_root.is_dir():
                return False, -1, f"drm path {drm_root} is not a directory"
            drm_verified = True
            try:
                for conn_dir in sorted(drm_root.glob("card*-*")):
                    if not conn_dir.is_dir():
                        continue
                    status_p = conn_dir / "status"
                    enabled_p = conn_dir / "enabled"
                    status_s = (
                        status_p.read_text(encoding="utf-8").strip().lower()
                        if status_p.is_file()
                        else ""
                    )
                    enabled_s = (
                        enabled_p.read_text(encoding="utf-8").strip().lower()
                        if enabled_p.is_file()
                        else ""
                    )
                    if status_s == "connected" and enabled_s == "enabled":
                        modes_p = conn_dir / "modes"
                        if not modes_p.is_file():
                            return (
                                False,
                                -1,
                                f"active DRM connector {conn_dir.name} missing modes sysfs",
                            )
                        first_mode = (
                            modes_p.read_text(encoding="utf-8").splitlines() or [""]
                        )[0].strip()
                        if "x" in first_mode:
                            mw_s, mh_s = first_mode.split("x", 1)
                            mh_digits = "".join(ch for ch in mh_s if ch.isdigit())
                            mw_digits = "".join(ch for ch in mw_s if ch.isdigit())
                            if mw_digits and mh_digits:
                                mode_bytes = int(mw_digits) * int(mh_digits) * 4
                                max_drm_bytes = max(max_drm_bytes, mode_bytes)
                                if mode_bytes > int(console_floor_bytes):
                                    return (
                                        False,
                                        mode_bytes,
                                        f"active DRM scanout {conn_dir.name} ({first_mode}, {mode_bytes} B) "
                                        f"exceeds {console_floor_bytes} B console reserve",
                                    )
            except OSError as exc:
                return False, -1, f"failed to inspect DRM sysfs {drm_root}: {exc}"

    if not fb0_verified and not drm_verified:
        return (
            False,
            -1,
            f"positive scanout validation failed: neither {fb_dir} nor {sysfs_drm_dir} readable",
        )
    return True, max(fb0_bytes, max_drm_bytes), "verified_non_scanout_headroom"


def probe_fb0_active_bytes(sysfs_fb0_dir: str | Path = "/sys/class/graphics/fb0") -> int:
    """Return validated ``/dev/fb0`` byte footprint, or ``-1`` if unreadable/unverified."""
    ok, nbytes, _reason = validate_scanout_state(
        sysfs_fb0_dir=sysfs_fb0_dir, sysfs_drm_dir=None
    )
    return nbytes if ok else -1


def _resolve_display_carveout_module(explicit_mod: Any = None) -> Any:
    if explicit_mod is not None:
        return explicit_mod
    mod = sys.modules.get("spark_ds41.worker.display_carveout")
    if mod is not None:
        return mod
    try:
        from spark_ds41.worker import display_carveout as dc_mod

        return dc_mod
    except Exception:
        return None


def _resolve_torch_module(explicit_mod: Any = None) -> Any:
    if explicit_mod is not None:
        return explicit_mod
    mod = sys.modules.get("torch")
    if mod is not None:
        return mod
    try:
        import torch as torch_mod

        return torch_mod
    except Exception:
        return None


def _extract_device_type_and_index(device: Any, torch_mod: Any) -> tuple[str, int]:
    if isinstance(device, str):
        if ":" in device:
            dev_type, idx_s = device.split(":", 1)
            try:
                return dev_type.strip().lower(), int(idx_s)
            except ValueError:
                return dev_type.strip().lower(), 0
        dev_type = device.strip().lower()
    else:
        dev_type = str(getattr(device, "type", "") or "").strip().lower()
        idx_attr = getattr(device, "index", None)
        if idx_attr is not None:
            return dev_type, int(idx_attr)
    if dev_type == "cuda" and torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        cur_fn = getattr(cuda_mod, "current_device", None)
        if callable(cur_fn):
            try:
                return "cuda", int(cur_fn())
            except Exception:
                return "cuda", 0
    return dev_type, 0


def _snapshot_carveout_spans(dc_mod: Any) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for c in getattr(dc_mod, "_carveouts", ()) or ():
        if bool(getattr(c, "closed", False)):
            continue
        ptr_obj = getattr(c, "pointer", None)
        base = getattr(ptr_obj, "value", ptr_obj)
        nb = getattr(c, "nbytes", 0)
        if base is not None and int(nb) > 0:
            spans.append((int(base), int(nb)))
    return spans


def _spans_overlap(start_a: int, len_a: int, spans: list[tuple[int, int]]) -> bool:
    end_a = start_a + len_a
    for start_b, len_b in spans:
        end_b = start_b + len_b
        if start_a < end_b and start_b < end_a:
            return True
    return False


def compute_carveout_tensor_checksum(tensor: Any, *, torch_mod: Any = None) -> int:
    """Compute deterministic 64-bit sum of 32-bit words without full-tensor int64 cast spikes."""
    t_mod = _resolve_torch_module(torch_mod)
    if (
        t_mod is not None
        and hasattr(tensor, "detach")
        and hasattr(tensor, "reshape")
        and hasattr(tensor, "view")
        and hasattr(t_mod, "uint8")
        and hasattr(t_mod, "int32")
        and hasattr(t_mod, "int64")
        and hasattr(t_mod, "stack")
    ):
        raw = tensor.detach().reshape(-1).view(t_mod.uint8)
        words = raw.view(t_mod.int32) if int(raw.numel()) % 4 == 0 else raw
        parts = words.split(_CHECKSUM_CHUNK_WORDS)
        total = t_mod.stack([part.sum(dtype=t_mod.int64) for part in parts]).sum()
        return int(total.item() if hasattr(total, "item") else int(total))

    buf_fn = getattr(tensor, "tobytes", None)
    raw_bytes: bytes | bytearray | memoryview | None = None
    if callable(buf_fn):
        raw_bytes = buf_fn()
    elif hasattr(tensor, "_backing_bytes"):
        raw_bytes = tensor._backing_bytes
    if raw_bytes is not None:
        mv = memoryview(raw_bytes)
        n = len(mv)
        if n % 4 == 0 and n > 0:
            import struct

            acc = 0
            for idx in range(0, n, 4):
                acc += struct.unpack_from("<i", mv, idx)[0]
            return int(acc)
        return int(sum(mv))
    return 0


def check_ordinary_uma_fallback_preflight(
    nbytes: int,
    *,
    meminfo_path: str | Path = "/proc/meminfo",
) -> tuple[bool, float | None, float]:
    """Positively verify whether ordinary UMA fallback preserves the hard UMA floor.

    Fail-closed (#433 P0-4):
      - Missing / unreadable ``MemAvailable`` returns ``(False, None, required_mib)``
        (never assumes fallback permission when ``MemAvailable`` cannot be read!).
      - Requires ``MemAvailable - (nbytes / 1 MiB) >= floor_mib`` where ``floor_mib``
        is at least ``1,536 MiB`` (and respects ``SPARK_UMA_ADMISSION_FLOOR_MIB`` /
        ``SPARK_V070_MTP_FRM_FALLBACK_FLOOR_MIB`` when configured higher, e.g. ``2,048 MiB``).
    """
    base_floor = _env_int(
        "SPARK_UMA_ADMISSION_FLOOR_MIB",
        DEFAULT_UMA_FALLBACK_FLOOR_MIB,
        MIN_WATCHDOG_UMA_FLOOR_MIB,
        16384,
    )
    floor_mib = _env_int(
        "SPARK_V070_MTP_FRM_FALLBACK_FLOOR_MIB",
        base_floor,
        MIN_WATCHDOG_UMA_FLOOR_MIB,
        16384,
    )
    need_mib = round((max(0, int(nbytes)) / (1024.0 * 1024.0)) + float(floor_mib), 2)
    avail_mib = read_mem_available_mib(meminfo_path)
    if avail_mib is None:
        return False, None, need_mib
    return (avail_mib >= need_mib), avail_mib, need_mib


def _reject_eligible_carveout(
    meta: dict[str, Any],
    *,
    nbytes: int,
    meminfo_path: str | Path,
    enforce_fallback_floor: bool,
) -> tuple[None, dict[str, Any]]:
    fallback_ok, avail_mib, required_mib = check_ordinary_uma_fallback_preflight(
        nbytes, meminfo_path=meminfo_path
    )
    projected_free = (
        round(avail_mib - (max(0, int(nbytes)) / (1024.0 * 1024.0)), 2)
        if avail_mib is not None
        else None
    )
    out_meta = {
        **meta,
        "fallback_permitted": fallback_ok,
        "mem_available_mib": avail_mib,
        "required_uma_mib": required_mib,
        "projected_free_mib": projected_free,
    }
    with _LEDGER_LOCK:
        _STATS["preflight_rejections"] += 1
        if not fallback_ok:
            _STATS["fallback_refusals"] += 1
    if not fallback_ok and enforce_fallback_floor:
        raise MtpCarveoutFallbackRefusedError(
            f"MTP DISPLAY_FRM carveout rejected ({out_meta.get('status')}: {out_meta.get('reason')}) "
            f"and ordinary UMA fallback refused before allocation: "
            f"MemAvailable={avail_mib!r} MiB < required {required_mib:.2f} MiB "
            f"(projected_free={projected_free!r} MiB)",
            meta=out_meta,
        )
    return None, out_meta


def maybe_allocate_mtp_w2(
    layer_idx: int,
    tensor_name: str,
    nbytes: int,
    device: Any,
    *,
    enforce_fallback_floor: bool | None = None,
    _dc_mod: Any = None,
    _torch_mod: Any = None,
    _sysfs_fb0_dir: str | Path = "/sys/class/graphics/fb0",
    _sysfs_drm_dir: str | Path | None = "/sys/class/drm",
    _meminfo_path: str | Path = "/proc/meminfo",
) -> tuple[Any, dict[str, Any]]:
    """Allocate a direct-stream ``DISPLAY_FRM`` uint8 buffer for ``mtp_00..01`` ``w2`` or fail closed.

    Cross-track contract with ``patches/spark_ds41_trellismx/hybrid_moe.py``:
      - Returns ``(None, meta)`` immediately when ``SPARK_V070_MTP_FRM=0`` (default),
        for any layer outside ``(40, 41)`` (``0..39`` target or ``42`` ``mtp_02``),
        or for any tensor outside ``("w2_trellis", "w2_stream")``.
      - Requires positive BIOS over-reservation, positive callable capacity & usage
        probes, and positive non-scanout validation (never optimistic defaults).
      - When carveout placement is rejected for an eligible ``mtp_00..01`` ``w2``
        tensor, checks ``MemAvailable`` against the UMA floor: if ``MemAvailable``
        is missing or ``projected_free < floor_mib``, raises
        ``MtpCarveoutFallbackRefusedError`` BEFORE any ordinary CUDA allocation!
    """
    lid = int(layer_idx)
    tname = str(tensor_name or "")
    nb = int(nbytes)
    with _LEDGER_LOCK:
        _STATS["attempts"] += 1

    if not is_mtp_frm_enabled():
        with _LEDGER_LOCK:
            _STATS["disabled_skips"] += 1
        return None, {
            "status": "disabled",
            "reason": "SPARK_V070_MTP_FRM=0",
            "layer_idx": lid,
            "tensor_name": tname,
            "nbytes": nb,
            "fallback_permitted": True,
        }

    if lid not in ELIGIBLE_MTP_LAYER_INDICES or tname not in ELIGIBLE_TENSOR_NAMES or nb <= 0:
        with _LEDGER_LOCK:
            _STATS["ineligible_skips"] += 1
        return None, {
            "status": "ineligible",
            "reason": "only layer_idx in (40, 41) and tensor_name in ('w2_trellis', 'w2_stream') eligible",
            "layer_idx": lid,
            "tensor_name": tname,
            "nbytes": nb,
            "fallback_permitted": True,
        }

    enforce_floor = (
        _env_flag("SPARK_V070_MTP_FRM_ENFORCE_FALLBACK_FLOOR", True)
        if enforce_fallback_floor is None
        else bool(enforce_fallback_floor)
    )

    if _env_flag("SPARK_DS41F_PREFILL_CONTEXT_KV_ONLY", False):
        return _reject_eligible_carveout(
            {
                "status": "rejected_prefill_context_kv_only",
                "reason": "drafter MoE weights are freed in prefill_context_kv_only mode",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    torch_mod = _resolve_torch_module(_torch_mod)
    dc_mod = _resolve_display_carveout_module(_dc_mod)
    if torch_mod is None or dc_mod is None:
        return _reject_eligible_carveout(
            {
                "status": "unavailable",
                "reason": "torch or spark_ds41.worker.display_carveout unavailable",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    dev_type, dev_index = _extract_device_type_and_index(device, torch_mod)
    if dev_type != "cuda":
        with _LEDGER_LOCK:
            _STATS["ineligible_skips"] += 1
        return None, {
            "status": "ineligible_device",
            "reason": f"expected cuda device, got {dev_type!r}",
            "layer_idx": lid,
            "tensor_name": tname,
            "nbytes": nb,
            "fallback_permitted": True,
        }

    # Positive API presence validation: NEVER assume optimistic 1,968/0 MiB defaults!
    req_fn = getattr(dc_mod, "required", None)
    probe_fn = getattr(dc_mod, "_probe_carveout_capacity", None)
    total_fn = getattr(dc_mod, "total_bytes", None)
    alloc_fn = getattr(dc_mod, "allocate", None)
    holds_fn = getattr(dc_mod, "holds", None)
    if not (
        callable(req_fn)
        and callable(probe_fn)
        and callable(total_fn)
        and callable(alloc_fn)
        and callable(holds_fn)
    ):
        return _reject_eligible_carveout(
            {
                "status": "rejected_missing_carveout_probes",
                "reason": "display_carveout missing required/_probe_carveout_capacity/total_bytes/allocate/holds",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    if not bool(req_fn()):
        return _reject_eligible_carveout(
            {
                "status": "rejected_carveout_not_required",
                "reason": "display_carveout.required() is False",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    console_floor = int(getattr(dc_mod, "_CONSOLE_HEADROOM_BYTES", CONSOLE_FB0_FLOOR_BYTES))
    if console_floor < CONSOLE_FB0_FLOOR_BYTES:
        return _reject_eligible_carveout(
            {
                "status": "rejected_console_floor_below_64mib",
                "reason": f"console reserve {console_floor} B < {CONSOLE_FB0_FLOOR_BYTES} B",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    scanout_ok, fb0_bytes, scanout_reason = validate_scanout_state(
        sysfs_fb0_dir=_sysfs_fb0_dir,
        sysfs_drm_dir=_sysfs_drm_dir,
        console_floor_bytes=console_floor,
    )
    if not scanout_ok:
        return _reject_eligible_carveout(
            {
                "status": "rejected_active_display_scanout",
                "reason": scanout_reason,
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
                "fb0_bytes": fb0_bytes,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    granule = int(getattr(dc_mod, "_GRANULE", 0))
    max_total = int(getattr(dc_mod, "_MAX_TOTAL_BYTES", 0))
    if granule < 4096 or (granule & (granule - 1)) != 0 or max_total <= 0:
        return _reject_eligible_carveout(
            {
                "status": "rejected_invalid_carveout_constants",
                "reason": f"invalid _GRANULE={granule} or _MAX_TOTAL_BYTES={max_total}",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    rounded = ((nb + granule - 1) // granule) * granule
    try:
        probed_cap = int(probe_fn(dev_index))
    except OSError as exc:
        return _reject_eligible_carveout(
            {
                "status": "rejected_probe_error",
                "reason": f"_probe_carveout_capacity failed: {exc}",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    usable_cap = min(probed_cap, max_total)
    best_effort = bool(getattr(dc_mod, "_best_effort_carveout", True))
    over_reserved = getattr(dc_mod, "_reserve_over_reserved", None)
    if (
        probed_cap <= 0
        or usable_cap < MIN_OVER_RESERVED_CARVEOUT_BYTES
        or best_effort
        or over_reserved is not True
    ):
        return _reject_eligible_carveout(
            {
                "status": "rejected_unsupported_bios_reserve",
                "reason": (
                    f"usable carveout {usable_cap >> 20} MiB < {MIN_OVER_RESERVED_CARVEOUT_BYTES >> 20} MiB "
                    f"(best_effort={best_effort}, over_reserved={over_reserved!r})"
                ),
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
                "usable_cap_bytes": usable_cap,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    try:
        used_before = int(total_fn())
    except Exception as exc:
        return _reject_eligible_carveout(
            {
                "status": "rejected_usage_probe_error",
                "reason": f"total_bytes() failed: {exc}",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    if used_before < 0:
        return _reject_eligible_carveout(
            {
                "status": "rejected_negative_usage",
                "reason": f"total_bytes() returned negative {used_before}",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    min_spare_mib = _env_int("SPARK_V070_MTP_FRM_MIN_SPARE_MIB", DEFAULT_MIN_SPARE_MIB, 0, 512)
    min_spare_bytes = min_spare_mib * 1024 * 1024
    if used_before + rounded + min_spare_bytes > usable_cap:
        return _reject_eligible_carveout(
            {
                "status": "rejected_insufficient_headroom",
                "reason": (
                    f"used={used_before >> 20} MiB + req={rounded >> 20} MiB + "
                    f"spare={min_spare_mib} MiB > cap={usable_cap >> 20} MiB"
                ),
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
                "rounded_bytes": rounded,
                "used_before_bytes": used_before,
                "usable_cap_bytes": usable_cap,
                "min_spare_bytes": min_spare_bytes,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    existing_spans = _snapshot_carveout_spans(dc_mod)
    carveouts_ref = getattr(dc_mod, "_carveouts", None)
    before_len = len(carveouts_ref) if isinstance(carveouts_ref, list) else 0
    cacheable = is_mtp_frm_cacheable()

    buf = alloc_fn(
        (nb,),
        torch_mod.uint8,
        device,
        optional=True,
        cacheable=cacheable,
    )
    if buf is None:
        return _reject_eligible_carveout(
            {
                "status": "allocate_returned_none",
                "reason": "display_carveout.allocate returned None",
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
                "cacheable": cacheable,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    ptr = int(buf.data_ptr())
    actual_bytes = int(buf.numel()) * int(buf.element_size())
    aligned_ok = (ptr % granule) == 0
    overlap = _spans_overlap(ptr, rounded, existing_spans)
    held_ok = bool(holds_fn(buf))
    contig_ok = bool(getattr(buf, "is_cuda", False)) and bool(buf.is_contiguous())
    if not (actual_bytes == nb and aligned_ok and not overlap and held_ok and contig_ok):
        if isinstance(carveouts_ref, list) and len(carveouts_ref) > before_len:
            bad_c = carveouts_ref.pop()
            close_fn = getattr(bad_c, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        return _reject_eligible_carveout(
            {
                "status": "rejected_post_alloc_validation",
                "reason": (
                    f"validation failed (bytes={actual_bytes}/{nb}, aligned={aligned_ok}, "
                    f"overlap={overlap}, held={held_ok}, contig={contig_ok})"
                ),
                "layer_idx": lid,
                "tensor_name": tname,
                "nbytes": nb,
            },
            nbytes=nb,
            meminfo_path=_meminfo_path,
            enforce_fallback_floor=enforce_floor,
        )

    used_after = int(total_fn())
    meta: dict[str, Any] = {
        "status": "allocated",
        "layer_idx": lid,
        "mtp_index": lid - 40,
        "tensor_name": tname,
        "nbytes": nb,
        "rounded_bytes": rounded,
        "granule_bytes": granule,
        "data_ptr": ptr,
        "device_index": dev_index,
        "cacheable": cacheable,
        "used_before_bytes": used_before,
        "used_after_bytes": used_after,
        "usable_cap_bytes": usable_cap,
        "remaining_after_bytes": max(0, usable_cap - used_after),
        "fallback_permitted": True,
    }
    with _LEDGER_LOCK:
        _STATS["allocated_buffers"] += 1
        _STATS["allocated_bytes"] += nb
        _ALLOC_RECORDS[ptr] = dict(meta)
    logger.info(
        "Direct-streaming MTP layer=%d (mtp_%02d) %s (%.2f MiB, cacheable=%s) into "
        "DISPLAY_FRM carveout ptr=%#x (used %.1f / %.1f MiB)",
        lid,
        lid - 40,
        tname,
        nb / (1024.0 * 1024.0),
        cacheable,
        ptr,
        used_after / (1024.0 * 1024.0),
        usable_cap / (1024.0 * 1024.0),
    )
    return buf, meta


def verify_mtp_w2_pointer_ownership(
    layer_module: Any,
    runtime_w2_tensor: Any,
    meta: dict[str, Any] | None = None,
    *,
    _dc_mod: Any = None,
) -> Any:
    """Assert exact live pointer equality between ``runtime_w2_tensor``, carveout, and ``named_parameters()``."""
    if layer_module is None or runtime_w2_tensor is None:
        raise RuntimeError("MTP carveout ownership check received None module or runtime tensor")
    dc_mod = _resolve_display_carveout_module(_dc_mod)
    if dc_mod is None or not callable(getattr(dc_mod, "holds", None)):
        raise RuntimeError("display_carveout unavailable during MTP pointer ownership verification")
    if not bool(dc_mod.holds(runtime_w2_tensor)):
        raise RuntimeError("runtime w2_stream tensor is NOT held by an active DISPLAY_FRM carveout buffer")

    rt_ptr = int(runtime_w2_tensor.data_ptr())
    meta_dict = dict(meta or {})
    expected_ptr = meta_dict.get("data_ptr")
    if expected_ptr is not None and int(expected_ptr) != rt_ptr:
        raise RuntimeError(
            f"MTP runtime w2_stream pointer {rt_ptr:#x} diverged from allocated carveout {int(expected_ptr):#x}"
        )

    named_fn = getattr(layer_module, "named_parameters", None)
    if callable(named_fn):
        for _pname, param in named_fn():
            if int(param.data_ptr()) == rt_ptr:
                return param
        raise RuntimeError(
            f"No live nn.Parameter in layer_module.named_parameters() owns carveout ptr {rt_ptr:#x}"
        )

    for attr in dir(layer_module):
        if attr.startswith(ownership_param_prefix):
            cand = getattr(layer_module, attr, None)
            if cand is not None and hasattr(cand, "data_ptr") and int(cand.data_ptr()) == rt_ptr:
                return cand
    raise RuntimeError(f"No registered Parameter attribute on layer_module owns carveout ptr {rt_ptr:#x}")


def register_mtp_w2_ownership(
    layer_module: Any,
    tensor: Any,
    meta: dict[str, Any] | None = None,
    *,
    runtime_tensor: Any = None,
    strict: bool = False,
    _dc_mod: Any = None,
    _torch_mod: Any = None,
) -> bool:
    """Attach real ``torch.nn.Parameter`` ownership on ``layer_module`` and verify pointer equality.

    Ensures ``root.named_parameters()`` inside ``display_carveout.streamed_weights``
    (invoked by ``U/model_runner.py:526-532``) discovers the exact live ``w2_stream``
    view (`param.data_ptr() == runtime.w2_stream.data_ptr() == carveout_ptr`).
    """
    def _fail(msg: str) -> bool:
        if strict:
            raise RuntimeError(msg)
        return False

    if layer_module is None or tensor is None:
        return _fail("layer_module and tensor must be non-None")
    torch_mod = _resolve_torch_module(_torch_mod)
    dc_mod = _resolve_display_carveout_module(_dc_mod)
    if torch_mod is None or dc_mod is None:
        return _fail("torch or display_carveout unavailable")

    target_tensor = runtime_tensor if runtime_tensor is not None else tensor
    if not bool(getattr(target_tensor, "is_cuda", False)):
        return _fail("MTP carveout tensor is not a CUDA tensor")
    is_contig = getattr(target_tensor, "is_contiguous", None)
    if callable(is_contig) and not bool(is_contig()):
        return _fail("MTP carveout tensor is not contiguous")

    holds_fn = getattr(dc_mod, "holds", None)
    if not callable(holds_fn) or not bool(holds_fn(target_tensor)):
        return _fail("display_carveout.holds(target_tensor) returned False")

    ptr = int(target_tensor.data_ptr())
    if int(tensor.data_ptr()) != ptr:
        return _fail(
            f"runtime_tensor ptr {ptr:#x} != carveout tensor ptr {int(tensor.data_ptr()):#x}"
        )
    meta_dict = dict(meta or {})
    alloc_ptr = meta_dict.get("data_ptr")
    if alloc_ptr is not None and int(alloc_ptr) != ptr:
        return _fail(
            f"carveout tensor ptr {ptr:#x} != allocated meta data_ptr {int(alloc_ptr):#x}"
        )

    nn_mod = getattr(torch_mod, "nn", None)
    param_cls = getattr(nn_mod, "Parameter", None)
    if param_cls is None:
        return _fail("torch.nn.Parameter unavailable")

    detached = target_tensor.detach() if hasattr(target_tensor, "detach") else target_tensor
    param = param_cls(detached, requires_grad=False)
    if int(param.data_ptr()) != ptr:
        return _fail(
            f"Parameter construction copied storage ({int(param.data_ptr()):#x} != {ptr:#x})"
        )

    attr_name = ownership_param_prefix
    existing = getattr(layer_module, attr_name, None)
    if existing is not None and hasattr(existing, "data_ptr") and int(existing.data_ptr()) != ptr:
        lid_suffix = meta_dict.get("layer_idx", ptr & 0xFFFF)
        attr_name = f"{ownership_param_prefix}_{lid_suffix}"

    reg_fn = getattr(layer_module, "register_parameter", None)
    if callable(reg_fn):
        reg_fn(attr_name, param)
    else:
        setattr(layer_module, attr_name, param)

    try:
        verified_param = verify_mtp_w2_pointer_ownership(
            layer_module, target_tensor, meta_dict, _dc_mod=dc_mod
        )
    except RuntimeError as exc:
        return _fail(str(exc))

    checksum_val: int | None = None
    if _env_flag("SPARK_V070_MTP_FRM_CHECKSUM", True):
        checksum_val = compute_carveout_tensor_checksum(detached, torch_mod=torch_mod)

    rec = {
        "layer_idx": meta_dict.get("layer_idx"),
        "tensor_name": meta_dict.get("tensor_name", ELIGIBLE_TENSOR_NAME),
        "attr_name": attr_name,
        "data_ptr": ptr,
        "nbytes": int(detached.numel()) * int(detached.element_size()),
        "cacheable": meta_dict.get("cacheable", is_mtp_frm_cacheable()),
        "checksum": checksum_val,
        "param_ref": weakref.ref(verified_param),
        "module_ref": weakref.ref(layer_module),
    }
    with _LEDGER_LOCK:
        if ptr not in _REGISTERED_RECORDS:
            _STATS["registered_owners"] += 1
        _REGISTERED_RECORDS[ptr] = rec
    return True


def verify_registered_mtp_checksums(*, _torch_mod: Any = None) -> tuple[bool, list[str]]:
    """Recompute chunked 32-bit word checksums on all live registered MTP carveout tensors."""
    torch_mod = _resolve_torch_module(_torch_mod)
    with _LEDGER_LOCK:
        entries = list(_REGISTERED_RECORDS.values())
    errors: list[str] = []
    for entry in entries:
        expected = entry.get("checksum")
        if expected is None:
            continue
        pref = entry.get("param_ref")
        param = pref() if callable(pref) else None
        if param is None:
            errors.append(
                f"layer={entry.get('layer_idx')} ptr={entry.get('data_ptr'):#x}: owner Parameter garbage-collected"
            )
            continue
        target = getattr(param, "data", param)
        got = compute_carveout_tensor_checksum(target, torch_mod=torch_mod)
        if got != int(expected):
            errors.append(
                f"layer={entry.get('layer_idx')} attr={entry.get('attr_name')}: "
                f"checksum mismatch expected={int(expected):#x} got={got:#x}"
            )
    with _LEDGER_LOCK:
        _STATS["checksum_verifications"] += 1
        if errors:
            _STATS["checksum_failures"] += len(errors)
    return (len(errors) == 0), errors


def get_mtp_carveout_stats() -> dict[str, Any]:
    """Return thread-safe snapshot of MTP ``DISPLAY_FRM`` carveout allocations and ownership."""
    with _LEDGER_LOCK:
        return {
            "enabled": is_mtp_frm_enabled(),
            "cacheable": is_mtp_frm_cacheable(),
            **dict(_STATS),
            "active_allocated_ptrs": sorted(_ALLOC_RECORDS.keys()),
            "registered_owner_ptrs": sorted(_REGISTERED_RECORDS.keys()),
        }


def reset_mtp_carveout_ledger_for_tests() -> None:
    """Clear in-process MTP carveout tracking counters (for isolated offline unit tests)."""
    with _LEDGER_LOCK:
        _ALLOC_RECORDS.clear()
        _REGISTERED_RECORDS.clear()
        for k in list(_STATS.keys()):
            _STATS[k] = 0


__all__ = [
    "CONSOLE_FB0_FLOOR_BYTES",
    "DEFAULT_GRANULE_BYTES",
    "ELIGIBLE_MTP_LAYER_INDICES",
    "ELIGIBLE_TENSOR_NAME",
    "ELIGIBLE_TENSOR_NAMES",
    "MIN_OVER_RESERVED_CARVEOUT_BYTES",
    "MIN_WATCHDOG_UMA_FLOOR_MIB",
    "MtpCarveoutFallbackRefusedError",
    "check_ordinary_uma_fallback_preflight",
    "compute_carveout_tensor_checksum",
    "get_mtp_carveout_stats",
    "is_mtp_frm_cacheable",
    "is_mtp_frm_enabled",
    "maybe_allocate_mtp_w2",
    "probe_fb0_active_bytes",
    "read_mem_available_mib",
    "register_mtp_w2_ownership",
    "reset_mtp_carveout_ledger_for_tests",
    "validate_scanout_state",
    "verify_mtp_w2_pointer_ownership",
    "verify_registered_mtp_checksums",
]
