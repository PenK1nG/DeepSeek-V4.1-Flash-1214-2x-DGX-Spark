# SPDX-License-Identifier: Apache-2.0
"""Opt-in FULL-CUDA-Graph-safe Batch Hot-Expert Budget hook for DeepSeek-V4.1-Flash-1214 MoE.

Wires the single-CTA ``sm_121a`` batch hot-expert budget kernel
(``csrc/expert_budget_kernel.py`` / ``libexpert_budget.so``) into
``TrellisMXTileLangHybridExperts.apply()``:

- **100% Lossless Default:** ``SPARK_EXPERT_BUDGET=0`` by default — zero kernel
  launches, zero runtime overhead, bit-identical routing to ``v0.3.0``.
- **Backbone-Only & Batch-Bounded:** Operates strictly on ``E=384`` backbone
  MoE layers (explicitly skipping ``E=128`` DSpark/MTP draft layers) and skips
  batches exceeding ``SPARK_EXPERT_BUDGET_MAX_M`` (default ``512``) so large
  prefill chunks are untouched.
- **Zero-Host-Sync Lockstep TP Control (`SPARK_EXPERT_BUDGET_CTRL`):**
  Watches an optional JSON control file on a daemon thread and stages
  ``at_calls`` transitions into device-resident ``sched`` (outside CUDA graph
  capture) so all TP ranks flip ``(armed, p, kcap, max_m, min_m)`` in exact
  lockstep inside live FULL CUDA Graphs without recapture.
- **Telemetry Export:** Exposes ``get_expert_budget_stats()`` decoding the
  ``17x8`` M-bucketed device stats table for ``GET /v1/spark/status`` and
  automated tuning scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

from .attach_ledger import increment_hook_fallback, record_hook_status
from .config import DS41_NUM_EXPERTS

logger = logging.getLogger(__name__)

_HOOK_INSTALLED: bool = False
_DEFAULT_BACKBONE_EXPERTS: int = DS41_NUM_EXPERTS  # 384 (skip 128-expert MTP draft layers)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class ExpertBudgetConfig:
    """Runtime configuration for opt-in batch hot-expert budgeting."""

    enabled: bool = False
    p: float = 0.95
    kcap: int = 0
    max_m: int = 512
    min_m: int = 1
    ctrl_file: str = ""
    record_stats: bool = True
    poll_interval_s: float = 0.5
    backbone_num_experts: int = _DEFAULT_BACKBONE_EXPERTS
    lib_path: str = ""

    @property
    def hook_active(self) -> bool:
        """True if either statically enabled OR armed for dynamic control-file switches."""
        return self.enabled or bool(self.ctrl_file)

    @classmethod
    def from_env(cls) -> "ExpertBudgetConfig":
        p_raw = _env_float("SPARK_EXPERT_BUDGET_P", 0.95)
        p_clamped = max(1e-4, min(1.0, p_raw))
        max_m = max(1, min(4096, _env_int("SPARK_EXPERT_BUDGET_MAX_M", 512)))
        min_m = max(1, min(max_m, _env_int("SPARK_EXPERT_BUDGET_MIN_M", 1)))
        kcap = max(0, min(DS41_NUM_EXPERTS, _env_int("SPARK_EXPERT_BUDGET_KCAP", 0)))
        ctrl = os.environ.get("SPARK_EXPERT_BUDGET_CTRL", "").strip()
        lib_path = (
            os.environ.get("DS41_EXPERT_BUDGET_LIB", "").strip()
            or os.environ.get("SPARK_EXPERT_BUDGET_LIB", "").strip()
        )
        return cls(
            enabled=_env_bool("SPARK_EXPERT_BUDGET", False),
            p=p_clamped,
            kcap=kcap,
            max_m=max_m,
            min_m=min_m,
            ctrl_file=ctrl,
            record_stats=_env_bool("SPARK_EXPERT_BUDGET_STATS", True),
            poll_interval_s=max(0.05, _env_float("SPARK_EXPERT_BUDGET_POLL_SEC", 0.5)),
            backbone_num_experts=_DEFAULT_BACKBONE_EXPERTS,
            lib_path=lib_path,
        )


def _import_kernel_module() -> Any | None:
    """Import ``csrc/expert_budget_kernel.py`` cleanly from sys.path or repo csrc/."""
    for mod_name in ("expert_budget_kernel", "csrc.expert_budget_kernel"):
        try:
            return __import__(mod_name, fromlist=["ExpertBudgetState"])
        except ImportError:
            continue
    return None


def should_apply_expert_budget(
    *,
    num_experts: int,
    m_tokens: int,
    config: ExpertBudgetConfig,
) -> bool:
    """Return True iff this MoE call is eligible for batch hot-expert budgeting.

    Explicitly skips:
      - Disabled hook (neither ``SPARK_EXPERT_BUDGET=1`` nor ``SPARK_EXPERT_BUDGET_CTRL``),
      - Non-backbone layers (e.g., ``E=128`` DSpark/MTP draft layers),
      - Empty or oversize prefill batches (``m_tokens <= 0`` or ``m_tokens > max_m``).
    """
    if not config.hook_active:
        return False
    if int(num_experts) != int(config.backbone_num_experts):
        return False
    if int(m_tokens) <= 0 or int(m_tokens) > int(config.max_m):
        return False
    return True


def parse_control_file_payload(raw: dict[str, Any], defaults: ExpertBudgetConfig) -> dict[str, Any]:
    """Validate and normalize a JSON control payload for live/scheduled updates."""
    if not isinstance(raw, dict):
        raise ValueError("Expert budget control file must contain a JSON object")
    out: dict[str, Any] = {}
    if "armed" in raw:
        val = raw["armed"]
        if isinstance(val, bool):
            out["armed"] = val
        elif isinstance(val, (int, float)):
            out["armed"] = bool(int(val))
        else:
            out["armed"] = str(val).strip().lower() not in ("0", "false", "no", "off")
    else:
        out["armed"] = defaults.enabled

    p_val = float(raw.get("p", defaults.p))
    out["p"] = max(1e-4, min(1.0, p_val))
    out["kcap"] = max(0, min(DS41_NUM_EXPERTS, int(raw.get("kcap", defaults.kcap))))
    max_m = max(1, min(4096, int(raw.get("max_m", defaults.max_m))))
    min_m = max(1, min(max_m, int(raw.get("min_m", defaults.min_m))))
    out["max_m"] = max_m
    out["min_m"] = min_m
    out["at_calls"] = int(raw.get("at_calls", 0) or 0)
    out["cancel_schedule"] = bool(raw.get("cancel_schedule", False))
    out["reset_stats"] = bool(raw.get("reset_stats", False))
    if "record_stats" in raw:
        out["record_stats"] = bool(raw["record_stats"])
    return out


class ExpertBudgetController:
    """Manages per-device ``ExpertBudgetState`` instances and synchronized JSON control."""

    def __init__(self, config: ExpertBudgetConfig | None = None) -> None:
        self.config = config or ExpertBudgetConfig.from_env()
        self._lock = threading.Lock()
        self._states: dict[str, Any] = {}
        self._ctrl_streams: dict[str, Any] = {}
        self._ctrl_mtime: float = -1.0
        self._pending_cmd: dict[str, Any] | None = None
        self._poll_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._applied_ctrl_updates: int = 0
        self._last_ctrl_error: str = ""
        self._effective_max_m: int = int(self.config.max_m)
        self._kernel_mod: Any | None = _import_kernel_module()
        if self.config.ctrl_file:
            self._start_poller_thread()

    @property
    def effective_max_m(self) -> int:
        return self._effective_max_m

    @property
    def kernel_module_available(self) -> bool:
        return self._kernel_mod is not None

    def native_cuda_available(self) -> bool:
        if self._kernel_mod is None:
            return False
        fn = getattr(self._kernel_mod, "is_available", None)
        if not callable(fn):
            return False
        try:
            return bool(fn(self.config.lib_path or None))
        except Exception:
            return False

    def _start_poller_thread(self) -> None:
        if self._poll_thread is not None and self._poll_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self.config.poll_interval_s):
                self.poll_ctrl_file()

        t = threading.Thread(
            target=_loop, name="spark-expert-budget-ctrl", daemon=True
        )
        t.start()
        self._poll_thread = t

    def stop(self) -> None:
        self._stop_event.set()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=1.0)

    def poll_ctrl_file(self, *, force: bool = False) -> bool:
        """Read ``SPARK_EXPERT_BUDGET_CTRL`` if modified and stage pending command."""
        ctrl_path = self.config.ctrl_file
        if not ctrl_path:
            return False
        p = Path(ctrl_path)
        if not p.is_file():
            return False
        try:
            st = p.stat()
            mtime = float(st.st_mtime)
        except OSError:
            return False
        if not force and mtime == self._ctrl_mtime:
            return False
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            parsed = parse_control_file_payload(raw, self.config)
        except Exception as exc:
            self._last_ctrl_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Ignoring invalid expert budget control file %s: %s", p, exc)
            self._ctrl_mtime = mtime
            return False

        with self._lock:
            self._ctrl_mtime = mtime
            self._pending_cmd = parsed
            self._last_ctrl_error = ""
            has_states = bool(self._states)
        # Flush immediately on dedicated non-capturing per-device CUDA control streams
        # so live edits commit even during 100% FULL CUDA Graph decode replay!
        if has_states:
            self.flush_pending_all_devices()
        return True

    def _apply_cmd_to_state(self, state: Any, cmd: dict[str, Any], *, ctrl_stream: Any | None = None) -> bool:
        """Apply parsed JSON command onto one ``ExpertBudgetState`` with zero D2H readback."""
        def _run() -> None:
            if cmd.get("reset_stats"):
                state.reset_stats()
            if cmd.get("cancel_schedule"):
                try:
                    state.cancel_schedule(non_blocking=True)
                except TypeError:
                    state.cancel_schedule()
            at_calls = int(cmd.get("at_calls", 0))
            if at_calls > 0:
                try:
                    state.set_schedule(
                        at_calls=at_calls,
                        armed=bool(cmd["armed"]),
                        p=float(cmd["p"]),
                        kcap=int(cmd["kcap"]),
                        max_m=int(cmd["max_m"]),
                        min_m=int(cmd["min_m"]),
                        readback=False,
                    )
                except TypeError:
                    state.set_schedule(
                        at_calls=at_calls,
                        armed=bool(cmd["armed"]),
                        p=float(cmd["p"]),
                        kcap=int(cmd["kcap"]),
                        max_m=int(cmd["max_m"]),
                        min_m=int(cmd["min_m"]),
                    )
            else:
                try:
                    state.set_config(
                        armed=bool(cmd["armed"]),
                        p=float(cmd["p"]),
                        kcap=int(cmd["kcap"]),
                        max_m=int(cmd["max_m"]),
                        min_m=int(cmd["min_m"]),
                        record_stats=cmd.get("record_stats"),
                        readback=False,
                    )
                except TypeError:
                    state.set_config(
                        armed=bool(cmd["armed"]),
                        p=float(cmd["p"]),
                        kcap=int(cmd["kcap"]),
                        max_m=int(cmd["max_m"]),
                        min_m=int(cmd["min_m"]),
                        record_stats=cmd.get("record_stats"),
                    )

        try:
            if ctrl_stream is not None:
                import torch

                with torch.cuda.stream(ctrl_stream):
                    _run()
            else:
                _run()
            self._effective_max_m = max(self._effective_max_m, int(cmd["max_m"]))
            self._applied_ctrl_updates += 1
            return True
        except Exception as exc:
            self._last_ctrl_error = f"{type(exc).__name__}: {exc}"
            increment_hook_fallback(
                "expert_budget_hook",
                reason=f"ctrl_file apply failed: {exc}",
                flush=False,
            )
            logger.warning("Failed to apply expert budget control update: %s", exc)
            return False

    def flush_pending_all_devices(self) -> int:
        """Flush any staged control-file update to ALL initialized devices via non-capturing streams."""
        with self._lock:
            cmd = self._pending_cmd
            if cmd is None or not self._states:
                return 0
            self._pending_cmd = None
            targets = [
                (dev_key, state, self._ctrl_streams.get(dev_key))
                for dev_key, state in self._states.items()
            ]
        applied = 0
        for _dev_key, state, cstream in targets:
            if self._apply_cmd_to_state(state, cmd, ctrl_stream=cstream):
                applied += 1
        return applied

    def flush_pending_for_device(self, device: Any) -> bool:
        """Flush a staged control update for ``device`` if present (safe on eager prefill too)."""
        dev_key = str(device)
        with self._lock:
            if self._pending_cmd is None:
                return False
            state = self._states.get(dev_key)
            cstream = self._ctrl_streams.get(dev_key)
        if state is None:
            return False
        if dev_key.startswith("cuda") and cstream is None:
            try:
                import torch

                if torch.cuda.is_current_stream_capturing():
                    return False
            except Exception:
                pass
        return self.flush_pending_all_devices() > 0

    def _flush_pending_command(self, state: Any) -> bool:
        """Apply a staged control-file update to ``state`` (never called inside CUDA graph capture)."""
        with self._lock:
            cmd = self._pending_cmd
            if cmd is None:
                return False
            self._pending_cmd = None
            cstream = self._ctrl_streams.get(str(getattr(state, "device", "")))
        return self._apply_cmd_to_state(state, cmd, ctrl_stream=cstream)

    def prepare_device(self, device: Any) -> Any | None:
        """Eagerly allocate pinned ``ctrl`` / ``sched`` / ``stats`` buffers before CUDA Graph capture."""
        if not self.config.hook_active:
            return None
        if self._kernel_mod is None:
            return None
        dev_key = str(device)
        with self._lock:
            existing = self._states.get(dev_key)
            if existing is not None:
                return existing
        try:
            state = self._kernel_mod.ExpertBudgetState(
                device=device,
                armed=self.config.enabled,
                p=self.config.p,
                kcap=self.config.kcap,
                max_m=self.config.max_m,
                min_m=self.config.min_m,
                record_stats=self.config.record_stats,
                lib_path=self.config.lib_path or None,
            )
        except Exception as exc:
            increment_hook_fallback(
                "expert_budget_hook",
                reason=f"ExpertBudgetState init failed on {dev_key}: {exc}",
                flush=True,
            )
            logger.warning(
                "ExpertBudgetState init on %s failed (falling back to lossless pass-through): %s",
                dev_key,
                exc,
            )
            return None
        ctrl_stream = None
        if dev_key.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    ctrl_stream = torch.cuda.Stream(device=device)
            except Exception:
                ctrl_stream = None
        with self._lock:
            self._states[dev_key] = state
            if ctrl_stream is not None:
                self._ctrl_streams[dev_key] = ctrl_stream
        # Apply initial control file if present right before graph capture
        if self.config.ctrl_file:
            self.poll_ctrl_file(force=True)
            self._flush_pending_command(state)
        return state

    def apply_in_place(
        self,
        topk_ids: Any,
        topk_weights: Any,
        *,
        num_experts: int,
        stream: int | None = None,
    ) -> bool:
        """Invoke batch hot-expert budget kernel in-place (FULL CUDA Graph safe, 0 host sync).

        Returns True if the kernel ran, False if skipped/pass-through.
        """
        m_tokens = int(topk_ids.shape[0]) if hasattr(topk_ids, "shape") else len(topk_ids)
        if (
            not self.config.hook_active
            or int(num_experts) != int(self.config.backbone_num_experts)
            or m_tokens <= 0
            or m_tokens > self._effective_max_m
        ):
            return False

        dev = getattr(topk_ids, "device", "python")
        dev_key = str(dev)
        state = self._states.get(dev_key)
        if state is None:
            # Never allocate inside CUDA graph capture; prepare_device() runs at model load.
            if dev_key.startswith("cuda"):
                try:
                    import torch

                    if torch.cuda.is_current_stream_capturing():
                        return False
                except Exception:
                    pass
            state = self.prepare_device(dev)
            if state is None:
                return False

        # Flush any staged JSON control update ONLY when not inside CUDA graph capture
        if self._pending_cmd is not None:
            capturing = False
            if dev_key.startswith("cuda"):
                try:
                    import torch

                    capturing = bool(torch.cuda.is_current_stream_capturing())
                except Exception:
                    capturing = False
            if not capturing:
                self._flush_pending_command(state)

        try:
            state.apply(topk_ids, topk_weights, num_experts=int(num_experts), stream=stream)
            return True
        except Exception as exc:
            increment_hook_fallback(
                "expert_budget_hook",
                reason=f"apply failed: {type(exc).__name__}: {exc}",
                flush=False,
            )
            logger.debug("Expert budget apply skipped cleanly: %s", exc, exc_info=True)
            return False

    def export_stats(self, *, include_empty_buckets: bool = False) -> dict[str, Any]:
        """Export device telemetry across all initialized devices as JSON-safe dict."""
        with self._lock:
            items = list(self._states.items())
        devices: dict[str, Any] = {}
        for dev_key, state in items:
            try:
                devices[dev_key] = state.read_stats(
                    include_empty_buckets=include_empty_buckets
                )
            except Exception as exc:
                devices[dev_key] = {"error": f"{type(exc).__name__}: {exc}"}
        return {
            "enabled": self.config.enabled,
            "hook_active": self.config.hook_active,
            "p": self.config.p,
            "kcap": self.config.kcap,
            "max_m": self.config.max_m,
            "min_m": self.config.min_m,
            "ctrl_file": self.config.ctrl_file,
            "applied_ctrl_updates": self._applied_ctrl_updates,
            "last_ctrl_error": self._last_ctrl_error,
            "devices": devices,
        }


_GLOBAL_CONTROLLER: ExpertBudgetController | None = None
_CTRL_LOCK = threading.Lock()


def get_expert_budget_controller(*, reload_from_env: bool = False) -> ExpertBudgetController:
    """Return the process-wide ``ExpertBudgetController`` singleton."""
    global _GLOBAL_CONTROLLER
    with _CTRL_LOCK:
        if _GLOBAL_CONTROLLER is None or reload_from_env:
            if _GLOBAL_CONTROLLER is not None:
                _GLOBAL_CONTROLLER.stop()
            _GLOBAL_CONTROLLER = ExpertBudgetController(ExpertBudgetConfig.from_env())
        return _GLOBAL_CONTROLLER


def get_expert_budget_stats(*, include_empty_buckets: bool = False) -> dict[str, Any]:
    """Return current process expert-budget telemetry (safe when uninitialized)."""
    if _GLOBAL_CONTROLLER is None:
        cfg = ExpertBudgetConfig.from_env()
        return {
            "enabled": cfg.enabled,
            "hook_active": cfg.hook_active,
            "p": cfg.p,
            "kcap": cfg.kcap,
            "max_m": cfg.max_m,
            "min_m": cfg.min_m,
            "ctrl_file": cfg.ctrl_file,
            "applied_ctrl_updates": 0,
            "last_ctrl_error": "",
            "devices": {},
        }
    return _GLOBAL_CONTROLLER.export_stats(include_empty_buckets=include_empty_buckets)


def install_expert_budget_hook(*, reload_from_env: bool = False) -> bool:
    """Initialize & register the F3 batch hot-expert budget hook in the attach ledger."""
    global _HOOK_INSTALLED
    ctrl = get_expert_budget_controller(reload_from_env=reload_from_env)
    cfg = ctrl.config

    if not ctrl.kernel_module_available:
        record_hook_status(
            "expert_budget_hook",
            "off",
            reason="csrc/expert_budget_kernel.py not importable on PYTHONPATH",
            fix="Ensure /opt/deepseek-v41-1214/csrc is on PYTHONPATH and libexpert_budget.so is built",
            detail={"enabled": cfg.enabled, "p": cfg.p, "max_m": cfg.max_m},
        )
        return False

    native_ok = ctrl.native_cuda_available()
    detail = {
        "enabled": cfg.enabled,
        "hook_active": cfg.hook_active,
        "p": cfg.p,
        "kcap": cfg.kcap,
        "max_m": cfg.max_m,
        "min_m": cfg.min_m,
        "ctrl_file": cfg.ctrl_file,
        "native_so_available": native_ok,
        "backbone_experts": cfg.backbone_num_experts,
    }
    if cfg.enabled:
        if native_ok:
            record_hook_status("expert_budget_hook", "on", detail=detail)
        else:
            record_hook_status(
                "expert_budget_hook",
                "idle",
                reason="SPARK_EXPERT_BUDGET=1 requested but libexpert_budget.so not compiled (CPU ref only)",
                fix="Build sm_121a kernel via: make -C csrc libexpert_budget.so",
                detail=detail,
            )
    elif cfg.ctrl_file:
        record_hook_status(
            "expert_budget_hook",
            "idle",
            reason="armed via SPARK_EXPERT_BUDGET_CTRL (pass-through until control file sets armed=1)",
            detail=detail,
        )
    else:
        record_hook_status(
            "expert_budget_hook",
            "idle",
            reason="SPARK_EXPERT_BUDGET=0 (100% lossless default)",
            fix="Set SPARK_EXPERT_BUDGET=1 SPARK_EXPERT_BUDGET_P=0.95 to enable opt-in hot-expert budgeting",
            detail=detail,
        )
    _HOOK_INSTALLED = True
    return True
