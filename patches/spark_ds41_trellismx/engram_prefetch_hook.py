# SPDX-License-Identifier: Apache-2.0
"""Deliverable B4: Early per-layer Engram chunk-(k+1) async prefetch + Off-Node APIServer plan.

Engram Audit Findings (DeepSeek-V4.1-Flash-1214 on 2x DGX Spark):
    ``spark_ds41`` places disk-backed Engram embedding tables at decoder layers
    ``L01`` (``layer_hash_index = 0``) and ``L14`` (``layer_hash_index = 1``).
    Stock ``DeepseekV4ModelState._make_engram_prefetch()`` already hashes and
    prefetches chunk ``k+1``'s Engram rows, *but* ``model.py`` triggers the
    entire prefetch closure only after Layer 14 finishes — leaving Layer 1's
    ``io_uring`` Engram reader completely idle across Layers 2..14 (13 layers)
    even though Layer 1 is the *first* Engram consumer on chunk ``k+1``!

    This hook splits ``_make_engram_prefetch`` into per-layer prefetch hooks so:
      - ``L01`` (``layer_hash_index == 0``) immediately begins prefetching
        chunk ``k+1``'s ``L01`` rows right after Layer 1 completes (39 decoder
        layers of overlap instead of 25!),
      - ``L14`` (``layer_hash_index == 1``) prefetches chunk ``k+1``'s ``L14``
        rows right after Layer 14 completes (26 + 14 = 40 layers of overlap!),
      - Exposes ``collect_engram_wait_stats(model)`` to inspect exact
        ``CTRL_WAITED_US`` GPU stall microseconds during 500K prefill.

Off-Node Head ``APIServer`` Frontend Plan:
    Live telemetry on the head DGX Spark showed:
      - ``vllm APIServer`` (PID 1): ``1.57 GiB`` host RSS
      - ``VLLM::EngineCore``:       ``1.07 GiB`` host RSS
      - ``VLLM::Worker_TP0``:       ``4.03 GiB`` host RSS (+ ~105 GiB GPU UMA)
    Because GB10 shares 121.69 GiB UMA between CPU RSS and GPU VRAM, running
    ``vllm serve --headless`` on Head (rank 0 EngineCore + Worker_TP0) and
    hosting the OpenAI ``APIServer`` externally on a companion host frees
    ``+1.57 GiB`` on Head — matching Worker's ~3.95 GiB headroom and unlocking
    ``KV_CACHE_GIB=2.4-2.8`` (2.3M-2.7M KV tokens) and ``MAX_NUM_BATCHED_TOKENS=8192``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_HOOK_INSTALLED: bool = False


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class EngramSlruConfig:
    """Configuration for the C++17 L1 RAM SLRU + Bloom Doorkeeper Engram cache."""

    enabled: bool = True
    budget_mib: float = 64.0
    protected_fraction: float = 0.75
    prefill_doorkeeper: bool = True
    num_shards: int = 1  # Single io_uring worker per table (~19.6 ns/row)

    @classmethod
    def from_env(cls) -> "EngramSlruConfig":
        budget = max(32.0, min(4096.0, _env_float("SPARK_ENGRAM_SLRU_BUDGET_MIB", 64.0)))
        prot = max(0.10, min(0.90, _env_float("SPARK_ENGRAM_SLRU_PROTECTED_FRAC", 0.75)))
        return cls(
            enabled=_env_bool("SPARK_ENGRAM_SLRU", True),
            budget_mib=budget,
            protected_fraction=prot,
            prefill_doorkeeper=_env_bool("SPARK_ENGRAM_SLRU_DOORKEEPER", True),
            num_shards=1,
        )

    def per_table_capacity_rows(self, num_tables: int = 2) -> int:
        per_mib = self.budget_mib / max(1, int(num_tables))
        bytes_per_row = 321.0 if self.prefill_doorkeeper else 320.0
        rows = int((per_mib * 1024.0 * 1024.0) / bytes_per_row)
        return max(1024, (rows // 64) * 64)

    def to_env(self) -> dict[str, str]:
        return {
            "SPARK_ENGRAM_SLRU": "1" if self.enabled else "0",
            "SPARK_ENGRAM_SLRU_BUDGET_MIB": f"{self.budget_mib:.1f}",
            "SPARK_ENGRAM_SLRU_PROTECTED_FRAC": f"{self.protected_fraction:.2f}",
            "SPARK_ENGRAM_SLRU_DOORKEEPER": "1" if self.prefill_doorkeeper else "0",
        }


@dataclass(frozen=True)
class OffNodeAPIServerPlan:
    """Validated two-process launch topology moving ``APIServer`` off the Head Spark.

    Note: In vLLM v0.35.0, when ``data_parallel_size == 1`` and
    ``data_parallel_size_local == 1`` (Head ``--headless``), ``ParallelConfig``
    reads ``VLLM_DP_MASTER_IP`` rather than ``--data-parallel-address``, while
    the frontend (``data_parallel_size_local == 0``) binds ZMQ ROUTER on
    ``--data-parallel-address``.  Both ``head_env`` and CLI flags are emitted
    so the handshake over 200GbE succeeds out of the box.
    """

    head_engine_addr: str
    rpc_port: int
    api_host: str
    api_port: int
    estimated_head_uma_freed_gib: float
    head_extra_flags: tuple[str, ...]
    frontend_extra_flags: tuple[str, ...]
    head_env: tuple[tuple[str, str], ...] = ()
    frontend_env: tuple[tuple[str, str], ...] = ()


def build_offnode_apiserver_plan(
    *,
    head_engine_addr: str,
    rpc_port: int = 13345,
    api_host: str = "0.0.0.0",
    api_port: int = 8001,
) -> OffNodeAPIServerPlan:
    """Return validated CLI flags & env vars for running Head in ``--headless``
    mode and attaching a remote OpenAI ``APIServer`` over the cluster fabric.

    ``head_engine_addr`` is the reachable IP of the frontend ``APIServer`` host
    where the ZMQ handshake ROUTER socket binds on ``rpc_port``.
    """
    if not head_engine_addr or not head_engine_addr.strip():
        raise ValueError("head_engine_addr must be a non-empty IP or hostname")
    if not (1024 <= int(rpc_port) <= 65535):
        raise ValueError(f"rpc_port must be in [1024, 65535], got {rpc_port}")
    if not (1 <= int(api_port) <= 65535):
        raise ValueError(f"api_port must be in [1, 65535], got {api_port}")

    addr = head_engine_addr.strip()
    head_flags = (
        "--headless",
        "--data-parallel-size",
        "1",
        "--data-parallel-size-local",
        "1",
        "--data-parallel-address",
        addr,
        "--data-parallel-rpc-port",
        str(int(rpc_port)),
    )
    frontend_flags = (
        "--host",
        api_host,
        "--port",
        str(int(api_port)),
        "--data-parallel-size",
        "1",
        "--data-parallel-size-local",
        "0",
        "--data-parallel-address",
        addr,
        "--data-parallel-rpc-port",
        str(int(rpc_port)),
    )
    return OffNodeAPIServerPlan(
        head_engine_addr=addr,
        rpc_port=int(rpc_port),
        api_host=api_host,
        api_port=int(api_port),
        estimated_head_uma_freed_gib=1.57,
        head_extra_flags=head_flags,
        frontend_extra_flags=frontend_flags,
        head_env=(("VLLM_DP_MASTER_IP", addr),),
        frontend_env=(("VLLM_HOST_IP", addr),),
    )


def collect_engram_wait_stats(model: Any) -> list[dict[str, Any]]:
    """Inspect per-layer Engram disk-row reader telemetry & GPU wait microseconds."""
    results: list[dict[str, Any]] = []
    layers = getattr(model, "layers", None)
    if layers is None:
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", ())
    for idx, layer in enumerate(layers or ()):
        engram = getattr(layer, "engram", None)
        if engram is None:
            continue
        embed = getattr(engram, "embed_tokens", None)
        disk_rows = getattr(embed, "disk_rows", None)
        if disk_rows is None:
            continue
        entry: dict[str, Any] = {
            "layer_idx": idx,
            "layer_hash_index": int(getattr(engram, "layer_hash_index", 0)),
        }
        try:
            st = disk_rows.stats()
            if isinstance(st, dict):
                entry.update(st)
        except Exception:
            pass
        ctrl = getattr(disk_rows, "_control", None)
        native = getattr(disk_rows, "native", None)
        if ctrl is not None and native is not None and hasattr(native, "CTRL_WAITED_US"):
            try:
                entry["ctrl_waited_us"] = int(ctrl[native.CTRL_WAITED_US])
            except Exception:
                pass
        results.append(entry)
    return results


def split_engram_prefetch_by_layer(
    engram_layers: tuple[Any, ...],
    compute_ids_fn: Any,
) -> dict[int, Any]:
    """Create per-layer lazy prefetch closures sharing one host n-gram hash pass.

    When ``layer_hash_index == 0`` (Layer 1) finishes, ``compute_ids_fn()`` runs
    once, caches ``next_ids``, and immediately submits ``L01``'s NVMe ``io_uring``
    prefetch for chunk ``k+1`` (39 layers of compute overlap).  When Layer 14
    finishes, ``L14`` reuses the already-computed ``next_ids`` and submits
    ``L14``'s NVMe prefetch immediately.
    """
    state: dict[str, Any] = {"computed": False, "next_ids": None}

    def _ensure_ids() -> Any:
        if not state["computed"]:
            computed_ids = compute_ids_fn()
            state["next_ids"] = computed_ids
            state["computed"] = True
        return state["next_ids"]

    closures: dict[int, Any] = {}
    for engram in engram_layers:
        h_idx = int(getattr(engram, "layer_hash_index", 0))

        def _make_layer_prefetch(target_engram: Any = engram, col_idx: int = h_idx):
            fired = [False]

            def _run() -> None:
                if fired[0]:
                    return
                ids = _ensure_ids()
                if ids is not None:
                    disk_rows = getattr(
                        getattr(target_engram, "embed_tokens", None), "disk_rows", None
                    )
                    if disk_rows is not None:
                        disk_rows.prefetch(ids[:, col_idx])
                # Mark fired ONLY after ID computation and prefetch submission succeed
                # so a transient exception at Layer 1 retries cleanly at Layer 14.
                fired[0] = True

            return _run

        closures[h_idx] = _make_layer_prefetch()
    return closures


def _is_segmented_prefill_active(*objs: Any) -> bool:
    """Return True when layer-segmented prefill is active on any model/state/batch object.

    Checks ``_active_prefill_segment`` / ``_paused_prefill_carry`` (``spark_ds41``
    ``DeepseekV4Model``) as well as ``prefill_layer_segment`` / ``prefill_segment_final``
    so early Layer-1 chunk-(k+1) prefetch NEVER re-targets L01's prefetch buffer
    mid-segment.
    """
    for obj in objs:
        if obj is None:
            continue
        for attr in (
            "_active_prefill_segment",
            "active_prefill_segment",
            "_paused_prefill_carry",
            "prefill_layer_segment",
            "_prefill_layer_segment",
        ):
            if getattr(obj, attr, None) is not None:
                return True
        if getattr(obj, "prefill_segment_final", None) is False:
            return True
        seg_fn = getattr(obj, "active_segment_engram_layer_indices", None)
        if callable(seg_fn):
            try:
                if seg_fn() is not None:
                    return True
            except Exception:
                pass
    return False


def install_engram_early_prefetch_hook(
    *,
    model_state_cls: Any | None = None,
) -> bool:
    """Idempotently patch ``DeepseekV4ModelState._make_engram_prefetch`` so
    Layer 1's Engram prefetch fires right after Layer 1 (rather than waiting
    for Layer 14) whenever ``SPARK_ENGRAM_EARLY_PREFETCH=1``.
    """
    global _HOOK_INSTALLED
    is_default = model_state_cls is None
    if is_default and _HOOK_INSTALLED:
        return True

    if model_state_cls is None and is_default:
        try:
            from spark_ds41.model import model_state as _ms_mod

            for name in dir(_ms_mod):
                obj = getattr(_ms_mod, name)
                if isinstance(obj, type) and hasattr(obj, "_make_engram_prefetch"):
                    model_state_cls = obj
                    break
        except (ImportError, AttributeError, RuntimeError, OSError):
            return False

    if model_state_cls is None:
        return False

    orig_make = getattr(model_state_cls, "_make_engram_prefetch", None)
    if not callable(orig_make):
        return False
    if getattr(orig_make, "_ds41_1214_early_prefetch_patched", False):
        if is_default:
            _HOOK_INSTALLED = True
        return True

    def _patched_make_engram_prefetch(self: Any, model: Any, input_batch: Any) -> Any:
        base_fn = orig_make(self, model, input_batch)
        if base_fn is None or not _env_bool("SPARK_ENGRAM_EARLY_PREFETCH", True):
            return base_fn
        if _is_segmented_prefill_active(
            self, model, getattr(model, "model", None), input_batch
        ):
            return base_fn

        # True per-layer split: L01 prefetches ONLY L01's chunk-(k+1) rows right
        # after L01 completes (never touching L14's chunk-k prefetch buffer!),
        # and L14 prefetches ONLY L14's chunk-(k+1) rows after L14 completes.
        layers = getattr(model, "layers", ())
        start_l = int(getattr(model, "start_layer", 0))
        end_l = int(getattr(model, "end_layer", len(layers)))
        engram_layers = tuple(
            layer.engram
            for layer in layers[start_l:end_l]
            if getattr(layer, "engram", None) is not None
            and getattr(
                getattr(layer.engram, "embed_tokens", None), "disk_rows", None
            )
            is not None
        )
        if len(engram_layers) < 2:
            return base_fn

        # Extract stock closure cells (host_hash, total_next_rows, next_requests,
        # columns, next_key) so we reuse the exact upstream hashing & cache key
        # while strictly isolating L01 vs L14 disk_rows.prefetch() calls.
        freevars = getattr(getattr(base_fn, "__code__", None), "co_freevars", ())
        closure = getattr(base_fn, "__closure__", None) or ()
        cells = {
            name: cell.cell_contents
            for name, cell in zip(freevars, closure)
        }
        host_hash = cells.get("host_hash")
        total_next_rows = cells.get("total_next_rows")
        next_requests = cells.get("next_requests")
        columns = cells.get("columns")
        next_key = cells.get("next_key")
        if (
            host_hash is None
            or total_next_rows is None
            or next_requests is None
            or columns is None
            or next_key is None
        ):
            # Fallback to unmodified stock L14 trigger if upstream closure changed
            return base_fn

        def _compute_ids() -> Any:
            next_ids = host_hash.step_ids(
                total_next_rows, next_requests, columns=columns
            )
            self._prefetched_engram_ids = (next_key, next_ids)
            return next_ids

        per_layer = split_engram_prefetch_by_layer(engram_layers, _compute_ids)
        l0_prefetch = per_layer.get(0)
        l1_prefetch = per_layer.get(1)
        if l0_prefetch is None or l1_prefetch is None:
            return base_fn

        # Attach one-shot early trigger on Layer 1 (layer_hash_index == 0) that
        # fires ONLY L01's chunk-(k+1) prefetch after L01 finishes AND after
        # model._pending_engram_stage has kicked off L14's chunk-k read.
        l0_engram = engram_layers[0]
        if not getattr(l0_engram, "_ds41_1214_early_forward_wrapped", False):
            orig_fwd = l0_engram.forward

            def _wrapped_l0_forward(*args: Any, **kwargs: Any) -> Any:
                out = orig_fwd(*args, **kwargs)
                pending_early = getattr(l0_engram, "_ds41_1214_pending_early_prefetch", None)
                if pending_early is not None:
                    l0_engram._ds41_1214_pending_early_prefetch = None
                    if _is_segmented_prefill_active(
                        self, model, getattr(model, "model", None)
                    ):
                        return out
                    stage_fn = getattr(model, "_pending_engram_stage", None)
                    try:
                        # If model still has chunk-k L14 stage pending, kick it
                        # off first so L14's current-chunk read enters io_uring
                        # ahead of L01's next-chunk prefetch.
                        if stage_fn is not None:
                            model._pending_engram_stage = None
                            try:
                                stage_fn()
                            except Exception:
                                model._pending_engram_stage = stage_fn
                                raise
                        pending_early()
                    except Exception:
                        logger.debug("Early L01 Engram prefetch skipped", exc_info=True)
                return out

            l0_engram.forward = _wrapped_l0_forward
            l0_engram._ds41_1214_early_forward_wrapped = True

        l0_engram._ds41_1214_pending_early_prefetch = l0_prefetch

        def _l14_and_fallback() -> None:
            # Ensure L01 also ran even if L01 wrapper was skipped (e.g. graph replay)
            l0_engram._ds41_1214_pending_early_prefetch = None
            l0_prefetch()
            l1_prefetch()

        return _l14_and_fallback

    _patched_make_engram_prefetch._ds41_1214_early_prefetch_patched = True  # type: ignore[attr-defined]
    model_state_cls._make_engram_prefetch = _patched_make_engram_prefetch
    if is_default:
        _HOOK_INSTALLED = True
    return True
