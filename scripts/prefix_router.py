#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prefix-affinity + bounded-load OpenAI HTTP/SSE router for N x (2x DGX Spark) pairs.

Layer 1 of the Multi-Pair Spark Cache Reuse architecture (100% Python stdlib asyncio):
  - Consistent Rendezvous (HRW) prefix-affinity hashing keyed on 256-token-aligned
    system + opening-turn prefix chunks (with explicit ``x-affinity-key`` /
    ``x-session-id`` / ``user`` fallbacks), keeping returning 500K sessions & agent
    loops pinned to the Spark pair holding their hot RAM APC + NVMe KV cache.
  - Bounded-load overflow combining router-local in-flight counts with background
    Prometheus ``/metrics`` scraping (``num_requests_running``, ``num_requests_waiting``,
    ``kv_cache_usage``) so bursts cleanly spill to idle pairs without head-of-line stalls.
  - Zero-buffer async SSE streaming (``text/event-stream``) and HTTP/1.1 forwarding.
  - Cluster-wide ``POST /v1/kv/prewarm?fanout=all|affinity``, aggregated
    ``GET /v1/spark/status``, and live ``GET /v1/router/stats`` telemetry.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import http.client
import json
import math
import os
import re
import struct
import sys
import threading
import time
from typing import Any, Mapping
from urllib.parse import parse_qs, urlsplit

SCHEMA_VERSION = 1

# Quantize prefix strings to ~256-token (~1024-char) boundaries so slight trailing
# prompt variations still hash to the same hot 256-token DSA KV block prefix.
PREFIX_BLOCK_CHARS = 1024
PREFIX_BLOCK_BYTES = 1024
PREFIX_EST_TOKENS_PER_BLOCK = 256
MAX_PREFIX_SAMPLE_CHARS = 32768
MAX_WARM_PREFIX_LRU = 8192

# v0.7.1 KV1 Locked Contracts (#521):
#   - <= 24 hierarchical chained 64-bit BLAKE2b checkpoints over canonical 256-token blocks
#   - Packed 65,536-entry (16,384 sets x 4 ways x 32 B = 2.00 MiB < 4.00 MiB) fixed arena
MAX_HIERARCHICAL_CHECKPOINTS = 24
PACKED_DIR_NUM_SETS = 16384
PACKED_DIR_WAYS = 4
PACKED_DIR_TOTAL_ENTRIES = PACKED_DIR_NUM_SETS * PACKED_DIR_WAYS  # 65,536
PACKED_DIR_ENTRY_STRUCT = struct.Struct("<QIIIIHHI")  # 32 bytes exact -> 2.00 MiB
DS41_KV_BYTES_PER_TOKEN = 890.0
DEFAULT_LIVE_PREFILL_TOK_S = 7300.0
DEFAULT_NVME_BW_BYTES_S = 2.85e9
DEFAULT_PEER_BW_BYTES_S = 1.05e9
DEFAULT_UMA_FLOOR_MIB = 1536.0
DEFAULT_KV_POSITIONS = 536728.0

_HIERARCHICAL_BLOCK_INDICES: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    5,
    7,
    11,
    15,
    23,
    31,
    47,
    63,
    95,
    127,
    191,
    255,
    383,
    511,
    767,
    1023,
    1279,
    1535,
    1791,
)

_METRIC_RUNNING_RE = re.compile(
    r"^(?:vllm:)?num_requests_running(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M
)
_METRIC_WAITING_RE = re.compile(
    r"^(?:vllm:)?num_requests_waiting(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M
)
_METRIC_KV_RE = re.compile(
    r"^(?:vllm:)?(?:kv_cache_usage_perc|gpu_cache_usage_perc)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
    re.M,
)
_METRIC_CLOCK_MHZ_RE = re.compile(
    r"^(?:spark:)?gpu_clock_mhz(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M
)
_METRIC_MEM_AVAIL_MIB_RE = re.compile(
    r"^(?:spark:)?mem_available_mib(?:\{([^}]*)\})?\s+([0-9eE.+\-]+)", re.M
)
_METRIC_HEAD_MEM_AVAIL_MIB_RE = re.compile(
    r"^(?:spark:)?head_mem_available_mib(?:\{([^}]*)\})?\s+([0-9eE.+\-]+)", re.M
)
_METRIC_WORKER_MEM_AVAIL_MIB_RE = re.compile(
    r"^(?:spark:)?worker_mem_available_mib(?:\{([^}]*)\})?\s+([0-9eE.+\-]+)", re.M
)
_PROM_LABEL_PAIR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"([^"]*)"')
_METRIC_PF_TPS_RE = re.compile(
    r"^(?:spark:)?live_prefill_tok_per_s(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M
)
_METRIC_PEER_BW_RE = re.compile(
    r"^(?:spark:)?kvpeer_bw_bytes_per_s(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", re.M
)


def is_v071_prefix_router_enabled(override: bool | None = None) -> bool:
    """Return True iff ``SPARK_V071_PREFIX_ROUTER=1`` is enabled (default ``0``)."""
    if override is not None:
        return bool(override)
    raw = os.environ.get("SPARK_V071_PREFIX_ROUTER", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)


class NoEligibleBackendError(RuntimeError):
    """Raised when every candidate backend is unhealthy, stale, or below UMA floor (#538 P1-11)."""

    def __init__(self, message: str, *, reason: str = "unavailable") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass
class BackendState:
    backend_id: str
    base_url: str
    host: str
    port: int
    base_path: str = ""
    healthy: bool = True
    inflight: int = 0
    control_inflight: int = 0
    pending_reserved_tokens: int = 0
    scraped_running: float = 0.0
    scraped_waiting: float = 0.0
    kv_cache_usage: float = 0.0
    live_pf_tok_s: float = DEFAULT_LIVE_PREFILL_TOK_S
    nvme_bw_bytes_s: float = DEFAULT_NVME_BW_BYTES_S
    peer_bw_bytes_s: float = DEFAULT_PEER_BW_BYTES_S
    gpu_clock_mhz: float = 2418.0
    thermal_derate: float = 1.0
    mem_available_mib: float = 0.0  # <= 0.0 = unknown -> strictly INELIGIBLE when floor > 0 (#546 P1-11)
    head_mem_available_mib: float = 0.0
    worker_mem_available_mib: float = 0.0
    uma_node_count: int = 0
    required_uma_nodes: int = 2
    kv_positions: float = DEFAULT_KV_POSITIONS
    service_overhead_s: float = 0.012
    weight: float = 1.0
    total_routed: int = 0
    affinity_routed: int = 0
    overflow_routed: int = 0
    errors: int = 0
    last_health_ms: float = 0.0
    last_check_ts: float = 0.0
    last_health_ts: float = 0.0
    last_uma_ts: float = 0.0
    last_error: str = ""

    def record_dual_node_uma(
        self,
        head_mib: float,
        worker_mib: float,
        *,
        now_ts: float | None = None,
    ) -> None:
        """Record validated dual-node (Head + Worker) UMA telemetry (#546 P1-11)."""
        h_val = float(head_mib)
        w_val = float(worker_mib)
        if not (math.isfinite(h_val) and math.isfinite(w_val) and h_val > 0.0 and w_val > 0.0):
            self.mem_available_mib = 0.0
            self.head_mem_available_mib = 0.0
            self.worker_mem_available_mib = 0.0
            self.uma_node_count = 0
            return
        ts = time.time() if now_ts is None else float(now_ts)
        self.head_mem_available_mib = h_val
        self.worker_mem_available_mib = w_val
        self.mem_available_mib = min(h_val, w_val)
        self.uma_node_count = 2
        self.last_uma_ts = ts
        if self.last_health_ts < ts:
            self.last_health_ts = ts
            self.last_check_ts = ts

    @property
    def bypass_load(self) -> float:
        """Direct traffic bypassing this router (`scraped_running - local_inflight`)."""
        return max(0.0, self.scraped_running - float(self.inflight))

    @property
    def effective_load(self) -> float:
        # Combine router-local inflight with Prometheus running/waiting without double-counting
        remote = max(self.scraped_running, float(self.inflight))
        return remote + self.scraped_waiting

    def is_uma_eligible(
        self,
        floor_mib: float = DEFAULT_UMA_FLOOR_MIB,
        *,
        required_nodes: int | None = None,
    ) -> bool:
        """Require valid positive dual-node UMA measurements >= ``floor_mib`` (#546 P1-11)."""
        eff_floor = float(floor_mib)
        if eff_floor <= 0.0:
            return True
        req_nodes = (
            int(self.required_uma_nodes)
            if required_nodes is None
            else int(required_nodes)
        )
        if self.uma_node_count < max(1, req_nodes):
            return False
        if not math.isfinite(self.mem_available_mib) or self.mem_available_mib <= 0.0:
            return False
        if req_nodes >= 2 and (
            self.head_mem_available_mib > 0.0 or self.worker_mem_available_mib > 0.0
        ):
            if (
                not math.isfinite(self.head_mem_available_mib)
                or not math.isfinite(self.worker_mem_available_mib)
                or self.head_mem_available_mib < eff_floor
                or self.worker_mem_available_mib < eff_floor
            ):
                return False
        return self.mem_available_mib >= eff_floor

    def is_health_fresh(self, now_ts: float, max_age_s: float) -> bool:
        if max_age_s <= 0.0:
            return True
        eff_health_ts = self.last_health_ts if self.last_health_ts > 0.0 else self.last_check_ts
        return eff_health_ts > 0.0 and (float(now_ts) - eff_health_ts) <= float(max_age_s)

    def is_uma_fresh(self, now_ts: float, max_age_s: float) -> bool:
        if max_age_s <= 0.0:
            return True
        return self.last_uma_ts > 0.0 and (float(now_ts) - self.last_uma_ts) <= float(max_age_s)

    def is_telemetry_fresh(
        self,
        now_ts: float,
        max_age_s: float,
        *,
        require_uma: bool = True,
    ) -> bool:
        if not self.is_health_fresh(now_ts, max_age_s):
            return False
        if require_uma and not self.is_uma_fresh(now_ts, max_age_s):
            return False
        return True

    @property
    def effective_pf_rate(self) -> float:
        clk_ratio = (
            max(0.40, min(1.0, self.gpu_clock_mhz / 2418.0))
            if self.gpu_clock_mhz > 0.0
            else 1.0
        )
        derate = max(0.40, min(1.0, self.thermal_derate * clk_ratio))
        batch_factor = 0.67 if self.effective_load >= 4.0 else 1.0
        return max(500.0, self.live_pf_tok_s * derate * batch_factor)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.backend_id,
            "url": self.base_url,
            "healthy": self.healthy,
            "inflight": self.inflight,
            "pending_reserved_tokens": self.pending_reserved_tokens,
            "scraped_running": round(self.scraped_running, 2),
            "scraped_waiting": round(self.scraped_waiting, 2),
            "bypass_load": round(self.bypass_load, 2),
            "effective_load": round(self.effective_load, 2),
            "kv_cache_usage": round(self.kv_cache_usage, 4),
            "effective_pf_tok_s": round(self.effective_pf_rate, 1),
            "mem_available_mib": round(self.mem_available_mib, 1),
            "head_mem_available_mib": round(self.head_mem_available_mib, 1),
            "worker_mem_available_mib": round(self.worker_mem_available_mib, 1),
            "uma_node_count": self.uma_node_count,
            "last_health_ts": round(self.last_health_ts, 3),
            "last_uma_ts": round(self.last_uma_ts, 3),
            "total_routed": self.total_routed,
            "affinity_routed": self.affinity_routed,
            "overflow_routed": self.overflow_routed,
            "errors": self.errors,
            "last_health_ms": round(self.last_health_ms, 2),
            "last_error": self.last_error,
        }


class RouteReservation:
    """Single-release reservation guard for `(inflight, pending_reserved_tokens)`.

    Guarantees exact-once release across normal completion, cancellation, timeout,
    upstream failure, or mid-stream SSE disconnect (#521 KV1 contract).
    """

    __slots__ = ("backend", "reserved_tokens", "is_control", "_lock", "_released")

    def __init__(
        self,
        backend: BackendState,
        reserved_tokens: int,
        *,
        is_control: bool = False,
        lock: threading.Lock | None = None,
    ) -> None:
        self.backend = backend
        self.reserved_tokens = max(0, int(reserved_tokens))
        self.is_control = bool(is_control)
        self._lock = lock
        self._released = False
        if self._lock is not None:
            with self._lock:
                self._apply_acquire()
        else:
            self._apply_acquire()

    def _apply_acquire(self) -> None:
        self.backend.inflight += 1
        if self.is_control:
            self.backend.control_inflight += 1
        self.backend.pending_reserved_tokens += self.reserved_tokens
        self.backend.total_routed += 1

    def _apply_release(self) -> None:
        self.backend.inflight = max(0, self.backend.inflight - 1)
        if self.is_control:
            self.backend.control_inflight = max(0, self.backend.control_inflight - 1)
        self.backend.pending_reserved_tokens = max(
            0, self.backend.pending_reserved_tokens - self.reserved_tokens
        )

    @property
    def released(self) -> bool:
        return self._released

    def release_once(self) -> bool:
        if self._lock is not None:
            with self._lock:
                if self._released:
                    return False
                self._released = True
                self._apply_release()
                return True
        if self._released:
            return False
        self._released = True
        self._apply_release()
        return True

    def __enter__(self) -> "RouteReservation":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release_once()


def parse_backend_urls(raw_list: list[str]) -> list[BackendState]:
    """Parse comma-separated or repeated backend URLs into ``BackendState`` entries."""
    urls: list[str] = []
    for item in raw_list:
        for part in item.split(","):
            u = part.strip().rstrip("/")
            if u:
                urls.append(u)
    if not urls:
        raise ValueError("At least one backend URL is required via --backends.")

    backends: list[BackendState] = []
    seen_ids: set[str] = set()
    for idx, url in enumerate(urls):
        if "://" not in url:
            url = f"http://{url}"
        sp = urlsplit(url)
        if sp.scheme != "http":
            raise ValueError(f"Only http:// backend URLs are supported (got {url!r})")
        host = sp.hostname or "127.0.0.1"
        port = sp.port or 80
        bid = f"pair-{idx}"
        while bid in seen_ids:
            bid = f"{bid}-x"
        seen_ids.add(bid)
        backends.append(
            BackendState(
                backend_id=bid,
                base_url=f"http://{host}:{port}{sp.path.rstrip('/')}",
                host=host,
                port=port,
                base_path=sp.path.rstrip("/"),
            )
        )
    return backends


def canonicalize_tools_for_routing(
    body_obj: Mapping[str, Any] | None,
    *,
    sort_tools_by_name: bool = False,
    sort_schema_keys: bool = False,
) -> tuple[bytes, bytes]:
    """Build an order-preserving `(tools_bytes, response_format_bytes)` fingerprint for routing & cache credit.

    CRITICAL P0-9 & P1-12 INVARIANT (#538 / #546):
      1. NEVER mutates ``body_obj`` or forwarded model inputs.
      2. Defaults to ``sort_tools_by_name=False, sort_schema_keys=False`` because
         ``deepseek_v41_1214_encoding.py:374-485`` renders ``tools[]`` and JSON Schema
         parameter keys in exact caller declaration order (`to_json(t)`), so differing
         tool declaration orders produce distinct encoded prompts and MUST NOT receive
         false prefix-cache credit!
    """
    if not isinstance(body_obj, Mapping):
        return b"", b""
    tools_bytes = b""
    fmt_bytes = b""
    tools = body_obj.get("tools")
    if isinstance(tools, list) and tools:
        if sort_tools_by_name or sort_schema_keys:
            canon_t = json.loads(
                json.dumps(
                    tools,
                    sort_keys=bool(sort_schema_keys),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            if sort_tools_by_name and all(isinstance(t, dict) for t in canon_t):
                def _tool_sort_key(t: dict[str, Any]) -> tuple[str, str]:
                    fn = t.get("function")
                    fn_name = str(fn.get("name") or "") if isinstance(fn, dict) else ""
                    return (
                        str(t.get("type") or ""),
                        fn_name or json.dumps(t, sort_keys=True, separators=(",", ":")),
                    )

                canon_t.sort(key=_tool_sort_key)
            tools_bytes = json.dumps(
                canon_t,
                sort_keys=bool(sort_schema_keys),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8", "ignore")
        else:
            tools_bytes = json.dumps(
                tools,
                sort_keys=False,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8", "ignore")

    rfmt = body_obj.get("response_format")
    if isinstance(rfmt, Mapping) and rfmt:
        fmt_bytes = json.dumps(
            rfmt,
            sort_keys=bool(sort_schema_keys),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8", "ignore")
    return tools_bytes, fmt_bytes


def canonicalize_tools_and_format(
    body_obj: dict[str, Any],
    *,
    sort_tools_by_name: bool = True,
    mutate_in_place: bool = False,
) -> bool:
    """Compare or (only when ``mutate_in_place=True``) canonicalize ``tools`` / ``response_format``.

    Defaults to ``mutate_in_place=False`` so model inputs are NEVER altered (#538 P0-9).
    """
    would_differ = False
    tools = body_obj.get("tools")
    canon_tools = None
    if isinstance(tools, list) and tools:
        orig_tools_json = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
        canon_tools = json.loads(
            json.dumps(tools, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        )
        if sort_tools_by_name and all(isinstance(t, dict) for t in canon_tools):
            def _tool_sort_key(t: dict[str, Any]) -> tuple[str, str]:
                fn = t.get("function")
                fn_name = str(fn.get("name") or "") if isinstance(fn, dict) else ""
                return (
                    str(t.get("type") or ""),
                    fn_name or json.dumps(t, sort_keys=True, separators=(",", ":")),
                )

            canon_tools.sort(key=_tool_sort_key)
        new_tools_json = json.dumps(canon_tools, ensure_ascii=False, separators=(",", ":"))
        if new_tools_json != orig_tools_json:
            would_differ = True
            if mutate_in_place:
                body_obj["tools"] = canon_tools

    resp_fmt = body_obj.get("response_format")
    if isinstance(resp_fmt, dict) and resp_fmt:
        orig_fmt_json = json.dumps(resp_fmt, ensure_ascii=False, separators=(",", ":"))
        canon_fmt = json.loads(
            json.dumps(resp_fmt, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        )
        new_fmt_json = json.dumps(canon_fmt, ensure_ascii=False, separators=(",", ":"))
        if new_fmt_json != orig_fmt_json:
            would_differ = True
            if mutate_in_place:
                body_obj["response_format"] = canon_fmt
    return would_differ


def _encode_multimodal_part_canonical(part: Any) -> bytes:
    """Deterministic multimodal & text block encoder for chained BLAKE2b prefix hashing."""
    if isinstance(part, str):
        return b"T:" + part.encode("utf-8", "ignore") + b"\x00"
    if not isinstance(part, dict):
        return b"S:" + str(part).encode("utf-8", "ignore") + b"\x00"
    ptype = str(part.get("type") or "").strip().lower()
    if ptype == "text":
        return b"T:" + str(part.get("text") or "").encode("utf-8", "ignore") + b"\x00"
    if ptype in ("image_url", "video_url", "input_audio", "image", "video", "audio"):
        media_obj = part.get(ptype)
        if isinstance(media_obj, dict):
            raw_ref = json.dumps(media_obj, sort_keys=False, separators=(",", ":"))
        else:
            raw_ref = str(media_obj or "")
        digest = hashlib.blake2b(raw_ref.encode("utf-8", "ignore"), digest_size=16).hexdigest()
        return f"MM:{ptype}:{digest}\x00".encode("ascii")
    return (
        b"J:"
        + json.dumps(part, sort_keys=False, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8", "ignore"
        )
        + b"\x00"
    )


def _resolve_thinking_tag(body_obj: Mapping[str, Any]) -> str:
    ctk = body_obj.get("chat_template_kwargs")
    if isinstance(ctk, Mapping):
        if "thinking" in ctk:
            return "1" if bool(ctk.get("thinking")) else "0"
        if "enable_thinking" in ctk:
            return "1" if bool(ctk.get("enable_thinking")) else "0"
    th = body_obj.get("thinking")
    if isinstance(th, Mapping) and th.get("type") in ("enabled", "disabled"):
        return "1" if th.get("type") == "enabled" else "0"
    if isinstance(th, bool):
        return "1" if th else "0"
    if isinstance(body_obj.get("enable_thinking"), bool):
        return "1" if body_obj["enable_thinking"] else "0"
    return "d"


@dataclass(frozen=True)
class ChainedPrefixPlan:
    primary_key_hex12: str
    checkpoints: tuple[tuple[int, int], ...]  # ((digest_u64, cumulative_est_tokens), ...)
    total_est_tokens: int
    session_seed: str
    explicit_affinity: str = ""


def extract_chained_prefix_checkpoints(
    headers: Mapping[str, str] | None,
    body_obj: Mapping[str, Any] | None,
    *,
    max_checkpoints: int = MAX_HIERARCHICAL_CHECKPOINTS,
) -> ChainedPrefixPlan:
    """Compute <=24 tenant/model/template/tools/multimodal-scoped chained BLAKE2b checkpoints.

    100% prompt-agnostic (#521 KV1):
      - Zero hardcoded system prompts, tool names, or magic strings.
      - Scope preamble binds ``tenant_hash | model | tokenizer_template_tag | thinking | canonical_tools | response_format``.
      - Streams canonical UTF-8 message bytes in exact causal order, chaining 64-bit
        BLAKE2b digests across every 1,024-byte (~256-token) block so block ``b`` matches
        iff blocks ``0..b`` match identically.
      - Excludes volatile control fields (`priority`, `max_tokens`, `temperature`, `stream`, `metadata`).
    """
    hdrs = {str(k).lower(): str(v).strip() for k, v in (headers or {}).items() if v is not None}
    explicit_aff = hdrs.get("x-affinity-key", "")
    session_hdr = hdrs.get("x-session-id") or hdrs.get("x-request-session") or ""

    # Tenant scope: prefer explicit X-Tenant-Id, else HMAC/BLAKE2b of Authorization token (never raw!)
    tenant_raw = hdrs.get("x-tenant-id", "")
    if not tenant_raw:
        auth_raw = hdrs.get("authorization", "")
        tenant_raw = auth_raw if auth_raw else "anon"
    tenant_scope = hashlib.blake2b(
        b"tenant:" + tenant_raw.encode("utf-8", "ignore"), digest_size=8
    ).digest()

    tokenizer_tag = hdrs.get("x-tokenizer-id") or hdrs.get("x-chat-template-id") or "v1"
    model_name = ""
    thinking_tag = "d"
    effort_tag = ""
    tool_choice_bytes = b""
    tools_bytes = b""
    fmt_bytes = b""
    session_body = ""
    stream_buf = bytearray()

    if isinstance(body_obj, Mapping):
        model_name = str(body_obj.get("model") or "").strip()
        thinking_tag = _resolve_thinking_tag(body_obj)
        ctk_eff = body_obj.get("chat_template_kwargs")
        raw_eff = body_obj.get("reasoning_effort")
        if raw_eff is None and isinstance(ctk_eff, Mapping):
            raw_eff = ctk_eff.get("reasoning_effort")
        if raw_eff is not None:
            effort_tag = str(raw_eff).strip()
        tc_choice = body_obj.get("tool_choice")
        if tc_choice is not None:
            tool_choice_bytes = json.dumps(
                tc_choice, sort_keys=False, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8", "ignore")
        meta = body_obj.get("metadata")
        meta_sess = str(meta.get("session_id") or "") if isinstance(meta, Mapping) else ""
        session_body = (
            str(body_obj.get("session") or "").strip()
            or meta_sess.strip()
            or str(body_obj.get("user") or "").strip()
        )
        tools_bytes, fmt_bytes = canonicalize_tools_for_routing(body_obj)

        messages = body_obj.get("messages")
        if isinstance(messages, list) and messages:
            for msg in messages:
                if not isinstance(msg, Mapping):
                    continue
                role = str(msg.get("role") or "").strip().lower()
                stream_buf.extend(b"\x1eR:")
                stream_buf.extend(role.encode("utf-8", "ignore"))
                name_f = msg.get("name")
                if isinstance(name_f, str) and name_f:
                    stream_buf.extend(b":N:")
                    stream_buf.extend(name_f.encode("utf-8", "ignore"))
                tc_id = msg.get("tool_call_id")
                if isinstance(tc_id, str) and tc_id:
                    stream_buf.extend(b":TCID:")
                    stream_buf.extend(tc_id.encode("utf-8", "ignore"))
                stream_buf.extend(b"\x1f")
                content = msg.get("content")
                if isinstance(content, str):
                    stream_buf.extend(content.encode("utf-8", "ignore"))
                elif isinstance(content, list):
                    for part in content:
                        stream_buf.extend(_encode_multimodal_part_canonical(part))
                elif content is not None:
                    stream_buf.extend(str(content).encode("utf-8", "ignore"))
                tcalls = msg.get("tool_calls")
                if isinstance(tcalls, list) and tcalls:
                    stream_buf.extend(b"\x1fTC:")
                    stream_buf.extend(
                        json.dumps(
                            tcalls, sort_keys=False, ensure_ascii=False, separators=(",", ":")
                        ).encode("utf-8", "ignore")
                    )
        elif body_obj.get("prompt") is not None:
            raw_p = body_obj.get("prompt")
            if isinstance(raw_p, list):
                for item in raw_p:
                    stream_buf.extend(_encode_multimodal_part_canonical(item))
            else:
                stream_buf.extend(str(raw_p).encode("utf-8", "ignore"))

    # Scope root seed: binds tenant + model + template + thinking + effort + order-preserving tools + format
    root_hasher = hashlib.blake2b(digest_size=8)
    root_hasher.update(tenant_scope)
    root_hasher.update(
        f"|M:{model_name}|TK:{tokenizer_tag}|TH:{thinking_tag}|EF:{effort_tag}|".encode("utf-8")
    )
    if tools_bytes:
        root_hasher.update(b"TL:")
        root_hasher.update(hashlib.blake2b(tools_bytes, digest_size=16).digest())
    if tool_choice_bytes:
        root_hasher.update(b"|TC:")
        root_hasher.update(hashlib.blake2b(tool_choice_bytes, digest_size=8).digest())
    if fmt_bytes:
        root_hasher.update(b"|RF:")
        root_hasher.update(hashlib.blake2b(fmt_bytes, digest_size=8).digest())
    chain_prev = root_hasher.digest()

    tools_est_tokens = len(tools_bytes) // 4
    total_stream_bytes = len(stream_buf)
    total_est_tokens = max(1, tools_est_tokens + (total_stream_bytes + 3) // 4)

    # CRITICAL P1-12 INVARIANT (#538): Content checkpoints MUST stay 100% independent
    # of `X-Affinity-Key` / `session_seed` so two unrelated requests sharing an affinity
    # header NEVER mistake a prior 10K warm request for 20K cached tokens!
    full_blocks = total_stream_bytes // PREFIX_BLOCK_BYTES
    block_digests: list[tuple[int, int]] = []
    mv = memoryview(stream_buf)
    try:
        if full_blocks > 0:
            for b_idx in range(full_blocks):
                off = b_idx * PREFIX_BLOCK_BYTES
                h = hashlib.blake2b(digest_size=8)
                h.update(chain_prev)
                h.update(mv[off : off + PREFIX_BLOCK_BYTES])
                chain_prev = h.digest()
                d_u64 = int.from_bytes(chain_prev, "little") or 1
                cum_tok = tools_est_tokens + (b_idx + 1) * PREFIX_EST_TOKENS_PER_BLOCK
                block_digests.append((d_u64, cum_tok))
        elif total_stream_bytes > 0:
            # Short (<256-token) request: emit 1 sub-block digest for exact content match
            h = hashlib.blake2b(digest_size=8)
            h.update(chain_prev)
            h.update(mv)
            chain_prev = h.digest()
            d_u64 = int.from_bytes(chain_prev, "little") or 1
            block_digests.append((d_u64, total_est_tokens))
    finally:
        mv.release()

    # Tail hash (includes trailing unaligned user question!) for unique Turn-1 HRW seed
    tail_rem = total_stream_bytes % PREFIX_BLOCK_BYTES
    tail_hasher = hashlib.blake2b(digest_size=8)
    tail_hasher.update(chain_prev)
    if tail_rem > 0:
        tail_hasher.update(stream_buf[total_stream_bytes - tail_rem :])
    full_req_hex = tail_hasher.hexdigest()

    cap = max(1, min(MAX_HIERARCHICAL_CHECKPOINTS, int(max_checkpoints)))
    selected: list[tuple[int, int]] = []
    if block_digests:
        n_b = len(block_digests)
        picked_indices: list[int] = [idx for idx in _HIERARCHICAL_BLOCK_INDICES if idx < n_b]
        if (n_b - 1) not in picked_indices:
            if len(picked_indices) >= cap:
                picked_indices = picked_indices[: cap - 1] + [n_b - 1]
            else:
                picked_indices.append(n_b - 1)
        picked_indices = picked_indices[:cap]
        selected = [block_digests[idx] for idx in picked_indices]

    eff_session = (
        f"explicit:{explicit_aff}"
        if explicit_aff
        else (session_hdr or session_body or f"req:{full_req_hex}")
    )
    primary_hex = (
        hashlib.blake2b(f"explicit:{explicit_aff}".encode("utf-8"), digest_size=6).hexdigest()
        if explicit_aff
        else (
            f"{selected[-1][0]:016x}"[:12]
            if selected
            else hashlib.blake2b(eff_session.encode("utf-8"), digest_size=6).hexdigest()
        )
    )
    return ChainedPrefixPlan(
        primary_key_hex12=primary_hex,
        checkpoints=tuple(selected),
        total_est_tokens=total_est_tokens,
        session_seed=eff_session,
        explicit_affinity=explicit_aff,
    )


class PackedPrefixDirectory:
    """Fixed 2.00 MiB (`65,536` entries = `16,384` sets x `4` ways x `32 B`) 2-Tier Directory.

    Zero Python objects per entry (`arena_bytes == 2,097,152 < 4 MiB` #521 KV1 budget).
    Tracks per-checkpoint `(ram_set_mask, nvme_set_mask, est_tokens, ram_exp_s, nvme_exp_s)`.
    """

    def __init__(
        self,
        *,
        num_sets: int = PACKED_DIR_NUM_SETS,
        ways: int = PACKED_DIR_WAYS,
    ) -> None:
        if num_sets <= 0 or (num_sets & (num_sets - 1)) != 0:
            raise ValueError("num_sets must be a positive power of 2")
        self.num_sets = int(num_sets)
        self.set_mask = self.num_sets - 1
        self.ways = max(1, int(ways))
        self.entry_bytes = PACKED_DIR_ENTRY_STRUCT.size
        self.max_entries = self.num_sets * self.ways
        self.arena_bytes = self.max_entries * self.entry_bytes
        self._arena = bytearray(self.arena_bytes)
        self._origin_mono = time.monotonic()
        self._lock = threading.Lock()
        self._live_entries = 0

    def _rel_sec(self, now_mono: float | None = None) -> int:
        now = time.monotonic() if now_mono is None else float(now_mono)
        return max(1, int(now - self._origin_mono) + 1)

    @property
    def live_entries(self) -> int:
        with self._lock:
            return self._live_entries

    def record_checkpoints(
        self,
        checkpoints: tuple[tuple[int, int], ...] | list[tuple[int, int]],
        backend_idx: int,
        *,
        ram_ttl_s: float = 300.0,
        nvme_ttl_s: float = 7200.0,
        record_ram: bool = True,
        record_nvme: bool = True,
        now_mono: float | None = None,
    ) -> None:
        if not checkpoints or not (0 <= int(backend_idx) < 16):
            return
        bit = 1 << int(backend_idx)
        now_s = self._rel_sec(now_mono)
        r_exp = now_s + max(1, int(ram_ttl_s))
        n_exp = now_s + max(1, int(nvme_ttl_s))
        st = PACKED_DIR_ENTRY_STRUCT
        eb = self.entry_bytes
        ways = self.ways
        smask = self.set_mask
        arena = self._arena

        with self._lock:
            for digest_u64, est_tok in checkpoints:
                d = int(digest_u64) & 0xFFFFFFFFFFFFFFFF
                if d == 0:
                    d = 1
                tok_u32 = min(0xFFFFFFFF, max(1, int(est_tok)))
                set_idx = (d ^ (d >> 32)) & smask
                base_off = set_idx * ways * eb

                victim_off = base_off
                victim_score = (2, 0xFFFFFFFF)  # (tier_live_rank, last_touch_s)
                matched_off = -1

                for w in range(ways):
                    off = base_off + w * eb
                    cur_d, _ctok, cur_rexp, cur_nexp, cur_touch, cur_rm, cur_nm, _fl = (
                        st.unpack_from(arena, off)
                    )
                    if cur_d == d:
                        matched_off = off
                        break
                    if cur_d == 0:
                        victim_off = off
                        victim_score = (-1, 0)
                        continue
                    live_r = cur_rm if cur_rexp > now_s else 0
                    live_n = cur_nm if cur_nexp > now_s else 0
                    rank = 0 if (live_r == 0 and live_n == 0) else (1 if live_r == 0 else 2)
                    cand_score = (rank, cur_touch)
                    if cand_score < victim_score:
                        victim_score = cand_score
                        victim_off = off

                if matched_off >= 0:
                    cur_d, cur_tok, cur_rexp, cur_nexp, _ct, cur_rm, cur_nm, cur_fl = (
                        st.unpack_from(arena, matched_off)
                    )
                    if cur_rexp <= now_s:
                        cur_rm = 0
                    if cur_nexp <= now_s:
                        cur_nm = 0
                    new_rm = (cur_rm | bit) if record_ram else cur_rm
                    new_nm = (cur_nm | bit) if record_nvme else cur_nm
                    new_rexp = max(cur_rexp, r_exp) if record_ram else cur_rexp
                    new_nexp = max(cur_nexp, n_exp) if record_nvme else cur_nexp
                    st.pack_into(
                        arena,
                        matched_off,
                        d,
                        max(cur_tok, tok_u32),
                        new_rexp,
                        new_nexp,
                        now_s,
                        new_rm & 0xFFFF,
                        new_nm & 0xFFFF,
                        cur_fl,
                    )
                else:
                    old_d = struct.unpack_from("<Q", arena, victim_off)[0]
                    if old_d == 0:
                        self._live_entries += 1
                    st.pack_into(
                        arena,
                        victim_off,
                        d,
                        tok_u32,
                        r_exp if record_ram else 0,
                        n_exp if record_nvme else 0,
                        now_s,
                        bit if record_ram else 0,
                        bit if record_nvme else 0,
                        0,
                    )

    def lookup_lpm(
        self,
        checkpoints: tuple[tuple[int, int], ...] | list[tuple[int, int]],
        num_backends: int,
        *,
        now_mono: float | None = None,
    ) -> tuple[list[int], list[int]]:
        """Return ``(deepest_ram_tokens_per_backend, deepest_nvme_tokens_per_backend)``."""
        n_b = max(0, min(16, int(num_backends)))
        ram_tok = [0] * n_b
        nvme_tok = [0] * n_b
        if not checkpoints or n_b == 0:
            return ram_tok, nvme_tok

        now_s = self._rel_sec(now_mono)
        st = PACKED_DIR_ENTRY_STRUCT
        eb = self.entry_bytes
        ways = self.ways
        smask = self.set_mask
        arena = self._arena

        with self._lock:
            for digest_u64, est_tok in checkpoints:
                d = int(digest_u64) & 0xFFFFFFFFFFFFFFFF
                if d == 0:
                    d = 1
                set_idx = (d ^ (d >> 32)) & smask
                base_off = set_idx * ways * eb
                for w in range(ways):
                    off = base_off + w * eb
                    cur_d, cur_tok, cur_rexp, cur_nexp, _ct, cur_rm, cur_nm, _fl = (
                        st.unpack_from(arena, off)
                    )
                    if cur_d != d:
                        continue
                    live_rm = cur_rm if cur_rexp > now_s else 0
                    live_nm = cur_nm if cur_nexp > now_s else 0
                    if live_rm or live_nm:
                        # P1-12 invariant: a stored checkpoint of `cur_tok` tokens NEVER
                        # credits more cached tokens than `min(est_tok, cur_tok)`!
                        eff_t = min(int(est_tok), int(cur_tok))
                        for bi in range(n_b):
                            bit = 1 << bi
                            if live_rm & bit and eff_t > ram_tok[bi]:
                                ram_tok[bi] = eff_t
                            if (live_nm | live_rm) & bit and eff_t > nvme_tok[bi]:
                                nvme_tok[bi] = eff_t
                        # Refresh LRU touch timestamp on hit
                        struct.pack_into("<I", arena, off + 20, now_s)
                    break
        return ram_tok, nvme_tok
def _flatten_content_prefix(content: Any, limit: int = MAX_PREFIX_SAMPLE_CHARS) -> str:
    if isinstance(content, str):
        return content[:limit]
    if isinstance(content, list):
        parts: list[str] = []
        used = 0
        for blk in content:
            if used >= limit:
                break
            if isinstance(blk, str):
                piece = blk[: limit - used]
            elif isinstance(blk, dict):
                btype = str(blk.get("type") or "")
                if btype == "text":
                    piece = str(blk.get("text") or "")[: limit - used]
                elif btype == "image_url":
                    iu = blk.get("image_url")
                    u = iu.get("url", "") if isinstance(iu, dict) else str(iu or "")
                    piece = f"[img:{hashlib.sha256(u.encode('utf-8', 'ignore')).hexdigest()[:16]}]"
                elif btype == "video_url":
                    vu = blk.get("video_url")
                    u = vu.get("url", "") if isinstance(vu, dict) else str(vu or "")
                    piece = f"[vid:{hashlib.sha256(u.encode('utf-8', 'ignore')).hexdigest()[:16]}]"
                else:
                    piece = json.dumps(blk, sort_keys=True, separators=(",", ":"))[: min(256, limit - used)]
            else:
                piece = str(blk)[: limit - used]
            parts.append(piece)
            used += len(piece)
        return "".join(parts)
    return str(content or "")[:limit]


def _quantize_prefix_chunk(text: str) -> str:
    """Align long prefixes to 256-token-scale (~1024-char) block boundaries."""
    t = text.strip()
    if len(t) >= PREFIX_BLOCK_CHARS:
        aligned = (len(t) // PREFIX_BLOCK_CHARS) * PREFIX_BLOCK_CHARS
        return t[: min(aligned, MAX_PREFIX_SAMPLE_CHARS)]
    return t[:PREFIX_BLOCK_CHARS]


def extract_prefix_keys(
    headers: dict[str, str],
    body_obj: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    """Extract multi-level prefix affinity keys from headers & OpenAI JSON payload.

    Returns ``(primary_key_hex12, ordered_candidate_keys)`` where:
      - Explicit ``x-affinity-key`` always wins.
      - Shared system/developer prompts hash to a 256-token-aligned prefix key so
        multiple users querying the same 500K repo/spec coalesce onto the warm pair.
      - Multi-turn agent loops without a system prompt pin via opening message prefix
        and/or ``x-session-id`` / ``user``.
    """
    hdrs = {k.lower(): v.strip() for k, v in headers.items() if v is not None}
    candidates: list[str] = []

    explicit = hdrs.get("x-affinity-key")
    if explicit:
        h = hashlib.sha256(f"explicit:{explicit}".encode("utf-8")).hexdigest()[:12]
        return h, [h]

    session_id = hdrs.get("x-session-id") or hdrs.get("x-request-session") or ""
    user_field = ""
    if isinstance(body_obj, dict):
        user_field = str(body_obj.get("user") or "").strip()
        model_prefix = str(body_obj.get("model") or "").strip()

        messages = body_obj.get("messages")
        if isinstance(messages, list) and messages:
            sys_parts: list[str] = []
            first_non_sys = ""
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role") or "").strip().lower()
                txt = _flatten_content_prefix(msg.get("content"))
                if role in ("system", "developer"):
                    if txt:
                        sys_parts.append(txt)
                elif not first_non_sys and txt:
                    first_non_sys = f"{role}:{txt}"
            if sys_parts:
                sys_blob = "\n".join(sys_parts)
                sys_aligned = _quantize_prefix_chunk(sys_blob)
                candidates.append(
                    hashlib.sha256(
                        f"sys:{model_prefix}:{sys_aligned}".encode("utf-8")
                    ).hexdigest()[:12]
                )
            if first_non_sys:
                first_aligned = _quantize_prefix_chunk(first_non_sys)
                candidates.append(
                    hashlib.sha256(
                        f"msg0:{model_prefix}:{first_aligned}".encode("utf-8")
                    ).hexdigest()[:12]
                )
        elif body_obj.get("prompt") is not None:
            raw_p = body_obj.get("prompt")
            if isinstance(raw_p, list):
                p_txt = _flatten_content_prefix(raw_p[0] if raw_p else "")
            else:
                p_txt = _flatten_content_prefix(raw_p)
            p_aligned = _quantize_prefix_chunk(p_txt)
            if p_aligned:
                candidates.append(
                    hashlib.sha256(
                        f"prompt:{model_prefix}:{p_aligned}".encode("utf-8")
                    ).hexdigest()[:12]
                )

    if session_id:
        candidates.append(
            hashlib.sha256(f"session:{session_id}".encode("utf-8")).hexdigest()[:12]
        )
    if user_field:
        candidates.append(
            hashlib.sha256(f"user:{user_field}".encode("utf-8")).hexdigest()[:12]
        )

    # Deduplicate preserving priority order
    dedup: list[str] = []
    for k in candidates:
        if k not in dedup:
            dedup.append(k)
    if not dedup:
        dedup.append("default00000")
    return dedup[0], dedup


def rendezvous_rank(key: str, backends: list[BackendState]) -> list[BackendState]:
    """Deterministic Highest-Random-Weight (Rendezvous) consistent hash ordering."""
    def _score(b: BackendState) -> bytes:
        return hashlib.blake2b(
            f"{key}|{b.backend_id}|{b.base_url}".encode("utf-8"),
            digest_size=16,
        ).digest()

    return sorted(backends, key=_score, reverse=True)


def weighted_rendezvous_rank(seed: str, backends: list[BackendState]) -> list[BackendState]:
    """Weighted Rendezvous (HRW) consistent ranking (`-ln(u) / weight`)."""
    def _wscore(b: BackendState) -> float:
        raw = hashlib.blake2b(
            f"{seed}|{b.backend_id}|{b.base_url}".encode("utf-8"),
            digest_size=8,
        ).digest()
        u = (int.from_bytes(raw, "little") + 1) / float((1 << 64) + 2)
        w = max(1e-3, float(b.weight))
        return w / (-math.log(u))

    return sorted(backends, key=_wscore, reverse=True)


def parse_prometheus_metrics(text: str) -> tuple[float, float, float]:
    """Parse ``(running, waiting, kv_cache_usage)`` from vLLM ``/metrics`` text."""
    def _sum_matches(rx: re.Pattern[str]) -> float:
        vals = [float(m.group(1)) for m in rx.finditer(text)]
        return sum(vals) if vals else 0.0

    running = _sum_matches(_METRIC_RUNNING_RE)
    waiting = _sum_matches(_METRIC_WAITING_RE)
    kv_vals = [float(m.group(1)) for m in _METRIC_KV_RE.finditer(text)]
    kv_usage = max(kv_vals) if kv_vals else 0.0
    if kv_usage > 1.0:
        kv_usage = min(1.0, kv_usage / 100.0)
    return running, waiting, kv_usage


def _extract_uma_node_identity(
    raw_labels: str | None, default_role: str = ""
) -> tuple[str, str]:
    """Extract ``(canonical_phys_id, canonical_role)`` from Prometheus UMA gauge labels (#558/#566 P1-11).

    Whitelists ONLY canonical physical node roles (``head``/``rank0``/``tp0`` -> ``"head"``,
    ``worker``/``rank1``/``tp1`` -> ``"worker"``, ``tp_rank``/``rank``/``node_rank`` in ``{"0", "1"}``)
    so arbitrary service roles like ``role="api"`` / ``role="engine"`` NEVER qualify as physical nodes.
    """
    if not raw_labels or not raw_labels.strip():
        return "", default_role
    pairs = {
        k.strip().lower(): v.strip()
        for k, v in _PROM_LABEL_PAIR_RE.findall(raw_labels)
        if v.strip()
    }
    if not pairs:
        return "", default_role

    _HEAD_ROLE_ALIASES = ("head", "rank0", "tp0")
    _WORKER_ROLE_ALIASES = ("worker", "rank1", "tp1")
    _ALL_ROLE_ALIASES = _HEAD_ROLE_ALIASES + _WORKER_ROLE_ALIASES

    role = default_role
    has_invalid_role_or_rank = False
    for r_key in ("role", "node_role"):
        if r_key in pairs:
            rv = pairs[r_key].strip().lower()
            if rv in _HEAD_ROLE_ALIASES:
                if role == "worker":
                    return "", ""
                role = "head"
            elif rv in _WORKER_ROLE_ALIASES:
                if role == "head":
                    return "", ""
                role = "worker"
            else:
                has_invalid_role_or_rank = True

    for rk_key in ("tp_rank", "rank", "node_rank"):
        if rk_key in pairs:
            rkv = pairs[rk_key].strip().lower()
            if rkv in ("0", "head", "rank0", "tp0"):
                if role == "worker":
                    return "", ""
                role = "head"
            elif rkv in ("1", "worker", "rank1", "tp1"):
                if role == "head":
                    return "", ""
                role = "worker"
            else:
                has_invalid_role_or_rank = True

    raw_node_val = (pairs.get("node") or "").strip()
    if raw_node_val.lower() in _HEAD_ROLE_ALIASES:
        if role == "worker":
            return "", ""
        role = "head"
    elif raw_node_val.lower() in _WORKER_ROLE_ALIASES:
        if role == "head":
            return "", ""
        role = "worker"

    phys_id = ""
    for key_name in ("node_id", "host", "hostname", "spark_node", "node", "instance"):
        val = (pairs.get(key_name) or "").strip()
        if not val:
            continue
        low = val.lower()
        if key_name == "node" and low in _ALL_ROLE_ALIASES:
            continue
        # #562/#566 #7 Fix: Normalize trailing `:port` AND bracketed IPv6 (`[::1]:8080`, `[::1]`, `::1` -> `::1`)
        # across ALL physical-host aliases (`host="same:8080"` + `host="same:8082"` -> `"phys:same"`, 1 node)!
        if low.startswith("[") and "]" in low:
            inner_host, tail = low[1:].split("]", 1)
            if inner_host and (
                tail == "" or (tail.startswith(":") and tail[1:].isdigit())
            ):
                low = inner_host
        elif low.count(":") == 1:
            host_part, port_part = low.rsplit(":", 1)
            if host_part and port_part.isdigit():
                low = host_part
        phys_id = f"phys:{low}"
        break

    if has_invalid_role_or_rank and not phys_id:
        return "", ""
    return phys_id, role


def parse_extended_backend_metrics(text: str) -> dict[str, float]:
    """Parse vLLM + dual-node Spark UMA/thermal/rate gauges from ``/metrics`` text (#546/#553/#558 P1-11)."""
    running, waiting, kv_usage = parse_prometheus_metrics(text)
    out: dict[str, float] = {
        "running": running,
        "waiting": waiting,
        "kv_usage": kv_usage,
    }
    for key, rx in (
        ("gpu_clock_mhz", _METRIC_CLOCK_MHZ_RE),
        ("live_pf_tok_s", _METRIC_PF_TPS_RE),
        ("peer_bw_bytes_s", _METRIC_PEER_BW_RE),
    ):
        vals = [float(m.group(1)) for m in rx.finditer(text)]
        if vals:
            out[key] = vals[-1]

    samples: list[tuple[str, str, float]] = []
    head_vals: list[float] = []
    worker_vals: list[float] = []
    uma_corrupt = False

    for m_h in _METRIC_HEAD_MEM_AVAIL_MIB_RE.finditer(text):
        raw_lbls, raw_val = m_h.group(1), m_h.group(2)
        val = float(raw_val)
        if not math.isfinite(val) or val <= 0.0:
            uma_corrupt = True
            continue
        phys_id, role = _extract_uma_node_identity(raw_lbls, default_role="head")
        if not phys_id and not role:
            continue
        samples.append((phys_id, "head", val))
        head_vals.append(val)

    for m_w in _METRIC_WORKER_MEM_AVAIL_MIB_RE.finditer(text):
        raw_lbls, raw_val = m_w.group(1), m_w.group(2)
        val = float(raw_val)
        if not math.isfinite(val) or val <= 0.0:
            uma_corrupt = True
            continue
        phys_id, role = _extract_uma_node_identity(raw_lbls, default_role="worker")
        if not phys_id and not role:
            continue
        samples.append((phys_id, "worker", val))
        worker_vals.append(val)

    for m_any in _METRIC_MEM_AVAIL_MIB_RE.finditer(text):
        raw_lbls, raw_val = m_any.group(1), m_any.group(2)
        val = float(raw_val)
        if not math.isfinite(val) or val <= 0.0:
            uma_corrupt = True
            continue
        phys_id, role = _extract_uma_node_identity(raw_lbls)
        if not phys_id and not role:
            continue
        if role == "head":
            head_vals.append(val)
        elif role == "worker":
            worker_vals.append(val)
        samples.append((phys_id, role, val))

    # Deduplicate physical node identities BEFORE counting `uma_node_count` (#558/#562 P1-11):
    # 1) All samples sharing the same normalized `phys_id` collapse into ONE physical node.
    # 2) Reject ambiguous mixing of role-only samples (`phys_id == ""`) with unassociated
    #    physical samples (`phys_id != ""` and `role == ""`), because a role-only gauge
    #    (e.g. `spark:head_mem_available_mib`) could refer to that exact same physical host!
    phys_to_roles: dict[str, set[str]] = {}
    role_to_phys: dict[str, str] = {}
    has_unassociated_phys = False
    has_role_only = False
    for phys_id, role, _val in samples:
        if phys_id:
            roles_set = phys_to_roles.setdefault(phys_id, set())
            if role:
                roles_set.add(role)
                if role not in role_to_phys:
                    role_to_phys[role] = phys_id
            else:
                has_unassociated_phys = True
        elif role:
            has_role_only = True

    ambiguous_mixed_domains = False
    if has_role_only and phys_to_roles:
        # Any role-only sample whose role is NOT already bound to an explicit `phys_id`
        # cannot be proven distinct from an unassociated physical sample!
        unbound_roles = {
            role for phys_id, role, _val in samples if not phys_id and role not in role_to_phys
        }
        if unbound_roles and has_unassociated_phys:
            ambiguous_mixed_domains = True

    node_uma: dict[str, float] = {}
    for phys_id, role, val in samples:
        eff_key = phys_id if phys_id else role_to_phys.get(role, f"role={role}")
        prev = node_uma.get(eff_key)
        node_uma[eff_key] = val if prev is None else min(prev, val)

    if uma_corrupt or not node_uma:
        out["uma_node_count"] = 0.0
    elif ambiguous_mixed_domains and len(phys_to_roles) < 2:
        # Fail closed on ambiguous 1-physical-host + unbound role-only mixing: preserve
        # conservative `min()` memory reading while reporting `< 2` proven physical nodes!
        out["uma_node_count"] = float(len(phys_to_roles))
        out["mem_available_mib"] = min(node_uma.values())
        if head_vals:
            out["head_mem_available_mib"] = min(head_vals)
        if worker_vals:
            out["worker_mem_available_mib"] = min(worker_vals)
    else:
        out["uma_node_count"] = float(len(node_uma))
        out["mem_available_mib"] = min(node_uma.values())
        if head_vals:
            out["head_mem_available_mib"] = min(head_vals)
        if worker_vals:
            out["worker_mem_available_mib"] = min(worker_vals)
        if len(node_uma) >= 2 and ("head_mem_available_mib" not in out or "worker_mem_available_mib" not in out):
            ordered_vals = list(node_uma.values())
            out.setdefault("head_mem_available_mib", ordered_vals[0])
            out.setdefault("worker_mem_available_mib", min(ordered_vals[1:]))
    return out


class PrefixAffinityRouter:
    """Async OpenAI-compatible multi-pair Spark router with LPM TTFT-min & bounded-load affinity."""

    def __init__(
        self,
        backends: list[BackendState],
        *,
        max_inflight_skew: int = 2,
        kv_high_water: float = 0.92,
        poll_interval_s: float = 2.0,
        request_timeout_s: float = 600.0,
        api_key: str = "",
        enable_v071_lpm: bool | None = None,
        uma_floor_mib: float = DEFAULT_UMA_FLOOR_MIB,
        nvme_ttl_s: float = 7200.0,
        telemetry_max_age_s: float = 15.0,
        require_fresh_telemetry: bool = True,
    ) -> None:
        self.backends = backends
        self.by_id = {b.backend_id: b for b in backends}
        self.idx_by_id = {b.backend_id: idx for idx, b in enumerate(backends)}
        self.max_inflight_skew = max(1, int(max_inflight_skew))
        self.kv_high_water = float(kv_high_water)
        self.poll_interval_s = max(0.2, float(poll_interval_s))
        self.request_timeout_s = max(5.0, float(request_timeout_s))
        self.api_key = api_key
        self.enable_v071_lpm = is_v071_prefix_router_enabled(enable_v071_lpm)
        self.uma_floor_mib = float(uma_floor_mib)
        self.nvme_ttl_s = max(60.0, float(nvme_ttl_s))
        self.telemetry_max_age_s = max(0.5, float(telemetry_max_age_s))
        self.require_fresh_telemetry = bool(require_fresh_telemetry)
        self._res_lock = threading.Lock()

        self.start_time = time.monotonic()
        self.total_requests = 0
        self.affinity_hits = 0
        self.overflow_routes = 0
        self.prewarm_requests = 0
        self.errors = 0

        # Legacy v0.6.x warm prefix LRU
        self._warm_prefixes: OrderedDict[str, set[str]] = OrderedDict()
        # v0.7.1 KV1 fixed 2.00 MiB (65,536-entry) 2-tier RAM/NVMe prefix directory
        self.prefix_dir = PackedPrefixDirectory()
        self._poll_task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._thread_stop_event = threading.Event()
        self._poll_thread: threading.Thread | None = None

    def eligible_backends(self, exclude_ids: set[str] | None = None) -> list[BackendState]:
        """Return strictly healthy, fresh, dual-node UMA-eligible backends, or raise ``NoEligibleBackendError`` (#546 P1-11)."""
        excl = exclude_ids or set()
        candidates = [b for b in self.backends if b.backend_id not in excl]
        if not candidates:
            raise NoEligibleBackendError(
                "All candidate Spark backends excluded or failed",
                reason="all_unhealthy",
            )
        now_ts = time.time()
        healthy = [b for b in candidates if b.healthy]
        if not healthy:
            raise NoEligibleBackendError(
                "No healthy Spark backends available",
                reason="all_unhealthy",
            )
        if self.require_fresh_telemetry:
            fresh_health = [
                b for b in healthy if b.is_health_fresh(now_ts, self.telemetry_max_age_s)
            ]
            if not fresh_health:
                raise NoEligibleBackendError(
                    f"All Spark backend health telemetry older than {self.telemetry_max_age_s:.1f}s",
                    reason="telemetry_stale",
                )
            healthy = fresh_health
        if self.uma_floor_mib > 0.0:
            if self.require_fresh_telemetry:
                fresh_uma = [
                    b for b in healthy if b.is_uma_fresh(now_ts, self.telemetry_max_age_s)
                ]
                if not fresh_uma:
                    raise NoEligibleBackendError(
                        f"All Spark backend dual-node UMA telemetry missing or older than {self.telemetry_max_age_s:.1f}s",
                        reason="uma_stale",
                    )
                healthy = fresh_uma
            uma_ok = [b for b in healthy if b.is_uma_eligible(self.uma_floor_mib)]
            if not uma_ok:
                raise NoEligibleBackendError(
                    f"All healthy Spark backends missing dual-node UMA or below UMA floor ({self.uma_floor_mib:.0f} MiB)",
                    reason="uma_exhausted",
                )
            return uma_ok
        return healthy

    def ensure_backend_eligible(self, backend: BackendState) -> None:
        now_ts = time.time()
        if not backend.healthy:
            raise NoEligibleBackendError(
                f"Backend {backend.backend_id} is unhealthy", reason="all_unhealthy"
            )
        if self.require_fresh_telemetry and not backend.is_health_fresh(
            now_ts, self.telemetry_max_age_s
        ):
            raise NoEligibleBackendError(
                f"Backend {backend.backend_id} health telemetry is stale",
                reason="telemetry_stale",
            )
        if self.uma_floor_mib > 0.0:
            if self.require_fresh_telemetry and not backend.is_uma_fresh(
                now_ts, self.telemetry_max_age_s
            ):
                raise NoEligibleBackendError(
                    f"Backend {backend.backend_id} dual-node UMA telemetry is missing or stale",
                    reason="uma_stale",
                )
            if not backend.is_uma_eligible(self.uma_floor_mib):
                raise NoEligibleBackendError(
                    f"Backend {backend.backend_id} missing dual-node UMA or below UMA floor ({self.uma_floor_mib:.0f} MiB)",
                    reason="uma_exhausted",
                )

    def compute_dynamic_ram_ttl_s(self, backend: BackendState) -> float:
        base_ttl = max(
            120.0,
            min(900.0, backend.kv_positions / max(200.0, backend.effective_pf_rate * 0.25)),
        )
        pressure = max(0.0, (backend.kv_cache_usage - 0.75) / 0.25)
        return max(60.0, base_ttl * (1.0 - 0.5 * min(1.0, pressure)))

    def record_warm_plan(self, plan: ChainedPrefixPlan, backend: BackendState) -> None:
        self.record_warm_prefix(plan.primary_key_hex12, backend.backend_id)
        b_idx = self.idx_by_id.get(backend.backend_id)
        if b_idx is not None and plan.checkpoints:
            self.prefix_dir.record_checkpoints(
                plan.checkpoints,
                b_idx,
                ram_ttl_s=self.compute_dynamic_ram_ttl_s(backend),
                nvme_ttl_s=self.nvme_ttl_s,
            )

    def estimate_backend_ttft_s(
        self,
        backend: BackendState,
        *,
        local_ram_tok: int,
        local_nvme_tok: int,
        best_remote_tok: int,
        total_est_tokens: int,
        priority: int = 0,
    ) -> tuple[float, int]:
        """Compute `#521` KV1 estimated TTFT seconds & `(uncached_tokens_to_reserve)`.

        ``TTFT = queue_delay + uncached_tok / live_pf_rate + remote_bytes / live_bw + service_overhead``
        including bypass traffic, pending reservations, thermal derating, and KV pressure.
        """
        eff_pf = backend.effective_pf_rate
        local_cached = max(int(local_ram_tok), int(local_nvme_tok))
        nvme_only_tok = max(0, int(local_nvme_tok) - int(local_ram_tok))
        remote_pull_tok = max(0, int(best_remote_tok) - local_cached)
        uncached_tok = max(0, int(total_est_tokens) - max(local_cached, int(best_remote_tok)))

        if priority < 0:
            # Control (-10) preempts at next 2-layer segment (~25-35 ms) behind active control only
            queue_delay = 0.030 * float(backend.control_inflight)
        else:
            reserved_wait = float(backend.pending_reserved_tokens) / eff_pf
            bypass_wait = float(backend.bypass_load + backend.scraped_waiting) * 0.45
            inflight_wait = max(0.0, float(backend.inflight) - 1.0) * 0.12
            kv_penalty = 2.0 if backend.kv_cache_usage >= self.kv_high_water else 0.0
            queue_delay = reserved_wait + bypass_wait + inflight_wait + kv_penalty

        prefill_s = float(uncached_tok) / eff_pf
        local_nvme_s = (
            0.004 + (float(nvme_only_tok) * DS41_KV_BYTES_PER_TOKEN) / max(1e7, backend.nvme_bw_bytes_s)
            if nvme_only_tok > 0
            else 0.0
        )
        remote_s = (
            0.035 + (float(remote_pull_tok) * DS41_KV_BYTES_PER_TOKEN) / max(1e6, backend.peer_bw_bytes_s)
            if remote_pull_tok > 0
            else 0.0
        )
        total_s = queue_delay + prefill_s + local_nvme_s + remote_s + backend.service_overhead_s
        return total_s, uncached_tok

    def select_backend_lpm(
        self,
        plan: ChainedPrefixPlan,
        *,
        priority: int = 0,
        exclude_ids: set[str] | None = None,
    ) -> tuple[BackendState, str, int, float]:
        """Select optimal backend minimizing predicted TTFT with Weighted HRW equivalence tie-break.

        Returns ``(backend, route_mode, uncached_tokens_to_reserve, est_ttft_s)``.
        Raises ``NoEligibleBackendError`` when all candidate backends are unhealthy, stale,
        or below ``self.uma_floor_mib`` (#538 P1-11).
        """
        pool = self.eligible_backends(exclude_ids)

        ram_by_idx, nvme_by_idx = self.prefix_dir.lookup_lpm(
            plan.checkpoints, len(self.backends)
        )
        max_any_cached = 0
        best_cache_owners: set[str] = set()
        for b in pool:
            bi = self.idx_by_id[b.backend_id]
            c_tok = max(ram_by_idx[bi], nvme_by_idx[bi])
            if c_tok > max_any_cached:
                max_any_cached = c_tok
                best_cache_owners = {b.backend_id}
            elif c_tok > 0 and c_tok == max_any_cached:
                best_cache_owners.add(b.backend_id)

        min_pool_load = min(b.effective_load for b in pool)
        scored: list[tuple[float, int, BackendState]] = []
        for b in pool:
            bi = self.idx_by_id[b.backend_id]
            best_remote = max(
                (
                    max(ram_by_idx[oj], nvme_by_idx[oj])
                    for oj in range(len(self.backends))
                    if oj != bi and self.backends[oj].healthy
                ),
                default=0,
            )
            ttft_s, uncached_tok = self.estimate_backend_ttft_s(
                b,
                local_ram_tok=ram_by_idx[bi],
                local_nvme_tok=nvme_by_idx[bi],
                best_remote_tok=best_remote,
                total_est_tokens=plan.total_est_tokens,
                priority=priority,
            )
            if priority >= 0 and (b.effective_load - min_pool_load) > self.max_inflight_skew:
                ttft_s += (b.effective_load - min_pool_load - self.max_inflight_skew) * 0.75
            scored.append((ttft_s, uncached_tok, b))

        min_ttft = min(item[0] for item in scored)
        # Equivalence band: candidates within [5ms, 20ms] (3% of min_ttft) tie-break via Weighted HRW
        # keyed on `plan.session_seed` (NOT shared system-prompt digest -> zero Turn-1 hotspot!).
        band_s = min(0.020, max(0.005, 0.03 * min_ttft))
        equiv = [item for item in scored if (item[0] - min_ttft) <= band_s]
        if len(equiv) == 1:
            best_ttft, best_uncached, chosen = equiv[0]
        else:
            hrw_order = weighted_rendezvous_rank(
                plan.session_seed, [item[2] for item in equiv]
            )
            chosen = hrw_order[0]
            best_ttft, best_uncached = next(
                (item[0], item[1]) for item in equiv if item[2].backend_id == chosen.backend_id
            )

        if (
            best_cache_owners
            and len(best_cache_owners) < len(pool)
            and chosen.backend_id not in best_cache_owners
        ):
            mode = "overflow"
        elif (
            not best_cache_owners
            and (chosen.effective_load > 0)
            and any(b.effective_load < chosen.effective_load for b in pool)
        ):
            mode = "affinity"
        else:
            hrw_primary = weighted_rendezvous_rank(plan.session_seed, pool)[0]
            min_load = min(b.effective_load for b in pool)
            if (
                not best_cache_owners
                and chosen.backend_id != hrw_primary.backend_id
                and (hrw_primary.effective_load - min_load) > self.max_inflight_skew
            ):
                mode = "overflow"
            else:
                mode = "affinity"
        return chosen, mode, best_uncached, best_ttft

    def reserve_route(
        self,
        backend: BackendState,
        uncached_tokens: int,
        *,
        priority: int = 0,
    ) -> RouteReservation:
        return RouteReservation(
            backend,
            uncached_tokens,
            is_control=(priority < 0),
            lock=self._res_lock,
        )

    def record_warm_prefix(self, prefix_key: str, backend_id: str) -> None:
        if prefix_key == "default00000":
            return
        entry = self._warm_prefixes.get(prefix_key)
        if entry is None:
            entry = set()
            self._warm_prefixes[prefix_key] = entry
        entry.add(backend_id)
        self._warm_prefixes.move_to_end(prefix_key)
        while len(self._warm_prefixes) > MAX_WARM_PREFIX_LRU:
            self._warm_prefixes.popitem(last=False)

    def select_backend(
        self,
        prefix_key: str,
        candidate_keys: list[str] | None = None,
        *,
        exclude_ids: set[str] | None = None,
    ) -> tuple[BackendState, str]:
        """Choose target backend with Rendezvous affinity + bounded-load overflow.

        Returns ``(backend, route_mode)`` where ``route_mode`` is
        ``"affinity" | "overflow"``. Raises ``NoEligibleBackendError`` when all
        candidate backends are unhealthy, stale, or below UMA floor (#538 P1-11).
        """
        pool = self.eligible_backends(exclude_ids)
        min_load = min(b.effective_load for b in pool)

        ranked = rendezvous_rank(prefix_key, pool)

        # Prefer a healthy backend already known to have warm KV for any candidate key
        warm_ids: set[str] = set()
        for k in (candidate_keys or [prefix_key]):
            if k in self._warm_prefixes:
                warm_ids.update(self._warm_prefixes[k])
                self._warm_prefixes.move_to_end(k)
        if warm_ids:
            warm_ranked = [b for b in ranked if b.backend_id in warm_ids]
            cold_ranked = [b for b in ranked if b.backend_id not in warm_ids]
            ordered = warm_ranked + cold_ranked
        else:
            ordered = ranked

        primary = ordered[0]
        primary_overloaded = (
            (primary.effective_load - min_load) > self.max_inflight_skew
            or (
                primary.kv_cache_usage >= self.kv_high_water
                and any(b.kv_cache_usage < self.kv_high_water for b in pool)
            )
        )

        if not primary_overloaded:
            return primary, "affinity"

        # Bounded-load overflow: pick least-loaded healthy alternative (tie-break by Rendezvous rank)
        alternatives = ordered[1:]
        if alternatives:
            rank_idx = {b.backend_id: i for i, b in enumerate(ordered)}
            chosen = min(
                alternatives,
                key=lambda b: (
                    1 if b.kv_cache_usage >= self.kv_high_water else 0,
                    b.effective_load,
                    rank_idx[b.backend_id],
                ),
            )
            return chosen, "overflow"
        return primary, "affinity"

    def stats_dict(self) -> dict[str, Any]:
        routed_llm = self.affinity_hits + self.overflow_routes
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": "prefix_router",
            "uptime_s": round(time.monotonic() - self.start_time, 2),
            "total_requests": self.total_requests,
            "affinity_hits": self.affinity_hits,
            "overflow_routes": self.overflow_routes,
            "prewarm_requests": self.prewarm_requests,
            "errors": self.errors,
            "affinity_hit_rate": round(
                (self.affinity_hits / routed_llm) if routed_llm > 0 else 1.0, 4
            ),
            "overflow_rate": round(
                (self.overflow_routes / routed_llm) if routed_llm > 0 else 0.0, 4
            ),
            "warm_prefixes_tracked": len(self._warm_prefixes),
            "v071_lpm_enabled": self.enable_v071_lpm,
            "packed_dir_live_entries": self.prefix_dir.live_entries,
            "packed_dir_arena_bytes": self.prefix_dir.arena_bytes,
            "config": {
                "max_inflight_skew": self.max_inflight_skew,
                "kv_high_water": self.kv_high_water,
                "poll_interval_s": self.poll_interval_s,
                "uma_floor_mib": self.uma_floor_mib,
            },
            "backends": [b.as_dict() for b in self.backends],
        }

    def _apply_metrics_body(
        self,
        b: BackendState,
        body: bytes,
        *,
        now_ts: float | None = None,
    ) -> None:
        ts = time.time() if now_ts is None else float(now_ts)
        ext = parse_extended_backend_metrics(body.decode("utf-8", errors="replace"))
        b.scraped_running = ext["running"]
        b.scraped_waiting = ext["waiting"]
        b.kv_cache_usage = ext["kv_usage"]
        if "gpu_clock_mhz" in ext:
            b.gpu_clock_mhz = ext["gpu_clock_mhz"]
        if "live_pf_tok_s" in ext:
            b.live_pf_tok_s = ext["live_pf_tok_s"]
        if "peer_bw_bytes_s" in ext:
            b.peer_bw_bytes_s = ext["peer_bw_bytes_s"]

        node_cnt = int(ext.get("uma_node_count", 0.0))
        mem_min = float(ext.get("mem_available_mib", 0.0))
        if node_cnt >= b.required_uma_nodes and math.isfinite(mem_min) and mem_min > 0.0:
            b.uma_node_count = node_cnt
            b.mem_available_mib = mem_min
            b.head_mem_available_mib = float(ext.get("head_mem_available_mib", mem_min))
            b.worker_mem_available_mib = float(ext.get("worker_mem_available_mib", mem_min))
            b.last_uma_ts = ts
        else:
            # P1-11 (#546): Partial (<2 nodes), missing, or invalid UMA sample MUST NOT
            # refresh `last_uma_ts` or leave stale single-node UMA marked eligible!
            b.uma_node_count = max(0, node_cnt)
            b.mem_available_mib = 0.0
            b.head_mem_available_mib = 0.0
            b.worker_mem_available_mib = 0.0

        b.healthy = True
        b.last_error = ""
        b.last_health_ts = ts
        b.last_check_ts = ts

    def poll_backend_once_sync(self, b: BackendState) -> None:
        """Authenticated synchronous `/metrics` (with `/v1/models` health-only fallback) poll (#546 P1-11)."""
        t0 = time.perf_counter()
        hdrs: dict[str, str] = {}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        timeout_s = min(3.0, self.poll_interval_s)
        conn: http.client.HTTPConnection | None = None
        health_only_ok = False
        try:
            conn = http.client.HTTPConnection(b.host, b.port, timeout=timeout_s)
            conn.request("GET", f"{b.base_path}/metrics", headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read(256 * 1024)
            if 200 <= resp.status < 300:
                self._apply_metrics_body(b, raw)
            else:
                conn.close()
                conn = http.client.HTTPConnection(b.host, b.port, timeout=timeout_s)
                conn.request("GET", f"{b.base_path}/v1/models", headers=hdrs)
                resp2 = conn.getresponse()
                _ = resp2.read(65536)
                b.healthy = 200 <= resp2.status < 300
                b.last_error = "" if b.healthy else f"HTTP {resp2.status}"
                health_only_ok = b.healthy
        except Exception as exc:
            b.healthy = False
            b.last_error = str(exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            b.last_health_ms = (time.perf_counter() - t0) * 1000.0
            if health_only_ok:
                # CRITICAL P1-11 INVARIANT (#546): `/v1/models` fallback updates ONLY
                # `last_health_ts` (`last_check_ts`), NEVER `last_uma_ts`!
                now = time.time()
                b.last_health_ts = now
                b.last_check_ts = now

    def poll_all_backends_sync(self) -> None:
        for b in self.backends:
            self.poll_backend_once_sync(b)

    def _threaded_poll_loop(self) -> None:
        while not self._thread_stop_event.is_set():
            try:
                self.poll_all_backends_sync()
            except Exception:
                pass
            if self._thread_stop_event.wait(timeout=self.poll_interval_s):
                break

    def start_threaded_polling(self, *, enforce_freshness: bool = True) -> None:
        """Run initial synchronous poll and start daemon polling thread (#538 P1-11)."""
        if self._poll_thread is not None and self._poll_thread.is_alive():
            return
        self._thread_stop_event.clear()
        self.telemetry_max_age_s = max(self.telemetry_max_age_s, self.poll_interval_s * 3.0)
        self.poll_all_backends_sync()
        if enforce_freshness:
            self.require_fresh_telemetry = True
        self._poll_thread = threading.Thread(
            target=self._threaded_poll_loop,
            name="spark-prefix-router-poller",
            daemon=True,
        )
        self._poll_thread.start()

    def stop_threaded_polling(self, *, timeout_s: float = 2.0) -> None:
        self._thread_stop_event.set()
        th = self._poll_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=max(0.05, float(timeout_s)))
        self._poll_thread = None

    async def poll_backend_once(self, b: BackendState) -> None:
        t0 = time.perf_counter()
        hdrs = {}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        health_only_ok = False
        try:
            status_code, _, body = await _http_exchange_buffered(
                b.host,
                b.port,
                "GET",
                f"{b.base_path}/metrics",
                hdrs,
                b"",
                timeout_s=min(3.0, self.poll_interval_s),
            )
            if 200 <= status_code < 300:
                self._apply_metrics_body(b, body)
            else:
                # Fallback to /v1/models health check ONLY (NEVER refreshes last_uma_ts — #546 P1-11)
                st2, _, _ = await _http_exchange_buffered(
                    b.host,
                    b.port,
                    "GET",
                    f"{b.base_path}/v1/models",
                    hdrs,
                    b"",
                    timeout_s=min(3.0, self.poll_interval_s),
                )
                b.healthy = 200 <= st2 < 300
                b.last_error = "" if b.healthy else f"HTTP {st2}"
                health_only_ok = b.healthy
        except Exception as exc:
            b.healthy = False
            b.last_error = str(exc)
        finally:
            b.last_health_ms = (time.perf_counter() - t0) * 1000.0
            if health_only_ok:
                now = time.time()
                b.last_health_ts = now
                b.last_check_ts = now

    async def poll_all_backends(self) -> None:
        await asyncio.gather(*(self.poll_backend_once(b) for b in self.backends))

    async def _poll_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await self.poll_all_backends()
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_s)
            except asyncio.TimeoutError:
                pass

    def start_background_polling(self, *, enforce_freshness: bool = True) -> None:
        if self._poll_task is None:
            self._stop_event = asyncio.Event()
            self.telemetry_max_age_s = max(self.telemetry_max_age_s, self.poll_interval_s * 3.0)
            if enforce_freshness:
                self.require_fresh_telemetry = True
            self._poll_task = asyncio.create_task(self._poll_loop())

    async def stop_background_polling(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None

    async def handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req = await _read_http_request(reader, writer=writer, timeout_s=30.0)
            if req is None:
                return
            method, target, headers, body = req
            sp = urlsplit(target)
            path = sp.path
            query = parse_qs(sp.query)

            if method == "GET" and path in ("/health", "/v1/router/health"):
                healthy_cnt = sum(1 for b in self.backends if b.healthy)
                try:
                    elig_cnt = len(self.eligible_backends())
                except NoEligibleBackendError:
                    elig_cnt = 0
                code = 200 if elig_cnt > 0 else 503
                await _write_json_response(
                    writer,
                    code,
                    {
                        "status": "ok" if elig_cnt > 0 else "degraded",
                        "healthy_backends": healthy_cnt,
                        "eligible_backends": elig_cnt,
                        "total_backends": len(self.backends),
                    },
                )
                return

            if method == "GET" and path == "/v1/router/stats":
                await _write_json_response(writer, 200, self.stats_dict())
                return

            if method == "GET" and path == "/v1/spark/status":
                await self._handle_aggregated_spark_status(writer, headers)
                return

            if method == "POST" and path == "/v1/kv/prewarm":
                fanout = (query.get("fanout") or ["affinity"])[0].strip().lower()
                await self._handle_kv_prewarm(writer, target, headers, body, fanout)
                return

            # Parse JSON payload if present for prefix affinity extraction
            body_obj: dict[str, Any] | None = None
            if body and method in ("POST", "PUT"):
                try:
                    parsed = json.loads(body.decode("utf-8", errors="replace"))
                    if isinstance(parsed, dict):
                        body_obj = parsed
                except json.JSONDecodeError:
                    body_obj = None

            use_lpm = self.enable_v071_lpm
            req_prio = 0
            if (
                isinstance(body_obj, dict)
                and isinstance(body_obj.get("priority"), int)
                and not isinstance(body_obj.get("priority"), bool)
            ):
                req_prio = int(body_obj["priority"])
            # P0-9 invariant (#538): NEVER rewrite `body` or reorder `tools[]` in forwarded model inputs!
            plan = extract_chained_prefix_checkpoints(headers, body_obj) if use_lpm else None
            prefix_key, cand_keys = (
                (plan.primary_key_hex12, [plan.primary_key_hex12])
                if plan is not None
                else extract_prefix_keys(headers, body_obj)
            )
            self.total_requests += 1
            is_inference_path = path in (
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/embeddings",
            )

            # Preserve client Authorization; inject router api_key only when client omitted it
            fwd_req_headers = dict(headers)
            if self.api_key and not any(k.lower() == "authorization" for k in fwd_req_headers):
                fwd_req_headers["Authorization"] = f"Bearer {self.api_key}"

            # Try selected backend; on connect failure fail over to next replica!
            tried: set[str] = set()
            last_err = ""
            for attempt in range(min(3, len(self.backends))):
                est_uncached = plan.total_est_tokens if plan is not None else 0
                try:
                    if attempt == 0:
                        if plan is not None:
                            backend, route_mode, est_uncached, _ = self.select_backend_lpm(
                                plan, priority=req_prio
                            )
                        else:
                            backend, route_mode = self.select_backend(prefix_key, cand_keys)
                    else:
                        if plan is not None:
                            backend, _, est_uncached, _ = self.select_backend_lpm(
                                plan, priority=req_prio, exclude_ids=tried
                            )
                        else:
                            backend, _ = self.select_backend(
                                prefix_key, cand_keys, exclude_ids=tried
                            )
                        route_mode = "fallback"
                except NoEligibleBackendError as exc:
                    last_err = str(exc)
                    break
                tried.add(backend.backend_id)

                reservation = None
                extra_resp_headers = {
                    "X-Spark-Backend": backend.backend_id,
                    "X-Spark-Route-Mode": route_mode,
                    "X-Spark-Prefix-Key": prefix_key,
                }
                try:
                    reservation = self.reserve_route(
                        backend, est_uncached, priority=req_prio
                    )
                    up_code, stream_complete = await _proxy_streaming_http(
                        backend,
                        method,
                        target,
                        fwd_req_headers,
                        body,
                        writer,
                        extra_resp_headers=extra_resp_headers,
                        timeout_s=self.request_timeout_s,
                    )
                    if is_inference_path:
                        if route_mode == "overflow":
                            self.overflow_routes += 1
                            backend.overflow_routed += 1
                        elif route_mode == "affinity":
                            self.affinity_hits += 1
                            backend.affinity_routed += 1
                        # P1-12 invariant (#538): admit warmth ONLY on confirmed 2xx + complete body!
                        if 200 <= up_code < 300 and stream_complete:
                            if plan is not None:
                                self.record_warm_plan(plan, backend)
                            else:
                                self.record_warm_prefix(prefix_key, backend.backend_id)
                    return
                except ConnectionError as exc:
                    backend.healthy = False
                    backend.errors += 1
                    backend.last_error = str(exc)
                    last_err = str(exc)
                except _MidStreamError as exc:
                    backend.errors += 1
                    self.errors += 1
                    last_err = str(exc)
                    return
                except Exception as exc:
                    backend.errors += 1
                    self.errors += 1
                    last_err = str(exc)
                    await _write_json_response(
                        writer,
                        502,
                        {
                            "error": f"Upstream error from {backend.backend_id}: {exc}",
                            "backend": backend.backend_id,
                        },
                    )
                    return
                finally:
                    if reservation is not None:
                        reservation.release_once()

            self.errors += 1
            await _write_json_response(
                writer,
                503,
                {"error": f"All Spark backends unavailable: {last_err}"},
            )
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _handle_kv_prewarm(
        self,
        writer: asyncio.StreamWriter,
        target: str,
        headers: dict[str, str],
        body: bytes,
        fanout: str,
    ) -> None:
        self.prewarm_requests += 1
        body_obj: dict[str, Any] | None = None
        if body:
            try:
                parsed = json.loads(body.decode("utf-8", errors="replace"))
                if isinstance(parsed, dict):
                    body_obj = parsed
            except json.JSONDecodeError:
                body_obj = None

        # P0-9 invariant (#538): preserve forwarded prewarm payload verbatim without mutating tools[]!
        plan = (
            extract_chained_prefix_checkpoints(headers, body_obj)
            if self.enable_v071_lpm
            else None
        )
        prefix_key, cand_keys = (
            (plan.primary_key_hex12, [plan.primary_key_hex12])
            if plan is not None
            else extract_prefix_keys(headers, body_obj)
        )
        try:
            pool = self.eligible_backends()
        except NoEligibleBackendError as exc:
            self.errors += 1
            await _write_json_response(
                writer,
                503,
                {"status": "error", "error": str(exc)},
            )
            return

        if fanout == "all":
            targets = pool
            route_mode = "fanout"
        else:
            try:
                if plan is not None:
                    b, route_mode, _, _ = self.select_backend_lpm(plan, priority=5)
                else:
                    b, route_mode = self.select_backend(prefix_key, cand_keys)
            except NoEligibleBackendError as exc:
                self.errors += 1
                await _write_json_response(
                    writer,
                    503,
                    {"status": "error", "error": str(exc)},
                )
                return
            targets = [b]

        fwd_headers = _filter_forward_headers(headers)
        if self.api_key and not any(k.lower() == "authorization" for k in fwd_headers):
            fwd_headers["Authorization"] = f"Bearer {self.api_key}"
        t0 = time.perf_counter()

        async def _prewarm_one(b: BackendState) -> dict[str, Any]:
            t_b = time.perf_counter()
            try:
                code, _, resp_body = await _http_exchange_buffered(
                    b.host,
                    b.port,
                    "POST",
                    f"{b.base_path}/v1/kv/prewarm",
                    fwd_headers,
                    body,
                    timeout_s=self.request_timeout_s,
                )
                elapsed_ms = round((time.perf_counter() - t_b) * 1000.0, 2)
                try:
                    data = json.loads(resp_body.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    data = {"raw": resp_body.decode("utf-8", errors="replace")[:256]}
                ok = 200 <= code < 300
                if ok:
                    if plan is not None:
                        self.record_warm_plan(plan, b)
                    else:
                        self.record_warm_prefix(prefix_key, b.backend_id)
                return {
                    "backend": b.backend_id,
                    "url": b.base_url,
                    "ok": ok,
                    "status_code": code,
                    "elapsed_ms": elapsed_ms,
                    "response": data,
                }
            except Exception as exc:
                b.healthy = False
                b.errors += 1
                b.last_error = str(exc)
                return {
                    "backend": b.backend_id,
                    "url": b.base_url,
                    "ok": False,
                    "status_code": 502,
                    "elapsed_ms": round((time.perf_counter() - t_b) * 1000.0, 2),
                    "error": str(exc),
                }

        results = list(await asyncio.gather(*(_prewarm_one(b) for b in targets)))
        succeeded = sum(1 for r in results if r["ok"])
        failed = len(results) - succeeded
        overall_code = 200 if succeeded > 0 else 502
        await _write_json_response(
            writer,
            overall_code,
            {
                "status": "ok" if failed == 0 else ("partial" if succeeded > 0 else "error"),
                "fanout": fanout,
                "prefix_key": prefix_key,
                "succeeded": succeeded,
                "failed": failed,
                "total_backends": len(targets),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "results": results,
            },
            extra_headers={
                "X-Spark-Route-Mode": route_mode,
                "X-Spark-Prefix-Key": prefix_key,
            },
        )

    async def _handle_aggregated_spark_status(
        self,
        writer: asyncio.StreamWriter,
        headers: dict[str, str],
    ) -> None:
        fwd_headers = _filter_forward_headers(headers)

        async def _fetch_one(b: BackendState) -> dict[str, Any]:
            try:
                code, _, resp_body = await _http_exchange_buffered(
                    b.host,
                    b.port,
                    "GET",
                    f"{b.base_path}/v1/spark/status",
                    fwd_headers,
                    b"",
                    timeout_s=5.0,
                )
                if 200 <= code < 300:
                    data = json.loads(resp_body.decode("utf-8", errors="replace"))
                    return {
                        "backend": b.backend_id,
                        "url": b.base_url,
                        "ok": True,
                        "status": data,
                    }
                return {
                    "backend": b.backend_id,
                    "url": b.base_url,
                    "ok": False,
                    "error": f"HTTP {code}",
                }
            except Exception as exc:
                return {
                    "backend": b.backend_id,
                    "url": b.base_url,
                    "ok": False,
                    "error": str(exc),
                }

        replicas = list(await asyncio.gather(*(_fetch_one(b) for b in self.backends)))
        rank_map = {"off": 0, "idle": 1, "on": 2}
        merged_hooks: dict[str, dict[str, Any]] = {}
        all_processes: list[dict[str, Any]] = []

        for rep in replicas:
            if not rep["ok"] or not isinstance(rep.get("status"), dict):
                continue
            st_obj = rep["status"]
            for p in st_obj.get("processes") or []:
                if isinstance(p, dict):
                    p_copy = dict(p)
                    p_copy["replica"] = rep["backend"]
                    all_processes.append(p_copy)
            hooks = st_obj.get("hooks") or {}
            if isinstance(hooks, dict):
                for hname, hval in hooks.items():
                    if not isinstance(hval, dict):
                        continue
                    hst = str(hval.get("status", "off")).lower()
                    if hst not in rank_map:
                        hst = "off"
                    fb = int(hval.get("fallbacks", 0) or 0)
                    cur = merged_hooks.get(hname)
                    if cur is None:
                        merged_hooks[hname] = {
                            "status": hst,
                            "reason": str(hval.get("reason") or ""),
                            "fix": str(hval.get("fix") or ""),
                            "fallbacks": fb,
                            "detail": dict(hval.get("detail") or {})
                            if isinstance(hval.get("detail"), dict)
                            else {},
                        }
                    else:
                        cur["fallbacks"] += fb
                        if rank_map[hst] > rank_map[cur["status"]]:
                            cur["status"] = hst
                            cur["reason"] = str(hval.get("reason") or "")
                            cur["fix"] = str(hval.get("fix") or "")

        summary = {"on": 0, "idle": 0, "off": 0, "total_fallbacks": 0}
        for h in merged_hooks.values():
            summary[h["status"]] += 1
            summary["total_fallbacks"] += int(h["fallbacks"])

        await _write_json_response(
            writer,
            200,
            {
                "schema_version": SCHEMA_VERSION,
                "version": "v0.4.0",
                "source": "prefix_router",
                "hooks": dict(sorted(merged_hooks.items())),
                "processes": all_processes,
                "replicas": replicas,
                "summary": summary,
            },
        )


def _filter_forward_headers(headers: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower()
        if kl in _HOP_BY_HOP_HEADERS or kl in ("host", "content-length", "expect"):
            continue
        out[k] = v
    return out


async def _read_http_request(
    reader: asyncio.StreamReader,
    *,
    writer: asyncio.StreamWriter | None = None,
    timeout_s: float = 30.0,
) -> tuple[str, str, dict[str, str], bytes] | None:
    try:
        req_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
    except (asyncio.TimeoutError, ConnectionError):
        return None
    if not req_line:
        return None
    parts = req_line.decode("latin-1").strip().split(" ", 2)
    if len(parts) < 2:
        return None
    method, target = parts[0].upper(), parts[1]

    headers: dict[str, str] = {}
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not line or line in (b"\r\n", b"\n"):
            break
        decoded = line.decode("latin-1").rstrip("\r\n")
        if ":" in decoded:
            k, v = decoded.split(":", 1)
            headers[k.strip()] = v.strip()

    body = b""
    cl_raw = None
    te_raw = None
    expect_raw = ""
    for k, v in headers.items():
        kl = k.lower()
        if kl == "content-length":
            cl_raw = v
        elif kl == "transfer-encoding":
            te_raw = v.lower()
        elif kl == "expect":
            expect_raw = v.lower()

    # Immediately satisfy HTTP/1.1 `Expect: 100-continue` (sent by `curl -d` for
    # POST bodies > 1 KiB, e.g. 500K /v1/kv/prewarm) so clients transmit without stall.
    if writer is not None and "100-continue" in expect_raw:
        writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        await asyncio.wait_for(writer.drain(), timeout=timeout_s)

    if te_raw and "chunked" in te_raw:
        chunks: list[bytes] = []
        while True:
            sz_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not sz_line:
                break
            sz = int(sz_line.decode("latin-1").strip().split(";", 1)[0], 16)
            if sz == 0:
                await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                break
            chunks.append(await asyncio.wait_for(reader.readexactly(sz), timeout=timeout_s))
            await asyncio.wait_for(reader.readexactly(2), timeout=timeout_s)
        body = b"".join(chunks)
    elif cl_raw is not None:
        length = int(cl_raw)
        if length > 0:
            body = await asyncio.wait_for(reader.readexactly(length), timeout=timeout_s)
    return method, target, headers, body


async def _read_http_response_head(
    reader: asyncio.StreamReader, *, timeout_s: float
) -> tuple[int, str, list[tuple[str, str]]]:
    # Skip any interim 1xx responses (e.g. 100 Continue, 103 Early Hints) except 101 Switching Protocols
    while True:
        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not status_line:
            raise ConnectionError("empty upstream response")
        parts = status_line.decode("latin-1").strip().split(" ", 2)
        code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 502
        reason = parts[2] if len(parts) >= 3 else "OK"

        hdrs: list[tuple[str, str]] = []
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not line or line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("latin-1").rstrip("\r\n")
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                hdrs.append((k.strip(), v.strip()))
        if 100 <= code < 200 and code != 101:
            continue
        return code, reason, hdrs


async def _read_body_from_headers(
    reader: asyncio.StreamReader,
    headers: list[tuple[str, str]],
    *,
    timeout_s: float,
) -> bytes:
    cl = None
    chunked = False
    for k, v in headers:
        kl = k.lower()
        if kl == "content-length":
            cl = int(v)
        elif kl == "transfer-encoding" and "chunked" in v.lower():
            chunked = True

    if chunked:
        buf: list[bytes] = []
        while True:
            sz_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not sz_line:
                break
            sz = int(sz_line.decode("latin-1").strip().split(";", 1)[0], 16)
            if sz == 0:
                await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                break
            buf.append(await asyncio.wait_for(reader.readexactly(sz), timeout=timeout_s))
            await asyncio.wait_for(reader.readexactly(2), timeout=timeout_s)
        return b"".join(buf)
    if cl is not None:
        return await asyncio.wait_for(reader.readexactly(cl), timeout=timeout_s) if cl > 0 else b""
    return await asyncio.wait_for(reader.read(), timeout=timeout_s)


async def _http_exchange_buffered(
    host: str,
    port: int,
    method: str,
    target: str,
    headers: dict[str, str],
    body: bytes,
    *,
    timeout_s: float = 10.0,
) -> tuple[int, list[tuple[str, str]], bytes]:
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port), timeout=timeout_s
    )
    try:
        req_lines = [
            f"{method} {target} HTTP/1.1",
            f"Host: {host}:{port}",
            "Connection: close",
        ]
        for k, v in headers.items():
            if k.lower() not in ("host", "connection", "content-length"):
                req_lines.append(f"{k}: {v}")
        if body or method in ("POST", "PUT"):
            req_lines.append(f"Content-Length: {len(body)}")
        raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1") + body
        writer.write(raw_req)
        await asyncio.wait_for(writer.drain(), timeout=timeout_s)

        code, _, resp_hdrs = await _read_http_response_head(reader, timeout_s=timeout_s)
        resp_body = await _read_body_from_headers(reader, resp_hdrs, timeout_s=timeout_s)
        return code, resp_hdrs, resp_body
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


class _MidStreamError(RuntimeError):
    """Raised if upstream disconnects after HTTP response headers were already sent."""


async def _proxy_streaming_http(
    backend: BackendState,
    method: str,
    target: str,
    headers: dict[str, str],
    body: bytes,
    client_writer: asyncio.StreamWriter,
    *,
    extra_resp_headers: dict[str, str],
    timeout_s: float,
) -> tuple[int, bool]:
    """Zero-buffer async HTTP/SSE streaming proxy returning ``(status_code, stream_complete)``."""
    try:
        up_reader, up_writer = await asyncio.wait_for(
            asyncio.open_connection(backend.host, backend.port),
            timeout=min(5.0, timeout_s),
        )
    except OSError as exc:
        raise ConnectionError(f"connect {backend.host}:{backend.port} failed: {exc}") from exc

    try:
        fwd_target = f"{backend.base_path}{target}" if backend.base_path else target
        req_lines = [
            f"{method} {fwd_target} HTTP/1.1",
            f"Host: {backend.host}:{backend.port}",
            "Connection: close",
        ]
        for k, v in _filter_forward_headers(headers).items():
            req_lines.append(f"{k}: {v}")
        if body or method in ("POST", "PUT"):
            req_lines.append(f"Content-Length: {len(body)}")
        up_writer.write(("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1") + body)
        await asyncio.wait_for(up_writer.drain(), timeout=timeout_s)

        code, reason, resp_hdrs = await _read_http_response_head(up_reader, timeout_s=timeout_s)
        expected_cl: int | None = None
        is_chunked = False
        is_sse = False
        out_lines = [f"HTTP/1.1 {code} {reason}"]
        for k, v in resp_hdrs:
            kl = k.lower()
            if kl in ("connection", "keep-alive"):
                continue
            if kl == "content-length" and v.strip().isdigit():
                expected_cl = int(v.strip())
            elif kl == "transfer-encoding" and "chunked" in v.lower():
                is_chunked = True
            elif kl == "content-type" and "text/event-stream" in v.lower():
                is_sse = True
            out_lines.append(f"{k}: {v}")
        for k, v in extra_resp_headers.items():
            out_lines.append(f"{k}: {v}")
        out_lines.append("Connection: close")
        client_writer.write(("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1"))
        await client_writer.drain()

        # Stream upstream body verbatim chunk-by-chunk (preserves SSE latency & chunked encoding)
        forwarded_bytes = 0
        tail_window = bytearray()
        try:
            while True:
                chunk = await asyncio.wait_for(up_reader.read(8192), timeout=timeout_s)
                if not chunk:
                    break
                forwarded_bytes += len(chunk)
                tail_window.extend(chunk)
                if len(tail_window) > 32:
                    del tail_window[:-32]
                client_writer.write(chunk)
                await client_writer.drain()
        except Exception as exc:
            raise _MidStreamError(str(exc)) from exc

        stream_complete = 200 <= code < 300
        if stream_complete:
            if expected_cl is not None and forwarded_bytes != expected_cl:
                stream_complete = False
            elif is_chunked and not (
                bytes(tail_window).endswith(b"\r\n0\r\n\r\n")
                or bytes(tail_window) == b"0\r\n\r\n"
            ):
                stream_complete = False
            elif is_sse and forwarded_bytes == 0:
                stream_complete = False
        return code, stream_complete
    finally:
        up_writer.close()
        try:
            await up_writer.wait_closed()
        except Exception:
            pass


async def _write_json_response(
    writer: asyncio.StreamWriter,
    status_code: int,
    payload: dict[str, Any],
    *,
    extra_headers: dict[str, str] | None = None,
) -> None:
    reasons = {200: "OK", 400: "Bad Request", 404: "Not Found", 502: "Bad Gateway", 503: "Service Unavailable"}
    body = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    lines = [
        f"HTTP/1.1 {status_code} {reasons.get(status_code, 'OK')}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    if extra_headers:
        for k, v in extra_headers.items():
            lines.append(f"{k}: {v}")
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body)
    await writer.drain()


async def _run_offline_self_test_async() -> None:
    """Multi-backend SSE self-test: affinity, bounded-load overflow, fanout prewarm, status & failover."""

    class _MockSparkPair:
        def __init__(self, name: str) -> None:
            self.name = name
            self.running_metric = 0
            self.kv_usage = 0.20
            self.prewarm_calls = 0
            self.chat_calls = 0
            self.server: asyncio.Server | None = None
            self.port = 0

        async def start(self) -> None:
            self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
            self.port = self.server.sockets[0].getsockname()[1]

        async def stop(self) -> None:
            if self.server is not None:
                self.server.close()
                await self.server.wait_closed()
                self.server = None

        async def _handle(
            self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                req = await _read_http_request(reader, timeout_s=5.0)
                if req is None:
                    return
                method, target, _, _ = req
                path = urlsplit(target).path
                if method == "GET" and path == "/metrics":
                    text = (
                        f"vllm:num_requests_running {self.running_metric}\n"
                        f"vllm:num_requests_waiting 0\n"
                        f"vllm:kv_cache_usage_perc {self.kv_usage}\n"
                        f'spark:mem_available_mib{{node="head"}} 3850\n'
                        f'spark:mem_available_mib{{node="worker"}} 3720\n'
                    ).encode("utf-8")
                    hdr = (
                        f"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                        f"Content-Length: {len(text)}\r\nConnection: close\r\n\r\n"
                    ).encode("latin-1")
                    writer.write(hdr + text)
                    await writer.drain()
                elif method == "GET" and path == "/v1/spark/status":
                    await _write_json_response(
                        writer,
                        200,
                        {
                            "schema_version": 1,
                            "version": "v0.4.0",
                            "hooks": {
                                "cross_session_copy_hook": {"status": "on", "fallbacks": 0},
                                "expert_budget_hook": {"status": "off", "fallbacks": 0},
                            },
                            "processes": [{"pid": 100, "role": "engine_core"}],
                        },
                    )
                elif method == "POST" and path == "/v1/kv/prewarm":
                    self.prewarm_calls += 1
                    await _write_json_response(
                        writer,
                        200,
                        {"status": "ok", "backend": self.name, "cached_tokens": 500000},
                    )
                elif method == "POST" and path == "/v1/chat/completions":
                    self.chat_calls += 1
                    chunks = [
                        f"data: {json.dumps({'choices': [{'delta': {'content': f'hello-from-{self.name} '}}]})}\n\n",
                        f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})}\n\n",
                        "data: [DONE]\n\n",
                    ]
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                    )
                    await writer.drain()
                    for ch in chunks:
                        writer.write(ch.encode("utf-8"))
                        await writer.drain()
                else:
                    await _write_json_response(writer, 200, {"data": [{"id": "DeepSeek-V4.1-Flash-1214"}]})
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass

    pairs = [_MockSparkPair("pair-0"), _MockSparkPair("pair-1"), _MockSparkPair("pair-2")]
    for p in pairs:
        await p.start()

    backends = parse_backend_urls([f"http://127.0.0.1:{p.port}" for p in pairs])
    router = PrefixAffinityRouter(
        backends,
        max_inflight_skew=1,
        kv_high_water=0.90,
        poll_interval_s=0.3,
    )
    await router.poll_all_backends()
    srv = await asyncio.start_server(router.handle_client, "127.0.0.1", 0)
    rport = srv.sockets[0].getsockname()[1]

    try:
        big_sys = "REPO_SPEC_500K_BLOCK " * 120
        req1 = json.dumps(
            {
                "model": "DeepSeek-V4.1-Flash-1214",
                "messages": [
                    {"role": "system", "content": big_sys},
                    {"role": "user", "content": "Question 1 about module A"},
                ],
                "stream": True,
            }
        ).encode("utf-8")
        req2 = json.dumps(
            {
                "model": "DeepSeek-V4.1-Flash-1214",
                "messages": [
                    {"role": "system", "content": big_sys},
                    {"role": "user", "content": "Question 2 about module B"},
                ],
                "stream": True,
            }
        ).encode("utf-8")

        # 1. Same system prefix -> exact same affinity Spark pair + SSE stream intact
        c1, h1, b1 = await _http_exchange_buffered(
            "127.0.0.1", rport, "POST", "/v1/chat/completions", {"Content-Type": "application/json"}, req1
        )
        c2, h2, b2 = await _http_exchange_buffered(
            "127.0.0.1", rport, "POST", "/v1/chat/completions", {"Content-Type": "application/json"}, req2
        )
        assert c1 == 200 and c2 == 200
        h1_map = {k.lower(): v for k, v in h1}
        h2_map = {k.lower(): v for k, v in h2}
        assert h1_map["x-spark-backend"] == h2_map["x-spark-backend"], (h1_map, h2_map)
        assert h1_map["x-spark-route-mode"] == "affinity"
        assert h2_map["x-spark-route-mode"] == "affinity"
        assert b"data: [DONE]" in b1 and b"data: [DONE]" in b2
        primary_idx = int(h1_map["x-spark-backend"].split("-")[1])

        # 2. Bounded-load overflow: overload primary pair -> request spills to idle pair
        pairs[primary_idx].running_metric = 5
        await router.poll_all_backends()
        c3, h3, _ = await _http_exchange_buffered(
            "127.0.0.1", rport, "POST", "/v1/chat/completions", {"Content-Type": "application/json"}, req2
        )
        h3_map = {k.lower(): v for k, v in h3}
        assert c3 == 200
        assert h3_map["x-spark-route-mode"] == "overflow", h3_map
        assert h3_map["x-spark-backend"] != h1_map["x-spark-backend"], h3_map
        pairs[primary_idx].running_metric = 0
        await router.poll_all_backends()

        # 3. Cluster-wide POST /v1/kv/prewarm?fanout=all warms all 3 pairs in parallel
        pw_payload = json.dumps(
            {"model": "DeepSeek-V4.1-Flash-1214", "messages": [{"role": "system", "content": big_sys}]}
        ).encode("utf-8")
        c_pw, _, b_pw = await _http_exchange_buffered(
            "127.0.0.1", rport, "POST", "/v1/kv/prewarm?fanout=all", {"Content-Type": "application/json"}, pw_payload
        )
        assert c_pw == 200
        pw_json = json.loads(b_pw.decode("utf-8"))
        assert pw_json["succeeded"] == 3 and pw_json["failed"] == 0, pw_json
        assert all(p.prewarm_calls == 1 for p in pairs)

        # 4. Aggregated GET /v1/spark/status merges all 3 pairs
        c_st, _, b_st = await _http_exchange_buffered(
            "127.0.0.1", rport, "GET", "/v1/spark/status", {}, b""
        )
        assert c_st == 200
        st_json = json.loads(b_st.decode("utf-8"))
        assert len(st_json["replicas"]) == 3 and st_json["hooks"]["cross_session_copy_hook"]["status"] == "on"

        # 5. Live failover when primary pair goes down (fallback must NOT inflate affinity_hits!)
        await pairs[primary_idx].stop()
        c4, h4, _ = await _http_exchange_buffered(
            "127.0.0.1", rport, "POST", "/v1/chat/completions", {"Content-Type": "application/json"}, req1
        )
        h4_map = {k.lower(): v for k, v in h4}
        assert c4 == 200
        assert h4_map["x-spark-backend"] != h1_map["x-spark-backend"]
        assert h4_map["x-spark-route-mode"] == "fallback", h4_map

        # 6. Expect: 100-continue handshake (used by `curl -d` for POST > 1 KiB)
        r_c, w_c = await asyncio.open_connection("127.0.0.1", rport)
        try:
            head_100 = (
                f"POST /v1/kv/prewarm?fanout=affinity HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{rport}\r\n"
                f"Content-Type: application/json\r\n"
                f"Expect: 100-continue\r\n"
                f"Content-Length: {len(pw_payload)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("latin-1")
            w_c.write(head_100)
            await w_c.drain()
            cont_line = await asyncio.wait_for(r_c.readline(), timeout=3.0)
            assert cont_line.startswith(b"HTTP/1.1 100"), cont_line
            blank = await asyncio.wait_for(r_c.readline(), timeout=3.0)
            assert blank == b"\r\n", blank
            w_c.write(pw_payload)
            await w_c.drain()
            code_100, _, body_100 = await _read_http_response_head(r_c, timeout_s=5.0)
            assert code_100 == 200, code_100
        finally:
            w_c.close()
            try:
                await w_c.wait_closed()
            except Exception:
                pass

        # 7. Router telemetry GET /v1/router/stats (exact counts: 2 affinity + 1 overflow, 0 double-count on fallback)
        c_rs, _, b_rs = await _http_exchange_buffered(
            "127.0.0.1", rport, "GET", "/v1/router/stats", {}, b""
        )
        assert c_rs == 200
        rs_json = json.loads(b_rs.decode("utf-8"))
        assert rs_json["affinity_hits"] == 2 and rs_json["overflow_routes"] == 1, rs_json
        assert rs_json["prewarm_requests"] == 2
    finally:
        srv.close()
        await srv.wait_closed()
        for p in pairs:
            await p.stop()


def run_offline_self_test() -> int:
    asyncio.run(_run_offline_self_test_async())
    print("prefix_router.py --offline-self-test PASS (affinity + overflow + fanout prewarm + status + failover)")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Prefix-affinity + bounded-load multi-pair OpenAI HTTP/SSE router."
    )
    p.add_argument(
        "--backends",
        action="append",
        default=[],
        help="Comma-separated (or repeatable) Spark pair base URLs (e.g. http://pair-a:8001,http://pair-b:8001).",
    )
    p.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0).")
    p.add_argument("--port", type=int, default=8080, help="Listen port (default: 8080).")
    p.add_argument(
        "--max-inflight-skew",
        type=int,
        default=2,
        help="Max effective inflight skew above least-loaded pair before overflow (default: 2).",
    )
    p.add_argument(
        "--kv-high-water",
        type=float,
        default=0.92,
        help="KV cache usage fraction above which requests spill to cooler pairs (default: 0.92).",
    )
    p.add_argument(
        "--poll-interval-s",
        type=float,
        default=2.0,
        help="Background /metrics health & load poll interval in seconds (default: 2.0).",
    )
    p.add_argument(
        "--timeout-s",
        type=float,
        default=600.0,
        help="Upstream streaming request timeout in seconds (default: 600).",
    )
    p.add_argument("--api-key", default="", help="Optional Bearer API key for backend health polls.")
    p.add_argument(
        "--offline-self-test",
        action="store_true",
        help="Run multi-backend async SSE offline self-test and exit.",
    )
    return p


async def _serve_forever(args: argparse.Namespace) -> None:
    backends = parse_backend_urls(args.backends)
    router = PrefixAffinityRouter(
        backends,
        max_inflight_skew=args.max_inflight_skew,
        kv_high_water=args.kv_high_water,
        poll_interval_s=args.poll_interval_s,
        request_timeout_s=args.timeout_s,
        api_key=args.api_key,
    )
    await router.poll_all_backends()
    router.start_background_polling()
    srv = await asyncio.start_server(router.handle_client, args.host, args.port)
    print(
        f"[prefix_router] listening on http://{args.host}:{args.port} -> "
        f"{len(backends)} Spark pairs ({', '.join(b.base_url for b in backends)})",
        flush=True,
    )
    try:
        async with srv:
            await srv.serve_forever()
    finally:
        await router.stop_background_polling()


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.offline_self_test:
        return run_offline_self_test()
    if not args.backends:
        env_b = os.environ.get("ROUTER_BACKENDS", "").strip()
        if env_b:
            args.backends = [env_b]
        else:
            print(
                "ERROR: provide --backends http://pair-a:8001,http://pair-b:8001 (or set ROUTER_BACKENDS).",
                file=sys.stderr,
            )
            return 2
    try:
        asyncio.run(_serve_forever(args))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
