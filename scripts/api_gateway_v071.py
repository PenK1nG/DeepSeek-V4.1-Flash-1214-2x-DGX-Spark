#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""v0.7.1 Prompt-Agnostic 4-Lane Priority + Prefix-Aware API Gateway (`api_gateway_v071.py`).

Implements locked `#521` `KV1` & `#515` contracts (100% Python stdlib, all new flags `default=0`):
  1. **100% Prompt- & Workload-Agnostic Explicit Priority Contract**:
     Removes legacy workload-name and short-request heuristics (`api_gateway_v062.py:258-329`
     — ZERO `_estimate_prompt_tokens`, ZERO `thinking=disabled` + `max_tokens<=256` control
     inference, ZERO hardcoded customer/Harness task names). Maps strictly from:
       - Route `/v1/kv/prewarm` -> `(+5, "prewarm")`
       - Explicit headers `X-VLLM-Priority`, `X-Priority`, `X-Task-Purpose`, `X-Request-Purpose`
       - Explicit JSON `priority` and `metadata.{priority, lane, purpose}` (`-10` `control`,
         `0` `foreground`, `+5` `prewarm`, `+10` `compact`).
  2. **Immutable 256-Token Prefix Canonicalization & Affinity Propagation (`#515`)**:
     Canonicalizes `tools[]` & `response_format` JSON key ordering (eliminating Go `map`
     serialization jitter), extracts tenant/model/thinking/tools/multimodal-scoped chained
     64-bit BLAKE2b checkpoints (`<= 24` checkpoints, `< 4 MiB` 65,536-entry packed directory
     when `SPARK_V071_PREFIX_ROUTER=1`), and propagates authenticated `X-Session-Id`,
     `X-Affinity-Key`, and `X-Spark-Prefix-Key` headers upstream.
  3. **Stateless Per-Request Multi-Set Overflow & Zero-Buffer SSE Streaming**:
     Supports single-upstream (`UPSTREAM_HOST:UPSTREAM_PORT`) and multi-set upstream pools
     (`UPSTREAM_BACKENDS`) with exact-once reservation release (`RouteReservation`) on
     completion, cancellation, timeout, or SSE client disconnect, preserving end-to-end
     `Authorization` and immediate `read1(65536)` SSE delivery.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, field
import hmac
import http.client
import http.server
import json
import os
import pathlib
import select
import signal
import socket
import sys
import threading
import time
from typing import Any, Mapping

_SCRIPTS_DIR = str(pathlib.Path(__file__).resolve().parent)
_REPO_DIR = str(pathlib.Path(__file__).resolve().parents[1])
if "scripts.prefix_router" in sys.modules:
    _pr_mod = sys.modules["scripts.prefix_router"]
    sys.modules.setdefault("prefix_router", _pr_mod)
elif "prefix_router" in sys.modules:
    _pr_mod = sys.modules["prefix_router"]
    sys.modules.setdefault("scripts.prefix_router", _pr_mod)
else:
    try:
        if (_REPO_DIR not in sys.path) and (pathlib.Path(_REPO_DIR) / "scripts" / "prefix_router.py").is_file():
            sys.path.insert(0, _REPO_DIR)
        import scripts.prefix_router as _pr_mod  # type: ignore[no-redef]

        sys.modules.setdefault("prefix_router", _pr_mod)
    except ImportError:
        if _SCRIPTS_DIR not in sys.path:
            sys.path.insert(0, _SCRIPTS_DIR)
        import prefix_router as _pr_mod  # type: ignore[no-redef]

BackendState = _pr_mod.BackendState
ChainedPrefixPlan = _pr_mod.ChainedPrefixPlan
DEFAULT_UMA_FLOOR_MIB = _pr_mod.DEFAULT_UMA_FLOOR_MIB
NoEligibleBackendError = _pr_mod.NoEligibleBackendError
PrefixAffinityRouter = _pr_mod.PrefixAffinityRouter
extract_chained_prefix_checkpoints = _pr_mod.extract_chained_prefix_checkpoints
extract_prefix_keys = _pr_mod.extract_prefix_keys
is_v071_prefix_router_enabled = _pr_mod.is_v071_prefix_router_enabled
parse_backend_urls = _pr_mod.parse_backend_urls

GATEWAY_VERSION = "v0.7.1"

HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
    }
)

PRIORITY_CONTROL = -10
PRIORITY_INTERACTIVE = 0
PRIORITY_PREWARM = 5
PRIORITY_BACKGROUND = 10

# Strictly generic lane tokens ONLY (zero workload/Harness task-name inference per #521 KV1!)
_CANONICAL_CONTROL_LANES = frozenset({"control", "high", "urgent", "critical", "realtime"})
_CANONICAL_INTERACTIVE_LANES = frozenset({"foreground", "interactive", "normal", "default", "standard"})
_CANONICAL_PREWARM_LANES = frozenset({"prewarm", "kv_prewarm", "kv-prewarm"})
_CANONICAL_BACKGROUND_LANES = frozenset({"compact", "background", "low", "batch", "bulk", "offline"})


def _env_int(names: tuple[str, ...], default: int) -> int:
    for name in names:
        raw = os.environ.get(name)
        if raw is not None and raw.strip():
            return int(raw.strip())
    return default


def _env_float(names: tuple[str, ...], default: float) -> float:
    for name in names:
        raw = os.environ.get(name)
        if raw is not None and raw.strip():
            return float(raw.strip())
    return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def model_aliases(names: str | None, upstream: str | None) -> dict[str, str]:
    upstream_clean = (upstream or "").strip()
    if not upstream_clean:
        return {}
    return {
        alias.strip(): upstream_clean
        for alias in (names or "").split(",")
        if alias.strip() and alias.strip() != upstream_clean
    }


def _lane_for_int_priority(prio: int) -> str:
    if prio < 0:
        return "control"
    if prio == 0:
        return "foreground"
    if prio < 10:
        return "prewarm"
    return "compact"


def _parse_explicit_priority_token(raw: Any) -> int | None:
    """Parse explicit integer priority `[-100, 100]` or canonical 4-lane token ONLY."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return max(-100, min(100, int(raw)))
    if isinstance(raw, float) and raw.is_integer():
        return max(-100, min(100, int(raw)))
    if not isinstance(raw, str):
        return None
    token = raw.strip().lower()
    if not token:
        return None
    with contextlib.suppress(ValueError):
        return max(-100, min(100, int(token)))
    if token in _CANONICAL_CONTROL_LANES:
        return PRIORITY_CONTROL
    if token in _CANONICAL_PREWARM_LANES:
        return PRIORITY_PREWARM
    if token in _CANONICAL_BACKGROUND_LANES:
        return PRIORITY_BACKGROUND
    if token in _CANONICAL_INTERACTIVE_LANES:
        return PRIORITY_INTERACTIVE
    return None


def classify_request_priority(
    data: Mapping[str, Any] | None,
    headers: Mapping[str, str] | None = None,
    route: str = "/v1/chat/completions",
) -> tuple[int, str]:
    """Prompt-agnostic explicit priority mapping (#521 KV1: zero prompt/short-request heuristics)."""
    clean_route = (route or "").split("?", 1)[0]
    if clean_route == "/v1/kv/prewarm":
        return PRIORITY_PREWARM, "prewarm"

    if headers:
        lower_hdrs = {str(k).lower(): str(v).strip() for k, v in headers.items() if v is not None}
        for hdr_key in ("x-vllm-priority", "x-priority", "x-task-purpose", "x-request-purpose"):
            if hdr_key in lower_hdrs:
                mapped = _parse_explicit_priority_token(lower_hdrs[hdr_key])
                if mapped is not None:
                    return mapped, _lane_for_int_priority(mapped)

    if isinstance(data, Mapping):
        if "priority" in data:
            mapped = _parse_explicit_priority_token(data.get("priority"))
            if mapped is not None:
                return mapped, _lane_for_int_priority(mapped)

        meta = data.get("metadata")
        if isinstance(meta, Mapping):
            for field_name in ("priority", "lane", "purpose"):
                mapped = _parse_explicit_priority_token(meta.get(field_name))
                if mapped is not None:
                    return mapped, _lane_for_int_priority(mapped)

    return PRIORITY_INTERACTIVE, "foreground"


def clean_route_supports_priority(route: str) -> bool:
    clean = (route or "").split("?", 1)[0]
    return clean in ("/v1/chat/completions", "/v1/completions")


def normalize_chat_request(
    body: bytes,
    aliases: Mapping[str, str] | None = None,
    *,
    headers: Mapping[str, str] | None = None,
    route: str = "/v1/chat/completions",
    forward_priority: bool = True,
    canonicalize_prefix_tools: bool = False,
) -> tuple[bytes, dict[str, Any] | None, int, str]:
    """Normalize model alias, thinking flags, canonical tools order, & explicit integer priority."""
    try:
        data = json.loads(body)
    except (ValueError, UnicodeError):
        prio, lane = classify_request_priority(None, headers=headers, route=route)
        return body, None, prio, lane

    if not isinstance(data, dict):
        prio, lane = classify_request_priority(None, headers=headers, route=route)
        return body, None, prio, lane

    mutated = False
    if aliases and isinstance(data.get("model"), str) and data["model"] in aliases:
        data["model"] = aliases[data["model"]]
        mutated = True

    flag = data.get("thinking")
    want_thinking: bool | None = None
    if isinstance(flag, dict) and flag.get("type") in ("enabled", "disabled"):
        want_thinking = flag["type"] == "enabled"
    elif isinstance(data.get("enable_thinking"), bool):
        want_thinking = data["enable_thinking"]

    if want_thinking is not None:
        kwargs = data.get("chat_template_kwargs")
        kwargs_dict = dict(kwargs) if isinstance(kwargs, dict) else {}
        if "thinking" not in kwargs_dict:
            kwargs_dict["thinking"] = want_thinking
            data["chat_template_kwargs"] = kwargs_dict
            mutated = True

    # P0-9 invariant (#538): NEVER reorder or mutate `data["tools"]` or `data["response_format"]`
    # in forwarded model payloads! `deepseek_v41_1214_encoding.py:380-400` preserves schema order;
    # canonicalization is performed exclusively on a private routing representation.
    _ = canonicalize_prefix_tools

    prio, lane = classify_request_priority(data, headers=headers, route=route)

    if clean_route_supports_priority(route):
        if forward_priority:
            if data.get("priority") != prio or isinstance(data.get("priority"), bool):
                data["priority"] = int(prio)
                mutated = True
        elif "priority" in data and not isinstance(data.get("priority"), int):
            data.pop("priority", None)
            mutated = True

    out_bytes = (
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if mutated
        else body
    )
    return out_bytes, data, prio, lane


@dataclass
class LaneMetrics:
    limit: int
    inflight: int = 0
    admitted: int = 0
    rejected_429: int = 0


class SplitLaneController:
    """Independent bounded semaphores for ``control``, ``foreground``, ``prewarm``, and ``compact``."""

    def __init__(
        self,
        *,
        foreground_limit: int = 12,
        control_limit: int = 4,
        prewarm_limit: int = 2,
        compact_limit: int = 1,
        control_timeout_s: float = 30.0,
        foreground_timeout_s: float = 60.0,
        prewarm_timeout_s: float = 10.0,
        compact_timeout_s: float = 15.0,
    ) -> None:
        self._limits = {
            "control": max(1, int(control_limit)),
            "foreground": max(1, int(foreground_limit)),
            "prewarm": max(1, int(prewarm_limit)),
            "compact": max(1, int(compact_limit)),
        }
        self._timeouts = {
            "control": max(0.01, float(control_timeout_s)),
            "foreground": max(0.01, float(foreground_timeout_s)),
            "prewarm": max(0.01, float(prewarm_timeout_s)),
            "compact": max(0.01, float(compact_timeout_s)),
        }
        self._sems = {
            lane: threading.BoundedSemaphore(limit)
            for lane, limit in self._limits.items()
        }
        self._lock = threading.Lock()
        self._metrics = {
            lane: LaneMetrics(limit=limit) for lane, limit in self._limits.items()
        }

    def acquire(self, lane: str, *, timeout_override: float | None = None) -> bool:
        eff_lane = lane if lane in self._sems else "foreground"
        timeout = (
            max(0.001, float(timeout_override))
            if timeout_override is not None
            else self._timeouts[eff_lane]
        )
        ok = self._sems[eff_lane].acquire(timeout=timeout)
        with self._lock:
            m = self._metrics[eff_lane]
            if ok:
                m.inflight += 1
                m.admitted += 1
            else:
                m.rejected_429 += 1
        return ok

    def release(self, lane: str) -> None:
        eff_lane = lane if lane in self._sems else "foreground"
        with self._lock:
            self._metrics[eff_lane].inflight = max(0, self._metrics[eff_lane].inflight - 1)
        self._sems[eff_lane].release()

    def snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {
                lane: {
                    "limit": m.limit,
                    "inflight": m.inflight,
                    "admitted": m.admitted,
                    "rejected_429": m.rejected_429,
                }
                for lane, m in self._metrics.items()
            }


@dataclass
class GatewayConfig:
    api_key: str
    listen_hosts: list[str] = field(default_factory=lambda: ["0.0.0.0"])
    port: int = 8089
    upstream_host: str = "127.0.0.1"
    upstream_port: int = 8001
    upstream_backends: list[str] = field(default_factory=list)
    upstream_api_key: str = ""
    preserve_upstream_auth: bool = True
    enable_prefix_router: bool | None = None
    upstream_timeout: float = 900.0
    aliases: dict[str, str] = field(default_factory=dict)
    forward_priority: bool = True
    foreground_limit: int = 12
    control_limit: int = 4
    prewarm_limit: int = 2
    compact_limit: int = 1
    control_timeout_s: float = 30.0
    foreground_timeout_s: float = 60.0
    prewarm_timeout_s: float = 10.0
    compact_timeout_s: float = 15.0
    max_body_bytes: int = 64 * 1024 * 1024
    poll_metrics: bool = True
    poll_interval_s: float = 2.0
    telemetry_max_age_s: float = 15.0
    uma_floor_mib: float = DEFAULT_UMA_FLOOR_MIB


class GatewayServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[http.server.BaseHTTPRequestHandler],
        *,
        config: GatewayConfig,
        lanes: SplitLaneController,
        router: PrefixAffinityRouter | None = None,
        start_polling: bool | None = None,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.config = config
        self.lanes = lanes
        self._owns_router_polling = False
        if router is not None:
            self.router = router
        else:
            b_urls = (
                list(config.upstream_backends)
                if config.upstream_backends
                else [f"http://{config.upstream_host}:{config.upstream_port}"]
            )
            eff_poll_key = (config.upstream_api_key or config.api_key or "").strip()
            self.router = PrefixAffinityRouter(
                parse_backend_urls(b_urls),
                api_key=eff_poll_key,
                poll_interval_s=config.poll_interval_s,
                telemetry_max_age_s=config.telemetry_max_age_s,
                uma_floor_mib=config.uma_floor_mib,
                enable_v071_lpm=is_v071_prefix_router_enabled(config.enable_prefix_router),
            )
        should_poll = config.poll_metrics if start_polling is None else bool(start_polling)
        if should_poll:
            self.router.start_threaded_polling(enforce_freshness=True)
            self._owns_router_polling = (router is None) or (start_polling is True)

    def server_close(self) -> None:
        if self._owns_router_polling:
            with contextlib.suppress(Exception):
                self.router.stop_threaded_polling()
        super().server_close()


def _extract_session_and_affinity(
    headers: Mapping[str, str],
    parsed: Mapping[str, Any] | None,
) -> tuple[str, str]:
    lower = {str(k).lower(): str(v).strip() for k, v in headers.items() if v is not None}
    sess = lower.get("x-session-id") or lower.get("x-request-session") or ""
    aff = lower.get("x-affinity-key") or ""
    if isinstance(parsed, Mapping):
        if not sess:
            meta = parsed.get("metadata")
            meta_s = str(meta.get("session_id") or "").strip() if isinstance(meta, Mapping) else ""
            sess = (
                str(parsed.get("session") or "").strip()
                or meta_s
                or str(parsed.get("user") or "").strip()
            )
    return sess, aff


class GatewayHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("GATEWAY_QUIET", "0") == "1":
            return
        super().log_message(fmt, *args)

    def send_json(
        self,
        status: int,
        payload: Mapping[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def send_error_body(
        self,
        status: int,
        message: str,
        *,
        err_type: str = "gateway_error",
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_json(
            status,
            {"error": {"message": message, "type": err_type, "code": status}},
            extra_headers=extra_headers,
        )

    def _check_bearer_auth(self) -> bool:
        expected = self.server.config.api_key  # type: ignore[attr-defined]
        if not expected:
            return True
        auth = (self.headers.get("Authorization") or "").strip()
        if not auth.lower().startswith("bearer "):
            return False
        token = auth[7:].strip()
        return bool(token) and hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8"))

    def _downstream_connected(self) -> bool:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return True
            peek = self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            return len(peek) > 0
        except BlockingIOError:
            return True
        except OSError:
            return False

    def _send_model_list_with_aliases(self, raw_body: bytes) -> None:
        cfg: GatewayConfig = self.server.config  # type: ignore[attr-defined]
        try:
            doc = json.loads(raw_body)
            items = doc.get("data")
            if isinstance(items, list):
                existing = {
                    m.get("id") for m in items if isinstance(m, dict) and isinstance(m.get("id"), str)
                }
                template = items[0] if (items and isinstance(items[0], dict)) else {"object": "model"}
                for alias_name in cfg.aliases:
                    if alias_name not in existing:
                        cloned = dict(template)
                        cloned["id"] = alias_name
                        cloned.setdefault("object", "model")
                        items.append(cloned)
                raw_body = json.dumps(doc, ensure_ascii=False).encode("utf-8")
        except (ValueError, UnicodeError, TypeError):
            pass
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw_body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw_body)
        self.wfile.flush()

    def forward(self) -> None:
        cfg: GatewayConfig = self.server.config  # type: ignore[attr-defined]
        lanes: SplitLaneController = self.server.lanes  # type: ignore[attr-defined]
        router: PrefixAffinityRouter = self.server.router  # type: ignore[attr-defined]
        route = self.path.split("?", 1)[0]

        if self.command == "GET" and route in ("/health", "/gateway/health"):
            self.send_json(
                200,
                {
                    "status": "ok",
                    "version": GATEWAY_VERSION,
                    "upstream": f"{cfg.upstream_host}:{cfg.upstream_port}",
                    "backends": [b.as_dict() for b in router.backends],
                    "prefix_router_enabled": router.enable_v071_lpm,
                    "forward_priority": cfg.forward_priority,
                    "lanes": lanes.snapshot(),
                },
            )
            return

        if not self._check_bearer_auth():
            self.send_error_body(
                401,
                "Invalid or missing Bearer token",
                err_type="authentication_error",
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return

        if self.headers.get("Transfer-Encoding"):
            self.send_error_body(400, "Use Content-Length", err_type="invalid_request_error")
            return

        raw_len = self.headers.get("Content-Length")
        length = 0
        if raw_len is not None:
            try:
                length = int(raw_len.strip())
            except ValueError:
                self.send_error_body(400, "Invalid Content-Length", err_type="invalid_request_error")
                return
            if length < 0 or length > cfg.max_body_bytes:
                self.send_error_body(413, "Request body exceeds gateway limit", err_type="invalid_request_error")
                return

        body = self.rfile.read(length) if length > 0 else None
        parsed: dict[str, Any] | None = None
        prio = PRIORITY_INTERACTIVE
        lane = "foreground"
        prefix_router_on = router.enable_v071_lpm

        if body and self.command == "POST" and route in (
            "/v1/chat/completions",
            "/v1/completions",
            "/tokenize",
            "/v1/kv/prewarm",
        ):
            body, parsed, prio, lane = normalize_chat_request(
                body,
                cfg.aliases,
                headers=self.headers,
                route=route,
                forward_priority=cfg.forward_priority,
                canonicalize_prefix_tools=prefix_router_on,
            )
            try:
                import structured_compat as _sc  # type: ignore[import-not-found]
            except ImportError:
                _sc = None
            if _sc is not None and isinstance(parsed, dict):
                if route == "/tokenize" and hasattr(_sc, "tokenization"):
                    try:
                        parsed = _sc.tokenization(parsed)
                        body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
                    except (ValueError, TypeError, RecursionError) as exc:
                        self.send_error_body(400, str(exc), err_type="invalid_request_error")
                        return
                elif route == "/v1/chat/completions" and hasattr(_sc, "handle"):
                    saved_prio = parsed.get("priority")
                    if _sc.handle(self, parsed):
                        return
                    if cfg.forward_priority and saved_prio is not None:
                        parsed["priority"] = int(saved_prio)
                    body = json.dumps(parsed, ensure_ascii=False, separators=(",", ":")).encode(
                        "utf-8"
                    )
        else:
            prio, lane = classify_request_priority(None, headers=self.headers, route=route)

        is_generation = self.command == "POST" and route in (
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/kv/prewarm",
        )
        hold_until_eof = lane in ("compact", "prewarm")

        lane_held = False
        if is_generation:
            if not lanes.acquire(lane):
                self.send_error_body(
                    429,
                    f"Gateway {lane} lane saturated; retry shortly",
                    err_type="rate_limit_error",
                    extra_headers={"Retry-After": "5"},
                )
                return
            lane_held = True

        # P1-13 invariant (#538): enter `try/finally` IMMEDIATELY on lane acquisition so no
        # failure in prefix extraction, socket tuning, or backend selection can leak a permit!
        try:
            # P2 explicit rollback (#538): run LPM selection ONLY when `prefix_router_on` is True!
            # When `SPARK_V071_PREFIX_ROUTER=0`, multi-backend pools use legacy v0.6.2 Rendezvous
            # (`extract_prefix_keys` + `router.select_backend`) and single-backend uses direct routing.
            plan: ChainedPrefixPlan | None = (
                extract_chained_prefix_checkpoints(self.headers, parsed)
                if prefix_router_on
                else None
            )
            legacy_pkey = ""
            legacy_ckeys: list[str] = []
            if not prefix_router_on and len(router.backends) > 1:
                legacy_pkey, legacy_ckeys = extract_prefix_keys(dict(self.headers), parsed)
            eff_prefix_key = (
                plan.primary_key_hex12 if plan is not None else legacy_pkey
            )
            sess_id, aff_key = _extract_session_and_affinity(self.headers, parsed)

            with contextlib.suppress(OSError):
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            tried_backends: set[str] = set()
            max_attempts = min(3, max(1, len(router.backends)))
            started = False
            last_unavail_msg = "Model backend unavailable"

            for attempt in range(max_attempts):
                try:
                    if plan is not None:
                        backend, route_mode, est_uncached, _ = router.select_backend_lpm(
                            plan,
                            priority=prio,
                            exclude_ids=tried_backends if attempt > 0 else None,
                        )
                        if attempt > 0:
                            route_mode = "fallback"
                    elif len(router.backends) > 1:
                        backend, route_mode = router.select_backend(
                            legacy_pkey,
                            legacy_ckeys,
                            exclude_ids=tried_backends if attempt > 0 else None,
                        )
                        if attempt > 0:
                            route_mode = "fallback"
                        est_uncached = 0
                    else:
                        backend = router.backends[0]
                        router.ensure_backend_eligible(backend)
                        route_mode = "direct"
                        est_uncached = 0
                except NoEligibleBackendError as exc:
                    last_unavail_msg = str(exc)
                    break

                tried_backends.add(backend.backend_id)

                # P1-13 invariant (#538): acquire reservation & construct HTTPConnection INSIDE
                # `try/finally` so connection construction failures NEVER leak a reservation!
                reservation = None
                upstream: http.client.HTTPConnection | None = None
                try:
                    reservation = router.reserve_route(
                        backend, est_uncached if is_generation else 0, priority=prio
                    )
                    upstream = http.client.HTTPConnection(
                        backend.host,
                        backend.port,
                        timeout=cfg.upstream_timeout,
                    )
                    drop_hdrs = HOP_HEADERS | {"host"}
                    if not cfg.preserve_upstream_auth:
                        drop_hdrs = drop_hdrs | {"authorization"}
                    fwd_headers = {
                        k: v for k, v in self.headers.items() if k.lower() not in drop_hdrs
                    }
                    if cfg.upstream_api_key:
                        fwd_headers["Authorization"] = f"Bearer {cfg.upstream_api_key}"
                    if body is not None:
                        fwd_headers["Content-Length"] = str(len(body))
                    if sess_id and not any(k.lower() == "x-session-id" for k in fwd_headers):
                        fwd_headers["X-Session-Id"] = sess_id
                    if aff_key and not any(k.lower() == "x-affinity-key" for k in fwd_headers):
                        fwd_headers["X-Affinity-Key"] = aff_key
                    if eff_prefix_key:
                        fwd_headers["X-Spark-Prefix-Key"] = eff_prefix_key
                    if is_generation:
                        fwd_headers["X-Vllm-Priority"] = str(prio)
                        fwd_headers["X-Gateway-Lane"] = lane

                    fwd_path = f"{backend.base_path}{self.path}" if backend.base_path else self.path
                    upstream.request(self.command, fwd_path, body, fwd_headers)
                    if getattr(upstream, "sock", None) is not None:
                        with contextlib.suppress(OSError):
                            upstream.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    response = upstream.getresponse()

                    # Stateless per-request overflow on upstream 502/503/504 before headers sent
                    if response.status in (502, 503, 504) and attempt + 1 < max_attempts:
                        _ = response.read(4096)
                        backend.healthy = False
                        backend.errors += 1
                        continue

                    if lane_held and not hold_until_eof:
                        lanes.release(lane)
                        lane_held = False

                    if (
                        self.command == "GET"
                        and route == "/v1/models"
                        and response.status == 200
                        and cfg.aliases
                    ):
                        self._send_model_list_with_aliases(response.read())
                        started = True
                        return

                    expected_cl: int | None = None
                    cl_resp_hdr = response.getheader("Content-Length")
                    if cl_resp_hdr is not None and cl_resp_hdr.strip().isdigit():
                        expected_cl = int(cl_resp_hdr.strip())

                    self.send_response(response.status)
                    for hk, hv in response.getheaders():
                        if hk.lower() not in HOP_HEADERS:
                            self.send_header(hk, hv)
                    self.send_header("X-Gateway-Lane", lane)
                    self.send_header("X-Vllm-Priority", str(prio))
                    self.send_header("X-Spark-Backend", backend.backend_id)
                    self.send_header("X-Spark-Route-Mode", route_mode)
                    if eff_prefix_key:
                        self.send_header("X-Spark-Prefix-Key", eff_prefix_key)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.flush()
                    started = True

                    read_once = (
                        getattr(response, "read1", None)
                        or getattr(getattr(response, "fp", None), "read1", None)
                        or response.read
                    )
                    stream_completed = True
                    forwarded_bytes = 0
                    while True:
                        chunk = read_once(64 * 1024)
                        if not chunk:
                            break
                        forwarded_bytes += len(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        if not self._downstream_connected():
                            stream_completed = False
                            break

                    # P1-12 completeness check (#538): verify non-truncated framing & 2xx status
                    if expected_cl is not None and forwarded_bytes != expected_cl:
                        stream_completed = False
                    if getattr(response, "chunked", False) and getattr(response, "length", None) not in (None, 0):
                        stream_completed = False

                    if is_generation and 200 <= response.status < 300 and stream_completed:
                        if plan is not None:
                            router.record_warm_plan(plan, backend)
                        elif legacy_pkey:
                            router.record_warm_prefix(legacy_pkey, backend.backend_id)
                    return
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    OSError,
                    ValueError,
                    http.client.HTTPException,
                ) as exc:
                    backend.errors += 1
                    if started:
                        return
                    backend.healthy = False
                    backend.last_error = str(exc)
                    last_unavail_msg = str(exc)
                    if attempt + 1 < max_attempts:
                        continue
                    with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                        self.send_error_body(
                            503, "Model backend unavailable", err_type="service_unavailable"
                        )
                    return
                finally:
                    if reservation is not None:
                        reservation.release_once()
                    if upstream is not None:
                        with contextlib.suppress(Exception):
                            upstream.close()

            if not started:
                with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                    self.send_error_body(503, last_unavail_msg, err_type="service_unavailable")
        finally:
            if lane_held:
                lanes.release(lane)

    do_GET = forward
    do_POST = forward
    do_DELETE = forward


def build_config_from_env(*, allow_empty_key: bool = False) -> GatewayConfig:
    runtime_root = pathlib.Path(
        os.environ.get("RUNTIME", str(pathlib.Path.home() / ".cache" / "deepseek-v41-1214"))
    )
    inline_key = os.environ.get("GATEWAY_API_KEY", "").strip()
    if inline_key:
        key = inline_key
    else:
        key_file = pathlib.Path(
            os.environ.get("GATEWAY_KEY_FILE", str(runtime_root / "api-key"))
        )
        key = key_file.read_text(encoding="utf-8").strip() if key_file.is_file() else ""
    if not key and not allow_empty_key:
        raise ValueError(
            "Missing gateway API key: set GATEWAY_API_KEY or GATEWAY_KEY_FILE (or pass --allow-unauthenticated)"
        )

    listen_raw = os.environ.get("GATEWAY_LISTEN", "0.0.0.0")
    listen_hosts = [h.strip() for h in listen_raw.split(",") if h.strip()] or ["0.0.0.0"]
    port = _env_int(("GATEWAY_PORT",), 8089)
    upstream_host = os.environ.get("UPSTREAM_HOST", "127.0.0.1").strip() or "127.0.0.1"
    upstream_port = _env_int(("UPSTREAM_PORT",), 8001)
    backends_raw = os.environ.get("UPSTREAM_BACKENDS", "").strip()
    backend_list = [u.strip() for u in backends_raw.split(",") if u.strip()]

    if not backend_list and upstream_port == port and upstream_host in (
        {"127.0.0.1", "localhost", "0.0.0.0"} | set(listen_hosts)
    ):
        raise ValueError(
            f"UPSTREAM_PORT ({upstream_port}) must not point back to GATEWAY_PORT ({port})"
        )

    aliases = model_aliases(
        os.environ.get("GATEWAY_MODEL_ALIAS"),
        os.environ.get("GATEWAY_UPSTREAM_MODEL", "DeepSeek-V4.1-Flash-1214"),
    )
    return GatewayConfig(
        api_key=key,
        listen_hosts=listen_hosts,
        port=port,
        upstream_host=upstream_host,
        upstream_port=upstream_port,
        upstream_backends=backend_list,
        upstream_api_key=os.environ.get("UPSTREAM_API_KEY", "").strip(),
        preserve_upstream_auth=_env_bool("GATEWAY_PRESERVE_UPSTREAM_AUTH", True),
        upstream_timeout=_env_float(("UPSTREAM_TIMEOUT",), 900.0),
        aliases=aliases,
        forward_priority=_env_bool("GATEWAY_FORWARD_PRIORITY", True),
        foreground_limit=_env_int(("GATEWAY_FOREGROUND_SEM", "GATEWAY_FOREGROUND_CONCURRENCY"), 12),
        control_limit=_env_int(("GATEWAY_CONTROL_SEM", "GATEWAY_CONTROL_CONCURRENCY"), 4),
        prewarm_limit=_env_int(("GATEWAY_PREWARM_SEM", "GATEWAY_PREWARM_CONCURRENCY"), 2),
        compact_limit=_env_int(("GATEWAY_COMPACT_SEM", "GATEWAY_COMPACT_CONCURRENCY"), 1),
        control_timeout_s=_env_float(("GATEWAY_CONTROL_WAIT_TIMEOUT_S",), 30.0),
        foreground_timeout_s=_env_float(("GATEWAY_FOREGROUND_WAIT_TIMEOUT_S",), 60.0),
        prewarm_timeout_s=_env_float(("GATEWAY_PREWARM_WAIT_TIMEOUT_S",), 10.0),
        compact_timeout_s=_env_float(("GATEWAY_COMPACT_WAIT_TIMEOUT_S",), 15.0),
        poll_metrics=_env_bool("GATEWAY_POLL_METRICS", True),
        poll_interval_s=_env_float(("GATEWAY_POLL_INTERVAL_S",), 2.0),
        telemetry_max_age_s=_env_float(("GATEWAY_TELEMETRY_MAX_AGE_S",), 15.0),
        uma_floor_mib=_env_float(("GATEWAY_UMA_FLOOR_MIB",), DEFAULT_UMA_FLOOR_MIB),
    )


def run_offline_self_test() -> int:
    """Loopback self-test proving heuristic removal, explicit 4-lane priority, LPM affinity & SSE."""
    prev_quiet = os.environ.get("GATEWAY_QUIET")
    os.environ["GATEWAY_QUIET"] = "1"
    try:
        return _run_offline_self_test_impl()
    finally:
        if prev_quiet is None:
            os.environ.pop("GATEWAY_QUIET", None)
        else:
            os.environ["GATEWAY_QUIET"] = prev_quiet


def _run_offline_self_test_impl() -> int:
    # 1. MANDATORY #521 KV1 check: Short non-thinking request WITHOUT explicit priority
    #    MUST NOT be heuristically promoted to -10 control (stays 0 foreground)!
    p_short, l_short = classify_request_priority(
        {
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "pick route"}],
            "thinking": {"type": "disabled"},
            "max_tokens": 32,
        }
    )
    assert (p_short, l_short) == (0, "foreground"), (
        f"Short-request heuristic MUST be removed in v0.7.1, got {(p_short, l_short)}"
    )

    # Workload-specific legacy names (e.g. task.skill_pick) without integer/canonical lane stay 0 foreground
    p_legacy_wl, l_legacy_wl = classify_request_priority(
        {"metadata": {"task": "task.skill_pick"}, "messages": [{"role": "user", "content": "x"}]}
    )
    assert (p_legacy_wl, l_legacy_wl) == (0, "foreground"), (p_legacy_wl, l_legacy_wl)

    # Explicit header / integer / canonical lane tokens map cleanly to -10 / 0 / +5 / +10
    assert classify_request_priority({"priority": -10}) == (-10, "control")
    assert classify_request_priority({"metadata": {"lane": "control"}}) == (-10, "control")
    assert classify_request_priority({}, headers={"X-VLLM-Priority": "-10"}) == (-10, "control")
    assert classify_request_priority({"priority": "compact"}) == (10, "compact")
    assert classify_request_priority({}, route="/v1/kv/prewarm") == (5, "prewarm")

    # P0-9 & P1-12 invariant (#538 / #546): forwarded model input MUST preserve exact tool order
    # `[z_tool, a_tool]` AND routing checkpoints MUST be order-preserving (different tool orders
    # produce different encoded prompts and MUST NOT share false prefix-cache credit!).
    t_a = {
        "model": "deepseek-flash",
        "tools": [
            {"type": "function", "function": {"name": "z_tool", "parameters": {"b": 1, "a": 2}}},
            {"type": "function", "function": {"name": "a_tool", "parameters": {"y": 1, "x": 2}}},
        ],
        "messages": [{"role": "system", "content": "S" * 1200}],
    }
    t_b = {
        "model": "deepseek-flash",
        "tools": [
            {"type": "function", "function": {"parameters": {"x": 2, "y": 1}, "name": "a_tool"}},
            {"type": "function", "function": {"parameters": {"a": 2, "b": 1}, "name": "z_tool"}},
        ],
        "messages": [{"role": "system", "content": "S" * 1200}],
    }
    b_a, d_a, _, _ = normalize_chat_request(
        json.dumps(t_a).encode("utf-8"), canonicalize_prefix_tools=True
    )
    assert d_a is not None
    assert [t["function"]["name"] for t in d_a["tools"]] == ["z_tool", "a_tool"], (
        "normalize_chat_request must preserve caller tool order [z_tool, a_tool] verbatim!"
    )
    assert list(d_a["tools"][0]["function"]["parameters"].keys()) == ["b", "a"], (
        "normalize_chat_request must preserve caller schema key order verbatim!"
    )
    assert extract_chained_prefix_checkpoints({}, t_a).checkpoints != extract_chained_prefix_checkpoints({}, t_b).checkpoints

    # 2. Live multi-set loopback HTTP test: 4-lane isolation, Authorization preservation,
    #    stateless per-request overflow on 503 + immediate recovery, and zero-buffer SSE!
    compact_entered = threading.Event()
    release_compact = threading.Event()
    sse_event1_seen = threading.Event()
    fail_set0_once = [False]
    seen_headers_by_set: dict[str, list[dict[str, str]]] = {"set0": [], "set1": []}
    seen_lock = threading.Lock()

    def _make_upstream(set_tag: str) -> http.server.ThreadingHTTPServer:
        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/metrics":
                    if self.headers.get("Authorization") != "Bearer gw-v071-secret":
                        self.send_response(401)
                        self.end_headers()
                        return
                    raw_m = (
                        b"vllm:num_requests_running 0\n"
                        b"vllm:num_requests_waiting 0\n"
                        b"vllm:kv_cache_usage_perc 0.15\n"
                        b'spark:mem_available_mib{node="head"} 3850\n'
                        b'spark:mem_available_mib{node="worker"} 3800\n'
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(raw_m)))
                    self.end_headers()
                    self.wfile.write(raw_m)
                    return
                if self.path == "/v1/models":
                    raw = json.dumps(
                        {"object": "list", "data": [{"id": "DeepSeek-V4.1-Flash-1214", "object": "model"}]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                doc = json.loads(self.rfile.read(n)) if n > 0 else {}
                with seen_lock:
                    seen_headers_by_set[set_tag].append(
                        {
                            "auth": self.headers.get("Authorization", ""),
                            "session": self.headers.get("X-Session-Id", ""),
                            "prefix_key": self.headers.get("X-Spark-Prefix-Key", ""),
                            "prio": str(doc.get("priority")),
                        }
                    )
                if set_tag == "set0" and fail_set0_once[0]:
                    fail_set0_once[0] = False
                    self.send_response(503)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{}")
                    return
                if doc.get("stream") is True:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    ev1 = b'data: {"choices":[{"delta":{"content":"FIRST"}}]}\n\n'
                    self.wfile.write(f"{len(ev1):X}\r\n".encode("ascii") + ev1 + b"\r\n")
                    self.wfile.flush()
                    got = sse_event1_seen.wait(timeout=2.5)
                    ev2 = b"data: [DONE]\n\n" if got else b'data: {"error":"BUFFERED"}\n\n'
                    self.wfile.write(f"{len(ev2):X}\r\n".encode("ascii") + ev2 + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                    return
                if doc.get("priority") == 10:
                    compact_entered.set()
                    release_compact.wait(timeout=5.0)
                resp = json.dumps(
                    {
                        "id": f"cmpl-{set_tag}",
                        "set": set_tag,
                        "priority_echo": doc.get("priority"),
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    up0 = _make_upstream("set0")
    up1 = _make_upstream("set1")
    cfg = GatewayConfig(
        api_key="gw-v071-secret",
        listen_hosts=["127.0.0.1"],
        port=0,
        upstream_backends=[
            f"http://127.0.0.1:{up0.server_address[1]}",
            f"http://127.0.0.1:{up1.server_address[1]}",
        ],
        enable_prefix_router=True,
        aliases={"deepseek-flash": "DeepSeek-V4.1-Flash-1214"},
        compact_limit=1,
        compact_timeout_s=0.12,
    )
    lanes = SplitLaneController(compact_limit=1, compact_timeout_s=0.12)
    gw_srv = GatewayServer(("127.0.0.1", 0), GatewayHandler, config=cfg, lanes=lanes)
    gw_port = gw_srv.server_address[1]
    threading.Thread(target=gw_srv.serve_forever, daemon=True).start()

    def _call(
        method: str,
        path: str,
        body_obj: dict[str, Any] | None = None,
        *,
        token: str = "gw-v071-secret",
        extra_hdrs: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5.0)
        hdrs: dict[str, str] = dict(extra_hdrs or {})
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        raw = None
        if body_obj is not None:
            raw = json.dumps(body_obj).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
            hdrs["Content-Length"] = str(len(raw))
        conn.request(method, path, raw, hdrs)
        resp = conn.getresponse()
        data = resp.read()
        rh = {k.lower(): v for k, v in resp.getheaders()}
        st = resp.status
        conn.close()
        return st, json.loads(data), rh

    try:
        st_401, _, _ = _call("GET", "/v1/models", token="bad")
        assert st_401 == 401

        # Block compact lane -> 2nd compact gets 429 while explicit -10 control & 0 chat pass immediately
        t_c = threading.Thread(
            target=lambda: _call(
                "POST",
                "/v1/chat/completions",
                {"model": "deepseek-flash", "priority": 10, "messages": [{"role": "user", "content": "c1"}]},
            ),
            daemon=True,
        )
        t_c.start()
        assert compact_entered.wait(timeout=3.0)

        st_429, _, _ = _call(
            "POST",
            "/v1/chat/completions",
            {"model": "deepseek-flash", "priority": "compact", "messages": [{"role": "user", "content": "c2"}]},
        )
        assert st_429 == 429

        st_ctrl, doc_ctrl, rh_ctrl = _call(
            "POST",
            "/v1/chat/completions",
            {
                "model": "deepseek-flash",
                "session": "conv_alpha",
                "messages": [{"role": "system", "content": "SYS_" * 600}, {"role": "user", "content": "r"}],
            },
            extra_hdrs={"X-VLLM-Priority": "-10"},
        )
        assert st_ctrl == 200 and doc_ctrl["priority_echo"] == -10
        assert rh_ctrl["x-gateway-lane"] == "control"

        release_compact.set()
        t_c.join(timeout=3.0)

        # Verify Authorization & X-Session-Id propagated upstream AND reservations returned to 0
        all_seen = seen_headers_by_set["set0"] + seen_headers_by_set["set1"]
        assert any(h["auth"] == "Bearer gw-v071-secret" and h["session"] == "conv_alpha" for h in all_seen)
        assert all(b.inflight == 0 and b.pending_reserved_tokens == 0 for b in gw_srv.router.backends)

        # Stateless per-request overflow on transient 503 + next-turn local recovery
        fail_set0_once[0] = True
        st_ov, _, _ = _call(
            "POST",
            "/v1/chat/completions",
            {"model": "deepseek-flash", "session": "conv_alpha", "messages": [{"role": "user", "content": "turn2"}]},
        )
        assert st_ov == 200
        gw_srv.router.poll_all_backends_sync()
        assert all(b.healthy and b.mem_available_mib == 3800.0 for b in gw_srv.router.backends)
        assert all(b.inflight == 0 and b.pending_reserved_tokens == 0 for b in gw_srv.router.backends)

        # Immediate zero-buffer SSE streaming
        sse_conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=4.0)
        sse_raw = json.dumps(
            {"model": "deepseek-flash", "stream": True, "messages": [{"role": "user", "content": "s"}]}
        ).encode("utf-8")
        sse_conn.request(
            "POST",
            "/v1/chat/completions",
            sse_raw,
            {
                "Authorization": "Bearer gw-v071-secret",
                "Content-Type": "application/json",
                "Content-Length": str(len(sse_raw)),
            },
        )
        sse_resp = sse_conn.getresponse()
        assert sse_resp.status == 200
        c1 = sse_resp.read1(4096) if hasattr(sse_resp, "read1") else sse_resp.fp.readline()
        assert b"FIRST" in c1
        sse_event1_seen.set()
        rest = sse_resp.read()
        sse_conn.close()
        assert b"[DONE]" in rest and b"BUFFERED" not in rest
    finally:
        release_compact.set()
        gw_srv.shutdown()
        gw_srv.server_close()
        up0.shutdown()
        up0.server_close()
        up1.shutdown()
        up1.server_close()

    print("api_gateway_v071.py --offline-self-test: PASSED")
    return 0


def dispatch_servers_shutdown_async(
    servers: list[GatewayServer],
    router: PrefixAffinityRouter | None = None,
) -> threading.Thread:
    """Shut down ``GatewayServer`` instances from a helper thread so main-thread signal handlers NEVER deadlock (#538 P1-13)."""

    def _worker() -> None:
        if router is not None:
            with contextlib.suppress(Exception):
                router.stop_threaded_polling()
        for srv in servers:
            with contextlib.suppress(Exception):
                srv.shutdown()
            with contextlib.suppress(Exception):
                srv.server_close()

    th = threading.Thread(target=_worker, name="gateway-async-shutdown", daemon=True)
    th.start()
    return th


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="v0.7.1 Prompt-Agnostic 4-Lane Priority + Prefix-Aware API Gateway"
    )
    parser.add_argument(
        "--offline-self-test",
        action="store_true",
        help="Run pure-stdlib loopback unit & concurrency self-tests and exit",
    )
    parser.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Allow running without GATEWAY_API_KEY / GATEWAY_KEY_FILE (local dev only)",
    )
    args = parser.parse_args(argv)
    if args.offline_self_test:
        return run_offline_self_test()

    os.environ.setdefault("GATEWAY_QUIET", "0")
    cfg = build_config_from_env(allow_empty_key=args.allow_unauthenticated)
    lanes = SplitLaneController(
        foreground_limit=cfg.foreground_limit,
        control_limit=cfg.control_limit,
        prewarm_limit=cfg.prewarm_limit,
        compact_limit=cfg.compact_limit,
        control_timeout_s=cfg.control_timeout_s,
        foreground_timeout_s=cfg.foreground_timeout_s,
        prewarm_timeout_s=cfg.prewarm_timeout_s,
        compact_timeout_s=cfg.compact_timeout_s,
    )
    servers: list[GatewayServer] = []
    stop_event = threading.Event()

    b_urls = (
        list(cfg.upstream_backends)
        if cfg.upstream_backends
        else [f"http://{cfg.upstream_host}:{cfg.upstream_port}"]
    )
    eff_poll_key = (cfg.upstream_api_key or cfg.api_key or "").strip()
    shared_router = PrefixAffinityRouter(
        parse_backend_urls(b_urls),
        api_key=eff_poll_key,
        poll_interval_s=cfg.poll_interval_s,
        telemetry_max_age_s=cfg.telemetry_max_age_s,
        uma_floor_mib=cfg.uma_floor_mib,
        enable_v071_lpm=is_v071_prefix_router_enabled(cfg.enable_prefix_router),
    )
    if cfg.poll_metrics:
        shared_router.start_threaded_polling(enforce_freshness=True)

    def _stop(*_: Any) -> None:
        stop_event.set()
        dispatch_servers_shutdown_async(servers, shared_router)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    for host in cfg.listen_hosts:
        srv = GatewayServer(
            (host, cfg.port),
            GatewayHandler,
            config=cfg,
            lanes=lanes,
            router=shared_router,
            start_polling=False,
        )
        servers.append(srv)

    srv_threads: list[threading.Thread] = []
    for srv in servers:
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        srv_threads.append(th)

    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=0.5)
    finally:
        shutdown_th = dispatch_servers_shutdown_async(servers, shared_router)
        shutdown_th.join(timeout=3.0)
        for th in srv_threads:
            th.join(timeout=1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
