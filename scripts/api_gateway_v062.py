#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Drop-in v0.6.2 Bearer-authenticated streaming API gateway for DeepSeek-V4.1-Flash-1214.

Upgrades legacy single-semaphore site gateways with:
  1. **Split Bounded Lane Semaphores** (eliminates head-of-line deadlock where 4
     non-streaming background ``compact`` / JSON calls hold all handshake slots
     for 30-90s and starve ``router`` + interactive ``chat``):
       - ``CONTROL_SEM``    (default ``4``):  ``priority < 0`` (``-10`` router / title / short control)
       - ``FOREGROUND_SEM`` (default ``12``): ``priority == 0`` (interactive chat / coding / tools)
       - ``PREWARM_SEM``    (default ``2``):  ``0 < priority < 10`` (``+5`` ``/v1/kv/prewarm``)
       - ``COMPACT_SEM``    (default ``1``):  ``priority >= 10`` (``+10`` background / compact / summary)
     Background ``COMPACT_SEM`` holds its single slot across the full background
     request lifecycle (returning HTTP ``429`` + ``Retry-After`` on bounded queue
     timeout) while ``CONTROL_SEM`` and ``FOREGROUND_SEM`` release after upstream
     response headers arrive so SSE token streams flow without blocking new handshakes.
  2. **Native vLLM Integer ``priority`` Mapping**:
     Instead of stripping ``priority``, translates named ``priority``, task
     purpose headers/metadata, and short non-thinking control requests
     (``< 2K`` estimated prompt tokens with ``thinking=disabled`` and
     ``max_tokens <= 256``) into vLLM integer ``priority``:
       - ``router`` / ``control`` / short non-thinking -> ``-10``
       - interactive ``chat``                          -> ``0``
       - ``prewarm``                                   -> ``+5``
       - ``background`` / ``compact``                  -> ``+10``
  3. **100% Pure Python Stdlib & Drop-In Compatible**:
     Preserves constant-time ``hmac.compare_digest`` Bearer authentication,
     hosted-API ``thinking`` / ``enable_thinking`` -> ``chat_template_kwargs.thinking``
     translation, ``GATEWAY_MODEL_ALIAS`` + ``/v1/models`` alias expansion,
     64 KiB streaming pass-through, ``GET /health`` JSON lane metrics, and
     ``--offline-self-test``.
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

_CONTROL_NAMES = frozenset(
    {
        "control",
        "hot",
        "hot_path",
        "hot-path",
        "high",
        "urgent",
        "critical",
        "realtime",
        "router",
        "task.router",
        "title",
        "task.title",
        "skill_pick",
        "task.skill_pick",
        "skill_suggestion",
        "task.skill_suggestion",
        "intent",
        "classify",
    }
)

_INTERACTIVE_NAMES = frozenset(
    {
        "interactive",
        "foreground",
        "normal",
        "default",
        "standard",
        "medium",
        "chat",
        "task.chat",
        "code",
        "agent",
        "tool",
    }
)

_PREWARM_NAMES = frozenset(
    {
        "prewarm",
        "kv_prewarm",
        "kv-prewarm",
        "warm",
        "prefetch",
    }
)

_BACKGROUND_NAMES = frozenset(
    {
        "background",
        "compact",
        "task.compact",
        "compaction",
        "summarize",
        "summary",
        "memory_extract",
        "task.memory_extract",
        "low",
        "batch",
        "bulk",
        "anchor",
        "idle",
        "offline",
    }
)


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
    """Build caller-facing model alias -> upstream model mapping."""
    upstream_clean = (upstream or "").strip()
    if not upstream_clean:
        return {}
    return {
        alias.strip(): upstream_clean
        for alias in (names or "").split(",")
        if alias.strip() and alias.strip() != upstream_clean
    }


def _estimate_prompt_tokens(data: Mapping[str, Any]) -> int:
    """Fast stdlib O(N) conservative token estimate (~3 UTF-8 chars/token for mixed EN/ZH/code)."""
    total_chars = 0
    messages = data.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content")
                if isinstance(content, str):
                    total_chars += len(content) + 12
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict):
                            txt = part.get("text")
                            if isinstance(txt, str):
                                total_chars += len(txt)
                            elif part.get("type") in ("image_url", "video_url"):
                                total_chars += 3000
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list) and tool_calls:
                    total_chars += len(json.dumps(tool_calls, ensure_ascii=False))
    elif isinstance(data.get("prompt"), str):
        total_chars += len(data["prompt"])

    tools = data.get("tools")
    if isinstance(tools, list) and tools:
        total_chars += len(json.dumps(tools, ensure_ascii=False))
    return max(1, total_chars // 3)


def _is_thinking_explicitly_disabled(data: Mapping[str, Any]) -> bool:
    ct_kwargs = data.get("chat_template_kwargs")
    if isinstance(ct_kwargs, dict):
        if ct_kwargs.get("thinking") is False or ct_kwargs.get("enable_thinking") is False:
            return True
        if ct_kwargs.get("thinking") is True or ct_kwargs.get("enable_thinking") is True:
            return False
    flag = data.get("thinking")
    if isinstance(flag, dict) and flag.get("type") == "disabled":
        return True
    if flag is False:
        return True
    if data.get("enable_thinking") is False:
        return True
    return False


def _lane_for_int_priority(prio: int) -> str:
    if prio < 0:
        return "control"
    if prio == 0:
        return "foreground"
    if prio < 10:
        return "prewarm"
    return "compact"


def _parse_priority_token(raw: Any) -> int | None:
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
    if token in _CONTROL_NAMES or token.endswith((".router", ".title", ".skill_pick", ".skill_suggestion")):
        return PRIORITY_CONTROL
    if token in _PREWARM_NAMES:
        return PRIORITY_PREWARM
    if token in _BACKGROUND_NAMES or token.endswith((".compact", ".memory_extract", ".summarize")):
        return PRIORITY_BACKGROUND
    if token in _INTERACTIVE_NAMES:
        return PRIORITY_INTERACTIVE
    return None


def classify_request_priority(
    data: Mapping[str, Any] | None,
    headers: Mapping[str, str] | None = None,
    route: str = "/v1/chat/completions",
    *,
    short_control_max_tokens: int = 2000,
    short_control_max_output: int = 256,
) -> tuple[int, str]:
    """Map request headers, body ``priority``/metadata, or short-control shape to ``(priority, lane)``."""
    clean_route = (route or "").split("?", 1)[0]
    if clean_route == "/v1/kv/prewarm":
        return PRIORITY_PREWARM, "prewarm"

    lower_hdrs: dict[str, str] = {}
    if headers:
        lower_hdrs = {str(k).lower(): str(v).strip() for k, v in headers.items()}

    # 1. Explicit header overrides
    for hdr_key in ("x-vllm-priority", "x-priority", "x-task-purpose", "x-request-purpose"):
        if hdr_key in lower_hdrs:
            mapped = _parse_priority_token(lower_hdrs[hdr_key])
            if mapped is not None:
                return mapped, _lane_for_int_priority(mapped)

    if isinstance(data, Mapping):
        # 2. Explicit body `priority` (int or named string)
        if "priority" in data:
            mapped = _parse_priority_token(data.get("priority"))
            if mapped is not None:
                return mapped, _lane_for_int_priority(mapped)

        # 3. Task purpose in metadata / user / top-level helper fields
        meta = data.get("metadata")
        candidates: list[Any] = [
            data.get("purpose"),
            data.get("task"),
        ]
        if isinstance(meta, Mapping):
            candidates.extend(
                [
                    meta.get("priority"),
                    meta.get("purpose"),
                    meta.get("task"),
                    meta.get("task_type"),
                    meta.get("lane"),
                ]
            )
        for cand in candidates:
            mapped = _parse_priority_token(cand)
            if mapped is not None:
                return mapped, _lane_for_int_priority(mapped)

        # 4. Short non-thinking control request heuristic (<2K prompt, thinking=disabled, small output cap)
        if clean_route in ("/v1/chat/completions", "/v1/completions"):
            if _is_thinking_explicitly_disabled(data):
                max_out_raw = (
                    data.get("max_completion_tokens")
                    if data.get("max_completion_tokens") is not None
                    else data.get("max_tokens")
                )
                max_out = (
                    int(max_out_raw)
                    if isinstance(max_out_raw, int) and not isinstance(max_out_raw, bool)
                    else 999999
                )
                if (
                    0 < max_out <= int(short_control_max_output)
                    and _estimate_prompt_tokens(data) < int(short_control_max_tokens)
                ):
                    return PRIORITY_CONTROL, "control"

    return PRIORITY_INTERACTIVE, "foreground"


def normalize_chat_request(
    body: bytes,
    aliases: Mapping[str, str] | None = None,
    *,
    headers: Mapping[str, str] | None = None,
    route: str = "/v1/chat/completions",
    forward_priority: bool = True,
    short_control_max_tokens: int = 2000,
    short_control_max_output: int = 256,
) -> tuple[bytes, dict[str, Any] | None, int, str]:
    """Normalize model alias, hosted thinking flags, and integer vLLM ``priority``."""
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

    # Translate hosted DeepSeek `{"thinking":{"type":"disabled"}}` or `enable_thinking`
    # into `chat_template_kwargs.thinking` when not already specified, and strip top-level
    # hosted-only `thinking` / `enable_thinking` keys if desired? Note: vLLM accepts or
    # ignores extra body fields according to endpoint config; preserve existing behavior
    # while ensuring `thinking` dict doesn't break strict schemas if translated.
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

    prio, lane = classify_request_priority(
        data,
        headers=headers,
        route=route,
        short_control_max_tokens=short_control_max_tokens,
        short_control_max_output=short_control_max_output,
    )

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


def clean_route_supports_priority(route: str) -> bool:
    clean = (route or "").split("?", 1)[0]
    return clean in ("/v1/chat/completions", "/v1/completions")


def translate_thinking(body: bytes) -> bytes:
    """Backward-compatible helper translating hosted ``thinking`` flags."""
    return normalize_chat_request(body, forward_priority=False)[0]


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
    upstream_timeout: float = 900.0
    aliases: dict[str, str] = field(default_factory=dict)
    forward_priority: bool = True
    short_control_max_tokens: int = 2000
    short_control_max_output: int = 256
    foreground_limit: int = 12
    control_limit: int = 4
    prewarm_limit: int = 2
    compact_limit: int = 1
    control_timeout_s: float = 30.0
    foreground_timeout_s: float = 60.0
    prewarm_timeout_s: float = 10.0
    compact_timeout_s: float = 15.0
    max_body_bytes: int = 64 * 1024 * 1024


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
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.config = config
        self.lanes = lanes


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
        route = self.path.split("?", 1)[0]

        if self.command == "GET" and route in ("/health", "/gateway/health"):
            self.send_json(
                200,
                {
                    "status": "ok",
                    "version": "v0.6.2",
                    "upstream": f"{cfg.upstream_host}:{cfg.upstream_port}",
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
                short_control_max_tokens=cfg.short_control_max_tokens,
                short_control_max_output=cfg.short_control_max_output,
            )
            # Optional site `structured_compat` hook (re-applying integer priority afterward
            # so legacy structured_compat never strips vLLM priority!)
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

        upstream = http.client.HTTPConnection(
            cfg.upstream_host,
            cfg.upstream_port,
            timeout=cfg.upstream_timeout,
        )
        with contextlib.suppress(OSError):
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        started = False
        try:
            fwd_headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in (HOP_HEADERS | {"host", "authorization"})
            }
            if body is not None:
                fwd_headers["Content-Length"] = str(len(body))
            if is_generation:
                fwd_headers["X-Vllm-Priority"] = str(prio)
                fwd_headers["X-Gateway-Lane"] = lane

            upstream.request(self.command, self.path, body, fwd_headers)
            if getattr(upstream, "sock", None) is not None:
                with contextlib.suppress(OSError):
                    upstream.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            response = upstream.getresponse()

            # Release handshake semaphore for streaming foreground/control lanes as soon
            # as response headers arrive; hold compact/prewarm across full response EOF.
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

            self.send_response(response.status)
            for hk, hv in response.getheaders():
                if hk.lower() not in HOP_HEADERS:
                    self.send_header(hk, hv)
            self.send_header("X-Gateway-Lane", lane)
            self.send_header("X-Vllm-Priority", str(prio))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()
            started = True

            # P0-5 Fix: MUST use `read1(65536)` (single underlying buffered read), NEVER `read(65536)`!
            # `read(65536)` blocks on chunked SSE streams until 64 KiB accumulate or EOF, destroying TTFT!
            read_once = (
                getattr(response, "read1", None)
                or getattr(getattr(response, "fp", None), "read1", None)
                or response.read
            )
            while True:
                chunk = read_once(64 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
                if not self._downstream_connected():
                    break
        except (BrokenPipeError, ConnectionResetError):
            if not started:
                with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                    self.send_error_body(503, "Model backend unavailable", err_type="service_unavailable")
        except (OSError, http.client.HTTPException):
            if not started:
                with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                    self.send_error_body(503, "Model backend unavailable", err_type="service_unavailable")
        finally:
            if lane_held:
                lanes.release(lane)
            with contextlib.suppress(Exception):
                upstream.close()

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
    if upstream_port == port and upstream_host in (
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
        upstream_timeout=_env_float(("UPSTREAM_TIMEOUT",), 900.0),
        aliases=aliases,
        forward_priority=_env_bool("GATEWAY_FORWARD_PRIORITY", True),
        short_control_max_tokens=_env_int(("GATEWAY_SHORT_CONTROL_MAX_TOKENS",), 2000),
        short_control_max_output=_env_int(("GATEWAY_SHORT_CONTROL_MAX_OUTPUT",), 256),
        foreground_limit=_env_int(("GATEWAY_FOREGROUND_SEM", "GATEWAY_FOREGROUND_CONCURRENCY"), 12),
        control_limit=_env_int(("GATEWAY_CONTROL_SEM", "GATEWAY_CONTROL_CONCURRENCY"), 4),
        prewarm_limit=_env_int(("GATEWAY_PREWARM_SEM", "GATEWAY_PREWARM_CONCURRENCY"), 2),
        compact_limit=_env_int(("GATEWAY_COMPACT_SEM", "GATEWAY_COMPACT_CONCURRENCY"), 1),
        control_timeout_s=_env_float(("GATEWAY_CONTROL_WAIT_TIMEOUT_S",), 30.0),
        foreground_timeout_s=_env_float(("GATEWAY_FOREGROUND_WAIT_TIMEOUT_S",), 60.0),
        prewarm_timeout_s=_env_float(("GATEWAY_PREWARM_WAIT_TIMEOUT_S",), 10.0),
        compact_timeout_s=_env_float(("GATEWAY_COMPACT_WAIT_TIMEOUT_S",), 15.0),
    )


def run_offline_self_test() -> int:
    """Pure-stdlib loopback self-test verifying priority mapping, auth, aliases, & split-lane isolation."""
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
    # 1. Unit assertions on priority mapping & thinking normalization
    p_router, l_router = classify_request_priority(
        {
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "pick route"}],
            "thinking": {"type": "disabled"},
            "max_tokens": 64,
        }
    )
    assert (p_router, l_router) == (-10, "control"), (p_router, l_router)

    p_named, l_named = classify_request_priority(
        {"priority": "task.compact", "messages": [{"role": "user", "content": "summarize"}]}
    )
    assert (p_named, l_named) == (10, "compact"), (p_named, l_named)

    p_chat, l_chat = classify_request_priority(
        {"priority": "normal", "messages": [{"role": "user", "content": "hello"}]}
    )
    assert (p_chat, l_chat) == (0, "foreground"), (p_chat, l_chat)

    p_pw, l_pw = classify_request_priority({"messages": []}, route="/v1/kv/prewarm")
    assert (p_pw, l_pw) == (5, "prewarm"), (p_pw, l_pw)

    norm_bytes, norm_doc, norm_p, norm_l = normalize_chat_request(
        json.dumps(
            {
                "model": "deepseek-flash",
                "priority": "high",
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8"),
        aliases={"deepseek-flash": "DeepSeek-V4.1-Flash-1214"},
    )
    assert norm_doc is not None
    assert norm_doc["model"] == "DeepSeek-V4.1-Flash-1214"
    assert norm_doc["chat_template_kwargs"]["thinking"] is False
    assert norm_doc["priority"] == -10
    assert (norm_p, norm_l) == (-10, "control")
    assert json.loads(norm_bytes)["priority"] == -10

    # Verify self-loop port guard raises clean ValueError (P2 regression check)
    prev_env = {k: os.environ.get(k) for k in ("GATEWAY_API_KEY", "GATEWAY_PORT", "UPSTREAM_PORT", "UPSTREAM_HOST")}
    try:
        os.environ["GATEWAY_API_KEY"] = "k"
        os.environ["GATEWAY_PORT"] = "18089"
        os.environ["UPSTREAM_PORT"] = "18089"
        os.environ["UPSTREAM_HOST"] = "127.0.0.1"
        raised_ve = False
        try:
            build_config_from_env()
        except ValueError:
            raised_ve = True
        assert raised_ve, "Expected ValueError when UPSTREAM_PORT == GATEWAY_PORT"
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 2. Live loopback HTTP test: block COMPACT_SEM(1) with a slow non-streaming compact
    #    request, prove concurrent router (-10) & chat (0) succeed immediately, AND prove
    #    chunked SSE event 1 is delivered to the client BEFORE event 2 is even generated!
    compact_entered = threading.Event()
    release_compact = threading.Event()
    sse_event1_seen_by_client = threading.Event()
    seen_upstream: list[dict[str, Any]] = []
    seen_lock = threading.Lock()

    class MockUpstreamHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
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
                seen_upstream.append(
                    {
                        "path": self.path,
                        "priority": doc.get("priority"),
                        "model": doc.get("model"),
                        "hdr_prio": self.headers.get("X-Vllm-Priority"),
                    }
                )
            if doc.get("stream") is True:
                # Chunked SSE response: do NOT generate event 2 until client confirms receiving event 1!
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                ev1 = b'data: {"choices":[{"delta":{"content":"FIRST"}}]}\n\n'
                self.wfile.write(f"{len(ev1):X}\r\n".encode("ascii") + ev1 + b"\r\n")
                self.wfile.flush()
                got_ev1 = sse_event1_seen_by_client.wait(timeout=2.5)
                ev2 = (
                    b"data: [DONE]\n\n"
                    if got_ev1
                    else b'data: {"error":"BUFFERED_UNTIL_TIMEOUT"}\n\n'
                )
                self.wfile.write(f"{len(ev2):X}\r\n".encode("ascii") + ev2 + b"\r\n0\r\n\r\n")
                self.wfile.flush()
                return
            if doc.get("priority") == 10:
                compact_entered.set()
                release_compact.wait(timeout=5.0)
            resp = json.dumps(
                {
                    "id": "cmpl-test",
                    "model": doc.get("model", "DeepSeek-V4.1-Flash-1214"),
                    "priority_echo": doc.get("priority"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    upstream_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockUpstreamHandler)
    up_port = upstream_srv.server_address[1]
    threading.Thread(target=upstream_srv.serve_forever, daemon=True).start()

    cfg = GatewayConfig(
        api_key="test-gateway-secret",
        listen_hosts=["127.0.0.1"],
        port=0,
        upstream_host="127.0.0.1",
        upstream_port=up_port,
        aliases={"deepseek-flash": "DeepSeek-V4.1-Flash-1214"},
        foreground_limit=12,
        control_limit=4,
        prewarm_limit=2,
        compact_limit=1,
        compact_timeout_s=0.15,
    )
    lanes = SplitLaneController(
        foreground_limit=cfg.foreground_limit,
        control_limit=cfg.control_limit,
        prewarm_limit=cfg.prewarm_limit,
        compact_limit=cfg.compact_limit,
        compact_timeout_s=cfg.compact_timeout_s,
    )
    gw_srv = GatewayServer(("127.0.0.1", 0), GatewayHandler, config=cfg, lanes=lanes)
    gw_port = gw_srv.server_address[1]
    threading.Thread(target=gw_srv.serve_forever, daemon=True).start()

    def _call(method: str, path: str, body_obj: dict[str, Any] | None = None, token: str = "test-gateway-secret"):
        conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5.0)
        hdrs: dict[str, str] = {}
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
        status = resp.status
        conn.close()
        return status, json.loads(data)

    try:
        # Unauthorized rejected with 401
        st_unauth, _ = _call("GET", "/v1/models", token="wrong-token")
        assert st_unauth == 401, st_unauth

        # /v1/models injects alias
        st_models, doc_models = _call("GET", "/v1/models")
        assert st_models == 200
        model_ids = {m["id"] for m in doc_models["data"]}
        assert "deepseek-flash" in model_ids and "DeepSeek-V4.1-Flash-1214" in model_ids

        # Saturate COMPACT_SEM(1) in background thread
        compact_res: list[tuple[int, dict[str, Any]]] = []

        def _bg_compact() -> None:
            compact_res.append(
                _call(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "deepseek-flash",
                        "priority": "task.compact",
                        "messages": [{"role": "user", "content": "long compact"}],
                    },
                )
            )

        t_compact = threading.Thread(target=_bg_compact, daemon=True)
        t_compact.start()
        assert compact_entered.wait(timeout=3.0), "compact request did not reach upstream"

        # While COMPACT_SEM(1) is 100% blocked:
        # (a) 2nd compact sheds fast with HTTP 429
        st_c2, _ = _call(
            "POST",
            "/v1/chat/completions",
            {"model": "deepseek-flash", "priority": "compact", "messages": [{"role": "user", "content": "c2"}]},
        )
        assert st_c2 == 429, f"expected 429 on saturated compact lane, got {st_c2}"

        # (b) router (-10) and interactive chat (0) succeed IMMEDIATELY with 0 ms blocking!
        t0 = time.monotonic()
        st_router, doc_router = _call(
            "POST",
            "/v1/chat/completions",
            {
                "model": "deepseek-flash",
                "thinking": {"type": "disabled"},
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "route query"}],
            },
        )
        st_chat, doc_chat = _call(
            "POST",
            "/v1/chat/completions",
            {
                "model": "deepseek-flash",
                "messages": [{"role": "user", "content": "interactive coding chat"}],
            },
        )
        elapsed_fg = time.monotonic() - t0
        assert st_router == 200 and doc_router["priority_echo"] == -10, (st_router, doc_router)
        assert st_chat == 200 and doc_chat["priority_echo"] == 0, (st_chat, doc_chat)
        assert elapsed_fg < 1.5, f"foreground/control blocked behind compact: {elapsed_fg:.3f}s"

        release_compact.set()
        t_compact.join(timeout=3.0)
        assert compact_res and compact_res[0][0] == 200 and compact_res[0][1]["priority_echo"] == 10

        st_health, doc_health = _call("GET", "/health", token="")
        assert st_health == 200 and doc_health["lanes"]["compact"]["rejected_429"] == 1

        # (c) Streaming SSE test: prove event 1 arrives BEFORE upstream generates event 2!
        sse_conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=4.0)
        sse_body = json.dumps(
            {
                "model": "deepseek-flash",
                "stream": True,
                "messages": [{"role": "user", "content": "stream immediate"}],
            }
        ).encode("utf-8")
        sse_conn.request(
            "POST",
            "/v1/chat/completions",
            sse_body,
            {
                "Authorization": "Bearer test-gateway-secret",
                "Content-Type": "application/json",
                "Content-Length": str(len(sse_body)),
            },
        )
        sse_resp = sse_conn.getresponse()
        assert sse_resp.status == 200, sse_resp.status
        first_chunk = sse_resp.read1(4096) if hasattr(sse_resp, "read1") else sse_resp.fp.readline()
        assert b"FIRST" in first_chunk, f"Expected immediate first SSE event, got {first_chunk!r}"
        sse_event1_seen_by_client.set()
        rest = sse_resp.read()
        sse_conn.close()
        assert b"[DONE]" in rest and b"BUFFERED_UNTIL_TIMEOUT" not in rest, rest
    finally:
        release_compact.set()
        gw_srv.shutdown()
        gw_srv.server_close()
        upstream_srv.shutdown()
        upstream_srv.server_close()

    print("api_gateway_v062.py --offline-self-test: PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="v0.6.2 Split-Semaphore Priority API Gateway for DeepSeek-V4.1-Flash-1214"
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

    def _stop(*_: Any) -> None:
        for srv in servers:
            with contextlib.suppress(Exception):
                srv.shutdown()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    try:
        for host in cfg.listen_hosts:
            servers.append(
                GatewayServer((host, cfg.port), GatewayHandler, config=cfg, lanes=lanes)
            )
        for srv in servers[:-1]:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers[-1].serve_forever()
    finally:
        for srv in servers:
            with contextlib.suppress(Exception):
                srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
