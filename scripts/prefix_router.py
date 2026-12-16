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
import json
import os
import re
import sys
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

SCHEMA_VERSION = 1

# Quantize prefix strings to ~256-token (~1024-char) boundaries so slight trailing
# prompt variations still hash to the same hot 256-token DSA KV block prefix.
PREFIX_BLOCK_CHARS = 1024
MAX_PREFIX_SAMPLE_CHARS = 32768
MAX_WARM_PREFIX_LRU = 8192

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


@dataclass
class BackendState:
    backend_id: str
    base_url: str
    host: str
    port: int
    base_path: str = ""
    healthy: bool = True
    inflight: int = 0
    scraped_running: float = 0.0
    scraped_waiting: float = 0.0
    kv_cache_usage: float = 0.0
    total_routed: int = 0
    affinity_routed: int = 0
    overflow_routed: int = 0
    errors: int = 0
    last_health_ms: float = 0.0
    last_check_ts: float = 0.0
    last_error: str = ""

    @property
    def effective_load(self) -> float:
        # Combine router-local inflight with Prometheus running/waiting without double-counting
        remote = max(self.scraped_running, float(self.inflight))
        return remote + self.scraped_waiting

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.backend_id,
            "url": self.base_url,
            "healthy": self.healthy,
            "inflight": self.inflight,
            "scraped_running": round(self.scraped_running, 2),
            "scraped_waiting": round(self.scraped_waiting, 2),
            "effective_load": round(self.effective_load, 2),
            "kv_cache_usage": round(self.kv_cache_usage, 4),
            "total_routed": self.total_routed,
            "affinity_routed": self.affinity_routed,
            "overflow_routed": self.overflow_routed,
            "errors": self.errors,
            "last_health_ms": round(self.last_health_ms, 2),
            "last_error": self.last_error,
        }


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


def _flatten_content_prefix(content: Any, limit: int = MAX_PREFIX_SAMPLE_CHARS) -> str:
    """Extract deterministic text/media markers from OpenAI string or content_blocks."""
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


class PrefixAffinityRouter:
    """Async OpenAI-compatible multi-pair Spark router with bounded-load affinity."""

    def __init__(
        self,
        backends: list[BackendState],
        *,
        max_inflight_skew: int = 2,
        kv_high_water: float = 0.92,
        poll_interval_s: float = 2.0,
        request_timeout_s: float = 600.0,
        api_key: str = "",
    ) -> None:
        self.backends = backends
        self.by_id = {b.backend_id: b for b in backends}
        self.max_inflight_skew = max(1, int(max_inflight_skew))
        self.kv_high_water = float(kv_high_water)
        self.poll_interval_s = max(0.2, float(poll_interval_s))
        self.request_timeout_s = max(5.0, float(request_timeout_s))
        self.api_key = api_key

        self.start_time = time.monotonic()
        self.total_requests = 0
        self.affinity_hits = 0
        self.overflow_routes = 0
        self.prewarm_requests = 0
        self.errors = 0

        # Warm prefix LRU: prefix_key -> set of backend_ids known to hold warm KV
        self._warm_prefixes: OrderedDict[str, set[str]] = OrderedDict()
        self._poll_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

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
    ) -> tuple[BackendState, str]:
        """Choose target backend with Rendezvous affinity + bounded-load overflow.

        Returns ``(backend, route_mode)`` where ``route_mode`` is
        ``"affinity" | "overflow" | "fallback"``.
        """
        healthy = [b for b in self.backends if b.healthy]
        pool = healthy if healthy else list(self.backends)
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
            mode = "affinity" if healthy else "fallback"
            return primary, mode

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
        return primary, "affinity" if healthy else "fallback"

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
            "config": {
                "max_inflight_skew": self.max_inflight_skew,
                "kv_high_water": self.kv_high_water,
                "poll_interval_s": self.poll_interval_s,
            },
            "backends": [b.as_dict() for b in self.backends],
        }

    async def poll_backend_once(self, b: BackendState) -> None:
        t0 = time.perf_counter()
        hdrs = {}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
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
                running, waiting, kv_u = parse_prometheus_metrics(
                    body.decode("utf-8", errors="replace")
                )
                b.scraped_running = running
                b.scraped_waiting = waiting
                b.kv_cache_usage = kv_u
                b.healthy = True
                b.last_error = ""
            else:
                # Fallback to /v1/models health check if /metrics disabled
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
        except Exception as exc:
            b.healthy = False
            b.last_error = str(exc)
        finally:
            b.last_health_ms = (time.perf_counter() - t0) * 1000.0
            b.last_check_ts = time.time()

    async def poll_all_backends(self) -> None:
        await asyncio.gather(*(self.poll_backend_once(b) for b in self.backends))

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.poll_all_backends()
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_s)
            except asyncio.TimeoutError:
                pass

    def start_background_polling(self) -> None:
        if self._poll_task is None:
            self._poll_task = asyncio.create_task(self._poll_loop())

    async def stop_background_polling(self) -> None:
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
                code = 200 if healthy_cnt > 0 else 503
                await _write_json_response(
                    writer,
                    code,
                    {
                        "status": "ok" if healthy_cnt > 0 else "degraded",
                        "healthy_backends": healthy_cnt,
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

            prefix_key, cand_keys = extract_prefix_keys(headers, body_obj)
            self.total_requests += 1
            is_inference_path = path in (
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/embeddings",
            )

            # Try selected backend; on connect failure fail over to next Rendezvous replica!
            tried: set[str] = set()
            last_err = ""
            for attempt in range(min(3, len(self.backends))):
                if attempt == 0:
                    backend, route_mode = self.select_backend(prefix_key, cand_keys)
                else:
                    rem = [b for b in self.backends if b.backend_id not in tried]
                    if not rem:
                        break
                    backend = rendezvous_rank(prefix_key, rem)[0]
                    route_mode = "fallback"
                tried.add(backend.backend_id)

                backend.inflight += 1
                backend.total_routed += 1

                extra_resp_headers = {
                    "X-Spark-Backend": backend.backend_id,
                    "X-Spark-Route-Mode": route_mode,
                    "X-Spark-Prefix-Key": prefix_key,
                }
                try:
                    ok = await _proxy_streaming_http(
                        backend,
                        method,
                        target,
                        headers,
                        body,
                        writer,
                        extra_resp_headers=extra_resp_headers,
                        timeout_s=self.request_timeout_s,
                    )
                    if ok:
                        if is_inference_path:
                            if route_mode == "overflow":
                                self.overflow_routes += 1
                                backend.overflow_routed += 1
                            elif route_mode == "affinity":
                                self.affinity_hits += 1
                                backend.affinity_routed += 1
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
                    backend.inflight = max(0, backend.inflight - 1)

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

        prefix_key, cand_keys = extract_prefix_keys(headers, body_obj)
        healthy = [b for b in self.backends if b.healthy]
        pool = healthy if healthy else list(self.backends)

        if fanout == "all":
            targets = pool
            route_mode = "fanout"
        else:
            b, route_mode = self.select_backend(prefix_key, cand_keys)
            targets = [b]

        fwd_headers = _filter_forward_headers(headers)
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
) -> bool:
    """Zero-buffer async HTTP/SSE streaming proxy to ``backend``."""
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
        out_lines = [f"HTTP/1.1 {code} {reason}"]
        for k, v in resp_hdrs:
            kl = k.lower()
            if kl in ("connection", "keep-alive"):
                continue
            out_lines.append(f"{k}: {v}")
        for k, v in extra_resp_headers.items():
            out_lines.append(f"{k}: {v}")
        out_lines.append("Connection: close")
        client_writer.write(("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1"))
        await client_writer.drain()

        # Stream upstream body verbatim chunk-by-chunk (preserves SSE latency & chunked encoding)
        try:
            while True:
                chunk = await asyncio.wait_for(up_reader.read(8192), timeout=timeout_s)
                if not chunk:
                    break
                client_writer.write(chunk)
                await client_writer.drain()
        except Exception as exc:
            raise _MidStreamError(str(exc)) from exc
        return True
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
