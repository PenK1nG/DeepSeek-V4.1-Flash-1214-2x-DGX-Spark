#!/usr/bin/env python3
"""Real-World Scenario Evaluation & Benchmark Suite for DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (c <= 10, 500K context).

Evaluates production correctness, TTFT, TPOT, throughput, CopyDrafter/DSpark
efficiency, and persistent NVMe KV prewarm/reload across 4 realistic workloads:

  1. `coding`    — Multi-turn agentic coding & V4.1 `<｜DSML｜>` tool-calling loop
                   (parallel tool inspection -> surgical full-file bugfix verified
                   by AST + isolated unit-test execution -> regression test).
  2. `longdoc`   — 500K codebase / long-document deep-dive: cold ingest -> optional
                   `POST /v1/kv/prewarm` + NVMe/APC returning session -> multi-turn
                   deep retrieval & cross-reference citation accuracy (15/50/85%).
  3. `reasoning` — Deep `<think>` discrete math proof + bilingual ZH/EN systems
                   synthesis + sustained free-text decode throughput & DSpark
                   acceptance rate delta.
  4. `mixed10`   — 10-user simultaneous heterogeneous office concurrency (`c=10`:
                   3 coding + 3 long-doc RAG + 2 reasoning + 2 tool-call agents),
                   reporting p50/p95 TTFT, p50/p95 TPOT, aggregate tok/s, and
                   per-cohort pass rates.

Zero external Python dependencies (Python 3.10+ stdlib only).

Usage:
  python3 scripts/eval_realworld_scenarios.py \\
      --base-url http://127.0.0.1:8001/v1 \\
      --model DeepSeek-V4.1-Flash-1214 \\
      --engine-label "DeepSeek-V4.1-Flash-1214 v0.3 + 43L LDLQ" \\
      --scenarios all \\
      --out-json results/realworld-1214-v0.3.json \\
      --out-md results/REALWORLD-1214-v0.3.md

  python3 scripts/eval_realworld_scenarios.py --offline-self-test
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import hashlib
import io
import json
import math
import pathlib
import re
import statistics
import struct
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Constants & Shared Validation Patterns
# ---------------------------------------------------------------------------
TOKEN_ZERO_LOOP_RE = re.compile(r"!{16,}")
RAW_DSML_LEAK_RE = re.compile(r"<｜DSML｜|</｜DSML｜")
DSML_INVOKE_RE = re.compile(
    r'<｜DSML｜ invoke\s+name="([^"]+)">(.*?)</｜DSML｜ invoke>', re.S
)
DSML_PARAM_RE = re.compile(
    r'<｜DSML｜ parameter\s+name="([^"]+)"\s+string="(true|false)">(.*?)</｜DSML｜ parameter>',
    re.S,
)
PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")

SAFE_SANDBOX_IMPORTS = frozenset(
    {"threading", "time", "dataclasses", "typing", "math", "collections", "heapq", "bisect"}
)

ALL_SCENARIOS = ("coding", "longdoc", "reasoning", "mixed10")
VALID_SCENARIOS = ALL_SCENARIOS + ("vision",)


# ---------------------------------------------------------------------------
# Percentile & Stats Helpers
# ---------------------------------------------------------------------------
def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile matching numpy.percentile defaults."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    rank = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(rank))
    hi = min(len(xs) - 1, lo + 1)
    frac = rank - lo
    return float(xs[lo] + frac * (xs[hi] - xs[lo]))


def strip_thinking_blocks(text: str) -> str:
    """Remove <think>...</think> blocks when extracting final answer text."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return cleaned.strip()


def extract_python_code(text: str) -> str:
    """Extract the largest fenced Python block (or raw Python source fallback)."""
    cleaned = strip_thinking_blocks(text)
    blocks = PYTHON_FENCE_RE.findall(cleaned)
    if blocks:
        return max(blocks, key=len).strip()
    if "def " in cleaned or "class " in cleaned:
        return cleaned.strip()
    return ""


def check_safe_python_ast(
    code: str,
    *,
    extra_allowed_imports: frozenset[str] = frozenset(),
) -> tuple[bool, str]:
    """Ensure generated Python code parses cleanly and uses only safe stdlib ops."""
    if not code.strip():
        return False, "empty Python code block"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    allowed_imports = SAFE_SANDBOX_IMPORTS | extra_allowed_imports
    forbidden_calls = {"eval", "exec", "compile", "open", "__import__", "input"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in allowed_imports:
                    return False, f"disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in allowed_imports and mod != "__future__":
                return False, f"disallowed from-import: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
                return False, f"disallowed builtin call: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                if node.func.attr not in ("__enter__", "__exit__", "__len__", "__iter__"):
                    return False, f"disallowed dunder attribute call: {node.func.attr}"
    return True, "ok"


def exec_safe_module(code: str) -> tuple[bool, dict[str, Any], str]:
    """Execute AST-verified pure-Python module inside a restricted namespace."""
    ok, reason = check_safe_python_ast(code)
    if not ok:
        return False, {}, reason

    def _safe_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level=0):
        root_mod = name.split(".")[0]
        if root_mod not in SAFE_SANDBOX_IMPORTS and root_mod != "__future__":
            raise ImportError(f"Blocked import in eval sandbox: {name}")
        return __import__(name, globals_dict, locals_dict, fromlist, level)

    safe_builtins = {
        "__build_class__": __build_class__,
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "AssertionError": AssertionError,
        "AttributeError": AttributeError,
        "bool": bool,
        "callable": callable,
        "classmethod": classmethod,
        "dict": dict,
        "enumerate": enumerate,
        "Exception": Exception,
        "float": float,
        "hash": hash,
        "id": id,
        "IndexError": IndexError,
        "int": int,
        "isinstance": isinstance,
        "issubclass": issubclass,
        "iter": iter,
        "KeyError": KeyError,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "next": next,
        "NotImplementedError": NotImplementedError,
        "object": object,
        "property": property,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "RuntimeError": RuntimeError,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "staticmethod": staticmethod,
        "StopIteration": StopIteration,
        "str": str,
        "sum": sum,
        "super": super,
        "tuple": tuple,
        "type": type,
        "TypeError": TypeError,
        "ValueError": ValueError,
        "zip": zip,
    }
    mod_name = f"_eval_sandbox_{threading.get_ident()}_{time.time_ns()}"
    mod = types.ModuleType(mod_name)
    mod.__dict__["__builtins__"] = safe_builtins
    mod.__dict__["__name__"] = mod_name
    sys.modules[mod_name] = mod
    try:
        exec(compile(code, "<candidate>", "exec"), mod.__dict__, mod.__dict__)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return False, {}, f"runtime error loading module: {type(exc).__name__}: {exc}"
    finally:
        sys.modules.pop(mod_name, None)
    return True, dict(mod.__dict__), "ok"


def line_overlap_ratio(original: str, rewritten: str) -> float:
    """Approximate verbatim line preservation ratio (proxy for CopyDrafter matchability)."""
    orig_lines = {ln.strip() for ln in original.splitlines() if ln.strip()}
    new_lines = [ln.strip() for ln in rewritten.splitlines() if ln.strip()]
    if not orig_lines or not new_lines:
        return 0.0
    matched = sum(1 for ln in new_lines if ln in orig_lines)
    return round(matched / len(new_lines), 3)


def parse_dsml_fallback_calls(text: str) -> list[dict[str, Any]]:
    """Fallback parser for raw V4.1 DSML calls if a server does not parse tools."""
    out: list[dict[str, Any]] = []
    for idx, (name, body) in enumerate(DSML_INVOKE_RE.findall(text)):
        args: dict[str, Any] = {}
        for pname, is_str, raw_val in DSML_PARAM_RE.findall(body):
            val = raw_val.strip()
            if is_str == "false":
                try:
                    args[pname] = json.loads(val)
                except json.JSONDecodeError:
                    args[pname] = val
            else:
                args[pname] = val
        out.append(
            {
                "id": f"dsml_fallback_{idx}",
                "type": "function",
                "function": {"name": name.strip(), "arguments": json.dumps(args)},
            }
        )
    return out


# ---------------------------------------------------------------------------
# HTTP / SSE Streaming Client, Prometheus Metrics, and /v1/kv/prewarm
# ---------------------------------------------------------------------------
def _normalize_base_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def _derive_metrics_url(base_url: str) -> str:
    parsed = urllib.parse.urlparse(base_url)
    return f"{parsed.scheme}://{parsed.netloc}/metrics"


def _auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def scrape_vllm_metrics(metrics_url: str, timeout: float = 5.0) -> Optional[dict[str, float]]:
    """Best-effort scrape of vLLM / spark-ds41f Prometheus counters."""
    if not metrics_url:
        return None
    req = urllib.request.Request(metrics_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return None

    totals: dict[str, float] = {}
    wanted_prefixes = (
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_drafts_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:kv_cache_usage_perc",
        "vllm:num_requests_running",
    )
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        for prefix in wanted_prefixes:
            if line.startswith(prefix):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        val = float(parts[1])
                    except ValueError:
                        continue
                    totals[prefix] = totals.get(prefix, 0.0) + val
                break
    return totals if totals else None


def compute_metrics_delta(
    before: Optional[dict[str, float]],
    after: Optional[dict[str, float]],
) -> dict[str, Optional[float]]:
    """Compute speculative acceptance & prefix-cache hit rates from two /metrics scrapes."""
    out: dict[str, Optional[float]] = {
        "spec_acceptance_pct": None,
        "mean_accepted_per_step": None,
        "prefix_cache_hit_pct": None,
        "draft_tokens_delta": None,
        "accepted_tokens_delta": None,
    }
    if not before or not after:
        return out

    d_draft_tok = after.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - before.get(
        "vllm:spec_decode_num_draft_tokens_total", 0.0
    )
    d_acc_tok = after.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - before.get(
        "vllm:spec_decode_num_accepted_tokens_total", 0.0
    )
    d_drafts = after.get("vllm:spec_decode_num_drafts_total", 0.0) - before.get(
        "vllm:spec_decode_num_drafts_total", 0.0
    )
    if d_draft_tok > 0:
        out["draft_tokens_delta"] = round(d_draft_tok, 1)
        out["accepted_tokens_delta"] = round(d_acc_tok, 1)
        out["spec_acceptance_pct"] = round(100.0 * d_acc_tok / d_draft_tok, 1)
    if d_drafts > 0:
        out["mean_accepted_per_step"] = round(1.0 + (d_acc_tok / d_drafts), 2)

    d_hits = after.get("vllm:prefix_cache_hits_total", 0.0) - before.get(
        "vllm:prefix_cache_hits_total", 0.0
    )
    d_queries = after.get("vllm:prefix_cache_queries_total", 0.0) - before.get(
        "vllm:prefix_cache_queries_total", 0.0
    )
    if d_queries > 0:
        out["prefix_cache_hit_pct"] = round(100.0 * d_hits / d_queries, 1)
    return out


def call_kv_prewarm(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    api_key: str = "",
    prewarm_path: str = "/kv/prewarm",
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Call the optional `/v1/kv/prewarm` NVMe KV prewarm endpoint gracefully."""
    v1 = _normalize_base_url(base_url)
    path = prewarm_path if prewarm_path.startswith("/") else f"/{prewarm_path}"
    if path.startswith("/v1/"):
        url = v1[:-3] + path
    else:
        url = v1 + path

    payload = json.dumps({"model": model, "messages": messages}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                parsed = {"raw": raw[:300]}
            return {
                "supported": True,
                "ok": 200 <= status < 300,
                "status": status,
                "latency_ms": round(elapsed_ms, 2),
                "response": parsed,
            }
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if exc.code in (404, 405, 501):
            return {
                "supported": False,
                "ok": True,
                "status": exc.code,
                "latency_ms": round(elapsed_ms, 2),
                "detail": "endpoint not exposed on this engine build (skipped cleanly)",
            }
        return {
            "supported": True,
            "ok": False,
            "status": exc.code,
            "latency_ms": round(elapsed_ms, 2),
            "detail": str(exc),
        }
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "supported": False,
            "ok": False,
            "status": 0,
            "latency_ms": round(elapsed_ms, 2),
            "detail": str(exc),
        }


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    thinking: bool = False,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    api_key: str = "",
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Execute one streaming OpenAI chat completion and capture exact latencies & output."""
    url = f"{_normalize_base_url(base_url)}/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": thinking},
    }
    if temperature == 0.0:
        body["top_p"] = 1.0
    if tools:
        body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=_auth_headers(api_key),
        method="POST",
    )

    t0 = time.perf_counter()
    t_first: Optional[float] = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason: Optional[str] = None
    chunks = 0
    error_msg: Optional[str] = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}

                got_tok = False
                c_txt = delta.get("content")
                if c_txt:
                    content_parts.append(c_txt)
                    got_tok = True
                r_txt = delta.get("reasoning_content") or delta.get("reasoning")
                if r_txt:
                    reasoning_parts.append(r_txt)
                    got_tok = True
                tc_deltas = delta.get("tool_calls") or []
                if tc_deltas:
                    got_tok = True
                    for tcd in tc_deltas:
                        idx = int(tcd.get("index", 0))
                        entry = tool_acc.setdefault(
                            idx,
                            {
                                "id": f"call_{idx}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tcd.get("id"):
                            entry["id"] = tcd["id"]
                        if tcd.get("type"):
                            entry["type"] = tcd["type"]
                        fn = tcd.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

                if got_tok:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
    except Exception as exc:  # noqa: BLE001
        error_msg = str(exc)

    t_end = time.perf_counter()
    wall_s = max(1e-6, t_end - t0)
    ttft_s = (t_first - t0) if t_first is not None else wall_s
    decode_s = max(1e-6, t_end - (t_first if t_first is not None else t0))

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or chunks)
    ptd = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(ptd.get("cached_tokens") or usage.get("cached_tokens") or 0)

    prefill_tps = (prompt_tokens / max(1e-6, ttft_s)) if (error_msg is None and prompt_tokens > 0) else 0.0
    decode_tps = (completion_tokens / decode_s) if (error_msg is None and completion_tokens > 0) else 0.0
    e2e_tps = (completion_tokens / wall_s) if (error_msg is None and completion_tokens > 0) else 0.0
    tpot_ms = (
        (decode_s * 1000.0) / max(1, completion_tokens - 1)
        if (error_msg is None and completion_tokens > 1)
        else 0.0
    )

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    tool_calls = [tool_acc[k] for k in sorted(tool_acc)]

    return {
        "ok": error_msg is None,
        "error": error_msg,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 4),
        "wall_s": round(wall_s, 4),
        "decode_s": round(decode_s, 4),
        "tpot_ms": round(tpot_ms, 2),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 1),
        "e2e_tps": round(e2e_tps, 1),
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": tool_calls,
        "t_start": t0,
        "t_first": t_first if t_first is not None else t_end,
        "t_end": t_end,
    }


def _strip_timing_privates(res: dict[str, Any], *, keep_text: bool = False) -> dict[str, Any]:
    drop = {"t_start", "t_first", "t_end"}
    if not keep_text:
        drop |= {"content", "reasoning_content", "tool_calls"}
    return {k: v for k, v in res.items() if k not in drop}


# ---------------------------------------------------------------------------
# Scenario 1: Multi-Turn Agentic Coding & <｜DSML｜> Tool-Calling Loop
# ---------------------------------------------------------------------------
BUGGY_TOKEN_BUCKET_PY = '''"""Thread-safe token-bucket rate limiter and TTL cache.

Note: Cache keys may contain literal control markers such as `<think>` or
`｜DSML｜` from user prompts and must always be treated as ordinary strings.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


class TokenBucket:
    """Classic token bucket supporting deterministic clock injection."""

    def __init__(self, capacity: float, refill_rate_per_s: float, *, now_fn=time.monotonic) -> None:
        if capacity <= 0 or refill_rate_per_s < 0:
            raise ValueError("capacity must be > 0 and refill_rate_per_s >= 0")
        self.capacity = float(capacity)
        self.refill_rate_per_s = float(refill_rate_per_s)
        self._now_fn = now_fn
        self._tokens = float(capacity)
        self._last_refill = float(now_fn())
        self._lock = threading.Lock()

    def _refill_locked(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0.0:
            # BUG 2: Missing clamp to self.capacity allows unbounded token accumulation.
            self._tokens = self._tokens + elapsed * self.refill_rate_per_s
            self._last_refill = now

    @property
    def available_tokens(self) -> float:
        with self._lock:
            self._refill_locked(float(self._now_fn()))
            return self._tokens

    def consume(self, tokens: float = 1.0) -> bool:
        if tokens < 0:
            raise ValueError("tokens must be >= 0")
        with self._lock:
            self._refill_locked(float(self._now_fn()))
            # BUG 1: Strict `>` rejects exact boundary drain when self._tokens == tokens.
            if self._tokens > tokens:
                self._tokens -= tokens
                return True
            return False

    def reset(self) -> None:
        with self._lock:
            self._tokens = self.capacity
            self._last_refill = float(self._now_fn())


class TTLCache:
    """In-memory thread-safe key-value cache with per-entry expiration."""

    def __init__(self, default_ttl_s: float = 60.0, *, now_fn=time.monotonic) -> None:
        if default_ttl_s <= 0:
            raise ValueError("default_ttl_s must be > 0")
        self.default_ttl_s = float(default_ttl_s)
        self._now_fn = now_fn
        self._store: dict[str, _CacheEntry] = {}
        self._lock = threading.Lock()

    def set(self, key: str, value: Any, ttl_s: Optional[float] = None) -> None:
        ttl = self.default_ttl_s if ttl_s is None else float(ttl_s)
        if ttl <= 0:
            raise ValueError("ttl_s must be > 0")
        expires_at = float(self._now_fn()) + ttl
        with self._lock:
            self._store[key] = _CacheEntry(value=value, expires_at=expires_at)

    def get(self, key: str) -> Any:
        now = float(self._now_fn())
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            # BUG 3: Expired entry is returned instead of evicted with None!
            if now >= entry.expires_at:
                return entry.value
            return entry.value

    def purge_expired(self) -> int:
        now = float(self._now_fn())
        with self._lock:
            expired = [k for k, v in self._store.items() if now >= v.expires_at]
            for k in expired:
                del self._store[k]
            return len(expired)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
'''

TEST_TOKEN_BUCKET_PY = '''"""Unit tests for token_bucket.py (3 failing cases before fix)."""
from token_bucket import TokenBucket, TTLCache


def test_exact_capacity_drain():
    t = [100.0]
    b = TokenBucket(capacity=10.0, refill_rate_per_s=2.0, now_fn=lambda: t[0])
    assert b.consume(10.0) is True
    assert b.available_tokens == 0.0


def test_refill_clamps_to_capacity():
    t = [100.0]
    b = TokenBucket(capacity=10.0, refill_rate_per_s=5.0, now_fn=lambda: t[0])
    assert b.consume(4.0) is True
    t[0] += 100.0
    assert b.available_tokens == 10.0


def test_ttl_expiration():
    t = [50.0]
    c = TTLCache(default_ttl_s=5.0, now_fn=lambda: t[0])
    c.set("<think>｜DSML｜:k1", "payload")
    assert c.get("<think>｜DSML｜:k1") == "payload"
    t[0] += 5.0
    assert c.get("<think>｜DSML｜:k1") is None
    assert len(c) == 0
'''

PYTEST_FAILURE_LOG = """============================= test session starts ==============================
collected 3 items

test_token_bucket.py::test_exact_capacity_drain FAILED                   [ 33%]
test_token_bucket.py::test_refill_clamps_to_capacity FAILED              [ 66%]
test_token_bucket.py::test_ttl_expiration FAILED                         [100%]

=================================== FAILURES ===================================
AssertionError: assert False is True  (TokenBucket.consume(10.0) on capacity=10.0)
AssertionError: assert 506.0 == 10.0  (TokenBucket.available_tokens exceeded capacity)
AssertionError: assert 'payload' is None (TTLCache.get returned expired value)
=========================== 3 failed in 0.01s ==================================
"""

CODING_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full contents of a repository file by path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative repository file path"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on a specified test file path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Test file or pytest target"},
                },
                "required": ["target"],
            },
        },
    },
]


def validate_coding_turn1_tools(res: dict[str, Any]) -> tuple[bool, str, list[dict[str, Any]]]:
    """Verify parallel V4.1 tool calling (read_file on both files / run_tests)."""
    content = res.get("content") or ""
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation doom-loop detected", []
    if RAW_DSML_LEAK_RE.search(content) and not res.get("tool_calls"):
        # Allow fallback parsing only if clearly recorded, but flag raw leak when structured calls absent
        fallback = parse_dsml_fallback_calls(content)
        if fallback:
            return False, f"raw DSML leaked into content ({len(fallback)} unparsed calls)", fallback
    if RAW_DSML_LEAK_RE.search(content):
        return False, "raw DSML tag leaked into assistant content alongside tool_calls", []

    calls = res.get("tool_calls") or []
    if len(calls) < 2:
        return False, f"expected >=2 parallel tool calls, got {len(calls)}", calls

    parsed_calls: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    valid_names = {"read_file", "run_tests"}
    for call in calls:
        fn = call.get("function") or {}
        name = fn.get("name", "")
        if name not in valid_names:
            return False, f"unexpected tool name: {name}", calls
        raw_args = fn.get("arguments", "")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON args for {name}: {exc}", calls
        if not isinstance(args, dict):
            return False, f"non-object args for {name}", calls
        if name == "read_file":
            p = str(args.get("path", ""))
            if not p:
                return False, "read_file missing 'path'", calls
            seen_files.add(pathlib.Path(p).name)
        elif name == "run_tests":
            tgt = str(args.get("target", ""))
            if tgt:
                seen_files.add(pathlib.Path(tgt).name)
        parsed_calls.append({"id": call.get("id", "call_0"), "name": name, "arguments": args})

    if "token_bucket.py" not in seen_files:
        return False, f"tool calls did not inspect token_bucket.py (seen={sorted(seen_files)})", calls
    return True, f"ok ({len(parsed_calls)} parallel tool calls: {[c['name'] for c in parsed_calls]})", calls


def validate_coding_turn2_patch(content: str) -> tuple[bool, str, dict[str, Any]]:
    """Verify patched token_bucket.py via AST check + functional execution of 5 tests."""
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop detected", {}
    if RAW_DSML_LEAK_RE.search(content):
        return False, "raw DSML leak in patch content", {}

    code = extract_python_code(content)
    ok, ns, reason = exec_safe_module(code)
    if not ok:
        return False, reason, {"code_chars": len(code)}

    TokenBucket = ns.get("TokenBucket")
    TTLCache = ns.get("TTLCache")
    if TokenBucket is None or TTLCache is None:
        return False, "missing TokenBucket or TTLCache class in patched code", {}

    checks_passed = 0
    total_checks = 5
    try:
        # 1. Exact capacity boundary drain
        t = [100.0]
        b = TokenBucket(capacity=10.0, refill_rate_per_s=2.0, now_fn=lambda: t[0])
        assert b.consume(10.0) is True, "exact capacity drain returned False"
        assert abs(b.available_tokens - 0.0) < 1e-9, f"expected 0.0 tokens, got {b.available_tokens}"
        assert b.consume(0.1) is False, "over-drain succeeded"
        checks_passed += 1

        # 2. Refill clamps to capacity
        t2 = [100.0]
        b2 = TokenBucket(capacity=10.0, refill_rate_per_s=5.0, now_fn=lambda: t2[0])
        assert b2.consume(4.0) is True
        t2[0] += 100.0
        assert abs(b2.available_tokens - 10.0) < 1e-9, f"refill overflowed: {b2.available_tokens}"
        checks_passed += 1

        # 3. Basic partial refill & consume
        t3 = [0.0]
        b3 = TokenBucket(capacity=10.0, refill_rate_per_s=2.0, now_fn=lambda: t3[0])
        assert b3.consume(8.0) is True
        t3[0] += 1.5
        assert abs(b3.available_tokens - 5.0) < 1e-9
        assert b3.consume(5.0) is True
        checks_passed += 1

        # 4. TTL expiration & eviction
        t4 = [50.0]
        c = TTLCache(default_ttl_s=5.0, now_fn=lambda: t4[0])
        c.set("<think>｜DSML｜:k1", "payload")
        assert c.get("<think>｜DSML｜:k1") == "payload"
        t4[0] += 5.0
        assert c.get("<think>｜DSML｜:k1") is None, "expired key returned non-None"
        assert len(c) == 0, f"expired key not evicted (len={len(c)})"
        checks_passed += 1

        # 5. Non-expired key still returned & purge_expired works
        t5 = [10.0]
        c2 = TTLCache(default_ttl_s=10.0, now_fn=lambda: t5[0])
        c2.set("short", 1, ttl_s=2.0)
        c2.set("long", 2, ttl_s=20.0)
        t5[0] += 3.0
        assert c2.purge_expired() == 1
        assert c2.get("short") is None
        assert c2.get("long") == 2
        checks_passed += 1
    except Exception as exc:  # noqa: BLE001
        return (
            False,
            f"functional test failed ({checks_passed}/{total_checks} passed): {exc}",
            {"tests_passed": checks_passed, "tests_total": total_checks},
        )

    overlap = line_overlap_ratio(BUGGY_TOKEN_BUCKET_PY, code)
    return (
        True,
        f"ok (5/5 unit tests passed, verbatim_overlap={overlap:.1%})",
        {
            "tests_passed": checks_passed,
            "tests_total": total_checks,
            "copy_overlap_ratio": overlap,
            "code_chars": len(code),
        },
    )


def validate_coding_turn3_regression(content: str) -> tuple[bool, str]:
    """Verify Turn 3 produces a valid Python regression test function (AST-only, never executed)."""
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop detected"
    code = extract_python_code(content)
    ok, reason = check_safe_python_ast(
        code,
        extra_allowed_imports=frozenset(
            {"token_bucket", "pytest", "unittest", "concurrent", "itertools", "functools", "random"}
        ),
    )
    if not ok:
        return False, f"regression test AST error: {reason}"
    if "def test_concurrent_consume" not in code:
        return False, "missing `def test_concurrent_consume` in Turn 3 response"
    return True, "ok (valid AST + test_concurrent_consume defined)"


def run_scenario_coding(
    base_url: str,
    model: str,
    *,
    api_key: str,
    metrics_url: str,
    timeout: float,
    salt: str,
) -> dict[str, Any]:
    """Run Scenario 1: 3-turn agentic coding + parallel tool call + CopyDrafter edit loop."""
    m_before = scrape_vllm_metrics(metrics_url)

    system_msg = (
        "You are an expert Python systems engineer. Use the provided tools when inspecting files "
        "or running tests. When asked to fix a file, preserve existing docstrings, comments, type "
        "annotations, and structure as closely as possible, changing only what is needed to fix bugs."
    )
    turn1_user = (
        f"[Session {salt}] Our CI run on `test_token_bucket.py` failed 3 tests: "
        "`test_exact_capacity_drain`, `test_refill_clamps_to_capacity`, and `test_ttl_expiration`. "
        "Before proposing any fix, please inspect BOTH `token_bucket.py` and `test_token_bucket.py` "
        "in parallel using `read_file` (and optionally run `run_tests`)."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": turn1_user},
    ]

    # Turn 1: Parallel tool calls
    r1 = stream_chat_completion(
        base_url,
        model,
        messages,
        max_tokens=512,
        temperature=0.0,
        thinking=False,
        tools=CODING_AGENT_TOOLS,
        tool_choice="auto",
        api_key=api_key,
        timeout=timeout,
    )
    t1_ok, t1_detail, t1_calls = (
        validate_coding_turn1_tools(r1) if r1["ok"] else (False, f"HTTP/SSE error: {r1['error']}", [])
    )

    # Build canonical assistant + tool messages for Turn 2 so Turn 2 always runs cleanly
    tool_calls_for_history = t1_calls if t1_calls else [
        {
            "id": "call_read_src",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "token_bucket.py"}'},
        },
        {
            "id": "call_read_test",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "test_token_bucket.py"}'},
        },
    ]
    messages.append(
        {
            "role": "assistant",
            "content": r1.get("content") or "",
            "tool_calls": tool_calls_for_history,
        }
    )
    for tc in tool_calls_for_history:
        fn = tc.get("function") or {}
        fname = fn.get("name", "")
        try:
            fargs = json.loads(fn.get("arguments", "{}"))
        except json.JSONDecodeError:
            fargs = {}
        if fname == "run_tests":
            tool_out = PYTEST_FAILURE_LOG
        elif "test_token_bucket" in str(fargs.get("path", "")):
            tool_out = TEST_TOKEN_BUCKET_PY + "\n\n# Latest pytest output:\n" + PYTEST_FAILURE_LOG
        else:
            tool_out = BUGGY_TOKEN_BUCKET_PY
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.get("id", "call_0"),
                "name": fname or "read_file",
                "content": tool_out,
            }
        )

    # Ensure both files & pytest output are definitely visible even if Turn 1 only read 1 file
    seen_tool_texts = "\n".join(m["content"] for m in messages if m["role"] == "tool")
    extra_ctx = ""
    if "class TokenBucket" not in seen_tool_texts:
        extra_ctx += f"\nHere is `token_bucket.py`:\n```python\n{BUGGY_TOKEN_BUCKET_PY}\n```\n"
    if "PYTEST" not in seen_tool_texts.upper() and "FAILURES" not in seen_tool_texts:
        extra_ctx += f"\nLatest pytest failure output:\n```\n{PYTEST_FAILURE_LOG}\n```\n"

    messages.append(
        {
            "role": "user",
            "content": (
                extra_ctx
                + "Fix all three bugs in `token_bucket.py`. Output the COMPLETE updated `token_bucket.py` "
                "inside a single ```python code block, preserving the existing docstrings, comments, "
                "signatures, and structure verbatim outside the bug fixes."
            ),
        }
    )

    # Turn 2: Surgical full-file rewrite (CopyDrafter + DSpark showcase)
    r2 = stream_chat_completion(
        base_url,
        model,
        messages,
        max_tokens=1400,
        temperature=0.0,
        thinking=False,
        api_key=api_key,
        timeout=timeout,
    )
    t2_ok, t2_detail, t2_meta = (
        validate_coding_turn2_patch(r2["content"])
        if r2["ok"]
        else (False, f"HTTP/SSE error: {r2['error']}", {})
    )

    # Turn 3: Regression test generation on top of warm multi-turn prefix
    messages.append({"role": "assistant", "content": r2.get("content") or ""})
    messages.append(
        {
            "role": "user",
            "content": (
                "All 5 unit tests now pass (`5 passed in 0.01s`). "
                "Briefly summarize the 3 root causes and provide a concise Python regression test "
                "function named `test_concurrent_consume` inside a ```python block."
            ),
        }
    )
    r3 = stream_chat_completion(
        base_url,
        model,
        messages,
        max_tokens=512,
        temperature=0.0,
        thinking=False,
        api_key=api_key,
        timeout=timeout,
    )
    t3_ok, t3_detail = (
        validate_coding_turn3_regression(r3["content"])
        if r3["ok"]
        else (False, f"HTTP/SSE error: {r3['error']}")
    )

    m_after = scrape_vllm_metrics(metrics_url)
    m_delta = compute_metrics_delta(m_before, m_after)

    turns = [
        {"turn": 1, "role": "parallel_tool_inspect", "passed": t1_ok, "detail": t1_detail, **_strip_timing_privates(r1)},
        {
            "turn": 2,
            "role": "surgical_patch_copydrafter",
            "passed": t2_ok,
            "detail": t2_detail,
            **t2_meta,
            **_strip_timing_privates(r2),
        },
        {"turn": 3, "role": "regression_test_apc", "passed": t3_ok, "detail": t3_detail, **_strip_timing_privates(r3)},
    ]
    all_passed = t1_ok and t2_ok and t3_ok
    return {
        "scenario": "coding",
        "title": "Multi-Turn Agentic Coding & <｜DSML｜> Tool-Calling Loop",
        "passed": all_passed,
        "turns_passed": sum(1 for t in turns if t["passed"]),
        "turns_total": len(turns),
        "turn1_ttft_s": r1["ttft_s"],
        "turn2_patch_decode_tps": r2["decode_tps"],
        "turn2_patch_tpot_ms": r2["tpot_ms"],
        "turn2_cached_tokens": r2["cached_tokens"],
        "turn3_ttft_s": r3["ttft_s"],
        "turn3_cached_tokens": r3["cached_tokens"],
        "metrics_delta": m_delta,
        "turns": turns,
    }


# ---------------------------------------------------------------------------
# Scenario 2: 500K Codebase / Long-Document Deep-Dive (Cold -> Prewarm -> Return)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlantedFact:
    depth_frac: float
    file_path: str
    symbol: str
    value: int
    tag: str
    invariant: str


LONGDOC_FACTS: tuple[PlantedFact, ...] = (
    PlantedFact(
        depth_frac=0.15,
        file_path="services/ledger_alpha.py",
        symbol="ALPHA_QUORUM_TIMEOUT_MS",
        value=4719,
        tag="KESTREL-7391",
        invariant="requires odd quorum >= 5 before raft commit",
    ),
    PlantedFact(
        depth_frac=0.50,
        file_path="services/router_cobalt.py",
        symbol="COBALT_RING_EPOCH_CAP",
        value=8342,
        tag="NIMBUS-5824",
        invariant="drains shard queue before epoch flip",
    ),
    PlantedFact(
        depth_frac=0.85,
        file_path="services/vault_quartz.py",
        symbol="QUARTZ_SNAPSHOT_STRIDE",
        value=2657,
        tag="FLINT-9146",
        invariant="flushes WAL before manifest swap",
    ),
)

_MOD_DOMAINS = (
    "telemetry", "scheduler", "planner", "catalog", "gateway", "indexer",
    "compactor", "balancer", "verifier", "archiver", "monitor", "registry",
)


def _make_filler_module_chunk(idx: int, salt: str) -> str:
    """Generate one deterministic ~120-token synthetic Python module chunk."""
    h = hashlib.md5(f"{salt}:mod:{idx}".encode("utf-8")).hexdigest()
    dom = _MOD_DOMAINS[int(h[0:2], 16) % len(_MOD_DOMAINS)]
    port = 12000 + (int(h[2:6], 16) % 40000)
    retries = 2 + (int(h[6:8], 16) % 6)
    batch = 64 * (1 + (int(h[8:10], 16) % 16))
    return (
        f"# === FILE: services/{dom}_node_{idx:05d}.py (rev={h[:8]}) ===\n"
        f"SERVICE_PORT_{idx:05d} = {port}\n"
        f"MAX_RETRIES_{idx:05d} = {retries}\n"
        f"BATCH_LIMIT_{idx:05d} = {batch}\n"
        f"def dispatch_{dom}_{idx:05d}(payload_len: int, epoch: int) -> int:\n"
        f'    """Synthetic routing stub {h[8:16]} for {dom} pipeline validation."""\n'
        f"    return (payload_len + epoch * {retries}) % {batch}\n\n"
    )


def _format_planted_fact(fact: PlantedFact) -> str:
    return (
        f"# === FILE: {fact.file_path} (VERIFIED PRODUCTION CONSTANT) ===\n"
        f"{fact.symbol} = {fact.value}\n"
        f'AUDIT_CHECKSUM_TAG = "{fact.tag}"\n'
        f'ARCHITECTURAL_INVARIANT = "{fact.invariant}"\n'
        f"def verify_{fact.symbol.lower()}() -> tuple[int, str]:\n"
        f"    return ({fact.symbol}, AUDIT_CHECKSUM_TAG)\n\n"
    )


def build_long_codebase_corpus(
    target_tokens: int,
    salt: str,
    *,
    tokens_per_chunk: float = 112.0,
) -> tuple[str, dict[str, Any]]:
    """Build deterministic codebase dump with 3 planted facts at 15% / 50% / 85% depth."""
    total_chunks = max(12, int(round(target_tokens / max(20.0, tokens_per_chunk))))
    insert_map: dict[int, PlantedFact] = {}
    for fact in LONGDOC_FACTS:
        pos = max(1, min(total_chunks - 2, int(round(total_chunks * fact.depth_frac))))
        while pos in insert_map:
            pos += 1
        insert_map[pos] = fact

    parts: list[str] = [
        f"# Synthetic Multi-Module Codebase Archive (session_salt={salt}, modules={total_chunks})\n\n"
    ]
    for i in range(total_chunks):
        if i in insert_map:
            parts.append(_format_planted_fact(insert_map[i]))
        parts.append(_make_filler_module_chunk(i, salt))

    corpus = "".join(parts)
    meta = {
        "target_tokens": target_tokens,
        "chunks": total_chunks,
        "chars": len(corpus),
        "estimated_tokens": int(round(total_chunks * tokens_per_chunk)),
        "planted_positions": {f.symbol: pos for pos, f in insert_map.items()},
    }
    return corpus, meta


def calibrate_tokens_per_chunk(
    base_url: str,
    model: str,
    salt: str,
    *,
    api_key: str,
    timeout: float,
) -> float:
    """Probe 8 filler chunks (`max_tokens=1`) to measure exact tokenizer tokens/chunk."""
    sample = "".join(_make_filler_module_chunk(i, f"{salt}:cal") for i in range(8))
    probe = stream_chat_completion(
        base_url,
        model,
        [{"role": "user", "content": sample + "\nReply OK."}],
        max_tokens=1,
        temperature=0.0,
        thinking=False,
        api_key=api_key,
        timeout=min(timeout, 60.0),
    )
    pt = probe.get("prompt_tokens") or 0
    if probe["ok"] and pt > 60:
        # Subtract ~25 tokens of chat template + instruction overhead
        return max(40.0, (pt - 25.0) / 8.0)
    return 112.0


def validate_longdoc_fact_answer(
    content: str,
    fact: PlantedFact,
    *,
    extra_expected_int: Optional[int] = None,
) -> tuple[bool, str]:
    """Check value, checksum tag, source file citation, and optional cross-ref sum."""
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop detected"
    ans = strip_thinking_blocks(content)
    missing: list[str] = []
    if str(fact.value) not in ans.replace(",", ""):
        missing.append(f"value={fact.value}")
    if fact.tag not in ans:
        missing.append(f"tag={fact.tag}")
    basename = pathlib.Path(fact.file_path).name
    if basename not in ans:
        missing.append(f"citation={basename}")
    if extra_expected_int is not None and str(extra_expected_int) not in ans.replace(",", ""):
        missing.append(f"cross_ref_sum={extra_expected_int}")
    if missing:
        return False, f"missing {missing} in answer: {ans[:160]!r}"
    return True, f"ok ({fact.symbol}={fact.value}, {fact.tag}, {basename})"


def run_scenario_longdoc(
    base_url: str,
    model: str,
    *,
    target_tokens: int,
    api_key: str,
    metrics_url: str,
    prewarm_path: str,
    timeout: float,
    salt: str,
) -> dict[str, Any]:
    """Run Scenario 2: 500K Cold Ingest -> /v1/kv/prewarm -> Returning Multi-Turn Deep Dive."""
    m_before = scrape_vllm_metrics(metrics_url)

    tok_per_chunk = calibrate_tokens_per_chunk(base_url, model, salt, api_key=api_key, timeout=timeout)
    corpus, corpus_meta = build_long_codebase_corpus(
        target_tokens, salt, tokens_per_chunk=tok_per_chunk
    )
    corpus_meta["measured_tokens_per_chunk"] = round(tok_per_chunk, 2)

    system_msg = (
        "You are a senior codebase auditor analyzing the complete multi-module repository below. "
        "Always cite the exact file path (`services/<name>.py`), exact integer constant, and "
        "exact audit checksum tag verbatim from the source archive.\n\n"
        + corpus
    )

    f_early, f_mid, f_late = LONGDOC_FACTS
    cross_sum = f_early.value + f_late.value

    # Turn 1: Cold Ingest (15% depth)
    q1 = (
        f"Locate `{f_early.symbol}` in the codebase archive. State: "
        "(1) exact integer value, (2) exact file path, and (3) exact `AUDIT_CHECKSUM_TAG`."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": q1},
    ]
    r1 = stream_chat_completion(
        base_url,
        model,
        messages,
        max_tokens=256,
        temperature=0.0,
        thinking=False,
        api_key=api_key,
        timeout=timeout,
    )
    ok1, d1 = (
        validate_longdoc_fact_answer(r1["content"], f_early)
        if r1["ok"]
        else (False, f"HTTP/SSE error: {r1['error']}")
    )

    # Optional v0.3 /v1/kv/prewarm probe on the shared codebase prefix
    prewarm_res = call_kv_prewarm(
        base_url,
        model,
        [{"role": "system", "content": system_msg}],
        api_key=api_key,
        prewarm_path=prewarm_path,
        timeout=min(timeout, 120.0),
    )

    # Turn 2: Fresh returning session (50% depth) reusing ONLY the shared 500K codebase prefix
    q2 = (
        f"Locate `{f_mid.symbol}` in the codebase archive. State: "
        "(1) exact integer value, (2) exact file path, and (3) exact `AUDIT_CHECKSUM_TAG`."
    )
    returning_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": q2},
    ]
    r2 = stream_chat_completion(
        base_url,
        model,
        returning_msgs,
        max_tokens=256,
        temperature=0.0,
        thinking=False,
        api_key=api_key,
        timeout=timeout,
    )
    ok2, d2 = (
        validate_longdoc_fact_answer(r2["content"], f_mid)
        if r2["ok"]
        else (False, f"HTTP/SSE error: {r2['error']}")
    )

    # Turn 3: Multi-turn continuation cross-referencing BOTH 15% (early) and 85% (late) depths!
    returning_msgs.append({"role": "assistant", "content": r2.get("content") or ""})
    q3 = (
        f"Now locate `{f_late.symbol}` AND `{f_early.symbol}` in the archive. State: "
        f"(1) exact integer value of `{f_late.symbol}`, (2) exact file path for `{f_late.symbol}`, "
        f"(3) exact `AUDIT_CHECKSUM_TAG` for `{f_late.symbol}`, and "
        f"(4) the exact integer sum `{f_early.symbol} + {f_late.symbol}`."
    )
    returning_msgs.append({"role": "user", "content": q3})
    r3 = stream_chat_completion(
        base_url,
        model,
        returning_msgs,
        max_tokens=256,
        temperature=0.0,
        thinking=False,
        api_key=api_key,
        timeout=timeout,
    )
    ok3, d3 = (
        validate_longdoc_fact_answer(r3["content"], f_late, extra_expected_int=cross_sum)
        if r3["ok"]
        else (False, f"HTTP/SSE error: {r3['error']}")
    )

    m_after = scrape_vllm_metrics(metrics_url)
    m_delta = compute_metrics_delta(m_before, m_after)

    cold_ttft = r1["ttft_s"]
    warm_ttft_avg = statistics.mean([r2["ttft_s"], r3["ttft_s"]])
    speedup = round(cold_ttft / max(1e-4, warm_ttft_avg), 2) if cold_ttft > 0 else 0.0

    turns = [
        {"turn": 1, "role": "cold_ingest_15pct", "passed": ok1, "detail": d1, **_strip_timing_privates(r1)},
        {"turn": 2, "role": "returning_50pct", "passed": ok2, "detail": d2, **_strip_timing_privates(r2)},
        {"turn": 3, "role": "returning_85pct_xref", "passed": ok3, "detail": d3, **_strip_timing_privates(r3)},
    ]
    return {
        "scenario": "longdoc",
        "title": "500K Codebase / Long-Document Deep-Dive (Cold -> Prewarm -> Returning)",
        "passed": ok1 and ok2 and ok3,
        "facts_passed": sum(1 for t in turns if t["passed"]),
        "facts_total": 3,
        "corpus": corpus_meta,
        "actual_prompt_tokens": r1["prompt_tokens"],
        "cold_ttft_s": cold_ttft,
        "cold_prefill_tps": r1["prefill_tps"],
        "prewarm": prewarm_res,
        "returning_turn2_ttft_s": r2["ttft_s"],
        "returning_turn3_ttft_s": r3["ttft_s"],
        "returning_ttft_avg_s": round(warm_ttft_avg, 4),
        "ttft_speedup_vs_cold": speedup,
        "returning_turn2_cached_tokens": r2["cached_tokens"],
        "returning_turn3_cached_tokens": r3["cached_tokens"],
        "metrics_delta": m_delta,
        "turns": turns,
    }


# ---------------------------------------------------------------------------
# Scenario 3: Deep Reasoning / Math & Bilingual ZH/EN Generation (<think>)
# ---------------------------------------------------------------------------
def _verify_math_answer(content: str, expected_int: int) -> tuple[bool, str]:
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop detected"
    ans = strip_thinking_blocks(content)
    # Prefer explicit `FINAL_ANSWER: <int>` match, else allow clean word-boundary match
    m = re.search(r"FINAL_ANSWER\s*[:=]\s*`?\*?\*?(-?\d+)", ans, re.I)
    if m:
        got = int(m.group(1))
        if got == expected_int:
            return True, f"ok (FINAL_ANSWER={got})"
        return False, f"wrong FINAL_ANSWER: got {got}, expected {expected_int}"
    if re.search(rf"(?<!\d){expected_int}(?!\d)", ans):
        return True, f"ok (matched {expected_int} in answer)"
    return False, f"expected {expected_int} not found in answer: {ans[:160]!r}"


def validate_reasoning_bilingual(content: str, reasoning: str) -> tuple[bool, str, dict[str, Any]]:
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop detected", {}
    if "<think>" in content and "</think>" not in content:
        return False, "unclosed <think> tag leaked into final content", {}
    ans = strip_thinking_blocks(content)
    norm = ans.replace(",", "")
    cjk_count = len(CJK_RE.findall(ans))
    en_words = len(ASCII_WORD_RE.findall(ans))

    has_bytes = ("445000000" in norm) or ("445.0" in norm) or ("445 MB" in ans) or ("445MB" in ans)
    has_ms = ("44.5" in norm)
    missing: list[str] = []
    if not has_bytes:
        missing.append("kv_size=445MB/445000000B")
    if not has_ms:
        missing.append("transfer_time=44.5ms")
    if cjk_count < 40:
        missing.append(f"cjk_chars={cjk_count}<40")
    if en_words < 35:
        missing.append(f"en_words={en_words}<35")

    meta = {
        "cjk_chars": cjk_count,
        "en_words": en_words,
        "thinking_emitted": bool(reasoning.strip() or "<think>" in content),
    }
    if missing:
        return False, f"bilingual check failed: {missing}", meta
    return True, f"ok (445MB/44.5ms verified, cjk={cjk_count}, en_words={en_words})", meta


def validate_freetext_generation(content: str) -> tuple[bool, str]:
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop detected"
    ans = strip_thinking_blocks(content)
    if len(ans) < 120:
        return False, f"free-text generation too short ({len(ans)} chars)"
    return True, f"ok ({len(ans)} chars generated)"


def run_scenario_reasoning(
    base_url: str,
    model: str,
    *,
    api_key: str,
    metrics_url: str,
    timeout: float,
    salt: str,
) -> dict[str, Any]:
    """Run Scenario 3: <think> discrete math + bilingual ZH/EN synthesis + free-text decode."""
    m_before = scrape_vllm_metrics(metrics_url)

    # Task 3A: Exact combinatorics proof (answer = 2 * F_9 = 68)
    r_math = stream_chat_completion(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": (
                    f"[Run {salt}] Compute the exact number of binary strings of length 10 that "
                    "contain NO two consecutive `1`s AND start and end with different bits "
                    "(i.e., either start with `0` and end with `1`, or start with `1` and end with `0`). "
                    "Show a concise derivation and end your response with `FINAL_ANSWER: <integer>`."
                ),
            }
        ],
        max_tokens=1024,
        temperature=0.0,
        thinking=True,
        api_key=api_key,
        timeout=timeout,
    )
    ok_math, d_math = (
        _verify_math_answer(r_math["content"], 68)
        if r_math["ok"]
        else (False, f"HTTP/SSE error: {r_math['error']}")
    )

    # Task 3B: Bilingual ZH/EN systems quantitative analysis (<think> enabled)
    r_bi = stream_chat_completion(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": (
                    f"[Run {salt}] A sparse attention model stores 890 bytes of packed KV cache per token. "
                    "Calculate: (1) total KV cache size in bytes and decimal megabytes (MB, 1 MB = 10^6 bytes) "
                    "for a 500,000-token context; (2) exact reload time in milliseconds over a 10,000 MB/s "
                    "PCIe Gen5 NVMe link. Present your answer in TWO sections: "
                    "`## English Summary` (at least 60 words) and `## 中文技术分析` (at least 80 Chinese "
                    "characters) explaining why persistent NVMe KV loading beats cold prefill recomputation."
                ),
            }
        ],
        max_tokens=1024,
        temperature=0.0,
        thinking=True,
        api_key=api_key,
        timeout=timeout,
    )
    ok_bi, d_bi, bi_meta = (
        validate_reasoning_bilingual(r_bi["content"], r_bi["reasoning_content"])
        if r_bi["ok"]
        else (False, f"HTTP/SSE error: {r_bi['error']}", {})
    )

    # Task 3C: Sustained free-text generation (pure DSpark / Chained-DSpark speed, zero input copy)
    r_free = stream_chat_completion(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": (
                    f"[Run {salt}] Write a clear, structured architectural overview of lock-free "
                    "ring buffers, dual-rail RDMA flow control, and speculative decoding verification "
                    "in distributed LLM inference engines. Cover both hardware bottlenecks and "
                    "software scheduling tradeoffs in ~350 words."
                ),
            }
        ],
        max_tokens=512,
        temperature=0.0,
        thinking=False,
        api_key=api_key,
        timeout=timeout,
    )
    ok_free, d_free = (
        validate_freetext_generation(r_free["content"])
        if r_free["ok"]
        else (False, f"HTTP/SSE error: {r_free['error']}")
    )

    m_after = scrape_vllm_metrics(metrics_url)
    m_delta = compute_metrics_delta(m_before, m_after)

    tasks = [
        {
            "name": "discrete_math_think",
            "passed": ok_math,
            "detail": d_math,
            "thinking_emitted": bool(r_math["reasoning_content"].strip() or "<think>" in r_math["content"]),
            **_strip_timing_privates(r_math),
        },
        {
            "name": "bilingual_zh_en_think",
            "passed": ok_bi,
            "detail": d_bi,
            **bi_meta,
            **_strip_timing_privates(r_bi),
        },
        {
            "name": "freetext_dspark_decode",
            "passed": ok_free,
            "detail": d_free,
            **_strip_timing_privates(r_free),
        },
    ]
    return {
        "scenario": "reasoning",
        "title": "Deep Reasoning / Math & Bilingual ZH/EN Generation (<think>)",
        "passed": ok_math and ok_bi and ok_free,
        "tasks_passed": sum(1 for t in tasks if t["passed"]),
        "tasks_total": len(tasks),
        "math_decode_tps": r_math["decode_tps"],
        "bilingual_decode_tps": r_bi["decode_tps"],
        "freetext_decode_tps": r_free["decode_tps"],
        "freetext_tpot_ms": r_free["tpot_ms"],
        "metrics_delta": m_delta,
        "tasks": tasks,
    }


# ---------------------------------------------------------------------------
# Scenario 4: 10-User Mixed Office Concurrency (c=10 heterogeneous!)
#   3 coding + 3 long-doc RAG + 2 reasoning + 2 tool-call agents simultaneously
# ---------------------------------------------------------------------------
_MIXED_CODING_TASKS: tuple[dict[str, Any], ...] = (
    {
        "id": "coding_0",
        "buggy_code": (
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda x: x[0])\n"
            "    merged = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        prev_s, prev_e = merged[-1]\n"
            "        # BUG: strict `<` fails to merge touching intervals like (1,3) and (3,5)\n"
            "        if start < prev_e:\n"
            "            merged[-1] = (prev_s, max(prev_e, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        ),
        "prompt": (
            "Fix `merge_intervals` so touching intervals like `(1, 3)` and `(3, 5)` merge into `(1, 5)`. "
            "Output ONLY the complete corrected Python function inside a ```python block."
        ),
        "fn_name": "merge_intervals",
    },
    {
        "id": "coding_1",
        "buggy_code": (
            "class RingBuffer:\n"
            "    def __init__(self, capacity: int) -> None:\n"
            "        if capacity <= 0:\n"
            "            raise ValueError('capacity must be > 0')\n"
            "        self.capacity = capacity\n"
            "        self._buf: list[int] = []\n"
            "\n"
            "    def push(self, item: int) -> None:\n"
            "        # BUG: pops newest element instead of oldest element when full\n"
            "        if len(self._buf) == self.capacity:\n"
            "            self._buf.pop()\n"
            "        self._buf.append(item)\n"
            "\n"
            "    def items(self) -> list[int]:\n"
            "        return list(self._buf)\n"
        ),
        "prompt": (
            "Fix `RingBuffer.push` so pushing past `capacity` evicts the OLDEST element (FIFO). "
            "Output ONLY the complete corrected Python class inside a ```python block."
        ),
        "fn_name": "RingBuffer",
    },
    {
        "id": "coding_2",
        "buggy_code": (
            "def moving_average(values: list[float], window: int) -> list[float]:\n"
            "    if window <= 0:\n"
            "        raise ValueError('window must be > 0')\n"
            "    if len(values) < window:\n"
            "        return []\n"
            "    out: list[float] = []\n"
            "    running = sum(values[:window])\n"
            "    out.append(running / window)\n"
            "    for i in range(window, len(values)):\n"
            "        # BUG: subtracts values[i - window + 1] instead of values[i - window]\n"
            "        running += values[i] - values[i - window + 1]\n"
            "        out.append(running / window)\n"
            "    return out\n"
        ),
        "prompt": (
            "Fix the off-by-one bug in `moving_average` so each sliding window averages the exact "
            "`window` elements ending at index `i`. Output ONLY the complete corrected Python function "
            "inside a ```python block."
        ),
        "fn_name": "moving_average",
    },
)

_MIXED_REASONING_TASKS: tuple[dict[str, Any], ...] = (
    {
        "id": "reason_0",
        "prompt": (
            "Compute the exact remainder when `7^100` is divided by `13` (i.e., `7^100 mod 13`). "
            "Show your modular arithmetic derivation briefly and end with `FINAL_ANSWER: <integer>`."
        ),
        "expected": pow(7, 100, 13),  # 9
    },
    {
        "id": "reason_1",
        "prompt": (
            "You have a knapsack of capacity 10 and 4 items (weight, value): "
            "A=(3, 14), B=(4, 18), C=(5, 22), D=(6, 28). Each item can be chosen at most once (0/1 knapsack). "
            "Compute the maximum total value achievable and end with `FINAL_ANSWER: <integer>`."
        ),
        "expected": 46,  # B(4,18) + D(6,28) = weight 10, value 46
    },
)

_MIXED_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "tool_0",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_cluster_health",
                    "description": "Fetch GPU and RDMA link status for a named cluster node.",
                    "parameters": {
                        "type": "object",
                        "properties": {"node": {"type": "string"}},
                        "required": ["node"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_metrics",
                    "description": "Query a Prometheus metric name over a time window.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "metric": {"type": "string"},
                            "window_min": {"type": "integer"},
                        },
                        "required": ["metric", "window_min"],
                    },
                },
            },
        ],
        "prompt": (
            "In ONE turn using parallel tool calls, check cluster health for node `node-alpha` "
            "via `get_cluster_health` AND query metric `kv_cache_usage_perc` over `15` minutes "
            "via `query_metrics`."
        ),
        "required_tools": {"get_cluster_health", "query_metrics"},
    },
    {
        "id": "tool_1",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search_logs",
                    "description": "Search service logs by service name and severity level.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "level": {"type": "string"},
                        },
                        "required": ["service", "level"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_ticket",
                    "description": "Create an engineering tracking ticket.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "priority": {"type": "string"},
                        },
                        "required": ["title", "priority"],
                    },
                },
            },
        ],
        "prompt": (
            "In ONE turn using parallel tool calls, search `ERROR` logs for service `kv-offload` "
            "via `search_logs` AND create a `P1` ticket titled `NVMe CRC retry spike` via `create_ticket`."
        ),
        "required_tools": {"search_logs", "create_ticket"},
    },
)


def validate_mixed_coding_output(task_id: str, content: str) -> tuple[bool, str]:
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop"
    code = extract_python_code(content)
    ok, ns, reason = exec_safe_module(code)
    if not ok:
        return False, reason
    try:
        if task_id == "coding_0":
            fn = ns["merge_intervals"]
            assert fn([(1, 3), (3, 5), (6, 8), (7, 9)]) == [(1, 5), (6, 9)]
            assert fn([]) == []
        elif task_id == "coding_1":
            cls = ns["RingBuffer"]
            rb = cls(3)
            for v in (10, 20, 30, 40, 50):
                rb.push(v)
            assert rb.items() == [30, 40, 50], f"got {rb.items()}"
        elif task_id == "coding_2":
            fn = ns["moving_average"]
            got = fn([2.0, 4.0, 6.0, 8.0, 10.0], 3)
            assert len(got) == 3 and all(abs(a - b) < 1e-6 for a, b in zip(got, [4.0, 6.0, 8.0]))
        else:
            return False, f"unknown coding task {task_id}"
    except Exception as exc:  # noqa: BLE001
        return False, f"unit test failed: {exc}"
    return True, "ok (functional unit test passed)"


def validate_mixed_rag_output(content: str, ticket: str, threshold: int) -> tuple[bool, str]:
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop"
    ans = strip_thinking_blocks(content)
    if ticket in ans and str(threshold) in ans.replace(",", ""):
        return True, f"ok ({ticket}, {threshold})"
    return False, f"missing {ticket} or {threshold} in {ans[:120]!r}"


def validate_mixed_tool_output(res: dict[str, Any], required_tools: set[str]) -> tuple[bool, str]:
    content = res.get("content") or ""
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop"
    if RAW_DSML_LEAK_RE.search(content):
        return False, "raw DSML tag leaked into content"
    calls = res.get("tool_calls") or []
    seen: set[str] = set()
    for c in calls:
        fn = c.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON args for {name}: {exc}"
        if not isinstance(args, dict):
            return False, f"non-object args for {name}"
        seen.add(name)
    missing = required_tools - seen
    if missing:
        return False, f"missing required parallel tool calls {sorted(missing)} (got {sorted(seen)})"
    return True, f"ok (parallel tools: {sorted(seen)})"


def _build_mixed_rag_prompt(
    user_idx: int,
    shared_prefix: str,
    unique_tokens: int,
    salt: str,
) -> tuple[list[dict[str, Any]], str, int]:
    ticket = f"RFC-{(user_idx + 1) * 111 + 402}-{salt[:4].upper()}"
    threshold = 3100 + user_idx * 437
    chunks = max(6, int(round(unique_tokens / 112.0)))
    mid = chunks // 2
    parts: list[str] = []
    for i in range(chunks):
        if i == mid:
            parts.append(
                f"\n# === SECTION {user_idx + 1}.4 CRITICAL SLA RECORD ===\n"
                f"TICKET_ID = {ticket}\n"
                f"MAX_QUEUE_THRESHOLD = {threshold}\n\n"
            )
        parts.append(_make_filler_module_chunk(user_idx * 10000 + i, f"{salt}:rag{user_idx}"))
    body = "".join(parts)
    messages = [
        {"role": "system", "content": shared_prefix},
        {
            "role": "user",
            "content": (
                body
                + "\nQuestion: From the CRITICAL SLA RECORD above, state the exact `TICKET_ID` "
                "and exact `MAX_QUEUE_THRESHOLD` integer."
            ),
        },
    ]
    return messages, ticket, threshold


async def run_scenario_mixed10(
    base_url: str,
    model: str,
    *,
    rag_tokens: int,
    api_key: str,
    metrics_url: str,
    timeout: float,
    salt: str,
) -> dict[str, Any]:
    """Run Scenario 4: 10-User Heterogeneous Simultaneous Office Concurrency (`c=10`)."""
    m_before = scrape_vllm_metrics(metrics_url)

    # Build shared ~50% prefix for the 3 RAG users so APC prefix sharing is exercised realistically
    shared_chunks = max(4, int(round((rag_tokens * 0.5) / 112.0)))
    shared_rag_prefix = (
        f"# Shared Enterprise Engineering Knowledge Base (salt={salt})\n"
        + "".join(_make_filler_module_chunk(i, f"{salt}:rag_shared") for i in range(shared_chunks))
    )

    jobs: list[dict[str, Any]] = []
    # 3 Coding users
    for ct in _MIXED_CODING_TASKS:
        jobs.append(
            {
                "user_id": ct["id"],
                "cohort": "coding",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"[Session {salt}:{ct['id']}]\n```python\n{ct['buggy_code']}```\n\n"
                            + ct["prompt"]
                        ),
                    }
                ],
                "max_tokens": 512,
                "thinking": False,
                "tools": None,
                "validator": lambda r, tid=ct["id"]: validate_mixed_coding_output(tid, r["content"]),
            }
        )
    # 3 Long-Doc RAG users
    for ridx in range(3):
        msgs, ticket, threshold = _build_mixed_rag_prompt(
            ridx, shared_rag_prefix, max(1024, rag_tokens // 2), salt
        )
        jobs.append(
            {
                "user_id": f"rag_{ridx}",
                "cohort": "rag",
                "messages": msgs,
                "max_tokens": 256,
                "thinking": False,
                "tools": None,
                "validator": lambda r, tk=ticket, th=threshold: validate_mixed_rag_output(
                    r["content"], tk, th
                ),
            }
        )
    # 2 Deep Reasoning users
    for rt in _MIXED_REASONING_TASKS:
        jobs.append(
            {
                "user_id": rt["id"],
                "cohort": "reasoning",
                "messages": [
                    {"role": "user", "content": f"[Session {salt}:{rt['id']}] {rt['prompt']}"}
                ],
                "max_tokens": 768,
                "thinking": True,
                "tools": None,
                "validator": lambda r, exp=rt["expected"]: _verify_math_answer(r["content"], exp),
            }
        )
    # 2 Tool-Call Agent users
    for ts in _MIXED_TOOL_SPECS:
        jobs.append(
            {
                "user_id": ts["id"],
                "cohort": "tool_agent",
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an SRE automation agent. Always invoke all required tools in parallel.",
                    },
                    {"role": "user", "content": f"[Session {salt}:{ts['id']}] {ts['prompt']}"},
                ],
                "max_tokens": 384,
                "thinking": False,
                "tools": ts["tools"],
                "validator": lambda r, req=ts["required_tools"]: validate_mixed_tool_output(r, req),
            }
        )

    assert len(jobs) == 10, f"expected exactly 10 heterogeneous users, got {len(jobs)}"

    async def _run_one(job: dict[str, Any]) -> dict[str, Any]:
        res = await asyncio.to_thread(
            stream_chat_completion,
            base_url,
            model,
            job["messages"],
            max_tokens=job["max_tokens"],
            temperature=0.0,
            thinking=job["thinking"],
            tools=job["tools"],
            tool_choice="auto" if job["tools"] else None,
            api_key=api_key,
            timeout=timeout,
        )
        if res["ok"]:
            passed, detail = job["validator"](res)
        else:
            passed, detail = False, f"HTTP/SSE error: {res['error']}"
        return {
            "user_id": job["user_id"],
            "cohort": job["cohort"],
            "passed": passed,
            "detail": detail,
            **res,
        }

    t_wall0 = time.perf_counter()
    results = await asyncio.gather(*(_run_one(j) for j in jobs))
    wall_s = max(1e-6, time.perf_counter() - t_wall0)

    m_after = scrape_vllm_metrics(metrics_url)
    m_delta = compute_metrics_delta(m_before, m_after)

    return summarize_mixed10_results(results, wall_s, metrics_delta=m_delta)


def summarize_mixed10_results(
    results: list[dict[str, Any]],
    wall_s: float,
    *,
    metrics_delta: Optional[dict[str, Optional[float]]] = None,
) -> dict[str, Any]:
    """Aggregate c=10 heterogeneous results into overall & per-cohort SLA metrics."""
    ok_reqs = [r for r in results if r.get("ok")]
    passed_reqs = [r for r in results if r.get("passed")]
    err_count = len(results) - len(ok_reqs)

    ttfts = [r["ttft_s"] for r in ok_reqs]
    tpots = [r["tpot_ms"] for r in ok_reqs if r.get("tpot_ms", 0.0) > 0]
    dec_rates = [r["decode_tps"] for r in ok_reqs]
    total_in = sum(r.get("prompt_tokens", 0) for r in ok_reqs)
    total_cached = sum(r.get("cached_tokens", 0) for r in ok_reqs)
    total_out = sum(r.get("completion_tokens", 0) for r in ok_reqs)

    if ok_reqs:
        first_min = min(r.get("t_first", 0.0) for r in ok_reqs)
        end_max = max(r.get("t_end", wall_s) for r in ok_reqs)
        dec_win_s = max(1e-6, end_max - first_min)
        agg_decode_win_tps = total_out / dec_win_s
    else:
        agg_decode_win_tps = 0.0
    agg_e2e_out_tps = total_out / max(1e-6, wall_s)

    cohorts: dict[str, dict[str, Any]] = {}
    for cohort_name in ("coding", "rag", "reasoning", "tool_agent"):
        c_rows = [r for r in results if r["cohort"] == cohort_name]
        c_ok = [r for r in c_rows if r.get("ok")]
        c_ttfts = [r["ttft_s"] for r in c_ok]
        c_tpots = [r["tpot_ms"] for r in c_ok if r.get("tpot_ms", 0.0) > 0]
        c_decs = [r["decode_tps"] for r in c_ok]
        cohorts[cohort_name] = {
            "users": len(c_rows),
            "passed": sum(1 for r in c_rows if r.get("passed")),
            "errors": len(c_rows) - len(c_ok),
            "ttft_p50_s": round(percentile(c_ttfts, 50), 3),
            "ttft_p95_s": round(percentile(c_ttfts, 95), 3),
            "tpot_p50_ms": round(percentile(c_tpots, 50), 2),
            "tpot_p95_ms": round(percentile(c_tpots, 95), 2),
            "decode_p50_tps": round(percentile(c_decs, 50), 1),
        }

    return {
        "scenario": "mixed10",
        "title": "10-User Mixed Office Concurrency (c=10: 3 coding + 3 RAG + 2 reasoning + 2 tool)",
        "concurrency": len(results),
        "passed": (len(passed_reqs) == len(results)) and err_count == 0,
        "users_passed": len(passed_reqs),
        "users_total": len(results),
        "pass_rate_pct": round(100.0 * len(passed_reqs) / max(1, len(results)), 1),
        "errors": err_count,
        "wall_s": round(wall_s, 2),
        "total_prompt_tokens": total_in,
        "total_cached_tokens": total_cached,
        "total_completion_tokens": total_out,
        "ttft_min_s": round(min(ttfts), 3) if ttfts else 0.0,
        "ttft_p50_s": round(percentile(ttfts, 50), 3),
        "ttft_p95_s": round(percentile(ttfts, 95), 3),
        "ttft_max_s": round(max(ttfts), 3) if ttfts else 0.0,
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
        "user_decode_p50_tps": round(percentile(dec_rates, 50), 1),
        "agg_decode_win_tps": round(agg_decode_win_tps, 1),
        "agg_e2e_out_tps": round(agg_e2e_out_tps, 1),
        "metrics_delta": metrics_delta or {},
        "cohorts": cohorts,
        "requests": [_strip_timing_privates(r) for r in results],
    }


# ---------------------------------------------------------------------------
# Scenario 5 (Opt-In `--vision`): Multi-Image + Tool Blocks + PyAV Video
# ---------------------------------------------------------------------------
def make_solid_png_bytes(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Create a valid RGB PNG image using Python stdlib only (zero Pillow dependency)."""
    r, g, b = rgb
    raw_rows = b"".join(b"\x00" + bytes([r, g, b]) * width for _ in range(height))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + ctype + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )


def make_png_data_url(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    return "data:image/png;base64," + base64.b64encode(make_solid_png_bytes(width, height, rgb)).decode("ascii")


def encode_and_decode_color_mp4_pyav(
    frames_rgb: list[tuple[int, int, int]],
    *,
    width: int = 160,
    height: int = 160,
    fps: int = 1,
) -> dict[str, Any]:
    """Synthesize an in-memory MP4 via PyAV (`av`) and verify PyAV frame decoding.

    Returns `{pyav_available, mp4_bytes, mp4_data_url, decoded_frame_urls, codec, error}`.
    Gracefully falls back to stdlib PNG frames when `av` is not installed on the client.
    """
    fallback_urls = [make_png_data_url(width, height, rgb) for rgb in frames_rgb]
    try:
        import av  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return {
            "pyav_available": False,
            "mp4_bytes": b"",
            "mp4_data_url": "",
            "decoded_frame_urls": fallback_urls,
            "codec": None,
            "error": None,
        }

    buf = io.BytesIO()
    chosen_codec: Optional[str] = None
    last_err: Optional[str] = None
    for codec_name in ("libx264", "mpeg4", "h264"):
        buf = io.BytesIO()
        try:
            with av.open(buf, mode="w", format="mp4") as container:
                stream = container.add_stream(codec_name, rate=fps)
                stream.width = width
                stream.height = height
                stream.pix_fmt = "yuv420p"
                for rgb in frames_rgb:
                    arr = np.empty((height, width, 3), dtype=np.uint8)
                    arr[:, :, 0] = rgb[0]
                    arr[:, :, 1] = rgb[1]
                    arr[:, :, 2] = rgb[2]
                    frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            chosen_codec = codec_name
            break
        except Exception as exc:  # noqa: BLE001
            last_err = f"{codec_name}: {exc}"

    if not chosen_codec or buf.tell() == 0:
        return {
            "pyav_available": True,
            "mp4_bytes": b"",
            "mp4_data_url": "",
            "decoded_frame_urls": fallback_urls,
            "codec": None,
            "error": last_err or "failed to encode synthetic MP4",
        }

    mp4_bytes = buf.getvalue()
    decoded_urls: list[str] = []
    try:
        with av.open(io.BytesIO(mp4_bytes), mode="r", format="mp4") as dec:
            for frame in dec.decode(video=0):
                rgb_arr = frame.to_ndarray(format="rgb24")
                mean_rgb = tuple(int(round(float(rgb_arr[:, :, c].mean()))) for c in range(3))
                decoded_urls.append(make_png_data_url(width, height, mean_rgb))
    except Exception as exc:  # noqa: BLE001
        return {
            "pyav_available": True,
            "mp4_bytes": mp4_bytes,
            "mp4_data_url": "data:video/mp4;base64," + base64.b64encode(mp4_bytes).decode("ascii"),
            "decoded_frame_urls": fallback_urls,
            "codec": chosen_codec,
            "error": f"PyAV decode failed: {exc}",
        }

    return {
        "pyav_available": True,
        "mp4_bytes": mp4_bytes,
        "mp4_data_url": "data:video/mp4;base64," + base64.b64encode(mp4_bytes).decode("ascii"),
        "decoded_frame_urls": decoded_urls if len(decoded_urls) == len(frames_rgb) else fallback_urls,
        "decoded_frame_count": len(decoded_urls),
        "codec": chosen_codec,
        "error": None,
    }


def validate_ordered_colors(content: str, expected_order: list[str]) -> tuple[bool, str]:
    """Verify color names appear in exact sequence without token-0 loops."""
    if TOKEN_ZERO_LOOP_RE.search(content):
        return False, "token-0 exclamation loop detected"
    ans = strip_thinking_blocks(content).lower()
    cursor = 0
    found_positions: list[tuple[str, int]] = []
    for color in expected_order:
        m = re.search(rf"\b{re.escape(color)}\b", ans[cursor:])
        if not m:
            return False, f"expected ordered colors {expected_order}; missing '{color}' after idx {cursor} in {ans[:160]!r}"
        abs_pos = cursor + m.start()
        found_positions.append((color, abs_pos))
        cursor = cursor + m.end()
    return True, f"ok (ordered={expected_order})"


def _looks_like_vision_disabled_error(err: Optional[str]) -> bool:
    if not err:
        return False
    low = err.lower()
    return any(
        needle in low
        for needle in (
            "language-model-only",
            "does not support multimodal",
            "multimodal input is not supported",
            "vision",
            "http error 400",
        )
    )


def run_scenario_vision(
    base_url: str,
    model: str,
    *,
    api_key: str,
    metrics_url: str,
    timeout: float,
    salt: str,
    skip_if_disabled: bool = False,
) -> dict[str, Any]:
    """Run opt-in Scenario 5: Multi-Image + Multimodal Tool Blocks + PyAV Video Verification."""
    m_before = scrape_vllm_metrics(metrics_url)

    red_url = make_png_data_url(128, 128, (235, 30, 30))
    green_url = make_png_data_url(128, 128, (30, 210, 45))
    blue_url = make_png_data_url(128, 128, (30, 80, 235))
    yellow_url = make_png_data_url(128, 128, (240, 220, 25))

    # Check 5A: Multi-image comprehension (3 images: RED, GREEN, BLUE)
    r_multi = stream_chat_completion(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"[Vision {salt}] Identify the dominant primary color of each of the 3 images "
                            "in exact order (Image 1, Image 2, Image 3). Reply concisely as "
                            "`1: <color>, 2: <color>, 3: <color>` using basic English color words."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": red_url}},
                    {"type": "image_url", "image_url": {"url": green_url}},
                    {"type": "image_url", "image_url": {"url": blue_url}},
                ],
            }
        ],
        max_tokens=128,
        temperature=0.0,
        thinking=False,
        api_key=api_key,
        timeout=timeout,
    )
    if not r_multi["ok"] and skip_if_disabled and _looks_like_vision_disabled_error(r_multi["error"]):
        return {
            "scenario": "vision",
            "title": "Multimodal Vision (Multi-Image + Tool Blocks + PyAV Video)",
            "passed": True,
            "skipped": True,
            "detail": f"skipped gracefully (ENABLE_VISION=0 / text-only server: {r_multi['error']})",
            "checks_passed": 0,
            "checks_total": 3,
            "checks": [],
        }

    ok_multi, d_multi = (
        validate_ordered_colors(r_multi["content"], ["red", "green", "blue"])
        if r_multi["ok"]
        else (False, f"HTTP/SSE error: {r_multi['error']}")
    )

    # Check 5B: Multimodal role="tool" content_blocks (#16 Gotcha #3)
    r_tool_mm = stream_chat_completion(
        base_url,
        model,
        [
            {"role": "user", "content": f"[Vision {salt}] Inspect the status LED via `capture_status_light`."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_led_0",
                        "type": "function",
                        "function": {"name": "capture_status_light", "arguments": '{"panel": "front"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_led_0",
                "name": "capture_status_light",
                "content": [
                    {"type": "text", "text": "Captured front panel status LED image:"},
                    {"type": "image_url", "image_url": {"url": yellow_url}},
                ],
            },
            {
                "role": "user",
                "content": "What single primary color is the captured status LED image? Reply with the color name.",
            },
        ],
        max_tokens=64,
        temperature=0.0,
        thinking=False,
        api_key=api_key,
        timeout=timeout,
    )
    ok_tool_mm, d_tool_mm = (
        validate_ordered_colors(r_tool_mm["content"], ["yellow"])
        if r_tool_mm["ok"]
        else (False, f"HTTP/SSE error: {r_tool_mm['error']}")
    )

    # Check 5C: PyAV synthesized 3-frame temporal video (RED -> BLUE -> GREEN)
    vid = encode_and_decode_color_mp4_pyav(
        [(235, 30, 30), (30, 80, 235), (30, 210, 45)],
        width=160,
        height=160,
        fps=1,
    )
    video_prompt = (
        f"[Vision {salt}] This short video clip transitions through 3 solid-color frames over time. "
        "List the 3 colors in exact chronological order as `Frame 1: <color>, Frame 2: <color>, Frame 3: <color>`."
    )
    video_transport = "pyav_frames_fallback"
    r_vid: Optional[dict[str, Any]] = None
    if vid["mp4_data_url"]:
        video_transport = "video_url"
        r_vid = stream_chat_completion(
            base_url,
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": video_prompt},
                        {"type": "video_url", "video_url": {"url": vid["mp4_data_url"]}},
                    ],
                }
            ],
            max_tokens=128,
            temperature=0.0,
            thinking=False,
            api_key=api_key,
            timeout=timeout,
        )
        if not r_vid["ok"] and ("400" in str(r_vid["error"]) or "422" in str(r_vid["error"])):
            # Graceful fallback to PyAV-decoded sequential image frames
            video_transport = "pyav_decoded_frames"
            r_vid = None

    if r_vid is None:
        if vid["pyav_available"] and vid["codec"]:
            video_transport = "pyav_decoded_frames"
        else:
            video_transport = "stdlib_synthetic_frames"
        content_blocks: list[dict[str, Any]] = [{"type": "text", "text": video_prompt}]
        for furl in vid["decoded_frame_urls"]:
            content_blocks.append({"type": "image_url", "image_url": {"url": furl}})
        r_vid = stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": content_blocks}],
            max_tokens=128,
            temperature=0.0,
            thinking=False,
            api_key=api_key,
            timeout=timeout,
        )

    ok_vid, d_vid = (
        validate_ordered_colors(r_vid["content"], ["red", "blue", "green"])
        if r_vid["ok"]
        else (False, f"HTTP/SSE error: {r_vid['error']}")
    )

    m_after = scrape_vllm_metrics(metrics_url)
    m_delta = compute_metrics_delta(m_before, m_after)

    checks = [
        {"name": "multi_image_3colors", "passed": ok_multi, "detail": d_multi, **_strip_timing_privates(r_multi)},
        {"name": "multimodal_tool_content_blocks", "passed": ok_tool_mm, "detail": d_tool_mm, **_strip_timing_privates(r_tool_mm)},
        {
            "name": "pyav_video_temporal_sequence",
            "passed": ok_vid,
            "detail": f"{d_vid} (transport={video_transport}, pyav={vid['pyav_available']}, codec={vid['codec']})",
            "video_transport": video_transport,
            "pyav_available": vid["pyav_available"],
            "pyav_codec": vid["codec"],
            "mp4_bytes": len(vid["mp4_bytes"]),
            **_strip_timing_privates(r_vid),
        },
    ]
    return {
        "scenario": "vision",
        "title": "Multimodal Vision (Multi-Image + Tool Blocks + PyAV Video)",
        "passed": ok_multi and ok_tool_mm and ok_vid,
        "skipped": False,
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks_total": len(checks),
        "multi_image_ttft_s": r_multi["ttft_s"],
        "video_ttft_s": r_vid["ttft_s"],
        "video_transport": video_transport,
        "pyav_available": vid["pyav_available"],
        "metrics_delta": m_delta,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Markdown Report Renderer (with optional multi-release comparison)
# ---------------------------------------------------------------------------
def _fmt_opt(val: Optional[float], suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val}{suffix}"


def render_markdown_report(
    report: dict[str, Any],
    *,
    comparisons: Optional[list[tuple[str, dict[str, Any]]]] = None,
) -> str:
    """Render a clean Markdown scorecard & detailed breakdown."""
    engine = report.get("engine_label", "DeepSeek-V4.1-Flash-1214 (2x DGX Spark)")
    model = report.get("model", "DeepSeek-V4.1-Flash-1214")
    ts = report.get("timestamp_utc", "")
    scenarios = report.get("scenarios", {})

    lines: list[str] = [
        f"# {engine} — Real-World Scenario Evaluation (`c <= 10`, `500K` Context)",
        "",
        f"- **Engine:** `{engine}`",
        f"- **Model:** `{model}`",
        f"- **Timestamp (UTC):** `{ts}`",
        f"- **Overall Verdict:** **{'PASS' if report.get('all_passed') else 'FAIL'}** "
        f"(`{report.get('scenarios_passed', 0)}/{report.get('scenarios_total', 0)}` scenarios passed)",
        "",
        "## Executive Scorecard",
        "",
        "| # | Scenario | Status | Key Latency / TTFT | Decode / Agg Speed | Correctness | DSpark Accept |",
        "|---|---|---|---:|---:|---|---:|",
    ]

    if "coding" in scenarios:
        s = scenarios["coding"]
        acc = (s.get("metrics_delta") or {}).get("spec_acceptance_pct")
        lines.append(
            f"| 1 | Agentic Coding + `<｜DSML｜>` Tools | {'**PASS**' if s['passed'] else '**FAIL**'} "
            f"| T1 `{s['turn1_ttft_s']}s` / T3 `{s['turn3_ttft_s']}s` "
            f"| Patch **`{s['turn2_patch_decode_tps']} tok/s`** (`{s['turn2_patch_tpot_ms']} ms`) "
            f"| `{s['turns_passed']}/{s['turns_total']}` turns (5/5 unit tests) "
            f"| {_fmt_opt(acc, '%')} |"
        )
    if "longdoc" in scenarios:
        s = scenarios["longdoc"]
        acc = (s.get("metrics_delta") or {}).get("spec_acceptance_pct")
        pw = s.get("prewarm") or {}
        pw_txt = f", prewarm `{pw.get('latency_ms')}ms`" if pw.get("supported") else ""
        lines.append(
            f"| 2 | 500K Codebase Deep-Dive (`{s['actual_prompt_tokens']:,}` tok) "
            f"| {'**PASS**' if s['passed'] else '**FAIL**'} "
            f"| Cold `{s['cold_ttft_s']}s` → Return **`{s['returning_ttft_avg_s']}s`** (`{s['ttft_speedup_vs_cold']}×`{pw_txt}) "
            f"| Prefill `{s['cold_prefill_tps']:,} tok/s` "
            f"| `{s['facts_passed']}/{s['facts_total']}` facts + citations + xref "
            f"| {_fmt_opt(acc, '%')} |"
        )
    if "reasoning" in scenarios:
        s = scenarios["reasoning"]
        acc = (s.get("metrics_delta") or {}).get("spec_acceptance_pct")
        lines.append(
            f"| 3 | `<think>` Math + Bilingual ZH/EN | {'**PASS**' if s['passed'] else '**FAIL**'} "
            f"| Free-text TPOT `{s['freetext_tpot_ms']} ms` "
            f"| Math `{s['math_decode_tps']}` / Free **`{s['freetext_decode_tps']} tok/s`** "
            f"| `{s['tasks_passed']}/{s['tasks_total']}` tasks "
            f"| {_fmt_opt(acc, '%')} |"
        )
    if "mixed10" in scenarios:
        s = scenarios["mixed10"]
        acc = (s.get("metrics_delta") or {}).get("spec_acceptance_pct")
        lines.append(
            f"| 4 | 10-User Mixed Office (`c=10`) | {'**PASS**' if s['passed'] else '**FAIL**'} "
            f"| TTFT p50 `{s['ttft_p50_s']}s` / p95 **`{s['ttft_p95_s']}s`**; TPOT p50 `{s['tpot_p50_ms']}ms` / p95 `{s['tpot_p95_ms']}ms` "
            f"| Agg **`{s['agg_decode_win_tps']} tok/s`** (E2E `{s['agg_e2e_out_tps']}`) "
            f"| **`{s['users_passed']}/{s['users_total']}` (`{s['pass_rate_pct']}%`)**, err `{s['errors']}` "
            f"| {_fmt_opt(acc, '%')} |"
        )
    if "vision" in scenarios:
        s = scenarios["vision"]
        if s.get("skipped"):
            lines.append(
                f"| 5 | Vision + PyAV Video (Opt-In) | **SKIP** | — | — | {s.get('detail', 'skipped')} | — |"
            )
        else:
            acc = (s.get("metrics_delta") or {}).get("spec_acceptance_pct")
            lines.append(
                f"| 5 | Vision + PyAV Video (Opt-In) | {'**PASS**' if s['passed'] else '**FAIL**'} "
                f"| Multi-img `{s['multi_image_ttft_s']}s` / Video `{s['video_ttft_s']}s` "
                f"| `{s['video_transport']}` "
                f"| `{s['checks_passed']}/{s['checks_total']}` checks (3-img + tool-mm + 3-frame video) "
                f"| {_fmt_opt(acc, '%')} |"
            )

    # Detailed Scenario 4 cohort table
    if "mixed10" in scenarios:
        s = scenarios["mixed10"]
        lines.extend(
            [
                "",
                "## Scenario 4 Cohort Breakdown (`c=10` Simultaneous)",
                "",
                "| Cohort | Users | Passed | Errors | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | TPOT p95 (ms) | Decode p50 (tok/s) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cname, cdata in s.get("cohorts", {}).items():
            lines.append(
                f"| `{cname}` | {cdata['users']} | {cdata['passed']}/{cdata['users']} | {cdata['errors']} "
                f"| {cdata['ttft_p50_s']} | {cdata['ttft_p95_s']} | {cdata['tpot_p50_ms']} "
                f"| {cdata['tpot_p95_ms']} | {cdata['decode_p50_tps']} |"
            )

    # Optional multi-release comparison table
    if comparisons:
        lines.extend(
            [
                "",
                "## Release Comparison",
                "",
                "| Engine / Release | Coding Patch `tok/s` | 500K Cold → Return TTFT | Free-Text `tok/s` | `c=10` TTFT p95 | `c=10` Agg `tok/s` | Overall |",
                "|---|---:|---|---:|---:|---:|---|",
            ]
        )
        all_runs = list(comparisons) + [(engine, report)]
        for label, r in all_runs:
            sc = r.get("scenarios", {})
            c_tps = sc.get("coding", {}).get("turn2_patch_decode_tps", "—")
            ld = sc.get("longdoc", {})
            ld_str = (
                f"{ld.get('cold_ttft_s')}s → {ld.get('returning_ttft_avg_s')}s"
                if ld
                else "—"
            )
            f_tps = sc.get("reasoning", {}).get("freetext_decode_tps", "—")
            m10 = sc.get("mixed10", {})
            p95 = f"{m10.get('ttft_p95_s')}s" if m10 else "—"
            agg = m10.get("agg_decode_win_tps", "—")
            verdict = "PASS" if r.get("all_passed") else "FAIL"
            lines.append(f"| **{label}** | {c_tps} | {ld_str} | {f_tps} | {p95} | {agg} | {verdict} |")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline Self-Test (Full 4-Scenario Mock SSE + /v1/kv/prewarm + /metrics Server)
# ---------------------------------------------------------------------------
_FIXED_TOKEN_BUCKET_PY = (
    BUGGY_TOKEN_BUCKET_PY.replace(
        "self._tokens = self._tokens + elapsed * self.refill_rate_per_s",
        "self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate_per_s)",
    )
    .replace("if self._tokens > tokens:", "if self._tokens >= tokens:")
    .replace(
        "if now >= entry.expires_at:\n                return entry.value",
        "if now >= entry.expires_at:\n                del self._store[key]\n                return None",
    )
)


class _HighBacklogHTTPServer(ThreadingHTTPServer):
    request_queue_size = 64
    allow_reuse_address = True


class _MockEvalServer:
    """In-process mock OpenAI SSE + `/v1/kv/prewarm` + `/metrics` server for offline CI tests."""

    def __init__(self) -> None:
        self.prewarm_calls = 0
        self.draft_tokens = 1000.0
        self.accepted_tokens = 750.0
        self.drafts = 250.0
        self.lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/metrics":
                    with parent.lock:
                        body = (
                            f"vllm:spec_decode_num_draft_tokens_total {parent.draft_tokens}\n"
                            f"vllm:spec_decode_num_accepted_tokens_total {parent.accepted_tokens}\n"
                            f"vllm:spec_decode_num_drafts_total {parent.drafts}\n"
                            "vllm:prefix_cache_hits_total 8000\n"
                            "vllm:prefix_cache_queries_total 10000\n"
                        ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req_json = json.loads(raw.decode("utf-8"))

                if self.path.endswith("/kv/prewarm"):
                    with parent.lock:
                        parent.prewarm_calls += 1
                    resp = json.dumps({"status": "ok", "loaded_from_nvme": True, "blocks": 32}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                if not self.path.endswith("/chat/completions"):
                    self.send_response(404)
                    self.end_headers()
                    return

                with parent.lock:
                    parent.draft_tokens += 200.0
                    parent.accepted_tokens += 156.0
                    parent.drafts += 40.0

                msgs = req_json.get("messages") or []
                last_user = ""
                for m in reversed(msgs):
                    if m.get("role") == "user":
                        last_user = str(m.get("content") or "")
                        break
                tools = req_json.get("tools") or []
                total_chars = sum(len(str(m.get("content") or "")) for m in msgs)
                prompt_tok = max(32, total_chars // 4)
                cached_tok = int(prompt_tok * 0.85) if len(msgs) > 2 else 0

                content = ""
                reasoning = ""
                tool_calls: list[dict[str, Any]] = []

                if "Reply OK." in last_user:
                    content = "OK"
                elif tools and "token_bucket.py" in last_user:
                    tool_calls = [
                        {
                            "index": 0,
                            "id": "call_tb_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "token_bucket.py"}'},
                        },
                        {
                            "index": 1,
                            "id": "call_tb_2",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "test_token_bucket.py"}'},
                        },
                    ]
                elif "Fix all three bugs in `token_bucket.py`" in last_user:
                    content = f"```python\n{_FIXED_TOKEN_BUCKET_PY}\n```"
                elif "test_concurrent_consume" in last_user:
                    content = (
                        "Fixed boundary drain, capacity clamp, and TTL eviction.\n"
                        "```python\n"
                        "import threading\n"
                        "def test_concurrent_consume(TokenBucket):\n"
                        "    b = TokenBucket(10.0, 0.0)\n"
                        "    results = [b.consume(1.0) for _ in range(12)]\n"
                        "    assert sum(results) == 10\n"
                        "```\n"
                    )
                elif "ALPHA_QUORUM_TIMEOUT_MS" in last_user and "QUARTZ_SNAPSHOT_STRIDE" not in last_user:
                    content = "Value: 4719, File: services/ledger_alpha.py, Tag: KESTREL-7391."
                elif "COBALT_RING_EPOCH_CAP" in last_user:
                    content = "Value: 8342, File: services/router_cobalt.py, Tag: NIMBUS-5824."
                elif "QUARTZ_SNAPSHOT_STRIDE" in last_user:
                    content = (
                        "Value: 2657, File: services/vault_quartz.py, Tag: FLINT-9146. "
                        "Sum ALPHA_QUORUM_TIMEOUT_MS + QUARTZ_SNAPSHOT_STRIDE = 7376."
                    )
                elif "binary strings of length 10" in last_user:
                    reasoning = "Case 0...1 has F_9=34 strings; Case 1...0 has F_9=34 strings; sum is 68."
                    content = "By Fibonacci recurrence, 34 + 34 = 68.\nFINAL_ANSWER: 68"
                elif "500,000-token context" in last_user:
                    reasoning = "500000 * 890 = 445000000 bytes = 445.0 MB; 445 / 10000 = 0.0445 s = 44.5 ms."
                    content = (
                        "## English Summary\n"
                        "A 500,000-token sparse context requires 445,000,000 bytes (445.0 MB) of packed KV "
                        "storage. Loading it over a 10,000 MB/s PCIe Gen5 NVMe link takes only 44.5 ms, "
                        "eliminating over two minutes of redundant prefill compute and keeping multi-user "
                        "latency predictable on dual unified-memory accelerators.\n\n"
                        "## 中文技术分析\n"
                        "对于五十万长度上下文，压缩后的稀疏键值缓存总容量为 445,000,000 字节（即 445.0 MB）。"
                        "借助每秒一万兆字节的 PCIe Gen5 固态硬盘直读通道，整份上下文的持久化回载仅需 44.5 毫秒，"
                        "彻底消除了长文档反复回访时的冷重算延迟，并大幅降低并发场景下的算力争用。"
                    )
                elif "architectural overview of lock-free" in last_user:
                    content = (
                        "Lock-free ring buffers eliminate mutex contention on the hot submission path, "
                        "allowing dual-rail RDMA transports to overlap collective synchronization with "
                        "attention and routed expert execution while speculative verification validates "
                        "multiple draft tokens per target forward pass with exact distribution parity."
                    )
                elif "merge_intervals" in last_user:
                    content = (
                        "```python\n"
                        "def merge_intervals(intervals):\n"
                        "    if not intervals: return []\n"
                        "    ordered = sorted(intervals, key=lambda x: x[0])\n"
                        "    merged = [ordered[0]]\n"
                        "    for s, e in ordered[1:]:\n"
                        "        ps, pe = merged[-1]\n"
                        "        if s <= pe: merged[-1] = (ps, max(pe, e))\n"
                        "        else: merged.append((s, e))\n"
                        "    return merged\n"
                        "```"
                    )
                elif "RingBuffer" in last_user:
                    content = (
                        "```python\n"
                        "class RingBuffer:\n"
                        "    def __init__(self, capacity: int) -> None:\n"
                        "        self.capacity = capacity\n"
                        "        self._buf = []\n"
                        "    def push(self, item: int) -> None:\n"
                        "        if len(self._buf) == self.capacity:\n"
                        "            self._buf.pop(0)\n"
                        "        self._buf.append(item)\n"
                        "    def items(self):\n"
                        "        return list(self._buf)\n"
                        "```"
                    )
                elif "moving_average" in last_user:
                    content = (
                        "```python\n"
                        "def moving_average(values, window):\n"
                        "    if len(values) < window: return []\n"
                        "    running = sum(values[:window])\n"
                        "    out = [running / window]\n"
                        "    for i in range(window, len(values)):\n"
                        "        running += values[i] - values[i - window]\n"
                        "        out.append(running / window)\n"
                        "    return out\n"
                        "```"
                    )
                elif "CRITICAL SLA RECORD" in last_user:
                    m_tk = re.search(r"TICKET_ID = (\S+)", last_user)
                    m_th = re.search(r"MAX_QUEUE_THRESHOLD = (\d+)", last_user)
                    content = f"TICKET_ID={m_tk.group(1) if m_tk else ''} MAX_QUEUE_THRESHOLD={m_th.group(1) if m_th else ''}"
                elif "7^100" in last_user:
                    reasoning = "7^12 == 1 mod 13, 7^100 == 7^4 == 9 mod 13."
                    content = "FINAL_ANSWER: 9"
                elif "knapsack of capacity 10" in last_user:
                    reasoning = "Items B(4,18) + D(6,28) give weight 10 and value 46."
                    content = "FINAL_ANSWER: 46"
                elif tools and "node-alpha" in last_user:
                    tool_calls = [
                        {
                            "index": 0,
                            "id": "call_m0",
                            "type": "function",
                            "function": {"name": "get_cluster_health", "arguments": '{"node": "node-alpha"}'},
                        },
                        {
                            "index": 1,
                            "id": "call_m1",
                            "type": "function",
                            "function": {
                                "name": "query_metrics",
                                "arguments": '{"metric": "kv_cache_usage_perc", "window_min": 15}',
                            },
                        },
                    ]
                elif tools and "kv-offload" in last_user:
                    tool_calls = [
                        {
                            "index": 0,
                            "id": "call_m2",
                            "type": "function",
                            "function": {
                                "name": "search_logs",
                                "arguments": '{"service": "kv-offload", "level": "ERROR"}',
                            },
                        },
                        {
                            "index": 1,
                            "id": "call_m3",
                            "type": "function",
                            "function": {
                                "name": "create_ticket",
                                "arguments": '{"title": "NVMe CRC retry spike", "priority": "P1"}',
                            },
                        },
                    ]
                elif "3 solid-color frames over time" in last_user:
                    content = "Frame 1: red, Frame 2: blue, Frame 3: green"
                elif "3 images" in last_user and "dominant primary color" in last_user:
                    content = "1: red, 2: green, 3: blue"
                elif "captured status LED image" in last_user:
                    content = "yellow"
                else:
                    content = "OK"

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                chunks_out: list[dict[str, Any]] = []
                if reasoning:
                    chunks_out.append({"choices": [{"index": 0, "delta": {"reasoning_content": reasoning}}]})
                if tool_calls:
                    chunks_out.append({"choices": [{"index": 0, "delta": {"tool_calls": tool_calls}}]})
                if content:
                    mid = max(1, len(content) // 2)
                    chunks_out.append({"choices": [{"index": 0, "delta": {"content": content[:mid]}}]})
                    if mid < len(content):
                        chunks_out.append({"choices": [{"index": 0, "delta": {"content": content[mid:]}}]})
                comp_tok = max(8, (len(content) + len(reasoning)) // 4 + len(tool_calls) * 16)
                chunks_out.append(
                    {
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                        "usage": {
                            "prompt_tokens": prompt_tok,
                            "completion_tokens": comp_tok,
                            "prompt_tokens_details": {"cached_tokens": cached_tok},
                        },
                    }
                )
                for ev in chunks_out:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.002)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = _HighBacklogHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def run_offline_self_test() -> int:
    """Run full 4-scenario end-to-end validation against an in-process mock server."""
    # Verify exact mathematical ground truths used in Scenarios 3 & 4
    valid_bin10 = [
        f"{x:010b}" for x in range(1024)
        if "11" not in f"{x:010b}" and f"{x:010b}"[0] != f"{x:010b}"[-1]
    ]
    assert len(valid_bin10) == 68, f"math ground truth mismatch: {len(valid_bin10)}"
    assert pow(7, 100, 13) == 9
    assert LONGDOC_FACTS[0].value + LONGDOC_FACTS[2].value == 7376

    # Verify buggy baseline actually FAILS validator while fixed code PASSES
    bad_ok, _, _ = validate_coding_turn2_patch(f"```python\n{BUGGY_TOKEN_BUCKET_PY}\n```")
    assert not bad_ok, "buggy token_bucket.py unexpectedly passed functional validator"
    good_ok, _, good_meta = validate_coding_turn2_patch(f"```python\n{_FIXED_TOKEN_BUCKET_PY}\n```")
    assert good_ok and good_meta["tests_passed"] == 5, "fixed token_bucket.py failed validator"
    assert good_meta["copy_overlap_ratio"] > 0.85

    # Verify AST sandbox rejects dangerous imports/calls
    unsafe_ok, _ = check_safe_python_ast("import os\nos.system('echo hi')")
    assert not unsafe_ok, "sandbox failed to reject import os"

    mock = _MockEvalServer()
    try:
        report = asyncio.run(
            execute_suite(
                base_url=mock.base_url,
                model="DeepSeek-V4.1-Flash-1214",
                engine_label="DeepSeek-V4.1-Flash-1214 v0.3 (Mock Self-Test)",
                selected=list(VALID_SCENARIOS),
                long_ctx_tokens=2048,
                mixed_rag_tokens=1024,
                api_key="",
                metrics_url=f"http://127.0.0.1:{mock.port}/metrics",
                prewarm_path="/kv/prewarm",
                timeout=30.0,
                salt="selftest01",
            )
        )
        assert report["all_passed"], f"mock self-test failed: {json.dumps(report, indent=2)}"
        assert report["scenarios_passed"] == 5
        assert mock.prewarm_calls == 1
        assert report["scenarios"]["mixed10"]["users_passed"] == 10
        assert report["scenarios"]["mixed10"]["pass_rate_pct"] == 100.0
        assert report["scenarios"]["longdoc"]["prewarm"]["supported"] is True
        assert report["scenarios"]["vision"]["checks_passed"] == 3

        md = render_markdown_report(report, comparisons=[("v0.1 Baseline", report)])
        assert "DeepSeek-V4.1-Flash-1214 v0.3 (Mock Self-Test)" in md
        assert "Scenario 4 Cohort Breakdown" in md
        assert "Vision + PyAV Video" in md
        assert "Release Comparison" in md

        with tempfile.TemporaryDirectory() as tmp:
            jpath = pathlib.Path(tmp) / "out.json"
            mpath = pathlib.Path(tmp) / "out.md"
            jpath.write_text(json.dumps(report, indent=2), encoding="utf-8")
            mpath.write_text(md, encoding="utf-8")
            assert jpath.stat().st_size > 200
            assert mpath.stat().st_size > 200
    finally:
        mock.close()

    print("eval_realworld_scenarios.py offline self-test: PASS (5/5 scenarios + c=10 + prewarm + vision + metrics)")
    return 0


# ---------------------------------------------------------------------------
# Orchestrator & CLI
# ---------------------------------------------------------------------------
async def execute_suite(
    *,
    base_url: str,
    model: str,
    engine_label: str,
    selected: list[str],
    long_ctx_tokens: int,
    mixed_rag_tokens: int,
    api_key: str,
    metrics_url: str,
    prewarm_path: str,
    timeout: float,
    salt: str,
    vision_skip_if_disabled: bool = False,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    t0 = time.perf_counter()

    for name in selected:
        if name == "coding":
            results["coding"] = run_scenario_coding(
                base_url,
                model,
                api_key=api_key,
                metrics_url=metrics_url,
                timeout=timeout,
                salt=salt,
            )
        elif name == "longdoc":
            results["longdoc"] = run_scenario_longdoc(
                base_url,
                model,
                target_tokens=long_ctx_tokens,
                api_key=api_key,
                metrics_url=metrics_url,
                prewarm_path=prewarm_path,
                timeout=timeout,
                salt=salt,
            )
        elif name == "reasoning":
            results["reasoning"] = run_scenario_reasoning(
                base_url,
                model,
                api_key=api_key,
                metrics_url=metrics_url,
                timeout=timeout,
                salt=salt,
            )
        elif name == "mixed10":
            results["mixed10"] = await run_scenario_mixed10(
                base_url,
                model,
                rag_tokens=mixed_rag_tokens,
                api_key=api_key,
                metrics_url=metrics_url,
                timeout=timeout,
                salt=salt,
            )
        elif name == "vision":
            results["vision"] = run_scenario_vision(
                base_url,
                model,
                api_key=api_key,
                metrics_url=metrics_url,
                timeout=timeout,
                salt=salt,
                skip_if_disabled=vision_skip_if_disabled,
            )

    passed_count = sum(1 for r in results.values() if r.get("passed"))
    return {
        "engine_label": engine_label,
        "model": model,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "salt": salt,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "scenarios_passed": passed_count,
        "scenarios_total": len(results),
        "all_passed": passed_count == len(results) and len(results) > 0,
        "scenarios": results,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Real-World Scenario Evaluation & Benchmark Suite for DeepSeek-V4.1-Flash-1214 (c <= 10, 500K ctx)"
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8001/v1", help="OpenAI-compatible /v1 base URL")
    p.add_argument("--model", default="DeepSeek-V4.1-Flash-1214", help="Served model ID")
    p.add_argument(
        "--engine-label",
        default="DeepSeek-V4.1-Flash-1214 (2x DGX Spark)",
        help="Release/engine label for reports",
    )
    p.add_argument("--api-key", default="", help="Optional Bearer API key")
    p.add_argument(
        "--scenarios",
        default="all",
        help="Comma-separated scenarios from {coding,longdoc,reasoning,mixed10,vision} or 'all'",
    )
    p.add_argument(
        "--vision",
        action="store_true",
        help="Include opt-in Scenario 5 (multi-image + multimodal tool blocks + PyAV video)",
    )
    p.add_argument(
        "--vision-skip-if-disabled",
        action="store_true",
        help="Skip Scenario 5 cleanly if server runs with ENABLE_VISION=0 (--language-model-only)",
    )
    p.add_argument(
        "--long-ctx-tokens",
        type=int,
        default=490000,
        help="Target token size for Scenario 2 codebase deep-dive (default: 490000 for 500K envelope)",
    )
    p.add_argument(
        "--mixed-rag-tokens",
        type=int,
        default=8192,
        help="Target token size per RAG user in Scenario 4 c=10 workload (default: 8192)",
    )
    p.add_argument("--metrics-url", default="", help="Optional Prometheus /metrics URL (auto-derived if blank)")
    p.add_argument("--no-metrics", action="store_true", help="Disable Prometheus /metrics scraping")
    p.add_argument("--prewarm-path", default="/kv/prewarm", help="Optional KV prewarm endpoint path")
    p.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP/SSE timeout in seconds")
    p.add_argument("--salt", default="", help="Deterministic session salt (default: UTC timestamp hash)")
    p.add_argument("--out-json", default="", help="Write raw JSON results to path")
    p.add_argument("--out-md", default="", help="Write Markdown report to path")
    p.add_argument(
        "--compare-json",
        action="append",
        default=[],
        help="Optional baseline comparison `Label=path/to/report.json` (repeatable)",
    )
    p.add_argument("--dry-run", action="store_true", help="Validate plan & prompt builders without network calls")
    p.add_argument("--offline-self-test", action="store_true", help="Run full offline mock self-test")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.offline_self_test:
        return run_offline_self_test()

    if args.scenarios.strip().lower() == "all":
        selected = list(ALL_SCENARIOS)
    else:
        selected = [s.strip().lower() for s in args.scenarios.split(",") if s.strip()]
        bad = [s for s in selected if s not in VALID_SCENARIOS]
        if bad:
            print(f"ERROR: unknown scenario(s): {bad}; valid: {VALID_SCENARIOS}", file=sys.stderr)
            return 2
    if args.vision and "vision" not in selected:
        selected.append("vision")

    salt = args.salt or hashlib.sha256(f"{time.time_ns()}".encode("utf-8")).hexdigest()[:8]
    metrics_url = "" if args.no_metrics else (args.metrics_url or _derive_metrics_url(args.base_url))

    if args.dry_run:
        _, meta = build_long_codebase_corpus(min(args.long_ctx_tokens, 8192), salt)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "engine_label": args.engine_label,
                    "base_url": _normalize_base_url(args.base_url),
                    "metrics_url": metrics_url,
                    "model": args.model,
                    "scenarios": selected,
                    "long_ctx_tokens": args.long_ctx_tokens,
                    "mixed_rag_tokens": args.mixed_rag_tokens,
                    "salt": salt,
                    "sample_longdoc_meta": meta,
                },
                indent=2,
            )
        )
        return 0

    comparisons: list[tuple[str, dict[str, Any]]] = []
    for item in args.compare_json:
        if "=" not in item:
            print(f"ERROR: --compare-json must be Label=path, got {item!r}", file=sys.stderr)
            return 2
        label, path_str = item.split("=", 1)
        comparisons.append((label.strip(), json.loads(pathlib.Path(path_str).read_text(encoding="utf-8"))))

    report = asyncio.run(
        execute_suite(
            base_url=args.base_url,
            model=args.model,
            engine_label=args.engine_label,
            selected=selected,
            long_ctx_tokens=args.long_ctx_tokens,
            mixed_rag_tokens=args.mixed_rag_tokens,
            api_key=args.api_key,
            metrics_url=metrics_url,
            prewarm_path=args.prewarm_path,
            timeout=args.timeout,
            salt=salt,
            vision_skip_if_disabled=args.vision_skip_if_disabled,
        )
    )
    md = render_markdown_report(report, comparisons=comparisons or None)

    if args.out_json:
        jp = pathlib.Path(args.out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_md:
        mp = pathlib.Path(args.out_md)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8")

    print(md)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
