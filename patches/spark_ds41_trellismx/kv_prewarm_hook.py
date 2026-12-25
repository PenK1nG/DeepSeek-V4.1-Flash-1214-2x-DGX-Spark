# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible ``POST /v1/kv/prewarm`` & ``GET /v1/kv/stats`` FastAPI router hook.

Architecture:
    Registers two lightweight management endpoints on vLLM's FastAPI application
    via ``vllm.entrypoints.launchers.api_server.routers.register_api_routers``
    (including lazy import interception so it attaches cleanly on both co-located
    and Off-Node ``APIServer`` frontends):

      - ``POST /v1/kv/prewarm``:
          Accepts ``{"model": ..., "messages": [...]}`` (or ``"prompt": "..."``),
          optionally ``chat_template_kwargs`` / ``tools``.  Normalizes system-only
          prefix payloads so every 256-token block matches subsequent
          ``/v1/chat/completions`` turns bit-for-bit, dispatches a 1-token
          ``temperature=0`` hydrate call through vLLM's ``OpenAIServingChat``
          (or ``OpenAIServingCompletion``), pulling any persisted NVMe KV blocks
          into GPU RAM (or computing & offloading them if cold), and returns:
          ``{status, model, prompt_tokens, cached_tokens, cache_hit_ratio,
             prefill_tokens_computed, elapsed_ms, cache_source}``.

      - ``GET /v1/kv/stats``:
          Reports cumulative prewarm telemetry plus any co-located
          ``SparkNVMeOffloadingManager`` ring statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import threading
import time
from typing import Any
import zlib

logger = logging.getLogger(__name__)

_ROUTER_HOOK_INSTALLED: bool = False


@dataclass
class KVPrewarmStats:
    """Thread-safe cumulative telemetry for ``POST /v1/kv/prewarm``."""

    requests_total: int = 0
    succeeded_total: int = 0
    errors_total: int = 0
    prompt_tokens_total: int = 0
    cached_tokens_total: int = 0
    last_elapsed_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        hit_ratio = (
            self.cached_tokens_total / self.prompt_tokens_total
            if self.prompt_tokens_total > 0
            else 0.0
        )
        return {
            "requests_total": self.requests_total,
            "succeeded_total": self.succeeded_total,
            "errors_total": self.errors_total,
            "prompt_tokens_total": self.prompt_tokens_total,
            "cached_tokens_total": self.cached_tokens_total,
            "avg_cache_hit_ratio": round(hit_ratio, 4),
            "last_elapsed_ms": round(self.last_elapsed_ms, 2),
        }


_STATS_LOCK = threading.Lock()
_PREWARM_STATS = KVPrewarmStats()


def get_kv_prewarm_stats() -> dict[str, Any]:
    with _STATS_LOCK:
        return _PREWARM_STATS.as_dict()


def reset_kv_prewarm_stats() -> None:
    with _STATS_LOCK:
        _PREWARM_STATS.requests_total = 0
        _PREWARM_STATS.succeeded_total = 0
        _PREWARM_STATS.errors_total = 0
        _PREWARM_STATS.prompt_tokens_total = 0
        _PREWARM_STATS.cached_tokens_total = 0
        _PREWARM_STATS.last_elapsed_ms = 0.0


def normalize_prewarm_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Normalize ``messages`` for prefix hydration without mutating caller input.

    Returns ``(normalized_messages, add_generation_prompt)``.
    For system-only prefix payloads (e.g. ``[{"role": "system", "content": ...}]``
    sent by long-document returning-session prewarmers), keeps the exact
    ``<|begin_of_sentence|><|System|>...`` token prefix with
    ``add_generation_prompt=False`` so every 256-token KV block hashes
    bit-identically to subsequent ``[system, user]`` chat completions.
    """
    copied = [dict(m) for m in messages]
    if not copied:
        return copied, True
    last_role = str(copied[-1].get("role", "")).strip().lower()
    if last_role in ("system", "developer"):
        return copied, False
    return copied, True


def _extract_usage_counts(response_obj: Any) -> tuple[int, int]:
    """Extract ``(prompt_tokens, cached_tokens)`` from a vLLM response or dict."""
    if isinstance(response_obj, dict):
        usage = response_obj.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        ptd = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(
            ptd.get("cached_tokens") or usage.get("cached_tokens") or 0
        )
        return prompt_tokens, cached_tokens

    usage = getattr(response_obj, "usage", None)
    if usage is None:
        return 0, 0
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    ptd = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = 0
    if ptd is not None:
        if isinstance(ptd, dict):
            cached_tokens = int(ptd.get("cached_tokens") or 0)
        else:
            cached_tokens = int(getattr(ptd, "cached_tokens", 0) or 0)
    if cached_tokens == 0:
        cached_tokens = int(getattr(usage, "cached_tokens", 0) or 0)
    return prompt_tokens, cached_tokens


def _resolve_default_model(handler: Any) -> str:
    models = getattr(handler, "models", None)
    if models is not None:
        base_models = getattr(models, "base_model_paths", None) or ()
        if base_models:
            name = getattr(base_models[0], "name", None)
            if name:
                return str(name)
    return os.environ.get("SERVED_MODEL_NAME", "DeepSeek-V4.1-Flash-1214")


async def execute_kv_prewarm(
    payload: dict[str, Any],
    *,
    chat_handler: Any | None = None,
    completion_handler: Any | None = None,
    raw_request: Any | None = None,
    chat_request_cls: Any | None = None,
    completion_request_cls: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    """Core async handler for ``POST /v1/kv/prewarm`` (testable offline without FastAPI)."""
    t0 = time.perf_counter()
    with _STATS_LOCK:
        _PREWARM_STATS.requests_total += 1

    if not isinstance(payload, dict):
        with _STATS_LOCK:
            _PREWARM_STATS.errors_total += 1
        return 400, {"error": "JSON object payload required"}

    messages = payload.get("messages")
    prompt = payload.get("prompt")
    if not messages and prompt is None:
        with _STATS_LOCK:
            _PREWARM_STATS.errors_total += 1
        return 400, {
            "error": "Provide either non-empty 'messages' (chat format) or 'prompt' (string)."
        }

    try:
        if messages is not None:
            if not isinstance(messages, list) or not messages:
                with _STATS_LOCK:
                    _PREWARM_STATS.errors_total += 1
                return 400, {"error": "'messages' must be a non-empty list of message objects."}
            if chat_handler is None:
                with _STATS_LOCK:
                    _PREWARM_STATS.errors_total += 1
                return 503, {"error": "Chat completions handler is not ready."}

            model_name = str(payload.get("model") or _resolve_default_model(chat_handler))
            norm_messages, add_gen_prompt = normalize_prewarm_messages(messages)
            chat_template_kwargs = dict(payload.get("chat_template_kwargs") or {})
            chat_template_kwargs.setdefault("thinking", False)

            prewarm_prio = int(payload.get("priority", 5))
            req_kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": norm_messages,
                "max_tokens": 1,
                "temperature": 0.0,
                "top_p": 1.0,
                "stream": False,
                "priority": prewarm_prio,
                "add_generation_prompt": add_gen_prompt,
                "chat_template_kwargs": chat_template_kwargs,
            }
            if payload.get("tools"):
                req_kwargs["tools"] = payload["tools"]

            if chat_request_cls is None:
                from vllm.entrypoints.openai.chat_completion.protocol import (
                    ChatCompletionRequest as _ChatReqCls,
                )

                chat_request_cls = _ChatReqCls

            try:
                req_obj = chat_request_cls(**req_kwargs)
            except TypeError:
                req_kwargs_no_prio = dict(req_kwargs)
                req_kwargs_no_prio.pop("priority", None)
                try:
                    req_obj = chat_request_cls(**req_kwargs_no_prio)
                except Exception:
                    req_kwargs_no_prio.pop("add_generation_prompt", None)
                    if not add_gen_prompt:
                        req_kwargs_no_prio["messages"] = norm_messages + [
                            {"role": "user", "content": ""}
                        ]
                    req_obj = chat_request_cls(**req_kwargs_no_prio)
            except Exception:
                # Fallback for templates/validators that require add_generation_prompt=True
                req_kwargs.pop("add_generation_prompt", None)
                if not add_gen_prompt:
                    req_kwargs["messages"] = norm_messages + [
                        {"role": "user", "content": ""}
                    ]
                try:
                    req_obj = chat_request_cls(**req_kwargs)
                except Exception:
                    req_kwargs.pop("priority", None)
                    req_obj = chat_request_cls(**req_kwargs)
            if getattr(req_obj, "priority", None) is None:
                try:
                    setattr(req_obj, "priority", prewarm_prio)
                except Exception:
                    pass

            resp = await chat_handler.create_chat_completion(req_obj, raw_request)
        else:
            if completion_handler is None:
                with _STATS_LOCK:
                    _PREWARM_STATS.errors_total += 1
                return 503, {"error": "Completions handler is not ready."}
            model_name = str(
                payload.get("model") or _resolve_default_model(completion_handler)
            )
            if completion_request_cls is None:
                from vllm.entrypoints.openai.completion.protocol import (
                    CompletionRequest as _CompReqCls,
                )

                completion_request_cls = _CompReqCls

            prewarm_prio = int(payload.get("priority", 5))
            comp_kwargs: dict[str, Any] = {
                "model": model_name,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0.0,
                "top_p": 1.0,
                "stream": False,
                "priority": prewarm_prio,
            }
            try:
                req_obj = completion_request_cls(**comp_kwargs)
            except Exception:
                comp_kwargs.pop("priority", None)
                req_obj = completion_request_cls(**comp_kwargs)
            if getattr(req_obj, "priority", None) is None:
                try:
                    setattr(req_obj, "priority", prewarm_prio)
                except Exception:
                    pass
            resp = await completion_handler.create_completion(req_obj, raw_request)

        # Detect vLLM ErrorResponse cleanly
        err_attr = getattr(resp, "error", None)
        if err_attr is not None and not hasattr(resp, "choices"):
            code = int(getattr(err_attr, "code", 500) or 500)
            msg = str(getattr(err_attr, "message", str(err_attr)))
            with _STATS_LOCK:
                _PREWARM_STATS.errors_total += 1
            return code, {"status": "error", "error": msg, "code": code}

        prompt_tokens, cached_tokens = _extract_usage_counts(resp)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prefill_computed = max(0, prompt_tokens - cached_tokens)
        hit_ratio = (cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
        if cached_tokens > 0:
            cache_source = "nvme_or_apc"
        elif prompt_tokens > 0:
            cache_source = "cold_prefill_stored"
        else:
            cache_source = "empty"

        with _STATS_LOCK:
            _PREWARM_STATS.succeeded_total += 1
            _PREWARM_STATS.prompt_tokens_total += prompt_tokens
            _PREWARM_STATS.cached_tokens_total += cached_tokens
            _PREWARM_STATS.last_elapsed_ms = elapsed_ms

        return 200, {
            "status": "prewarmed",
            "model": model_name,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "cache_hit_ratio": round(hit_ratio, 4),
            "prefill_tokens_computed": prefill_computed,
            "elapsed_ms": round(elapsed_ms, 2),
            "cache_source": cache_source,
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("KV prewarm request failed: %s", exc, exc_info=True)
        with _STATS_LOCK:
            _PREWARM_STATS.errors_total += 1
        return 500, {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def execute_kv_block_get(
    sha256: str, *, shared_dir: str | None = None, ring_path: str | None = None
) -> tuple[int, bytes | dict[str, Any], dict[str, str]]:
    """Core handler for ``GET /v1/kv/blocks/{sha256}`` (testable offline without FastAPI)."""
    from .nvme_kv_connector import is_valid_sha256_hex, read_local_or_shared_block

    key_norm = str(sha256 or "").strip().lower()
    if not is_valid_sha256_hex(key_norm):
        return 400, {"status": "error", "error": "sha256 must be 64 lowercase hex characters"}, {}
    blob = read_local_or_shared_block(key_norm, shared_dir=shared_dir, ring_path=ring_path)
    if blob is None:
        return 404, {"status": "not_found", "sha256": key_norm}, {}
    crc = zlib.crc32(blob) & 0xFFFFFFFF
    return (
        200,
        blob,
        {
            "X-Spark-KV-SHA256": key_norm,
            "X-Spark-KV-CRC32": f"{crc:08x}",
            "X-Spark-KV-Bytes": str(len(blob)),
        },
    )


def execute_kv_blocks_has(
    payload: dict[str, Any], *, shared_dir: str | None = None, ring_path: str | None = None
) -> tuple[int, dict[str, Any]]:
    """Core handler for ``POST /v1/kv/blocks/has`` (batch existence probe)."""
    from .nvme_kv_connector import MAX_KV_PEER_HAS_SERVER_KEYS, has_local_or_shared_blocks

    if not isinstance(payload, dict) or not isinstance(payload.get("keys"), list):
        return 400, {"status": "error", "error": "JSON object with 'keys' list required"}
    raw_keys = [str(k).strip().lower() for k in payload["keys"][:MAX_KV_PEER_HAS_SERVER_KEYS]]
    present = has_local_or_shared_blocks(
        raw_keys, shared_dir=shared_dir, ring_path=ring_path
    )
    return 200, {"present": present, "requested": len(raw_keys), "found": len(present)}


def execute_kv_blocks_fetch(
    payload: dict[str, Any],
    *,
    shared_dir: str | None = None,
    ring_path: str | None = None,
    as_json: bool = False,
    max_response_bytes: int | None = None,
) -> tuple[int, bytes | dict[str, Any], str]:
    """Core handler for ``POST /v1/kv/blocks/fetch`` (binary ``SKVB`` or JSON metadata)."""
    from .nvme_kv_connector import (
        MAX_KV_PEER_FETCH_KEYS,
        MAX_KV_PEER_RESPONSE_BYTES,
        SKVB_HEADER_STRUCT,
        SKVB_ITEM_STRUCT,
        encode_skvb_batch,
        is_valid_sha256_hex,
        read_local_or_shared_block,
    )

    if not isinstance(payload, dict) or not isinstance(payload.get("keys"), list):
        return (
            400,
            {"status": "error", "error": "JSON object with 'keys' list required"},
            "application/json",
        )
    raw_keys = [str(k).strip().lower() for k in payload["keys"][:MAX_KV_PEER_FETCH_KEYS]]
    if any(not is_valid_sha256_hex(k) for k in raw_keys):
        return (
            400,
            {"status": "error", "error": "All keys must be 64 lowercase hex characters"},
            "application/json",
        )
    # Deduplicate preserving order so malicious/duplicate key lists never amplify RAM
    unique_keys = list(dict.fromkeys(raw_keys))
    byte_budget = (
        MAX_KV_PEER_RESPONSE_BYTES
        if max_response_bytes is None
        else max(SKVB_HEADER_STRUCT.size, int(max_response_bytes))
    )
    items: list[tuple[bytes, bytes | None]] = []
    found_keys: list[str] = []
    missing_keys: list[str] = []
    total_bytes = 0
    encoded_bytes = SKVB_HEADER_STRUCT.size
    budget_exhausted = False
    for idx, k_hex in enumerate(unique_keys):
        if budget_exhausted or (encoded_bytes + SKVB_ITEM_STRUCT.size > byte_budget):
            budget_exhausted = True
            missing_keys.extend(unique_keys[idx:])
            break
        blob = read_local_or_shared_block(
            k_hex, shared_dir=shared_dir, ring_path=ring_path
        )
        if blob is not None:
            needed = SKVB_ITEM_STRUCT.size + len(blob)
            if encoded_bytes + needed > byte_budget:
                budget_exhausted = True
                missing_keys.extend(unique_keys[idx:])
                break
            encoded_bytes += needed
            items.append((bytes.fromhex(k_hex), blob))
            found_keys.append(k_hex)
            total_bytes += len(blob)
        else:
            encoded_bytes += SKVB_ITEM_STRUCT.size
            items.append((bytes.fromhex(k_hex), None))
            missing_keys.append(k_hex)
    if as_json:
        return (
            200,
            {
                "found": found_keys,
                "missing": missing_keys,
                "total_bytes": total_bytes,
                "truncated_by_budget": budget_exhausted,
            },
            "application/json",
        )
    return 200, encode_skvb_batch(items), "application/octet-stream"


def execute_spark_status_heartbeat(
    raw_body: bytes,
    *,
    headers: dict[str, str] | Any | None = None,
    api_key: str | None = None,
    ttl_s: float = 60.0,
    now_mono: float | None = None,
) -> tuple[int, dict[str, Any]]:
    """Core handler for ``POST /v1/spark/status/heartbeat`` (<= 64 KiB cap, 60s TTL, optional auth)."""
    import json
    from .attach_ledger import (
        MAX_HEARTBEAT_BYTES,
        record_remote_heartbeat,
        verify_status_api_key,
    )

    if not verify_status_api_key(headers, expected_key=api_key):
        return 401, {"status": "error", "error": "Unauthorized"}
    if not isinstance(raw_body, (bytes, bytearray, memoryview)):
        return 400, {"status": "error", "error": "Raw JSON body required"}
    if len(raw_body) > MAX_HEARTBEAT_BYTES:
        return (
            413,
            {
                "status": "error",
                "error": f"Heartbeat payload exceeds {MAX_HEARTBEAT_BYTES} byte limit",
            },
        )
    try:
        data = json.loads(bytes(raw_body).decode("utf-8"))
    except Exception as exc:
        return 400, {"status": "error", "error": f"Invalid JSON body: {exc}"}
    ok, err, rec = record_remote_heartbeat(data, now_mono=now_mono, ttl_s=ttl_s)
    if not ok or rec is None:
        return 400, {"status": "error", "error": err}
    return 200, {
        "status": "ok",
        "node_id": rec["node_id"],
        "pid": rec["pid"],
        "role": rec["role"],
    }


MAX_RECALL_SEED_BYTES = 16 * 1024 * 1024


async def _resolve_runtime_tokenizer(app_state: Any) -> Any | None:
    """Best-effort lookup of the running model's tokenizer on ``app.state``."""
    import inspect

    if app_state is None:
        return None
    for attr in (
        "openai_serving_tokenization",
        "openai_serving_chat",
        "openai_serving_completion",
        "renderer",
        "engine_client",
    ):
        holder = getattr(app_state, attr, None)
        if holder is None:
            continue
        get_tok = getattr(holder, "get_tokenizer", None)
        if callable(get_tok):
            try:
                tok = get_tok()
                if inspect.isawaitable(tok):
                    tok = await tok
                if tok is not None:
                    return tok
            except Exception:
                continue
        tok = getattr(holder, "tokenizer", None)
        if tok is not None:
            return tok
    return None


def _encode_text_with_tokenizer(tokenizer: Any, text: str) -> list[int]:
    """Encode ``text`` without special tokens using a HuggingFace/vLLM tokenizer."""
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            ids = encode_fn(text, add_special_tokens=False)
        except TypeError:
            ids = encode_fn(text)
        return [int(x) for x in ids]
    if callable(tokenizer):
        out = tokenizer(text, add_special_tokens=False)
        if isinstance(out, dict) and "input_ids" in out:
            return [int(x) for x in out["input_ids"]]
    raise RuntimeError("Tokenizer does not expose encode()")


def _relay_recall_http(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    api_key: str = "",
    timeout_s: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    import json
    import urllib.error
    import urllib.request

    MAX_RELAY_RESPONSE_BYTES = 1024 * 1024

    class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                f"Recall relay redirect blocked (HTTP {code})",
                headers,
                fp,
            )

    data: bytes | None = None
    hdrs: dict[str, str] = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
        hdrs["X-Spark-Status-Key"] = api_key
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=max(1.0, float(timeout_s))) as resp:
            code = int(getattr(resp, "status", 200))
            raw_bytes = resp.read(MAX_RELAY_RESPONSE_BYTES + 1)
            if len(raw_bytes) > MAX_RELAY_RESPONSE_BYTES:
                return 502, {
                    "status": "error",
                    "error": f"Recall relay response exceeded {MAX_RELAY_RESPONSE_BYTES} byte limit",
                }
            raw = raw_bytes.decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw.strip() else {"status": "ok"}
            except ValueError:
                body = {"status": "ok", "raw": raw[:512]}
            if isinstance(body, dict):
                body.setdefault("relayed", True)
                return code, body
            return code, {"status": "ok", "relayed": True, "data": body}
    except urllib.error.HTTPError as exc:
        code = int(getattr(exc, "code", 502) or 502)
        if 300 <= code < 400:
            try:
                exc.close()
            except Exception:
                pass
            return 502, {
                "status": "error",
                "error": f"Recall relay redirect blocked (HTTP {code})",
            }
        try:
            raw = exc.read(MAX_RELAY_RESPONSE_BYTES).decode("utf-8", errors="replace")
            exc.close()
        except Exception:
            raw = str(exc)
        try:
            body = json.loads(raw) if raw.strip() else {"status": "error", "error": str(exc)}
        except ValueError:
            body = {"status": "error", "error": raw[:512] or str(exc)}
        return code, body if isinstance(body, dict) else {"status": "error", "error": str(body)}
    except Exception as exc:
        return 502, {
            "status": "error",
            "error": f"Recall relay request to {url} failed: {type(exc).__name__}: {exc}",
        }


async def execute_recall_seed(
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | Any | None = None,
    api_key: str | None = None,
    persist_dir: str | None = None,
    relay_url: str | None = None,
    tokenizer: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    """Core async handler for ``POST /v1/recall/seed`` (testable offline without FastAPI)."""
    import asyncio
    import json
    from .attach_ledger import verify_status_api_key
    from .cross_session_copy_hook import (
        CrossSessionCopyConfig,
        get_existing_cross_session_copy_bank,
        sanitize_seed_namespace,
        write_recall_seed_snapshot,
    )

    if not verify_status_api_key(headers, expected_key=api_key):
        return 401, {"status": "error", "error": "Unauthorized"}
    if not isinstance(payload, dict):
        return 400, {"status": "error", "error": "JSON object payload required"}

    try:
        ns = sanitize_seed_namespace(payload.get("namespace", ""))
    except ValueError as exc:
        return 400, {"status": "error", "error": str(exc)}

    raw_texts = payload.get("texts") or []
    raw_tools = payload.get("tools") or []
    raw_token_ids = payload.get("token_ids") or []
    raw_pairs = payload.get("pairs") or []

    if (
        not isinstance(raw_texts, list)
        or not isinstance(raw_tools, list)
        or not isinstance(raw_token_ids, list)
        or not isinstance(raw_pairs, list)
    ):
        return 400, {
            "status": "error",
            "error": "'texts', 'tools', 'token_ids', and 'pairs' must be lists when provided",
        }

    eff_dir = (
        str(persist_dir).strip()
        if persist_dir is not None
        else os.environ.get("SPARK_CROSS_SESSION_COPY_DIR", "").strip()
    )
    eff_relay = (
        str(relay_url).strip()
        if relay_url is not None
        else os.environ.get("SPARK_RECALL_RELAY_URL", "").strip()
    )
    relay_enabled = eff_relay.startswith("http://") or eff_relay.startswith("https://")
    eff_secret = (
        str(api_key).strip()
        if api_key is not None
        else os.environ.get("SPARK_STATUS_API_KEY", "").strip()
    )

    needs_tokenizer = bool(raw_texts) or bool(raw_tools) or any(
        isinstance(p, dict) and ("prompt" in p or "output" in p) for p in raw_pairs
    )
    if needs_tokenizer and tokenizer is None:
        if not eff_dir and relay_enabled:
            forward_body = dict(payload)
            forward_body["namespace"] = ns
            return await asyncio.to_thread(
                _relay_recall_http,
                "POST",
                f"{eff_relay.rstrip('/')}/v1/recall/seed",
                payload=forward_body,
                api_key=eff_secret,
            )
        return 503, {
            "status": "error",
            "error": "No tokenizer available on this server to encode raw 'texts', 'tools', or text 'pairs'.",
            "hint": "Pre-tokenize with `scripts/seed_recall.py` and submit 'token_ids' / 'prompt_ids' + 'output_ids'.",
        }

    token_sequences: list[list[int]] = []
    for item in raw_token_ids:
        if not isinstance(item, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in item):
            return 400, {"status": "error", "error": "Each entry in 'token_ids' must be a list of ints"}
        token_sequences.append([int(x) for x in item if int(x) >= 0])

    for txt in raw_texts:
        if not isinstance(txt, str):
            return 400, {"status": "error", "error": "Each entry in 'texts' must be a string"}

    for tool in raw_tools:
        if not isinstance(tool, dict):
            return 400, {"status": "error", "error": "Each entry in 'tools' must be a JSON object"}

    qhash_pairs: list[tuple[list[int], list[int]]] = []
    text_pairs: list[tuple[str, str]] = []
    for pair in raw_pairs:
        if not isinstance(pair, dict):
            return 400, {"status": "error", "error": "Each entry in 'pairs' must be a JSON object"}
        if "prompt_ids" in pair and "output_ids" in pair:
            pids = pair["prompt_ids"]
            oids = pair["output_ids"]
            if (
                not isinstance(pids, list)
                or not isinstance(oids, list)
                or any(isinstance(x, bool) or not isinstance(x, int) for x in pids)
                or any(isinstance(x, bool) or not isinstance(x, int) for x in oids)
            ):
                return 400, {"status": "error", "error": "'prompt_ids' and 'output_ids' must be lists of ints"}
            qhash_pairs.append(([int(x) for x in pids if int(x) >= 0], [int(x) for x in oids if int(x) >= 0]))
        elif "prompt" in pair and "output" in pair:
            if not isinstance(pair["prompt"], str) or not isinstance(pair["output"], str):
                return 400, {"status": "error", "error": "'prompt' and 'output' must be strings"}
            text_pairs.append((pair["prompt"], pair["output"]))
        else:
            return 400, {
                "status": "error",
                "error": "Each pair must contain ('prompt', 'output') or ('prompt_ids', 'output_ids')",
            }

    if needs_tokenizer:

        def _tokenize_inputs() -> tuple[list[list[int]], list[tuple[list[int], list[int]]]]:
            seqs: list[list[int]] = []
            for txt in raw_texts:
                if txt:
                    seqs.append(_encode_text_with_tokenizer(tokenizer, txt))
            for tool in raw_tools:
                canonical = json.dumps(
                    tool, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                )
                seqs.append(_encode_text_with_tokenizer(tokenizer, canonical))
            pairs_out: list[tuple[list[int], list[int]]] = []
            for p_str, o_str in text_pairs:
                pairs_out.append(
                    (
                        _encode_text_with_tokenizer(tokenizer, p_str),
                        _encode_text_with_tokenizer(tokenizer, o_str),
                    )
                )
            return seqs, pairs_out

        enc_seqs, enc_pairs = await asyncio.to_thread(_tokenize_inputs)
        token_sequences.extend(enc_seqs)
        qhash_pairs.extend(enc_pairs)

    cfg = CrossSessionCopyConfig.from_env()
    try:
        ngram_size = int(payload.get("ngram_size") or cfg.ngram_size)
        max_drafts = int(payload.get("max_drafts") or cfg.max_drafts)
        min_cont = int(payload.get("min_continuation") or cfg.min_continuation)
        stride = int(payload.get("stride") or 1)
        max_ng_entries = int(payload.get("max_ngram_entries") or cfg.max_entries)
        max_qh_entries = int(payload.get("max_qhash_entries") or cfg.qhash_max_entries)
    except (TypeError, ValueError) as exc:
        return 400, {"status": "error", "error": f"Invalid numeric parameter: {exc}"}

    if eff_dir:
        try:
            meta = await asyncio.to_thread(
                write_recall_seed_snapshot,
                eff_dir,
                ns,
                token_sequences=token_sequences,
                qhash_pairs=qhash_pairs,
                ngram_size=ngram_size,
                max_drafts=max_drafts,
                min_continuation=min_cont,
                max_ngram_entries=max_ng_entries,
                max_qhash_entries=max_qh_entries,
                stride=stride,
            )
        except OSError as exc:
            return 503, {
                "status": "error",
                "error": f"Failed writing recall seed to SPARK_CROSS_SESSION_COPY_DIR: {exc}",
                "hint": "Verify mount permissions or publish with `scripts/seed_recall.py --ssh-target user@host:/path/to/recall`.",
            }
        bank = get_existing_cross_session_copy_bank()
        if bank is not None:
            try:
                await asyncio.to_thread(bank.sync_from_peers, force=True)
            except Exception:
                logger.debug("In-process recall bank refresh skipped", exc_info=True)
        return 200, {"status": "seeded", "storage": "local", **meta}

    if relay_enabled:
        relay_payload = {
            "namespace": ns,
            "token_ids": token_sequences,
            "pairs": [{"prompt_ids": p, "output_ids": o} for p, o in qhash_pairs],
            "ngram_size": ngram_size,
            "max_drafts": max_drafts,
            "min_continuation": min_cont,
            "stride": stride,
            "max_ngram_entries": max_ng_entries,
            "max_qhash_entries": max_qh_entries,
        }
        return await asyncio.to_thread(
            _relay_recall_http,
            "POST",
            f"{eff_relay.rstrip('/')}/v1/recall/seed",
            payload=relay_payload,
            api_key=eff_secret,
        )

    return 503, {
        "status": "error",
        "error": "Recall persistence directory (SPARK_CROSS_SESSION_COPY_DIR) is not mounted on this server.",
        "hint": (
            "Mount a shared SPARK_CROSS_SESSION_COPY_DIR, set SPARK_RECALL_RELAY_URL, "
            "or publish directly via `scripts/seed_recall.py --ssh-target user@host:/path/to/recall`."
        ),
    }


def execute_kv_stats() -> dict[str, Any]:
    """Core handler for ``GET /v1/kv/stats`` (aggregates local + attach_ledger off-node heartbeats)."""
    from .nvme_kv_connector import (
        get_active_nvme_kv_stats,
        get_active_nvme_worker_stats,
    )

    managers = list(get_active_nvme_kv_stats())
    workers = list(get_active_nvme_worker_stats())
    if not managers or not workers:
        try:
            from .attach_ledger import build_spark_status_payload

            status_payload = build_spark_status_payload()
            procs = status_payload.get("processes") if isinstance(status_payload, dict) else ()
            for proc in procs or ():
                if not isinstance(proc, dict):
                    continue
                hooks = proc.get("hooks")
                if not isinstance(hooks, dict):
                    continue
                kv_hook = hooks.get("nvme_kv_connector")
                detail = kv_hook.get("detail") if isinstance(kv_hook, dict) else None
                if not isinstance(detail, dict):
                    continue
                if not managers:
                    rem_mgrs = detail.get("nvme_managers")
                    if isinstance(rem_mgrs, list):
                        managers.extend(m for m in rem_mgrs if isinstance(m, dict))
                    elif isinstance(detail.get("nvme_manager"), dict):
                        managers.append(dict(detail["nvme_manager"]))
                if not workers:
                    rem_wks = detail.get("nvme_workers")
                    if isinstance(rem_wks, list):
                        workers.extend(w for w in rem_wks if isinstance(w, dict))
                    elif isinstance(detail.get("nvme_worker"), dict):
                        workers.append(dict(detail["nvme_worker"]))
        except Exception:
            logger.debug("attach_ledger off-node KV stats lookup skipped", exc_info=True)
    return {
        "prewarm": get_kv_prewarm_stats(),
        "nvme_managers": managers,
        "nvme_workers": workers,
    }


def execute_recall_stats(
    *,
    persist_dir: str | None = None,
    relay_url: str | None = None,
    api_key: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Core handler for ``GET /v1/recall/stats`` (supports local dir, relay HTTP, and ledger heartbeats)."""
    from .cross_session_copy_hook import (
        get_existing_cross_session_copy_bank,
        list_recall_seed_namespaces,
    )

    eff_dir = (
        str(persist_dir).strip()
        if persist_dir is not None
        else os.environ.get("SPARK_CROSS_SESSION_COPY_DIR", "").strip()
    )
    eff_relay = (
        str(relay_url).strip()
        if relay_url is not None
        else os.environ.get("SPARK_RECALL_RELAY_URL", "").strip()
    )
    eff_secret = (
        str(api_key).strip()
        if api_key is not None
        else os.environ.get("SPARK_STATUS_API_KEY", "").strip()
    )
    bank = get_existing_cross_session_copy_bank()
    if not eff_dir and bank is None and (
        eff_relay.startswith("http://") or eff_relay.startswith("https://")
    ):
        return _relay_recall_http(
            "GET",
            f"{eff_relay.rstrip('/')}/v1/recall/stats",
            api_key=eff_secret,
            timeout_s=5.0,
        )

    namespaces = list_recall_seed_namespaces(eff_dir) if eff_dir else []
    bank_stats = bank.stats.as_dict() if bank is not None else None
    persist_configured = bool(eff_dir)

    if not persist_configured and bank_stats is None:
        try:
            from .attach_ledger import build_spark_status_payload

            status_payload = build_spark_status_payload()
            for proc in status_payload.get("processes", ()) or ():
                if not isinstance(proc, dict):
                    continue
                hooks = proc.get("hooks") if isinstance(proc.get("hooks"), dict) else {}
                cs_hook = hooks.get("cross_session_copy_hook")
                detail = cs_hook.get("detail") if isinstance(cs_hook, dict) else None
                if isinstance(detail, dict):
                    if isinstance(detail.get("bank_stats"), dict):
                        bank_stats = dict(detail["bank_stats"])
                    if detail.get("persist_dir_configured"):
                        persist_configured = True
                    if isinstance(detail.get("namespaces"), list) and not namespaces:
                        namespaces = list(detail["namespaces"])
                    if bank_stats is not None or persist_configured:
                        break
        except Exception:
            logger.debug("attach_ledger off-node recall stats lookup skipped", exc_info=True)

    return 200, {
        "status": "ok",
        "persist_dir_configured": persist_configured,
        "namespace_count": len(namespaces),
        "total_ngram_entries": sum(int(n.get("ngram_entries", 0)) for n in namespaces),
        "total_qhash_entries": sum(int(n.get("qhash_entries", 0)) for n in namespaces),
        "namespaces": namespaces,
        "bank_stats": bank_stats,
    }


async def execute_recall_delete(
    namespace: str,
    *,
    headers: dict[str, str] | Any | None = None,
    api_key: str | None = None,
    persist_dir: str | None = None,
    relay_url: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Core async handler for ``DELETE /v1/recall/seed/{namespace}``."""
    import asyncio
    from .attach_ledger import verify_status_api_key
    from .cross_session_copy_hook import (
        delete_recall_seed_snapshot,
        get_existing_cross_session_copy_bank,
        sanitize_seed_namespace,
    )

    if not verify_status_api_key(headers, expected_key=api_key):
        return 401, {"status": "error", "error": "Unauthorized"}
    try:
        ns = sanitize_seed_namespace(namespace)
    except ValueError as exc:
        return 400, {"status": "error", "error": str(exc)}

    eff_dir = (
        str(persist_dir).strip()
        if persist_dir is not None
        else os.environ.get("SPARK_CROSS_SESSION_COPY_DIR", "").strip()
    )
    eff_relay = (
        str(relay_url).strip()
        if relay_url is not None
        else os.environ.get("SPARK_RECALL_RELAY_URL", "").strip()
    )
    eff_secret = (
        str(api_key).strip()
        if api_key is not None
        else os.environ.get("SPARK_STATUS_API_KEY", "").strip()
    )

    if eff_dir:
        try:
            deleted = delete_recall_seed_snapshot(eff_dir, ns)
        except OSError as exc:
            return 503, {"status": "error", "error": f"Failed deleting recall seed: {exc}"}
        if not deleted:
            return 404, {"status": "not_found", "namespace": ns}
        bank = get_existing_cross_session_copy_bank()
        if bank is not None:
            try:
                bank.sync_from_peers(force=True)
            except Exception:
                logger.debug("In-process recall bank refresh skipped", exc_info=True)
        return 200, {"status": "deleted", "namespace": ns, "storage": "local"}

    if eff_relay.startswith("http://") or eff_relay.startswith("https://"):
        return await asyncio.to_thread(
            _relay_recall_http,
            "DELETE",
            f"{eff_relay.rstrip('/')}/v1/recall/seed/{ns}",
            api_key=eff_secret,
        )

    return 503, {
        "status": "error",
        "error": "Recall persistence directory (SPARK_CROSS_SESSION_COPY_DIR) is not mounted on this server.",
        "hint": (
            "Mount a shared SPARK_CROSS_SESSION_COPY_DIR, set SPARK_RECALL_RELAY_URL, "
            "or remove via `scripts/seed_recall.py --delete --ssh-target user@host:/path/to/recall`."
        ),
    }


def attach_kv_prewarm_router(app: Any) -> bool:
    """Attach KV prewarm, stats, spark status, and peer KV block routes to a FastAPI app."""
    if getattr(app, "_ds41_1214_kv_prewarm_attached", False):
        return True
    try:
        from fastapi import APIRouter, Request
        from fastapi.responses import JSONResponse, Response
    except ImportError:
        return False

    router = APIRouter()

    # Note: because this module uses `from __future__ import annotations`, FastAPI
    # resolves string annotations in module globals (where `Request` is not imported).
    # Bind concrete annotation types directly before `router.add_api_route(...)` so
    # FastAPI injects `fastapi.Request` instead of treating it as a query param.
    async def kv_prewarm_endpoint(raw_request):  # type: ignore[no-untyped-def]
        try:
            body = await raw_request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": f"Invalid JSON body: {exc}"},
            )
        state = getattr(raw_request.app, "state", None)
        chat_handler = getattr(state, "openai_serving_chat", None)
        comp_handler = getattr(state, "openai_serving_completion", None)
        status_code, result = await execute_kv_prewarm(
            body,
            chat_handler=chat_handler,
            completion_handler=comp_handler,
            raw_request=raw_request,
        )
        return JSONResponse(status_code=status_code, content=result)

    kv_prewarm_endpoint.__annotations__ = {
        "raw_request": Request,
        "return": JSONResponse,
    }
    router.add_api_route("/v1/kv/prewarm", kv_prewarm_endpoint, methods=["POST"])

    async def kv_stats_endpoint():  # type: ignore[no-untyped-def]
        import asyncio

        payload = await asyncio.to_thread(execute_kv_stats)
        return JSONResponse(status_code=200, content=payload)

    kv_stats_endpoint.__annotations__ = {"return": JSONResponse}
    router.add_api_route("/v1/kv/stats", kv_stats_endpoint, methods=["GET"])

    async def spark_status_endpoint():  # type: ignore[no-untyped-def]
        from .attach_ledger import build_spark_status_payload

        return JSONResponse(status_code=200, content=build_spark_status_payload())

    spark_status_endpoint.__annotations__ = {"return": JSONResponse}
    router.add_api_route("/v1/spark/status", spark_status_endpoint, methods=["GET"])

    async def spark_status_heartbeat_endpoint(raw_request):  # type: ignore[no-untyped-def]
        from .attach_ledger import MAX_HEARTBEAT_BYTES, verify_status_api_key

        if not verify_status_api_key(raw_request.headers):
            return JSONResponse(status_code=401, content={"status": "error", "error": "Unauthorized"})
        cl_hdr = raw_request.headers.get("content-length", "").strip()
        if cl_hdr.isdigit() and int(cl_hdr) > MAX_HEARTBEAT_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "status": "error",
                    "error": f"Heartbeat payload exceeds {MAX_HEARTBEAT_BYTES} byte limit",
                },
            )
        buf = bytearray()
        try:
            async for chunk in raw_request.stream():
                buf.extend(chunk)
                if len(buf) > MAX_HEARTBEAT_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "status": "error",
                            "error": f"Heartbeat payload exceeds {MAX_HEARTBEAT_BYTES} byte limit",
                        },
                    )
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": f"Failed reading request body: {exc}"},
            )
        code, res = execute_spark_status_heartbeat(bytes(buf), headers=raw_request.headers)
        return JSONResponse(status_code=code, content=res)

    spark_status_heartbeat_endpoint.__annotations__ = {
        "raw_request": Request,
        "return": JSONResponse,
    }
    router.add_api_route(
        "/v1/spark/status/heartbeat",
        spark_status_heartbeat_endpoint,
        methods=["POST"],
    )

    async def kv_block_get_endpoint(sha256: str):  # type: ignore[no-untyped-def]
        import asyncio

        code, body, hdrs = await asyncio.to_thread(execute_kv_block_get, sha256)
        if code == 200 and isinstance(body, (bytes, bytearray)):
            return Response(
                content=bytes(body),
                status_code=200,
                media_type="application/octet-stream",
                headers=hdrs,
            )
        return JSONResponse(status_code=code, content=body)

    kv_block_get_endpoint.__annotations__ = {"sha256": str, "return": Response}
    router.add_api_route("/v1/kv/blocks/{sha256}", kv_block_get_endpoint, methods=["GET"])

    async def kv_blocks_has_endpoint(raw_request):  # type: ignore[no-untyped-def]
        import asyncio

        try:
            body = await raw_request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": f"Invalid JSON body: {exc}"},
            )
        code, res = await asyncio.to_thread(execute_kv_blocks_has, body)
        return JSONResponse(status_code=code, content=res)

    kv_blocks_has_endpoint.__annotations__ = {
        "raw_request": Request,
        "return": JSONResponse,
    }
    router.add_api_route("/v1/kv/blocks/has", kv_blocks_has_endpoint, methods=["POST"])

    async def kv_blocks_fetch_endpoint(raw_request):  # type: ignore[no-untyped-def]
        import asyncio

        try:
            body = await raw_request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": f"Invalid JSON body: {exc}"},
            )
        as_json = str(raw_request.query_params.get("format", "")).lower() == "json"
        code, data, media = await asyncio.to_thread(
            execute_kv_blocks_fetch, body, as_json=as_json
        )
        if code == 200 and media == "application/octet-stream" and isinstance(data, (bytes, bytearray)):
            return Response(
                content=bytes(data),
                status_code=200,
                media_type="application/octet-stream",
            )
        return JSONResponse(status_code=code, content=data)

    kv_blocks_fetch_endpoint.__annotations__ = {
        "raw_request": Request,
        "return": Response,
    }
    router.add_api_route("/v1/kv/blocks/fetch", kv_blocks_fetch_endpoint, methods=["POST"])

    async def recall_seed_endpoint(raw_request):  # type: ignore[no-untyped-def]
        import json
        from .attach_ledger import verify_status_api_key

        if not verify_status_api_key(raw_request.headers):
            return JSONResponse(status_code=401, content={"status": "error", "error": "Unauthorized"})
        cl_hdr = raw_request.headers.get("content-length", "").strip()
        if cl_hdr.isdigit() and int(cl_hdr) > MAX_RECALL_SEED_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "status": "error",
                    "error": f"Recall seed payload exceeds {MAX_RECALL_SEED_BYTES} byte limit",
                },
            )
        buf = bytearray()
        try:
            async for chunk in raw_request.stream():
                buf.extend(chunk)
                if len(buf) > MAX_RECALL_SEED_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "status": "error",
                            "error": f"Recall seed payload exceeds {MAX_RECALL_SEED_BYTES} byte limit",
                        },
                    )
            body = json.loads(bytes(buf).decode("utf-8"))
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": f"Invalid JSON body: {exc}"},
            )
        state = getattr(raw_request.app, "state", None)
        tokenizer = await _resolve_runtime_tokenizer(state)
        code, res = await execute_recall_seed(
            body, headers=raw_request.headers, tokenizer=tokenizer
        )
        return JSONResponse(status_code=code, content=res)

    recall_seed_endpoint.__annotations__ = {
        "raw_request": Request,
        "return": JSONResponse,
    }
    router.add_api_route("/v1/recall/seed", recall_seed_endpoint, methods=["POST"])

    async def recall_stats_endpoint():  # type: ignore[no-untyped-def]
        import asyncio

        code, res = await asyncio.to_thread(execute_recall_stats)
        return JSONResponse(status_code=code, content=res)

    recall_stats_endpoint.__annotations__ = {"return": JSONResponse}
    router.add_api_route("/v1/recall/stats", recall_stats_endpoint, methods=["GET"])

    async def recall_delete_endpoint(namespace: str, raw_request):  # type: ignore[no-untyped-def]
        code, res = await execute_recall_delete(namespace, headers=raw_request.headers)
        return JSONResponse(status_code=code, content=res)

    recall_delete_endpoint.__annotations__ = {
        "namespace": str,
        "raw_request": Request,
        "return": JSONResponse,
    }
    router.add_api_route(
        "/v1/recall/seed/{namespace}", recall_delete_endpoint, methods=["DELETE"]
    )

    app.include_router(router)
    app._ds41_1214_kv_prewarm_attached = True
    try:
        from .attach_ledger import record_hook_status

        record_hook_status(
            "kv_prewarm_router_hook",
            "on",
            detail={
                "routes": [
                    "POST /v1/kv/prewarm",
                    "GET /v1/kv/stats",
                    "GET /v1/spark/status",
                    "POST /v1/spark/status/heartbeat",
                    "GET /v1/kv/blocks/{sha256}",
                    "POST /v1/kv/blocks/has",
                    "POST /v1/kv/blocks/fetch",
                    "POST /v1/recall/seed",
                    "GET /v1/recall/stats",
                    "DELETE /v1/recall/seed/{namespace}",
                ]
            },
            flush=True,
        )
    except Exception:
        pass
    logger.info(
        "Registered /v1/kv/prewarm, /v1/kv/stats, /v1/spark/status, /v1/kv/blocks/*, and /v1/recall/* endpoints"
    )
    return True


def install_kv_prewarm_router_hook(routers_mod: Any | None = None) -> bool:
    """Idempotently hook vLLM's ``register_api_routers`` to expose ``/v1/kv/prewarm``."""
    global _ROUTER_HOOK_INSTALLED
    is_default = routers_mod is None
    if is_default and _ROUTER_HOOK_INSTALLED:
        return True

    if routers_mod is None:
        try:
            from vllm.entrypoints.launchers.api_server import (
                routers as _routers_mod,
            )

            routers_mod = _routers_mod
        except ImportError:
            return False

    orig_register = getattr(routers_mod, "register_api_routers", None)
    if not callable(orig_register):
        return False
    if getattr(orig_register, "_ds41_1214_kv_prewarm_patched", False):
        if is_default:
            _ROUTER_HOOK_INSTALLED = True
        return True

    def _wrapped_register_api_routers(
        args: Any,
        app: Any,
        supported_tasks: Any,
        model_config: Any = None,
    ) -> Any:
        res = orig_register(args, app, supported_tasks, model_config=model_config)
        try:
            attach_kv_prewarm_router(app)
        except Exception:
            logger.debug("Skipping /v1/kv/prewarm attachment", exc_info=True)
        return res

    _wrapped_register_api_routers._ds41_1214_kv_prewarm_patched = True  # type: ignore[attr-defined]
    routers_mod.register_api_routers = _wrapped_register_api_routers
    if is_default:
        _ROUTER_HOOK_INSTALLED = True
    return True
