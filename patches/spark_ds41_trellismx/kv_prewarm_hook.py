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

            req_kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": norm_messages,
                "max_tokens": 1,
                "temperature": 0.0,
                "top_p": 1.0,
                "stream": False,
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
            except Exception:
                # Fallback for templates/validators that require add_generation_prompt=True
                req_kwargs.pop("add_generation_prompt", None)
                if not add_gen_prompt:
                    req_kwargs["messages"] = norm_messages + [
                        {"role": "user", "content": ""}
                    ]
                req_obj = chat_request_cls(**req_kwargs)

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

            req_obj = completion_request_cls(
                model=model_name,
                prompt=prompt,
                max_tokens=1,
                temperature=0.0,
                top_p=1.0,
                stream=False,
            )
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
    from .nvme_kv_connector import MAX_KV_PEER_FETCH_KEYS, has_local_or_shared_blocks

    if not isinstance(payload, dict) or not isinstance(payload.get("keys"), list):
        return 400, {"status": "error", "error": "JSON object with 'keys' list required"}
    raw_keys = [str(k).strip().lower() for k in payload["keys"][:MAX_KV_PEER_FETCH_KEYS]]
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
    for k_hex in unique_keys:
        if budget_exhausted:
            items.append((bytes.fromhex(k_hex), None))
            missing_keys.append(k_hex)
            continue
        blob = read_local_or_shared_block(
            k_hex, shared_dir=shared_dir, ring_path=ring_path
        )
        if blob is not None:
            needed = SKVB_ITEM_STRUCT.size + len(blob)
            if encoded_bytes + needed > byte_budget:
                budget_exhausted = True
                items.append((bytes.fromhex(k_hex), None))
                missing_keys.append(k_hex)
                continue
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
        from .nvme_kv_connector import get_active_nvme_kv_stats

        return JSONResponse(
            status_code=200,
            content={
                "prewarm": get_kv_prewarm_stats(),
                "nvme_managers": get_active_nvme_kv_stats(),
            },
        )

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
        code, body, hdrs = execute_kv_block_get(sha256)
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
        try:
            body = await raw_request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": f"Invalid JSON body: {exc}"},
            )
        code, res = execute_kv_blocks_has(body)
        return JSONResponse(status_code=code, content=res)

    kv_blocks_has_endpoint.__annotations__ = {
        "raw_request": Request,
        "return": JSONResponse,
    }
    router.add_api_route("/v1/kv/blocks/has", kv_blocks_has_endpoint, methods=["POST"])

    async def kv_blocks_fetch_endpoint(raw_request):  # type: ignore[no-untyped-def]
        try:
            body = await raw_request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": f"Invalid JSON body: {exc}"},
            )
        as_json = str(raw_request.query_params.get("format", "")).lower() == "json"
        code, data, media = execute_kv_blocks_fetch(body, as_json=as_json)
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
                ]
            },
            flush=True,
        )
    except Exception:
        pass
    logger.info(
        "Registered /v1/kv/prewarm, /v1/kv/stats, /v1/spark/status, and /v1/kv/blocks/* endpoints"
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
