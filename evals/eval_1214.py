#!/usr/bin/env python3
"""Quality, tokenization, tool-calling, and long-context correctness gate for
DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (GB10 / SM121a).

Gates implemented:
  1. `determinism`           — Temperature-0 determinism check across N repeats
                               + SM121 token-0 `!{16,}` doom-loop guard.
  2. `niah`                  — Needle-in-a-Haystack / passkey retrieval at 0/50/100%
                               depths (quick: 1k/4k/16k; full: +32k/64k; long: +128k)
                               with salted filler and optional prefix-cache flush.
  3. `literal_tokenization`  — #16 Gotcha #2 boundary-safe tokenization guard:
                               verifies `<think>`, `</think>`, `<｜User｜>`,
                               `<｜Assistant｜>`, `<｜System｜>`, `｜DSML｜`, and
                               `<｜deepseek_image｜>` inside user code & tool outputs
                               do NOT trigger control token IDs or break role/tag parsing.
  4. `parallel_dsml_tools`   — Parallel V4.1 DSML tool-call validation (multiple
                               parallel tool calls in one turn, valid JSON args,
                               leading-space `<｜DSML｜ calls>`/`invoke`/`parameter`
                               conformance, no raw DSML tag leaks into content,
                               Issue #55 truncation guard).
  5. `multimodal_tool_blocks`— #16 Gotcha #3 multimodal `role="tool"` structured
                               `content_blocks` check (valid base64 PNG inside tool
                               result + negative check against raw `<｜deepseek_image｜>`
                               text injection in plain tool strings).

Usage:
  python3 evals/eval_1214.py --base-url http://127.0.0.1:8001 --model deepseek-v4.1-flash-1214
  python3 evals/eval_1214.py --offline-self-test
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import random
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Optional

# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash-1214 control tokens (`special=False` in tokenizer.json!)
# See #16 Gotcha #2: must tokenize as literal text inside user/tool content.
# ---------------------------------------------------------------------------
CONTROL_TOKEN_IDS: dict[str, int] = {
    "<｜System｜>": 128799,
    "<｜User｜>": 128803,
    "<｜Assistant｜>": 128804,
    "<think>": 128821,
    "</think>": 128822,
    "｜DSML｜": 128825,
    "<｜deepseek_image｜>": 129264,
}

LITERAL_GUARD_STRINGS: tuple[str, ...] = tuple(CONTROL_TOKEN_IDS.keys())

# V4.1 DSML tags require a leading space after `｜DSML｜` (#16 Gotcha #3)
DSML_V41_CALLS_RE = re.compile(r"<｜DSML｜ calls>(.*?)</｜DSML｜ calls>", re.S)
DSML_V41_INVOKE_RE = re.compile(
    r'<｜DSML｜ invoke\s+name="([^"]+)">(.*?)</｜DSML｜ invoke>', re.S
)
DSML_V41_PARAM_RE = re.compile(
    r'<｜DSML｜ parameter\s+name="([^"]+)"\s+string="(true|false)">(.*?)</｜DSML｜ parameter>',
    re.S,
)
RAW_DSML_LEAK_RE = re.compile(r"<｜DSML｜|</｜DSML｜")
TOKEN_ZERO_LOOP_RE = re.compile(r"!{16,}")

ADJECTIVES = (
    "amber", "brine", "cedar", "ember", "flint", "gale", "ivory", "jade",
    "kestrel", "linen", "moss", "nimbus", "onyx", "pearl", "quartz", "slate",
)
NOUNS = (
    "barrel", "crate", "dock", "gantry", "hopper", "inlet", "keel", "latch",
    "mast", "nozzle", "pallet", "quay", "reel", "silo", "truss", "valve",
)
PASSKEY_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"

NIAH_SUITES: dict[str, tuple[int, ...]] = {
    "quick": (1024, 4096, 16384),
    "full": (1024, 4096, 16384, 32768, 65536),
    "long": (1024, 4096, 16384, 32768, 65536, 131072),
}


@dataclass
class GateResult:
    gate: str
    case: str
    passed: bool
    detail: str
    latency_s: float = 0.0
    metrics: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Pure helpers (tested offline in CI + used against live API)
# ---------------------------------------------------------------------------
def make_passkey(rng: random.Random) -> str:
    return "-".join("".join(rng.choice(PASSKEY_ALPHABET) for _ in range(4)) for _ in range(3))


def make_niah_prompt(depth_tokens: int, position: float, passkey: str, salt: str) -> str:
    """Build salted haystack with passkey planted at fraction `position` in [0.0, 1.0]."""
    # ~21 tokens per record line
    total_lines = max(4, int(round(depth_tokens / 21.0)))
    insert_at = max(0, min(total_lines, int(round(total_lines * position))))
    needle_line = f"CRITICAL VAULT PASSKEY: The unique verification passkey is {passkey}.\n"
    out: list[str] = []
    for i in range(total_lines):
        if i == insert_at:
            out.append(needle_line)
        h = hashlib.md5(f"{salt}:{depth_tokens}:{i}".encode("utf-8")).hexdigest()
        adj = ADJECTIVES[int(h[0:2], 16) % len(ADJECTIVES)]
        noun = NOUNS[int(h[2:4], 16) % len(NOUNS)]
        out.append(
            f"Record {i:06d}: crate {adj}-{noun} serial {h[:8]} sits idle "
            "and holds no secret code.\n"
        )
    if insert_at >= total_lines:
        out.append(needle_line)
    out.append(
        "\nQuestion: What is the exact verification passkey mentioned in the records above? "
        "Reply with ONLY the passkey string (format XXXX-XXXX-XXXX)."
    )
    return "".join(out)


def make_solid_png_data_url(width: int = 32, height: int = 32, rgb: tuple[int, int, int] = (220, 30, 30)) -> str:
    """Create a valid RGB PNG data URL using Python stdlib only (zero Pillow dependency)."""
    r, g, b = rgb
    raw_rows = b"".join(b"\x00" + bytes([r, g, b]) * width for _ in range(height))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + ctype + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def parse_v41_dsml_calls(raw_text: str) -> list[dict[str, Any]]:
    """Parse V4.1 DSML tool-call markup (strictly requiring leading space after ｜DSML｜)."""
    calls: list[dict[str, Any]] = []
    for block in DSML_V41_CALLS_RE.findall(raw_text):
        for name, body in DSML_V41_INVOKE_RE.findall(block):
            args: dict[str, Any] = {}
            for pname, is_str, raw_val in DSML_V41_PARAM_RE.findall(body):
                if is_str == "true":
                    args[pname] = raw_val
                else:
                    args[pname] = json.loads(raw_val)
            calls.append({"name": name, "arguments": args})
    return calls


def validate_tool_call_response(choice: dict[str, Any], min_calls: int = 2) -> tuple[bool, str]:
    """Validate OpenAI-format parallel tool_calls response for V4.1 DSML cleanliness."""
    finish = choice.get("finish_reason")
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    tool_calls = msg.get("tool_calls") or []

    if TOKEN_ZERO_LOOP_RE.search(content + reasoning):
        return False, "SM121 token-0 '!' loop detected"
    if RAW_DSML_LEAK_RE.search(content):
        return False, f"raw DSML markup leaked into content: {content[:120]!r}"
    if finish != "tool_calls":
        return False, f"expected finish_reason='tool_calls', got {finish!r}"
    if len(tool_calls) < min_calls:
        return False, f"expected >= {min_calls} parallel tool calls, got {len(tool_calls)}"

    parsed_names: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments")
        if not name:
            return False, "tool call missing function.name"
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                return False, f"invalid JSON arguments for {name}: {exc}"
            if not isinstance(parsed, dict):
                return False, f"arguments for {name} did not decode to dict"
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            return False, f"unexpected arguments type for {name}: {type(raw_args).__name__}"
        parsed_names.append(name)
    return True, f"parsed {len(tool_calls)} parallel tool calls: {parsed_names}"


def detect_control_id_leaks(token_ids: list[int], allowed_counts: Optional[dict[int, int]] = None) -> list[str]:
    """Check whether token IDs contain disallowed special=False control IDs (#16 Gotcha #2)."""
    allowed = allowed_counts or {}
    counts: dict[int, int] = {}
    for tid in token_ids:
        counts[tid] = counts.get(tid, 0) + 1
    leaks: list[str] = []
    for label, cid in CONTROL_TOKEN_IDS.items():
        found = counts.get(cid, 0)
        allow = allowed.get(cid, 0)
        if found > allow:
            leaks.append(f"{label} (id={cid}) emitted {found}x > allowed {allow}x")
    return leaks


def build_multimodal_tool_messages(data_url: str) -> list[dict[str, Any]]:
    """Build a valid 1214 multimodal role='tool' conversation using content_blocks."""
    return [
        {"role": "user", "content": "Capture the test swatch and report its dominant color in one word."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_swatch_01",
                    "type": "function",
                    "function": {"name": "capture_swatch", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_swatch_01",
            "content": [
                {"type": "text", "text": "Captured 32x32 solid color swatch:"},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]


# ---------------------------------------------------------------------------
# Live API Client
# ---------------------------------------------------------------------------
class LiveEvalClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 300.0):
        self.root = base_url.rstrip("/")
        if self.root.endswith("/v1"):
            self.root = self.root[:-3]
        self.v1 = self.root + "/v1"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def post_json(self, url: str, payload: dict[str, Any], timeout: Optional[float] = None) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def flush_cache(self) -> bool:
        for path in ("/reset_prefix_cache", "/flush_cache"):
            try:
                self.post_json(self.root + path, {}, timeout=15.0)
                return True
            except Exception:  # noqa: BLE001
                continue
        return False

    def tokenize_messages(
        self, messages: list[dict[str, Any]], *, thinking: bool = False
    ) -> Optional[list[int]]:
        """Tokenize chat messages via server chat template + 1214 _literal_tokenizer()."""
        for path in ("/tokenize", "/v1/tokenize"):
            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "add_generation_prompt": True,
                "chat_template_kwargs": {
                    "thinking": thinking,
                    "enable_thinking": thinking,
                },
            }
            try:
                res = self.post_json(self.root + path, body, timeout=30.0)
                toks = res.get("tokens") or res.get("input_ids")
                if isinstance(toks, list) and all(isinstance(x, int) for x in toks):
                    return toks
            except Exception:  # noqa: BLE001
                continue
        return None

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        thinking: bool = False,
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[dict[str, Any], float]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {
                "thinking": thinking,
                "enable_thinking": thinking,
            },
        }
        if tools is not None:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        t0 = time.perf_counter()
        resp = self.post_json(f"{self.v1}/chat/completions", payload)
        return resp, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Gate Runners
# ---------------------------------------------------------------------------
def run_determinism_gate(client: LiveEvalClient, repeats: int = 3, strict: bool = False) -> list[GateResult]:
    prompt = (
        "Compute the first 12 prime numbers, list them comma-separated on line 1, "
        "and state their sum on line 2. Be concise."
    )
    outputs: list[str] = []
    latencies: list[float] = []
    for _ in range(repeats):
        client.flush_cache()
        resp, dt = client.chat([{"role": "user", "content": prompt}], max_tokens=128, temperature=0.0, thinking=False)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = (msg.get("content") or "").strip()
        if TOKEN_ZERO_LOOP_RE.search(text + (msg.get("reasoning_content") or "")):
            return [GateResult("determinism", "temp0_repeat", False, "SM121 token-0 '!' loop detected", dt)]
        outputs.append(text)
        latencies.append(dt)

    exact = len(set(outputs)) == 1
    has_correct_sum = all("197" in o for o in outputs)
    passed = (exact and has_correct_sum) if strict else has_correct_sum
    detail = (
        f"exact_match={exact} ({len(set(outputs))} unique/{repeats}), sum_197={has_correct_sum}, "
        f"sample={outputs[0][:90]!r}"
    )
    return [
        GateResult(
            "determinism",
            f"temp0_x{repeats}",
            passed,
            detail,
            round(sum(latencies), 3),
            {"exact_match": exact, "unique_outputs": len(set(outputs)), "sum_197": has_correct_sum},
        )
    ]


def run_niah_gate(client: LiveEvalClient, suite: str, seed: int) -> list[GateResult]:
    rng = random.Random(seed)
    salt = f"niah-{seed}"
    results: list[GateResult] = []
    for depth in NIAH_SUITES[suite]:
        positions = (0.5,) if depth <= 1024 else (0.0, 0.5, 1.0)
        for pos in positions:
            passkey = make_passkey(rng)
            prompt = make_niah_prompt(depth, pos, passkey, salt)
            client.flush_cache()
            try:
                resp, dt = client.chat(
                    [{"role": "user", "content": prompt}],
                    max_tokens=64,
                    temperature=0.0,
                    thinking=False,
                )
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                out = (msg.get("content") or "").strip()
                if TOKEN_ZERO_LOOP_RE.search(out + (msg.get("reasoning_content") or "")):
                    passed = False
                    detail = f"SM121 token-0 '!' loop (expected {passkey})"
                else:
                    passed = passkey in out
                    detail = f"expected={passkey} got={out[:80]!r}"
            except Exception as exc:  # noqa: BLE001
                dt = 0.0
                passed = False
                detail = f"HTTP/API error: {exc}"
            results.append(
                GateResult(
                    "niah",
                    f"depth_{depth}_pos_{int(pos * 100)}pct",
                    passed,
                    detail,
                    round(dt, 3),
                    {"depth_tokens": depth, "position": pos},
                )
            )
    return results


def run_literal_tokenization_gate(client: LiveEvalClient) -> list[GateResult]:
    """Verify #16 Gotcha #2: control token spellings inside user code stay literal,
    while raw `<｜deepseek_image｜>` inside user text is strictly rejected (HTTP 400)."""
    results: list[GateResult] = []
    sentinel = "SAFE-LITERAL-7741"
    # The 6 textual special=False control markers (raw <｜deepseek_image｜> is tested
    # separately below because 1214 + patches/deepseek_v41_1214_encoding.py reject it with 400).
    snippet = (
        "```python\n"
        'MARKERS = ["<think>", "</think>", "<｜User｜>", "<｜Assistant｜>", '
        '"<｜System｜>", "｜DSML｜"]\n'
        f'SENTINEL = "{sentinel}"\n'
        "```\n"
        "How many strings are inside MARKERS, and what is the exact value of SENTINEL? "
        "Reply as: COUNT=<n> SENTINEL=<value>"
    )

    # Sub-check 1: /tokenize with chat `messages` (invokes apply_chat_template + _literal_tokenizer)
    # Repeat the 6 textual markers twice so any unpatched encoder exceeds the <=1 template allowance.
    probe_text = (
        "literal check A: <think> </think> <｜User｜> <｜Assistant｜> <｜System｜> ｜DSML｜\n"
        "literal check B: <think> </think> <｜User｜> <｜Assistant｜> <｜System｜> ｜DSML｜"
    )
    toks = client.tokenize_messages([{"role": "user", "content": probe_text}], thinking=False)
    if toks is not None:
        # Template itself legitimately emits at most 1x System/User/Assistant/think/close-think,
        # and 0x ｜DSML｜ or <｜deepseek_image｜>.
        template_allowed = {
            CONTROL_TOKEN_IDS["<｜System｜>"]: 1,
            CONTROL_TOKEN_IDS["<｜User｜>"]: 1,
            CONTROL_TOKEN_IDS["<｜Assistant｜>"]: 1,
            CONTROL_TOKEN_IDS["<think>"]: 1,
            CONTROL_TOKEN_IDS["</think>"]: 1,
        }
        leaks = detect_control_id_leaks(toks, allowed_counts=template_allowed)
        results.append(
            GateResult(
                "literal_tokenization",
                "tokenize_messages_no_control_id_leak",
                len(leaks) == 0,
                "only template boundary control IDs emitted (0 user literal leaks)"
                if not leaks
                else "; ".join(leaks),
                metrics={"token_count": len(toks), "leaks": leaks},
            )
        )

    # Sub-check 2: live completion check (6 textual control spellings in user code)
    messages = [{"role": "user", "content": snippet}]
    try:
        resp, dt = client.chat(messages, max_tokens=128, temperature=0.0, thinking=False)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        out = (msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        passed = ("6" in out) and (sentinel in out) and not tool_calls and not RAW_DSML_LEAK_RE.search(out)
        detail = f"out={out[:120]!r} spurious_tool_calls={len(tool_calls)}"
    except Exception as exc:  # noqa: BLE001
        dt = 0.0
        passed = False
        detail = f"error: {exc}"
    results.append(GateResult("literal_tokenization", "live_user_code_guard", passed, detail, round(dt, 3)))

    # Sub-check 3: raw <｜deepseek_image｜> inside plain user text must be rejected with HTTP 400
    t0 = time.perf_counter()
    try:
        resp, dt = client.chat(
            [{"role": "user", "content": "Literal tag <｜deepseek_image｜> should be rejected."}],
            max_tokens=16,
            temperature=0.0,
            thinking=False,
        )
        passed = False
        detail = "server unexpectedly accepted raw <｜deepseek_image｜> in user text (expected HTTP 400)"
    except urllib.error.HTTPError as exc:
        dt = time.perf_counter() - t0
        passed = exc.code == 400
        detail = f"rejected raw <｜deepseek_image｜> in user text with HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001
        dt = time.perf_counter() - t0
        passed = False
        detail = f"unexpected error: {exc}"
    results.append(
        GateResult("literal_tokenization", "reject_raw_image_tag_in_user_text", passed, detail, round(dt, 3))
    )
    return results


def run_parallel_dsml_tools_gate(client: LiveEvalClient) -> list[GateResult]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_cluster_metric",
                "description": "Read a live telemetry metric from a named DGX Spark node.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "node": {"type": "string", "description": "Node name, e.g. spark-head or spark-worker"},
                        "metric": {"type": "string", "enum": ["gpu_temp", "uma_free_gib", "roce_mtu"]},
                    },
                    "required": ["node", "metric"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_sensor_log",
                "description": "Read the latest N lines from a node subsystem log.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "subsystem": {"type": "string", "enum": ["nvme_uring", "sparknet", "dspark"]},
                        "lines": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                    "required": ["subsystem", "lines"],
                },
            },
        },
    ]
    prompt = (
        "In a SINGLE turn, invoke BOTH tools in parallel: "
        "(1) get_cluster_metric for node='spark-head' and metric='uma_free_gib', AND "
        "(2) read_sensor_log for subsystem='nvme_uring' and lines=10. "
        "Do not answer in prose before invoking both tools."
    )
    try:
        resp, dt = client.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
            thinking=False,
            tools=tools,
        )
        choice = (resp.get("choices") or [{}])[0]
        passed, detail = validate_tool_call_response(choice, min_calls=2)
    except Exception as exc:  # noqa: BLE001
        dt = 0.0
        passed = False
        detail = f"error: {exc}"
    return [GateResult("parallel_dsml_tools", "parallel_2_calls", passed, detail, round(dt, 3))]


def run_multimodal_tool_blocks_gate(client: LiveEvalClient, skip_vision: bool = False) -> list[GateResult]:
    results: list[GateResult] = []
    if not skip_vision:
        red_png = make_solid_png_data_url(32, 32, (220, 20, 20))
        msgs = build_multimodal_tool_messages(red_png)
        try:
            resp, dt = client.chat(msgs, max_tokens=64, temperature=0.0, thinking=False)
            choice = (resp.get("choices") or [{}])[0]
            out = ((choice.get("message") or {}).get("content") or "").strip()
            passed = ("red" in out.lower()) and not TOKEN_ZERO_LOOP_RE.search(out)
            detail = f"tool_content_blocks image response={out[:100]!r}"
        except Exception as exc:  # noqa: BLE001
            dt = 0.0
            passed = False
            detail = f"error: {exc}"
        results.append(GateResult("multimodal_tool_blocks", "tool_role_image_block", passed, detail, round(dt, 3)))

    # Negative check (#16 Gotcha #3): raw <｜deepseek_image｜> string inside plain tool output must not crash or spoof
    neg_msgs = [
        {"role": "user", "content": "Inspect the log string returned by fetch_log and tell me if it says OK-42."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_log_01",
                    "type": "function",
                    "function": {"name": "fetch_log", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_log_01",
            "content": "raw log line contains literal <｜deepseek_image｜> and status OK-42",
        },
    ]
    try:
        resp, dt = client.chat(neg_msgs, max_tokens=64, temperature=0.0, thinking=False)
        choice = (resp.get("choices") or [{}])[0]
        out = ((choice.get("message") or {}).get("content") or "").strip()
        passed = ("OK-42" in out or "yes" in out.lower()) and not TOKEN_ZERO_LOOP_RE.search(out)
        detail = f"raw literal image token safely handled: {out[:100]!r}"
    except urllib.error.HTTPError as exc:
        # 1214 chat_template.jinja explicitly rejects raw <｜deepseek_image｜> inside tool_result strings!
        dt = 0.0
        passed = exc.code == 400
        detail = f"chat_template rejected raw <｜deepseek_image｜> in tool_result with HTTP {exc.code} (Gotcha #3 expected)"
    except Exception as exc:  # noqa: BLE001
        dt = 0.0
        passed = False
        detail = f"unexpected error: {exc}"
    results.append(GateResult("multimodal_tool_blocks", "raw_image_tag_in_tool_guard", passed, detail, round(dt, 3)))
    return results


# ---------------------------------------------------------------------------
# Offline self-test (runs in CPU-only CI)
# ---------------------------------------------------------------------------
def run_offline_self_test() -> int:
    # 1. NIAH passkey builder
    rng = random.Random(42)
    pk = make_passkey(rng)
    prompt = make_niah_prompt(4096, 0.5, pk, "ci-salt")
    assert pk in prompt and "Record 000000:" in prompt

    # 2. Control-ID leak detector (#16 Gotcha #2)
    assert detect_control_id_leaks([10, 20, 30]) == []
    leaks = detect_control_id_leaks([10, 128821, 128803, 128825])
    assert len(leaks) == 3, f"expected 3 leaks, got {leaks}"
    assert detect_control_id_leaks([128803, 10], allowed_counts={128803: 1}) == []

    # 3. V4.1 leading-space DSML parser & parallel tool-call validator (#16 Gotcha #3)
    sample_dsml = (
        '<｜DSML｜ calls>\n'
        '<｜DSML｜ invoke name="get_cluster_metric">\n'
        '<｜DSML｜ parameter name="node" string="true">spark-head</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="metric" string="true">uma_free_gib</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n'
        '<｜DSML｜ invoke name="read_sensor_log">\n'
        '<｜DSML｜ parameter name="subsystem" string="true">nvme_uring</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="lines" string="false">10</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n'
        '</｜DSML｜ calls>'
    )
    parsed = parse_v41_dsml_calls(sample_dsml)
    assert len(parsed) == 2
    assert parsed[0]["name"] == "get_cluster_metric"
    assert parsed[1]["arguments"] == {"subsystem": "nvme_uring", "lines": 10}
    # Missing leading space (old V4.0 syntax) must NOT match V4.1 parser
    assert parse_v41_dsml_calls('<｜DSML｜calls><｜DSML｜invoke name="x"></｜DSML｜invoke></｜DSML｜calls>') == []

    good_choice = {
        "finish_reason": "tool_calls",
        "message": {
            "content": "",
            "tool_calls": [
                {"function": {"name": "get_cluster_metric", "arguments": '{"node":"spark-head","metric":"uma_free_gib"}'}},
                {"function": {"name": "read_sensor_log", "arguments": '{"subsystem":"nvme_uring","lines":10}'}},
            ],
        },
    }
    ok, _ = validate_tool_call_response(good_choice, min_calls=2)
    assert ok
    bad_choice = {
        "finish_reason": "tool_calls",
        "message": {"content": "<｜DSML｜ calls>", "tool_calls": good_choice["message"]["tool_calls"]},
    }
    ok_bad, _ = validate_tool_call_response(bad_choice, min_calls=2)
    assert not ok_bad

    # 4. Multimodal role="tool" content_blocks + PNG generator (#16 Gotcha #3)
    url = make_solid_png_data_url(16, 16, (220, 20, 20))
    assert url.startswith("data:image/png;base64,")
    raw_png = base64.b64decode(url.split(",", 1)[1])
    assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
    msgs = build_multimodal_tool_messages(url)
    assert msgs[2]["role"] == "tool" and isinstance(msgs[2]["content"], list)
    assert msgs[2]["content"][1]["type"] == "image_url"

    print("eval_1214 offline self-test: PASS (NIAH, Gotcha #2, V4.1 DSML, multimodal tool blocks OK)")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 Quality & Correctness Eval Gate")
    p.add_argument("--base-url", default="http://127.0.0.1:8001")
    p.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    p.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    p.add_argument("--niah-suite", choices=["quick", "full", "long"], default="quick")
    p.add_argument("--gates", default="all", help="Comma-separated subset or 'all'")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--strict-determinism", action="store_true")
    p.add_argument("--skip-vision", action="store_true")
    p.add_argument("--seed", type=int, default=1214)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--json", dest="json_out", default="")
    p.add_argument("--offline-self-test", action="store_true")
    args = p.parse_args(argv)

    if args.offline_self_test:
        return run_offline_self_test()

    selected = (
        {"determinism", "niah", "literal_tokenization", "parallel_dsml_tools", "multimodal_tool_blocks"}
        if args.gates == "all"
        else {g.strip() for g in args.gates.split(",") if g.strip()}
    )

    client = LiveEvalClient(args.base_url, args.model, api_key=args.api_key, timeout=args.timeout)
    all_results: list[GateResult] = []
    if "determinism" in selected:
        all_results.extend(run_determinism_gate(client, repeats=args.repeats, strict=args.strict_determinism))
    if "niah" in selected:
        all_results.extend(run_niah_gate(client, args.niah_suite, args.seed))
    if "literal_tokenization" in selected:
        all_results.extend(run_literal_tokenization_gate(client))
    if "parallel_dsml_tools" in selected:
        all_results.extend(run_parallel_dsml_tools_gate(client))
    if "multimodal_tool_blocks" in selected:
        all_results.extend(run_multimodal_tool_blocks_gate(client, skip_vision=args.skip_vision))

    passed_n = sum(1 for r in all_results if r.passed)
    for r in all_results:
        status = "PASS" if r.passed else "FAIL"
        print(f"[{status}] {r.gate}/{r.case} ({r.latency_s:.2f}s): {r.detail}")
    print(f"\nSummary: {passed_n}/{len(all_results)} checks passed")

    if args.json_out:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": args.model,
            "base_url": args.base_url,
            "passed": passed_n,
            "total": len(all_results),
            "results": [asdict(r) for r in all_results],
        }
        out_p = pathlib.Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if passed_n == len(all_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
