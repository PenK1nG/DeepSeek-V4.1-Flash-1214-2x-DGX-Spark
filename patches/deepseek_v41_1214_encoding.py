# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash-1214 boundary-safe prompt encoding & multimodal tool-result patch.

Closes the exact gaps between canonical vLLM (`de7cf7f8`) / `spark-ds41f-1209` (`0009` patch)
and the official `DeepSeek-V4.1-Flash-1214` `encoding/encoding.py` + `chat_template.jinja`:

1. Boundary-safe `_Prompt(str)` + `_literal_tokenizer()` + `tokenize_prompt()`:
   - Template control tokens (`<｜begin▁of▁sentence｜>`, `<｜end▁of▁sentence｜>`,
     `<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<｜latest_reminder｜>`,
     `<think>`, `</think>`, `｜DSML｜`, `<｜deepseek_image｜>`, and task tokens)
     keep their exact control token IDs via explicit `special_spans`.
   - Same-named spellings inside user/system/tool text or code are encoded as
     ordinary literal text (no control IDs emitted) without sentinel/escaping hacks.
   - The 8 visual grounding markers (`<｜ref｜>`, `<｜/ref｜>`, `<｜box｜>`,
     `<｜/box｜>`, `<｜point｜>`, `<｜/point｜>`, `<｜polygon｜>`, `<｜/polygon｜>`,
     IDs `129271..129278`) remain control tokens ONLY inside assistant content,
     reasoning, and tool-call arguments — never in user/system/tool turns.
   - Caller-supplied `_Prompt` spans on input are stripped so quoted prompts cannot
     spoof role delimiters.

2. Structured multimodal `role="tool"` `content_blocks` & raw image-tag rejection:
   - Preserves `content_blocks` (and list `content`) on `role="tool"` messages,
     including nested `image` / `image_url` / `input_image` / `image_pil` /
     `image_embeds` blocks inside `<tool_result>...</tool_result>` as genuine
     `<｜deepseek_image｜>` control tokens (`129264`), collected in final
     post-`sort_tool_results_by_call_order` prompt order.
   - Strictly rejects raw `<｜deepseek_image｜>` strings inside textual fields
     (`content`, `reasoning_content`, `text` blocks, and `tool_result` text) with
     `ValueError` instead of silently mutating them or emitting fake image IDs.

3. Drop-in vLLM integration:
   - `apply_1214_chat_template(...)` and `install_vllm_1214_encoding_patch()` wrap
     vLLM's `DeepseekV41Tokenizer` / `deepseek_v41_encoding` cleanly while preserving
     vLLM API controls (`add_generation_prompt`, `continue_final_message`,
     `prefix: true`, `developer` role, `response_format`, `tool_reference`, and
     OpenAI/DeepSeek `reasoning_effort` aliases).
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from functools import lru_cache
from string import Formatter
from typing import Any

# ============================================================
# Special Tokens & Constants
# ============================================================

bos_token: str = "<｜begin▁of▁sentence｜>"
eos_token: str = "<｜end▁of▁sentence｜>"
thinking_start_token: str = "<think>"
thinking_end_token: str = "</think>"
dsml_token: str = "｜DSML｜"

SYSTEM_SP_TOKEN: str = "<｜System｜>"
USER_SP_TOKEN: str = "<｜User｜>"
ASSISTANT_SP_TOKEN: str = "<｜Assistant｜>"
LATEST_REMINDER_SP_TOKEN: str = "<｜latest_reminder｜>"

IMAGE_PLACEHOLDER: str = "<｜deepseek_image｜>"
IMAGE_TAG_PATTERN = re.compile(r"<image>(.*?)</image>", re.DOTALL)

DS_TASK_SP_TOKENS: dict[str, str] = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
VALID_TASKS: set[str] = set(DS_TASK_SP_TOKENS.keys())

_GROUNDING_TOKENS: tuple[str, ...] = (
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
)
_GROUNDING_PATTERN = re.compile(
    "|".join(re.escape(token) for token in _GROUNDING_TOKENS)
)

_IMAGE_BLOCK_TYPES = frozenset(
    {"image", "image_url", "input_image", "image_pil", "image_embeds"}
)
_TEXT_BLOCK_TYPES = frozenset({"text", "input_text", "output_text"})

# ============================================================
# Boundary-Safe _Prompt & Literal Tokenizer
# ============================================================


class _Prompt(str):
    """`str` subclass carrying exact template control-token byte/char spans."""

    special_spans: tuple[tuple[int, int], ...]

    def __new__(
        cls,
        text: str,
        special_spans: tuple[tuple[int, int], ...] = (),
    ) -> _Prompt:
        result = super().__new__(cls, text)
        result.special_spans = special_spans
        return result

    def __add__(self, other: str) -> _Prompt:
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([self, other])

    def __radd__(self, other: str) -> _Prompt:
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([other, self])

    def strip_suffix(self, suffix: str) -> _Prompt:
        """Remove a trailing suffix while preserving remaining control spans."""
        if not suffix or not self.endswith(suffix):
            return self
        cut = len(self) - len(suffix)
        kept = tuple((s, e) for s, e in self.special_spans if e <= cut)
        return _Prompt(str(self)[:cut], kept)


def _join_prompts(parts: Iterable[str], separator: str = "") -> _Prompt:
    texts: list[str] = []
    spans: list[tuple[int, int]] = []
    offset = 0
    for part in parts:
        if texts:
            offset += len(separator)
        if isinstance(part, _Prompt):
            spans.extend(
                (start + offset, end + offset) for start, end in part.special_spans
            )
        texts.append(part)
        offset += len(part)
    return _Prompt(separator.join(texts), tuple(spans))


def _special(text: str) -> _Prompt:
    return _Prompt(text, ((0, len(text)),) if text else ())


def _format_prompt(template: str, **values: object) -> _Prompt:
    parts: list[str] = []
    for literal, field, format_spec, conversion in Formatter().parse(template):
        parts.append(literal)
        if field is not None:
            assert not format_spec and conversion is None
            value = values[field]
            parts.append(value if isinstance(value, _Prompt) else format(value, ""))
    return _join_prompts(parts)


def _assistant_content(text: str) -> _Prompt:
    """Keep the 8 visual grounding markers as control tokens in assistant turns."""
    spans = list(text.special_spans) if isinstance(text, _Prompt) else []
    existing = set(spans)
    for match in _GROUNDING_PATTERN.finditer(text):
        sp = match.span()
        if sp not in existing:
            spans.append(sp)
            existing.add(sp)
    return _Prompt(text, tuple(sorted(spans)))


def _strip_input_spans(value: Any) -> Any:
    """Discard caller-supplied control annotations in already-copied message data."""
    if isinstance(value, _Prompt):
        return str(value)
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _strip_input_spans(item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _strip_input_spans(item)
    return value


@lru_cache(maxsize=4)
def _literal_tokenizer(
    backend: Any, _model_vocab_size: int, _added_token_count: int
) -> tuple[Any, dict[str, int]]:
    """Build a cached plain-text clone of the HF Rust fast tokenizer.

    Stripping `added_tokens` ensures literal control-token strings in user/tool
    text are split by the base BPE model rather than mapped to control IDs.
    Clearing `padding` and `truncation` prevents caller batch settings from
    corrupting individual slice encodings without mutating the caller's backend.
    """
    data = json.loads(backend.to_str())
    special_ids = {token["content"]: token["id"] for token in data["added_tokens"]}
    data["added_tokens"] = []
    data["padding"] = None
    data["truncation"] = None
    return type(backend).from_str(json.dumps(data, ensure_ascii=False)), special_ids


def tokenize_prompt(
    prompt: str,
    tokenizer: Any,
    *,
    truncation: bool = False,
    max_length: int | None = None,
    truncation_side: str | None = None,
) -> list[int]:
    """Tokenize an intact `_Prompt` returned by `encode_messages()` / `encode_case()`.

    Preserves template control token IDs (and assistant grounding token IDs)
    while encoding every non-special slice through the added-token-free BPE
    tokenizer. Rejects plain `str` so callers cannot accidentally drop spans.
    """
    if not isinstance(prompt, _Prompt):
        raise TypeError(
            "Use the intact _Prompt returned by encode_messages() or encode_case()"
        )
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise TypeError("tokenize_prompt requires a Hugging Face fast tokenizer")
    plain, special_ids = _literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    token_ids: list[int] = []
    cursor = 0
    for start, end in prompt.special_spans:
        if start > cursor:
            token_ids.extend(
                plain.encode(prompt[cursor:start], add_special_tokens=False).ids
            )
        token = prompt[start:end]
        if token not in special_ids:
            raise ValueError(f"Tokenizer does not define control token {token!r}")
        token_ids.append(special_ids[token])
        cursor = end
    if cursor < len(prompt):
        token_ids.extend(plain.encode(prompt[cursor:], add_special_tokens=False).ids)

    if truncation and max_length is not None and len(token_ids) > max_length:
        side = truncation_side or getattr(tokenizer, "truncation_side", "right")
        if side == "left":
            token_ids = token_ids[-max_length:] if max_length > 0 else []
        else:
            token_ids = token_ids[:max_length]
    return token_ids


# ============================================================
# Templates & Reasoning Effort
# ============================================================

system_msg_template: str = "{content}"
user_msg_template: str = "{content}"
latest_reminder_msg_template: str = "{content}"
assistant_msg_template: str = "{reasoning}{content}{tool_calls}" + eos_token
assistant_msg_wo_eos_template: str = "{reasoning}{content}{tool_calls}"
thinking_template: str = "{reasoning_content}"

response_format_template: str = (
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"
)
tool_output_template: str = "<tool_result>{content}</tool_result>"

tool_calls_block_name: str = " calls"
tool_call_tag_name: str = " invoke"
tool_parameter_tag_name: str = " parameter"

tool_call_template: str = (
    '<{dsml_token}{tool_call_tag_name} name="{name}">\n'
    "{arguments}\n"
    "</{dsml_token}{tool_call_tag_name}>"
)
tool_calls_template: str = (
    "<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>"
)

REASONING_EFFORT_TEMPLATE: str = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)

# Reference mappings from 1214 encoding.py
REFERENCE_REASONING_EFFORT_MAPPINGS: dict[str, int] = {
    "low": 50,
    "high": 75,
    "max": 100,
}

# Extended OpenAI/DeepSeek API aliases matching chat_template.jinja + spark-ds41f 0009
API_REASONING_EFFORT_MAPPINGS: dict[str, int] = {
    "none": 75,
    "minimal": 50,
    "low": 50,
    "medium": 75,
    "high": 75,
    "xhigh": 75,
    "max": 100,
    "ultra": 100,
}
REASONING_EFFORT_MAPPINGS = REFERENCE_REASONING_EFFORT_MAPPINGS
DEFAULT_REASONING_EFFORT: str = "high"

TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:

<{dsml_token}{tc_block_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">
<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>
...
</{dsml_token}{tool_call_tag_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">
...
</{dsml_token}{tool_call_tag_name}>
</{dsml_token}{tc_block_name}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""


def to_json(value: Any) -> str:
    """Serialize a value to JSON string preserving key insertion order."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return json.dumps(value, ensure_ascii=True)


def _split_tool_name(
    name: str, namespace: str | None = None
) -> tuple[str | None, str]:
    prefix, separator, bare_name = name.partition("::")
    if separator:
        assert namespace in (None, prefix), (
            f"Conflicting tool namespaces: {namespace} != {prefix}"
        )
        namespace, name = prefix, bare_name
    assert "::" not in name, f"Tool name must not contain '::': {name}"
    assert namespace is None or "::" not in namespace, (
        f"Tool namespace must not contain '::': {namespace}"
    )
    return namespace, name


def _tool_name_for_encoding(tool: dict[str, Any]) -> str:
    namespace = tool.get("namespace")
    if isinstance(namespace, dict):
        namespace = namespace["name"]
    namespace, name = _split_tool_name(tool["name"], namespace)
    return name if namespace is None else f"{namespace}::{name}"


def _collect_tools(
    tools: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Normalize OpenAI tool definitions, honoring namespaces & `defer_loading`."""
    visible: list[dict[str, Any]] = []
    catalog: dict[str, dict[str, Any]] = {}
    for tool in tools:
        raw_fn = tool["function"] if "function" in tool else tool
        function = dict(raw_fn)
        if tool.get("namespace") is not None:
            function["namespace"] = tool["namespace"]
        function["name"] = _tool_name_for_encoding(function)
        namespace = function.pop("namespace", None)
        if isinstance(namespace, dict) and namespace.get("description"):
            function["description"] = (
                namespace["description"] + "\n" + (function.get("description") or "")
            )
        deferred = bool(
            function.pop("defer_loading", None)
            if "defer_loading" in function
            else tool.get("defer_loading", False)
        )
        name = function.get("name")
        if isinstance(name, str) and name:
            catalog[name] = function
        if not deferred:
            visible.append(function)
    return visible, catalog


def tools_from_openai_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract non-deferred function definitions with namespace-qualified names."""
    return _collect_tools(tools)[0]


def tool_calls_from_openai_format(
    tool_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    calls = []
    for tool_call in tool_calls:
        function = tool_call["function"]
        namespace, name = _split_tool_name(
            function["name"],
            tool_call.get("namespace") or function.get("namespace"),
        )
        call = {"name": name, "arguments": function["arguments"]}
        if namespace is not None:
            call["namespace"] = namespace
        calls.append(call)
    return calls


def tool_calls_to_openai_format(
    tool_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    calls = []
    for tool_call in tool_calls:
        call: dict[str, Any] = {
            "type": "function",
            "function": {
                "name": tool_call["name"],
                "arguments": tool_call["arguments"],
            },
        }
        if tool_call.get("namespace") is not None:
            call["namespace"] = tool_call["namespace"]
        calls.append(call)
    return calls


def render_reasoning_effort(
    index: int,
    thinking_mode: str,
    effort: str | int | None,
    *,
    allow_api_aliases: bool = False,
) -> str:
    """Render the V4.1 numeric reasoning effort prefix (thinking mode, index 0 only)."""
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    mappings = (
        API_REASONING_EFFORT_MAPPINGS
        if allow_api_aliases
        else REFERENCE_REASONING_EFFORT_MAPPINGS
    )
    assert (type(effort) is int and 1 <= effort <= 100) or (
        isinstance(effort, str) and effort in mappings
    ), (
        "Invalid reasoning effort for deepseek_v41: "
        f"{effort}, should be int within [1,100] or {list(mappings)}"
    )
    if isinstance(effort, str):
        effort = mappings[effort]
    if index == 0 and thinking_mode == "thinking":
        return REASONING_EFFORT_TEMPLATE.format(budget=effort)
    return ""


def render_tools(tools: list[dict[str, Any]]) -> _Prompt:
    tools_json = [to_json(t) for t in tools]
    return _format_prompt(
        TOOLS_TEMPLATE,
        tool_schemas="\n".join(tools_json),
        dsml_token=_special(dsml_token),
        tc_block_name=tool_calls_block_name,
        tool_call_tag_name=tool_call_tag_name,
        tool_parameter_tag_name=tool_parameter_tag_name,
        thinking_start_token=_special(thinking_start_token),
        thinking_end_token=_special(thinking_end_token),
    )


def encode_arguments_to_dsml(tool_call: dict[str, Any]) -> _Prompt:
    p_dsml_template = (
        '<{dsml_token}{tool_parameter_tag_name} name="{key}" string="{is_str}">'
        "{value}</{dsml_token}{tool_parameter_tag_name}>"
    )
    parts: list[_Prompt] = []
    arguments = tool_call["arguments"]
    if not isinstance(arguments, dict):
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": tool_call["arguments"]}

    for k, v in arguments.items():
        parts.append(
            _format_prompt(
                p_dsml_template,
                dsml_token=_special(dsml_token),
                tool_parameter_tag_name=tool_parameter_tag_name,
                key=_assistant_content(str(k)),
                is_str="true" if isinstance(v, str) else "false",
                value=_assistant_content(v if isinstance(v, str) else to_json(v)),
            )
        )
    return _join_prompts(parts, "\n")


# ============================================================
# Multimodal & Tool Preprocessing (1214 Gotcha #3)
# ============================================================


def parse_tagged_text(text: str) -> str | list[dict[str, Any]]:
    """Convert `<image>path</image>` compact notation into content blocks."""
    matches = list(IMAGE_TAG_PATTERN.finditer(text))
    remaining = IMAGE_TAG_PATTERN.sub("", text)
    if "<image>" in remaining or "</image>" in remaining:
        raise ValueError("Malformed <image>path</image> tag")
    if not matches:
        return text
    blocks: list[dict[str, Any]] = []
    cursor = 0
    for match in matches:
        if match.start() > cursor:
            blocks.append({"type": "text", "text": text[cursor : match.start()]})
        path = match.group(1)
        if not path:
            raise ValueError("Image path must not be empty")
        blocks.append({"type": "image_url", "image_url": {"url": path}})
        cursor = match.end()
    if cursor < len(text):
        blocks.append({"type": "text", "text": text[cursor:]})
    return blocks


def _is_image_block(block: Any) -> bool:
    return isinstance(block, Mapping) and block.get("type") in _IMAGE_BLOCK_TYPES


def _extract_image(block: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize OpenAI / Anthropic / vLLM image blocks into an image record."""
    btype = block.get("type")
    record: dict[str, Any] = {"type": "image"}
    if btype in ("image_url", "input_image"):
        image_url = block.get("image_url")
        if isinstance(image_url, str):
            record["url"] = image_url
        elif isinstance(image_url, Mapping):
            record["url"] = image_url.get("url", "")
        elif "url" in block:
            record["url"] = block["url"]
        elif "image_pil" in block:
            record["image_pil"] = block["image_pil"]
        else:
            record["url"] = ""
    else:
        for key in ("source", "url", "data", "image_pil", "image_embeds"):
            if key in block:
                record[key] = block[key]
    if not any(
        record.get(key) is not None and record.get(key) != ""
        for key in ("source", "url", "data", "image_pil", "image_embeds")
    ):
        raise ValueError("Image block does not contain a valid source")
    return record


def _validate_no_image_sp_tokens(msg: Mapping[str, Any]) -> None:
    """Reject raw `<｜deepseek_image｜>` in any textual message field."""
    content = msg.get("content")
    if isinstance(content, str) and IMAGE_PLACEHOLDER in content:
        raise ValueError(
            f"Message content contains image special token '{IMAGE_PLACEHOLDER}'. "
            "Images should be provided as image content blocks."
        )
    reasoning_content = msg.get("reasoning_content")
    if isinstance(reasoning_content, str) and IMAGE_PLACEHOLDER in reasoning_content:
        raise ValueError(
            f"reasoning_content contains image special token '{IMAGE_PLACEHOLDER}'"
        )
    # Also validate nested text inside content / content_blocks lists early.
    for field in ("content", "content_blocks"):
        val = msg.get(field)
        if isinstance(val, list):
            _validate_blocks_no_image_sp_tokens(val)


def _validate_blocks_no_image_sp_tokens(blocks: list[Any]) -> None:
    for block in blocks:
        if not isinstance(block, Mapping):
            continue
        btype = block.get("type")
        if btype in _TEXT_BLOCK_TYPES:
            text = block.get("text") or ""
            if isinstance(text, str) and IMAGE_PLACEHOLDER in text:
                raise ValueError(
                    f"Text block contains image placeholder '{IMAGE_PLACEHOLDER}': "
                    f"'{text[:100]}'. Images should be separate content blocks."
                )
        elif btype == "tool_result":
            tc = block.get("content")
            if isinstance(tc, str) and IMAGE_PLACEHOLDER in tc:
                raise ValueError(
                    f"tool_result contains image special token '{IMAGE_PLACEHOLDER}'. "
                    "Images should be provided as image content blocks."
                )
            if isinstance(tc, list):
                _validate_blocks_no_image_sp_tokens(tc)


def _process_image_blocks(
    blocks: list[Any], image_placeholder: str = IMAGE_PLACEHOLDER
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Replace image blocks with `_special(IMAGE_PLACEHOLDER)` in prompt order.

    Recurses into `tool_result` content lists so images returned by tools keep
    both their control token ID (`129264`) and their exact prompt ordering.
    """
    new_blocks: list[Any] = []
    images: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, Mapping):
            new_blocks.append(block)
            continue
        btype = block.get("type")
        if _is_image_block(block):
            new_blocks.append({"type": "text", "text": _special(image_placeholder)})
            extracted = _extract_image(block)
            if "_ds1214_img_idx" in block:
                extracted["_ds1214_img_idx"] = int(block["_ds1214_img_idx"])
            images.append(extracted)
        elif btype == "tool_result":
            tc = block.get("content")
            if isinstance(tc, str) and image_placeholder in tc:
                raise ValueError(
                    f"tool_result contains image special token '{image_placeholder}'. "
                    "Images should be provided as image content blocks."
                )
            if isinstance(tc, list):
                block_copy = dict(block)
                block_copy["content"], nested_images = _process_image_blocks(
                    tc, image_placeholder
                )
                new_blocks.append(block_copy)
                images.extend(nested_images)
            else:
                new_blocks.append(dict(block))
        elif btype in _TEXT_BLOCK_TYPES:
            text = block.get("text") or ""
            if isinstance(text, str) and not isinstance(text, _Prompt) and image_placeholder in text:
                raise ValueError(
                    f"Text block contains image placeholder '{image_placeholder}': "
                    f"'{text[:100]}'. Images should be separate content blocks."
                )
            new_blocks.append({"type": "text", "text": text})
        else:
            new_blocks.append(dict(block))
    return new_blocks, images


def merge_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge `role="tool"` messages into `<tool_result>` blocks on user turns.

    Preserves structured multimodal `content_blocks` (and list `content`) on
    `role="tool"` messages — matching `1214`'s `encoding.py` & `chat_template.jinja`.
    """
    merged: list[dict[str, Any]] = []
    for raw_msg in messages:
        msg = _strip_input_spans(copy.deepcopy(raw_msg))
        role = msg.get("role")
        if role == "tool":
            content = msg.get("content", "")
            if msg.get("content_blocks") and not isinstance(msg.get("content"), str):
                content = msg["content_blocks"]
            elif content is None:
                content = ""
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content,
            }
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
            ):
                merged[-1]["content_blocks"].append(tool_block)
            else:
                merged.append({"role": "user", "content_blocks": [tool_block]})
        elif role == "user":
            content_blocks = msg.get("content_blocks")
            if content_blocks is None:
                content = msg.get("content", "")
                content_blocks = (
                    content
                    if isinstance(content, list)
                    else [{"type": "text", "text": content or ""}]
                )
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(content_blocks)
            else:
                new_msg = msg
                new_msg["content_blocks"] = content_blocks
                merged.append(new_msg)
        else:
            merged.append(msg)
    return merged


def sort_tool_results_by_call_order(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Sort `tool_result` blocks inside user turns by the assistant's `tool_calls` order."""
    last_tool_call_order: dict[str, int] = {}
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx
        elif role == "user" and msg.get("content_blocks"):
            tool_blocks = [
                b for b in msg["content_blocks"] if b.get("type") == "tool_result"
            ]
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0),
                )
                sorted_idx = 0
                new_blocks = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks
    return messages


def order_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reorder OpenAI `role="tool"` messages to match post-sort prompt order."""
    order: list[dict[str, Any]] = list(messages)
    call_order: dict[str, int] = {}
    groups: list[tuple[list[int], dict[str, int]]] = []
    group: list[int] = []
    group_task = None
    for idx, msg in enumerate(order):
        role = msg.get("role")
        if role == "tool" and group:
            group.append(idx)
        elif role == "tool":
            group, group_task = [idx], None
        elif role == "user" and group and group_task is None:
            group.append(idx)
        elif role == "user":
            if len(group) > 1 and call_order:
                groups.append((group, dict(call_order)))
            group, group_task = [idx], msg.get("task")
        else:
            if len(group) > 1 and call_order:
                groups.append((group, dict(call_order)))
            group, group_task = [], None
            if role == "assistant" and msg.get("tool_calls"):
                call_order = {}
                for pos, call in enumerate(msg["tool_calls"]):
                    call_id = call.get("id") or call.get("function", {}).get("id", "")
                    if call_id:
                        call_order[call_id] = pos
    if len(group) > 1 and call_order:
        groups.append((group, dict(call_order)))
    for indices, calls in groups:
        tool_positions = [i for i in indices if order[i].get("role") == "tool"]
        if len(tool_positions) < 2 or not calls:
            continue
        tools = sorted(
            (order[i] for i in tool_positions),
            key=lambda m: calls.get(m.get("tool_call_id", ""), 0),
        )
        for pos, msg in zip(tool_positions, tools):
            order[pos] = msg
    return order


def process_image_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize image blocks across messages & nested `tool_result`s in prompt order."""
    processed: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    for raw_msg in messages:
        msg = _strip_input_spans(copy.deepcopy(raw_msg))
        _validate_no_image_sp_tokens(msg)
        if isinstance(msg.get("content"), list) and "content_blocks" not in msg:
            msg["content_blocks"] = msg.pop("content")
        if msg.get("content_blocks"):
            msg["content_blocks"], message_images = _process_image_blocks(
                msg["content_blocks"]
            )
            images.extend(message_images)
            if not isinstance(msg.get("content"), str):
                texts = [
                    block.get("text", "")
                    for block in msg["content_blocks"]
                    if isinstance(block, Mapping) and block.get("type") == "text"
                ]
                msg["content"] = _join_prompts(texts, "\n\n")
        processed.append(msg)
    return processed, images


# ============================================================
# Message Rendering & Main Encoding API
# ============================================================


def find_last_user_index(messages: list[dict[str, Any]]) -> int:
    last_user_index = -1
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role == "user" or (role == "system" and idx > 0):
            content_blocks = messages[idx].get("content_blocks")
            if content_blocks and not any(
                block.get("type") in ("text", "image", "image_url", "input_image")
                for block in content_blocks
            ):
                continue
            last_user_index = idx
            break
    return last_user_index


def render_message(
    index: int,
    messages: list[dict[str, Any]],
    thinking_mode: str,
    drop_thinking: bool = True,
    reasoning_effort: str | int | None = None,
    *,
    last_user_idx: int | None = None,
    tool_catalog: dict[str, dict[str, Any]] | None = None,
    allow_api_aliases: bool = False,
) -> _Prompt:
    assert 0 <= index < len(messages)
    assert thinking_mode in ("chat", "thinking"), (
        f"Invalid thinking_mode `{thinking_mode}`"
    )
    msg = messages[index]
    if last_user_idx is None:
        last_user_idx = find_last_user_index(messages)

    role = msg.get("role")
    content = msg.get("content")
    tools = msg.get("tools")
    response_format = msg.get("response_format")
    tool_calls = msg.get("tool_calls")
    reasoning_content = msg.get("reasoning_content")
    wo_eos = msg.get("wo_eos", False)

    if tools:
        tools, local_catalog = _collect_tools(tools)
        if tool_catalog is None:
            tool_catalog = local_catalog
        elif local_catalog:
            tool_catalog = {**local_catalog, **tool_catalog}
    if tool_calls:
        tool_calls = tool_calls_from_openai_format(tool_calls)

    reasoning_effort_prompt = render_reasoning_effort(
        index, thinking_mode, reasoning_effort, allow_api_aliases=allow_api_aliases
    )
    prompt = _special(
        SYSTEM_SP_TOKEN
        if index == 0 and (reasoning_effort_prompt or role == "system")
        else ""
    )
    prompt += reasoning_effort_prompt

    if role == "system":
        if index > 0:
            prompt += _special(SYSTEM_SP_TOKEN)
        prompt += _format_prompt(system_msg_template, content=content or "")
        if tools:
            prompt += "\n\n" + render_tools(tools)
        if response_format:
            prompt += "\n\n" + response_format_template.format(
                schema=to_json(response_format)
            )

    elif role == "user":
        prompt += _special(USER_SP_TOKEN)
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts: list[str] = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type in _TEXT_BLOCK_TYPES:
                    parts.append(block.get("text") or "")
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts: list[str] = []
                        for b in tool_content:
                            b_type = b.get("type")
                            if b_type in _TEXT_BLOCK_TYPES:
                                text_parts.append(b.get("text") or "")
                            elif b_type in _IMAGE_BLOCK_TYPES:
                                text_parts.append(_special(IMAGE_PLACEHOLDER))
                            elif b_type == "tool_reference":
                                ref_name = b.get("name") or b.get("tool_name") or ""
                                schema = (
                                    tool_catalog.get(ref_name)
                                    if tool_catalog and ref_name
                                    else None
                                )
                                if schema is not None:
                                    text_parts.append(
                                        f"<tool_schema>\n{to_json(schema)}\n</tool_schema>"
                                    )
                                elif ref_name:
                                    text_parts.append(ref_name)
                            else:
                                text_parts.append(f"[Unsupported {b_type}]")
                        tool_content = _join_prompts(text_parts, "\n\n")
                    parts.append(
                        _format_prompt(tool_output_template, content=tool_content)
                    )
                else:
                    parts.append(f"[Unsupported {block_type}]")
            prompt += _join_prompts(parts, "\n\n")
        else:
            prompt += content or ""

    elif role == "latest_reminder":
        prompt += _special(LATEST_REMINDER_SP_TOKEN) + _format_prompt(
            latest_reminder_msg_template, content=content or ""
        )

    elif role == "tool":
        raise NotImplementedError(
            "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"
        )

    elif role == "assistant":
        thinking_part: str | _Prompt = ""
        tc_content: str | _Prompt = ""
        if tool_calls:
            tc_list = [
                _format_prompt(
                    tool_call_template,
                    dsml_token=_special(dsml_token),
                    tool_call_tag_name=tool_call_tag_name,
                    name=_tool_name_for_encoding(tc),
                    arguments=encode_arguments_to_dsml(tc),
                )
                for tc in tool_calls
            ]
            tc_content = "\n\n" + _format_prompt(
                tool_calls_template,
                dsml_token=_special(dsml_token),
                tool_calls=_join_prompts(tc_list, "\n"),
                tc_block_name=tool_calls_block_name,
            )

        summary_content = _assistant_content(content or "")
        rc = _assistant_content(reasoning_content or "")
        prev_has_task = index - 1 >= 0 and messages[index - 1].get("task") is not None

        if thinking_mode == "thinking" and not prev_has_task:
            if not drop_thinking or index > last_user_idx:
                thinking_part = _format_prompt(
                    thinking_template, reasoning_content=rc
                ) + _special(thinking_end_token)

        if wo_eos:
            prompt += _format_prompt(
                assistant_msg_wo_eos_template,
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
        else:
            prompt += _format_prompt(
                assistant_msg_template.replace(eos_token, "{eos}"),
                eos=_special(eos_token),
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
    else:
        raise ValueError(f"Unknown role: {role}")

    if index + 1 < len(messages) and messages[index + 1].get("role") not in (
        "assistant",
        "latest_reminder",
    ):
        return prompt

    task = messages[index].get("task")
    if task is not None:
        assert task in VALID_TASKS, (
            f"Invalid task: '{task}'. Valid tasks are: {list(VALID_TASKS)}"
        )
        task_sp_token = DS_TASK_SP_TOKENS[task]
        if task != "action":
            prompt += _special(task_sp_token)
        else:
            prompt += _special(ASSISTANT_SP_TOKEN)
            prompt += _special(
                thinking_end_token
                if thinking_mode != "thinking"
                else thinking_start_token
            )
            prompt += _special(task_sp_token)
    elif role == "user" or (role == "system" and index > 0):
        prompt += _special(ASSISTANT_SP_TOKEN)
        if not drop_thinking and thinking_mode == "thinking":
            prompt += _special(thinking_start_token)
        elif drop_thinking and thinking_mode == "thinking" and index >= last_user_idx:
            prompt += _special(thinking_start_token)
        else:
            prompt += _special(thinking_end_token)

    return prompt


def _drop_thinking_messages(
    messages: list[dict[str, Any]], last_user_idx: int | None = None
) -> list[dict[str, Any]]:
    if last_user_idx is None:
        last_user_idx = find_last_user_index(messages)
    result = []
    keep_roles = {"user", "system", "tool", "latest_reminder", "direct_search_results"}
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role in keep_roles or idx >= last_user_idx:
            result.append(msg)
        elif role == "assistant":
            copied = copy.copy(msg)
            copied.pop("reasoning_content", None)
            result.append(copied)
    return result


def encode_messages(
    messages: list[dict[str, Any]],
    thinking_mode: str,
    context: list[dict[str, Any]] | None = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: str | int | None = None,
    return_multi_modal_data: bool = False,
    *,
    allow_api_aliases: bool = False,
) -> _Prompt | tuple[_Prompt, dict[str, list[dict[str, Any]]]]:
    """Encode text or multimodal messages into a boundary-safe `_Prompt`."""
    for msg in (context or []) + messages:
        _validate_no_image_sp_tokens(msg)

    merged_context = merge_tool_messages(context or [])
    merged_messages = merge_tool_messages(messages)
    merged_messages = sort_tool_results_by_call_order(
        merged_context + merged_messages
    )[len(merged_context) :]
    processed_context, _ = (
        process_image_messages(merged_context) if merged_context else ([], [])
    )
    processed_messages, images = process_image_messages(merged_messages)

    full_messages = processed_context + processed_messages
    prompt = _special(
        bos_token if add_default_bos_token and len(processed_context) == 0 else ""
    )

    effective_drop_thinking = drop_thinking
    if any(m.get("tools") for m in full_messages):
        effective_drop_thinking = False

    last_user_idx = find_last_user_index(full_messages)
    if thinking_mode == "thinking" and effective_drop_thinking:
        prev_len = len(full_messages)
        full_messages = _drop_thinking_messages(
            full_messages, last_user_idx=last_user_idx
        )
        if len(full_messages) != prev_len:
            last_user_idx = find_last_user_index(full_messages)
        num_to_render = len(full_messages) - (
            len(_drop_thinking_messages(processed_context)) if processed_context else 0
        )
        context_len = len(full_messages) - num_to_render
    else:
        num_to_render = len(processed_messages)
        context_len = len(processed_context)

    tool_catalog: dict[str, dict[str, Any]] = {}
    for m in full_messages:
        if m.get("tools"):
            _, msg_catalog = _collect_tools(m["tools"])
            tool_catalog.update(msg_catalog)

    for idx in range(num_to_render):
        prompt += render_message(
            idx + context_len,
            full_messages,
            thinking_mode=thinking_mode,
            drop_thinking=effective_drop_thinking,
            reasoning_effort=reasoning_effort,
            last_user_idx=last_user_idx,
            tool_catalog=tool_catalog,
            allow_api_aliases=allow_api_aliases,
        )

    if return_multi_modal_data:
        return prompt, {"images": images}
    return prompt


# ============================================================
# vLLM Serving Adapter & Drop-In Monkey Patch
# ============================================================


def _apply_generation_controls_prompt(
    prompt: _Prompt,
    final: dict[str, Any] | None,
    *,
    thinking: bool,
    add_generation_prompt: bool | None,
    continue_final_message: bool,
) -> _Prompt:
    cue = ASSISTANT_SP_TOKEN + (
        thinking_start_token if thinking else thinking_end_token
    )
    cue_prompt = _special(ASSISTANT_SP_TOKEN) + _special(
        thinking_start_token if thinking else thinking_end_token
    )
    final_is_assistant = final is not None and final.get("role") == "assistant"
    if continue_final_message:
        if not final_is_assistant:
            return prompt.strip_suffix(cue)
        if thinking and not final.get("content") and not final.get("tool_calls"):
            return prompt.strip_suffix(thinking_end_token)
        return prompt
    if add_generation_prompt is False and not final_is_assistant:
        return prompt.strip_suffix(cue)
    if add_generation_prompt and final_is_assistant and prompt.endswith(eos_token):
        return prompt + cue_prompt
    return prompt


def _normalize_vllm_messages(messages: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI / vLLM messages without flattening tool `content_blocks`."""
    normalized: list[dict[str, Any]] = []
    for raw in messages:
        msg = _strip_input_spans(copy.deepcopy(dict(raw)))
        content = msg.get("content")
        if isinstance(content, Iterator):
            msg["content"] = list(content)
        role = msg.get("role")
        if role not in (
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
            "latest_reminder",
        ):
            raise ValueError(f"Invalid role: {role}")
        if role == "developer":
            msg["role"] = "system"
        if msg.get("reasoning") is not None and msg.get("reasoning_content") is None:
            msg["reasoning_content"] = msg["reasoning"]
        # Validate raw image placeholder text strictly (never silently rewrite!).
        _validate_no_image_sp_tokens(msg)
        normalized.append(msg)
    return normalized


def _tag_input_image_indices(messages: list[dict[str, Any]]) -> None:
    """Attach 0-based input-order indices to every image block in ``messages``."""
    next_idx = 0

    def _tag_blocks(blocks: list[Any]) -> None:
        nonlocal next_idx
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            if _is_image_block(blk):
                blk["_ds1214_img_idx"] = next_idx
                next_idx += 1
            elif blk.get("type") == "tool_result" and isinstance(
                blk.get("content"), list
            ):
                _tag_blocks(blk["content"])

    for msg in messages:
        cb = msg.get("content_blocks")
        if isinstance(cb, list):
            _tag_blocks(cb)
        else:
            content = msg.get("content")
            if isinstance(content, list):
                _tag_blocks(content)


def apply_1214_chat_template(
    tokenizer: Any,
    messages: list[Mapping[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    tokenize: bool = True,
    thinking: bool | None = None,
    enable_thinking: bool | None = None,
    thinking_mode: str | None = None,
    reasoning_effort: str | int | None = None,
    drop_thinking: bool = True,
    response_format: Any = None,
    add_generation_prompt: bool | None = None,
    continue_final_message: bool = False,
    truncation: bool = False,
    max_length: int | None = None,
    image_order: list[int] | None = None,
) -> _Prompt | list[int]:
    """Drop-in replacement for vLLM's `DeepseekV41Tokenizer.apply_chat_template`."""
    conversation = _normalize_vllm_messages(messages)
    if image_order is not None:
        _tag_input_image_indices(conversation)

    if tools or response_format is not None:
        system = (
            conversation[0]
            if conversation and conversation[0].get("role") == "system"
            else None
        )
        if system is None:
            system = {"role": "system", "content": ""}
            conversation.insert(0, system)
        if tools and not system.get("tools"):
            system["tools"] = tools
        if response_format is not None:
            system["response_format"] = response_format

    # Resolve thinking mode matching chat_template.jinja + vLLM semantics
    if thinking_mode is None:
        if thinking is not None:
            resolved_thinking = bool(thinking)
        elif enable_thinking is not None:
            resolved_thinking = bool(enable_thinking)
        else:
            resolved_thinking = reasoning_effort != "none"
        thinking_mode = "thinking" if resolved_thinking else "chat"
    else:
        resolved_thinking = thinking_mode == "thinking"

    if reasoning_effort == "none":
        resolved_thinking = False
        thinking_mode = "chat"
        effort: str | int = "high"
    elif reasoning_effort is None:
        effort = DEFAULT_REASONING_EFFORT
    else:
        effort = reasoning_effort

    if not (
        (type(effort) is int and 1 <= effort <= 100)
        or (isinstance(effort, str) and effort in API_REASONING_EFFORT_MAPPINGS)
    ):
        raise ValueError(
            "DeepSeek V4.1 reasoning_effort must be minimal, low, medium, high, "
            "xhigh, max, ultra, or an integer within [1, 100]"
        )

    # Support DeepSeek `prefix: true` on final assistant message
    last_idx = len(conversation) - 1
    for i, m in enumerate(conversation):
        if m.get("prefix"):
            if i != last_idx or m.get("role") != "assistant":
                raise ValueError(
                    "Invalid completion message: prefix set true with message which "
                    "is not final message or message role is not assistant"
                )
            add_generation_prompt = False
            continue_final_message = True

    if continue_final_message and add_generation_prompt:
        raise ValueError(
            "Cannot set both `add_generation_prompt` and `continue_final_message` to True."
        )
    if continue_final_message and not conversation:
        raise ValueError("`continue_final_message` needs a final message.")

    final = conversation[-1] if conversation else None
    if continue_final_message and final is not None and final.get("role") == "assistant":
        final["wo_eos"] = True

    encoded = encode_messages(
        conversation,
        thinking_mode=thinking_mode,
        drop_thinking=drop_thinking,
        reasoning_effort=effort,
        return_multi_modal_data=(image_order is not None),
        allow_api_aliases=True,
    )
    if image_order is not None:
        assert isinstance(encoded, tuple)
        prompt, mm_out = encoded
        image_order.clear()
        image_order.extend(
            int(img["_ds1214_img_idx"])
            for img in mm_out.get("images", ())
            if isinstance(img, Mapping) and "_ds1214_img_idx" in img
        )
    else:
        prompt = encoded
    assert isinstance(prompt, _Prompt)
    prompt = _apply_generation_controls_prompt(
        prompt,
        final,
        thinking=resolved_thinking,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
    )
    if not tokenize:
        return prompt
    return tokenize_prompt(
        prompt,
        tokenizer,
        truncation=truncation,
        max_length=max_length,
    )


def install_vllm_1214_encoding_patch() -> bool:
    """Monkey-patch vLLM's `deepseek_v41` tokenizer module with `-1214` parity.

    Returns True if `vllm.tokenizers.deepseek_v41` was found and patched, False if
    running outside a vLLM environment.
    """
    try:
        from vllm.tokenizers import deepseek_v41 as vllm_ds41
        from vllm.tokenizers import deepseek_v41_encoding as vllm_enc
    except ImportError:
        return False

    # Expose 1214 primitives on vllm.tokenizers.deepseek_v41_encoding
    vllm_enc._Prompt = _Prompt
    vllm_enc.tokenize_prompt = tokenize_prompt
    vllm_enc.merge_tool_messages = merge_tool_messages
    vllm_enc.sort_tool_results_by_call_order = sort_tool_results_by_call_order
    vllm_enc.order_tool_results = order_tool_results

    orig_factory = vllm_ds41.get_deepseek_v41_tokenizer
    if getattr(orig_factory, "_ds1214_patched", False):
        return True

    def _patched_factory(tokenizer: Any) -> Any:
        wrapped = orig_factory(tokenizer)
        base_cls = wrapped.__class__

        class _DS1214Tokenizer(base_cls):  # type: ignore[misc,valid-type]
            def apply_chat_template(
                self,
                messages: list[Mapping[str, Any]],
                tools: list[dict[str, Any]] | None = None,
                **kwargs: Any,
            ) -> _Prompt | list[int]:
                return apply_1214_chat_template(
                    self,
                    messages,
                    tools=tools,
                    tokenize=bool(kwargs.get("tokenize", True)),
                    thinking=kwargs.get("thinking"),
                    enable_thinking=kwargs.get("enable_thinking"),
                    thinking_mode=kwargs.get("thinking_mode"),
                    reasoning_effort=kwargs.get("reasoning_effort"),
                    drop_thinking=bool(kwargs.get("drop_thinking", True)),
                    response_format=kwargs.get("response_format"),
                    add_generation_prompt=kwargs.get("add_generation_prompt"),
                    continue_final_message=bool(
                        kwargs.get("continue_final_message", False)
                    ),
                    truncation=bool(kwargs.get("truncation", False)),
                    max_length=kwargs.get("max_length"),
                    image_order=kwargs.get("image_order"),
                )

        _DS1214Tokenizer.__name__ = f"DS1214{base_cls.__name__}"
        wrapped.__class__ = _DS1214Tokenizer
        return wrapped

    _patched_factory._ds1214_patched = True  # type: ignore[attr-defined]
    vllm_ds41.get_deepseek_v41_tokenizer = _patched_factory
    return True
