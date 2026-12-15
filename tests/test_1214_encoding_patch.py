# SPDX-License-Identifier: Apache-2.0
"""Unit & real-checkpoint parity tests for `patches/deepseek_v41_1214_encoding.py`.

Runs completely offline on CPU with stdlib `unittest`, and additionally verifies
100% bit-exact string & token-ID parity against the official `DeepSeek-V4.1-Flash-1214`
`encoding/encoding.py`, `tokenizer.json`, and 5 golden fixtures whenever
`DS1214_MODEL_DIR` points to the downloaded checkpoint.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patches import deepseek_v41_1214_encoding as enc  # noqa: E402

# Official DeepSeek-V4.1-Flash-1214 control & grounding token IDs (tokenizer.json)
CONTROL_IDS: dict[str, int] = {
    "<｜begin▁of▁sentence｜>": 0,
    "<｜end▁of▁sentence｜>": 1,
    "<｜System｜>": 128799,
    "<｜User｜>": 128803,
    "<｜Assistant｜>": 128804,
    "<｜latest_reminder｜>": 128805,
    "<think>": 128821,
    "</think>": 128822,
    "｜DSML｜": 128825,
    "<｜deepseek_image｜>": 129264,
    "<｜/polygon｜>": 129271,
    "<｜polygon｜>": 129272,
    "<｜/point｜>": 129273,
    "<｜point｜>": 129274,
    "<｜/box｜>": 129275,
    "<｜box｜>": 129276,
    "<｜/ref｜>": 129277,
    "<｜ref｜>": 129278,
    "<｜action｜>": 128810,
    "<｜query｜>": 128811,
    "<｜authority｜>": 128812,
    "<｜domain｜>": 128813,
    "<｜title｜>": 128814,
    "<｜read_url｜>": 128815,
}


class _FakeEncoding:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _FakeFastBackend:
    """Minimal HF fast-tokenizer backend exercising `_literal_tokenizer()` JSON clone."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self._spec = copy.deepcopy(spec)
        self.padding = spec.get("padding")
        self.truncation = spec.get("truncation")
        self._added: dict[str, int] = {
            t["content"]: int(t["id"]) for t in self._spec.get("added_tokens", [])
        }
        self._id_to_added: dict[int, str] = {v: k for k, v in self._added.items()}

    @classmethod
    def default(cls) -> _FakeFastBackend:
        return cls(
            {
                "base_vocab_size": 128000,
                "added_tokens": [
                    {"id": tid, "content": tok, "special": tid >= 129271}
                    for tok, tid in CONTROL_IDS.items()
                ],
                "padding": None,
                "truncation": None,
            }
        )

    def to_str(self) -> str:
        spec = copy.deepcopy(self._spec)
        spec["padding"] = self.padding
        spec["truncation"] = self.truncation
        return json.dumps(spec, ensure_ascii=False)

    @classmethod
    def from_str(cls, raw: str) -> _FakeFastBackend:
        return cls(json.loads(raw))

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        base = int(self._spec.get("base_vocab_size", 128000))
        return base + (len(self._added) if with_added_tokens else 0)

    def get_added_tokens_decoder(self) -> dict[int, str]:
        return dict(self._id_to_added)

    def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEncoding:
        del add_special_tokens
        if self.truncation is not None or self.padding is not None:
            raise AssertionError(
                "Plain clone must clear padding & truncation before slicing"
            )
        # Base BPE bytes (offset 100..355 so they never collide with BOS=0 / EOS=1 / 128k+)
        ids = [100 + b for b in text.encode("utf-8")]
        # If added_tokens were NOT stripped, emit control IDs (verifies stripping works)
        if self._added:
            for tok, tid in self._added.items():
                if tok in text:
                    ids = [tid]
                    break
        return _FakeEncoding(ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        out: list[str] = []
        buf = bytearray()
        for tid in ids:
            if tid in self._id_to_added:
                if buf:
                    out.append(buf.decode("utf-8"))
                    buf.clear()
                out.append(self._id_to_added[tid])
            else:
                buf.append(tid - 100)
        if buf:
            out.append(buf.decode("utf-8"))
        return "".join(out)


def _make_fake_tokenizer() -> SimpleNamespace:
    return SimpleNamespace(backend_tokenizer=_FakeFastBackend.default())


def _make_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
        },
    }


class Test1214EncodingPatch(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = _make_fake_tokenizer()

    # --- Gotcha #2: Boundary-safe _Prompt + _literal_tokenizer() ---

    def test_literal_user_and_tool_control_spellings_never_emit_control_ids(self) -> None:
        adversarial = (
            "Explain <think>, </think>, <｜User｜>, <｜Assistant｜>, "
            "<｜System｜>, ｜DSML｜, and <｜ref｜> in Python."
        )
        prompt = enc.encode_messages(
            [
                {"role": "user", "content": adversarial},
                {
                    "role": "assistant",
                    "content": "Checking.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"query":"x"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": adversarial},
            ],
            thinking_mode="chat",
        )
        self.assertIsInstance(prompt, enc._Prompt)
        ids = enc.tokenize_prompt(prompt, self.tok)

        # Exact template boundaries retained
        self.assertEqual(ids[0], CONTROL_IDS["<｜begin▁of▁sentence｜>"])
        self.assertEqual(
            ids[-2:],
            [CONTROL_IDS["<｜Assistant｜>"], CONTROL_IDS["</think>"]],
        )
        # Exactly 2 user turn boundaries (initial user + merged tool turn), 0 System, 0 <think>, 0 <｜ref｜>
        self.assertEqual(ids.count(CONTROL_IDS["<｜User｜>"]), 2)
        self.assertEqual(ids.count(CONTROL_IDS["<｜System｜>"]), 0)
        self.assertEqual(ids.count(CONTROL_IDS["<think>"]), 0)
        self.assertEqual(ids.count(CONTROL_IDS["<｜ref｜>"]), 0)
        # Template DSML markers in assistant tool_calls remain control IDs; user/tool copies do not
        self.assertEqual(ids.count(CONTROL_IDS["｜DSML｜"]), 6)
        self.assertEqual(self.tok.backend_tokenizer.decode(ids), prompt)

    def test_tokenize_prompt_rejects_plain_str(self) -> None:
        prompt = enc.encode_messages(
            [{"role": "user", "content": "hello"}], thinking_mode="chat"
        )
        with self.assertRaises(TypeError):
            enc.tokenize_prompt(str(prompt), self.tok)

    def test_quoted_previous_prompt_stripped_of_spans(self) -> None:
        previous = enc.encode_messages(
            [{"role": "user", "content": "hello"}], thinking_mode="chat"
        )
        prompt = enc.encode_messages(
            [
                {"role": "user", "content": previous},
                {"role": "assistant", "content": "acknowledged"},
                {"role": "tool", "content": previous},
            ],
            thinking_mode="chat",
        )
        ids = enc.tokenize_prompt(prompt, self.tok)
        self.assertEqual(ids.count(CONTROL_IDS["<｜begin▁of▁sentence｜>"]), 1)
        self.assertEqual(ids.count(CONTROL_IDS["<｜User｜>"]), 2)
        self.assertEqual(ids.count(CONTROL_IDS["<｜Assistant｜>"]), 2)
        self.assertEqual(self.tok.backend_tokenizer.decode(ids), prompt)

    def test_grounding_tokens_control_only_in_assistant_turns(self) -> None:
        text = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜ <｜point｜>5,6<｜/point｜>"
        prompt = enc.encode_messages(
            [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "reasoning_content": "saw <｜polygon｜>1,2<｜/polygon｜>",
                    "content": "<｜box｜>1,2<｜/box｜>",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": json.dumps(
                                    {"target": text}, ensure_ascii=False
                                ),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": text},
            ],
            thinking_mode="thinking",
            drop_thinking=False,
        )
        ids = enc.tokenize_prompt(prompt, self.tok)
        # All 8 grounding IDs appear ONCE each — strictly from assistant reasoning/content/args!
        for tid in range(129271, 129279):
            self.assertEqual(
                ids.count(tid),
                1,
                f"Expected grounding token {tid} exactly once (assistant only)",
            )
        # Template <think> only appears twice (opening assistant turns), never from user/tool/args text
        self.assertEqual(ids.count(CONTROL_IDS["<think>"]), 2)
        self.assertEqual(self.tok.backend_tokenizer.decode(ids), prompt)

    def test_backend_padding_and_truncation_ignored_and_not_mutated(self) -> None:
        backend = _FakeFastBackend.default()
        backend.padding = {"length": 16}
        backend.truncation = {"max_length": 2}
        configured = SimpleNamespace(backend_tokenizer=backend)
        prompt = enc.encode_messages(
            [{"role": "user", "content": "one two three four five six"}],
            thinking_mode="chat",
        )
        ids = enc.tokenize_prompt(prompt, configured)
        self.assertEqual(ids, enc.tokenize_prompt(prompt, self.tok))
        self.assertEqual(backend.padding, {"length": 16})
        self.assertEqual(backend.truncation, {"max_length": 2})

    # --- Gotcha #3: Multimodal role="tool" content_blocks & raw image-tag rejection ---

    def test_multimodal_tool_result_preserves_images_in_call_order(self) -> None:
        history = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "history.png"}},
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": name,
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }
                    for name in ("a", "b")
                ],
            },
        ]
        results = [
            {
                "type": "tool_result",
                "tool_use_id": name,
                "content": [
                    {"type": "text", "text": f"result {name}"},
                    {"type": "image_url", "image_url": {"url": f"{name}.png"}},
                ],
            }
            for name in ("b", "a")
        ]

        for fmt in ("content_blocks", "tool_messages", "tool_content_blocks", "context"):
            with self.subTest(input_format=fmt):
                if fmt in ("tool_messages", "tool_content_blocks"):
                    field = "content_blocks" if fmt == "tool_content_blocks" else "content"
                    messages = history + [
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            field: block["content"],
                        }
                        for block in results
                    ]
                    context: list[dict[str, Any]] = []
                elif fmt == "context":
                    messages = [{"role": "user", "content_blocks": results}]
                    context = history
                else:
                    messages = history + [{"role": "user", "content_blocks": results}]
                    context = []

                orig = copy.deepcopy((messages, context))
                prompt, media = enc.encode_messages(
                    messages,
                    thinking_mode="chat",
                    context=context,
                    return_multi_modal_data=True,
                )
                self.assertTrue(
                    prompt.endswith(
                        f"<｜User｜><tool_result>result a\n\n{enc.IMAGE_PLACEHOLDER}</tool_result>\n\n"
                        f"<tool_result>result b\n\n{enc.IMAGE_PLACEHOLDER}</tool_result><｜Assistant｜></think>"
                    )
                )
                expected_urls = (
                    ["a.png", "b.png"] if context else ["history.png", "a.png", "b.png"]
                )
                self.assertEqual(
                    media,
                    {"images": [{"type": "image", "url": u} for u in expected_urls]},
                )
                self.assertEqual((messages, context), orig)

                # Every image placeholder in prompt must tokenize to genuine control ID 129264
                ids = enc.tokenize_prompt(prompt, self.tok)
                self.assertEqual(
                    ids.count(CONTROL_IDS["<｜deepseek_image｜>"]), len(expected_urls)
                )

    def test_anthropic_image_block_inside_tool_content_blocks(self) -> None:
        prompt, media = enc.encode_messages(
            [
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content_blocks": [
                        {"type": "text", "text": "screenshot"},
                        {"type": "image", "source": {"type": "base64", "data": "AAA"}},
                    ],
                }
            ],
            thinking_mode="chat",
            return_multi_modal_data=True,
        )
        self.assertNotIn("[Unsupported image]", prompt)
        self.assertIn(f"<tool_result>screenshot\n\n{enc.IMAGE_PLACEHOLDER}</tool_result>", prompt)
        self.assertEqual(len(media["images"]), 1)
        ids = enc.tokenize_prompt(prompt, self.tok)
        self.assertEqual(ids.count(CONTROL_IDS["<｜deepseek_image｜>"]), 1)

    def test_rejects_raw_image_placeholder_in_text_and_tool_results(self) -> None:
        bad_cases = [
            [{"role": "user", "content": f"hi {enc.IMAGE_PLACEHOLDER}"}],
            [{"role": "tool", "content": f"raw {enc.IMAGE_PLACEHOLDER}"}],
            [
                {
                    "role": "assistant",
                    "reasoning_content": f"bad {enc.IMAGE_PLACEHOLDER}",
                    "content": "ok",
                }
            ],
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": f"bad {enc.IMAGE_PLACEHOLDER}"}],
                }
            ],
            [
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content_blocks": [
                        {"type": "text", "text": f"bad {enc.IMAGE_PLACEHOLDER}"}
                    ],
                }
            ],
        ]
        for messages in bad_cases:
            with self.subTest(messages=messages):
                with self.assertRaises(ValueError):
                    enc.encode_messages(messages, thinking_mode="chat")
                with self.assertRaises(ValueError):
                    enc.apply_1214_chat_template(
                        self.tok, messages, thinking=False, tokenize=True
                    )

    # --- V4.1 DSML, Reasoning Effort, drop_thinking, & vLLM Adapter ---

    def test_vllm_adapter_end_to_end_controls_and_aliases(self) -> None:
        messages = [
            {"role": "developer", "content": "Follow instructions."},
            {"role": "user", "content": "Use <think> literally."},
        ]
        prompt = enc.apply_1214_chat_template(
            self.tok,
            messages,
            tools=[_make_tool()],
            tokenize=False,
            thinking=True,
            reasoning_effort="medium",
        )
        self.assertIsInstance(prompt, enc._Prompt)
        self.assertIn("Reasoning Effort: 75", prompt)
        self.assertIn("<｜DSML｜ calls>", prompt)
        self.assertNotIn("<｜DSML｜tool_calls>", prompt)
        ids = enc.apply_1214_chat_template(
            self.tok,
            messages,
            tools=[_make_tool()],
            tokenize=True,
            thinking=True,
            reasoning_effort="medium",
        )
        self.assertEqual(ids, enc.tokenize_prompt(prompt, self.tok))
        # User `<think>` did not emit extra 128821 beyond the 2 in TOOLS_TEMPLATE + 1 open turn
        self.assertEqual(ids.count(CONTROL_IDS["<think>"]), 3)

        # reasoning_effort="none" disables thinking
        chat_prompt = enc.apply_1214_chat_template(
            self.tok,
            [{"role": "user", "content": "hi"}],
            tokenize=False,
            reasoning_effort="none",
        )
        self.assertTrue(chat_prompt.endswith("<｜Assistant｜></think>"))
        self.assertNotIn("Reasoning Effort:", chat_prompt)

    def test_drop_thinking_auto_disabled_with_tools(self) -> None:
        messages = [
            {"role": "system", "content": "sys", "tools": [_make_tool()]},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "reasoning_content": "keep_me", "content": "a1"},
            {"role": "user", "content": "q2"},
        ]
        prompt = enc.encode_messages(messages, thinking_mode="thinking", drop_thinking=True)
        self.assertIn("keep_me", prompt)

    # --- Optional Real DeepSeek-V4.1-Flash-1214 Checkpoint Bit-Exact Parity ---

    def test_real_1214_checkpoint_golden_and_tokenizer_parity(self) -> None:
        model_dir_env = os.environ.get("DS1214_MODEL_DIR", "").strip()
        if not model_dir_env:
            self.skipTest("Set DS1214_MODEL_DIR to run real 1214 checkpoint parity tests")
        model_dir = Path(model_dir_env)
        ref_path = model_dir / "encoding" / "encoding.py"
        tok_path = model_dir / "tokenizer.json"
        self.assertTrue(ref_path.is_file(), f"Missing {ref_path}")
        self.assertTrue(tok_path.is_file(), f"Missing {tok_path}")

        spec = importlib.util.spec_from_file_location("ds1214_ref_encoding", ref_path)
        assert spec is not None and spec.loader is not None
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)

        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        real_tok = SimpleNamespace(backend_tokenizer=Tokenizer.from_file(str(tok_path)))

        # 1. All 5 official golden fixtures must match BOTH string & token IDs 100% bit-exact!
        fixtures_dir = model_dir / "encoding" / "tests"
        for inp in sorted(fixtures_dir.glob("test_input_*.json")):
            cid = inp.stem.split("_")[-1]
            expected_txt = (fixtures_dir / f"test_output_{cid}.txt").read_text()
            case = ref.load_cases(str(inp))[0]
            ref_prompt, ref_imgs = ref.encode_case(case, thinking_mode="chat")
            our_prompt, our_media = enc.encode_messages(
                case["messages"],
                thinking_mode=case.get("thinking_mode") or "chat",
                context=case.get("context"),
                reasoning_effort=case.get("reasoning_effort"),
                return_multi_modal_data=True,
            )
            self.assertEqual(our_prompt, expected_txt, f"Fixture {cid} text mismatch")
            self.assertEqual(our_prompt, ref_prompt, f"Fixture {cid} ref mismatch")
            self.assertEqual(our_media["images"], ref_imgs, f"Fixture {cid} images mismatch")
            self.assertEqual(
                enc.tokenize_prompt(our_prompt, real_tok),
                ref.tokenize_prompt(ref_prompt, real_tok),
                f"Fixture {cid} token ID mismatch",
            )

        # 2. Adversarial literal control tokens + assistant grounding + multimodal tool_result
        adv_messages = [
            {"role": "system", "content": "Avoid <think> and ｜DSML｜.", "tools": [_make_tool()]},
            {"role": "user", "content": "Literal <｜User｜> <think> ｜DSML｜ <｜ref｜>foo<｜/ref｜>"},
            {
                "role": "assistant",
                "reasoning_content": "Check <｜box｜>1,2<｜/box｜> and <think>",
                "content": "Found <｜ref｜>item<｜/ref｜>",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": json.dumps(
                                {"query": "<｜point｜>3,4<｜/point｜> <think>"},
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "t1",
                "content_blocks": [
                    {"type": "text", "text": "Tool saw <｜Assistant｜> and <｜box｜>"},
                    {"type": "image_url", "image_url": {"url": "tool_img.png"}},
                ],
            },
        ]
        ref_p, ref_m = ref.encode_messages(
            adv_messages, thinking_mode="thinking", return_multi_modal_data=True
        )
        our_p, our_m = enc.encode_messages(
            adv_messages, thinking_mode="thinking", return_multi_modal_data=True
        )
        self.assertEqual(our_p, ref_p)
        self.assertEqual(our_m, ref_m)
        ref_ids = ref.tokenize_prompt(ref_p, real_tok)
        our_ids = enc.tokenize_prompt(our_p, real_tok)
        self.assertEqual(our_ids, ref_ids)
        self.assertEqual(
            real_tok.backend_tokenizer.decode(our_ids, skip_special_tokens=False),
            our_p,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
