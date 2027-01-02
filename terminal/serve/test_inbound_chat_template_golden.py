"""Full-family inbound chat template & multi-turn tool-call golden snapshot contract.

Verifies official inbound prompt rendering across ALL major PolyStrata model families
(Qwen4, Qwen3.8, Qwen3.6 / qwen35moe, MiniCPM-o, Muse-Glimmer, DeepSeek, GLM, Gemma 4,
Inkling 2, Mistral / NemoChonk, Hy4, LFM2.5, plus all remaining `family_templates.json.gz`
entries):
  1. BOS / EOS integrity (no missing BOS, no double BOS, exact turn delimiters & openers).
  2. Multi-turn historical `<think>` stripping while preserving assistant content & tool turns.
  3. Tool-call request + tool-result round-trip exact wire dialect snapshots.
  4. Stop-token set completeness (prevents self-continuation such as generating `User:`).

Zero-GPU, pure CPU contract test:
    python3 -m unittest terminal/serve/test_inbound_chat_template_golden.py -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL_DIR = Path(__file__).resolve().parent.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import frontend
from serve.frontend import ChatTemplate
from serve.server import MockEngine, Service
from serve.test_family_parsers import FAMILIES, MATRIX, Tokens

SERVE_DIR = Path(__file__).resolve().parent
QWEN4_TPL = SERVE_DIR / "fixtures" / "qwen4_template.jinja"
QWEN38_TPL = SERVE_DIR / "chat_template.jinja"
HY4_TPL = TERMINAL_DIR / "tests" / "data" / "hy4" / "chat_template.jinja"

TOOL_FN = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}

MULTI_TURN_RC = [
    {"role": "user", "content": "First question"},
    {"role": "assistant", "reasoning_content": "HISTORICAL_SECRET_THINK", "content": "First final answer."},
    {"role": "user", "content": "Second question"},
]

MULTI_TURN_INLINE = [
    {"role": "user", "content": "First question"},
    {"role": "assistant", "content": "<think>HISTORICAL_INLINE_THINK</think>First final answer."},
    {"role": "user", "content": "Second question"},
]

TOOL_ROUNDTRIP_MSGS = [
    {"role": "user", "content": "Weather in Paris?"},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Need weather tool.",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "get_weather",
        "content": '{"temp": 18}',
    },
]


def _build_family_service(name: str, tmpdir: Path) -> tuple[Service, Tokens]:
    if name == "qwen4":
        tpl = ChatTemplate(QWEN4_TPL)
        tok = Tokens("function", "qwen4")
    elif name == "qwen38":
        tpl = ChatTemplate(QWEN38_TPL)
        tok = Tokens("function", "qwen35")
    elif name == "hy4":
        tpl = ChatTemplate(HY4_TPL)
        tok = Tokens("function", "qwen35")
        tok.SPECIALS = list(tok.SPECIALS) + [
            "<｜hy_start:opensource｜>",
            "<｜hy_middle:opensource｜>",
            "<｜hy_end:opensource｜>",
        ]
    else:
        row = FAMILIES[name]
        p = tmpdir / f"{name}.jinja"
        p.write_text(row["chat_template"], encoding="utf-8")
        tpl = ChatTemplate(p)
        tok = Tokens(MATRIX[name][2], row["pre"])
    eng = MockEngine(tok, "ok")
    if name == "hy4":
        eng.hy4_engine = True
    svc = Service(eng, tok, tpl)
    return svc, tok


class InboundChatTemplateGoldenContract(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.addCleanup(lambda: frontend.use_family(None))

    def _svc(self, name: str) -> tuple[Service, Tokens]:
        return _build_family_service(name, Path(self._dir.name))

    def test_1_bos_eos_and_turn_delimiter_integrity_all_major_families(self):
        """Verify exact BOS (present once, never doubled) and turn opener/suffix across all major families."""
        specs = {
            "qwen4": (None, "<|im_start|>assistant\n<think>"),
            "qwen38": (None, "<|im_start|>assistant\n<think>\n"),
            "qwen36": (None, "<|im_start|>assistant\n<think>\n"),
            "minicpmo": (None, "<|im_start|>assistant\n<think>\n"),
            "muse": ("<|begin_of_text|>", "<|start|>assistant"),
            "deepseek": ("<｜begin▁of▁sentence｜>", "<｜Assistant｜><think>"),
            "glm": ("[gMASK]<sop>", "<|assistant|><think>"),
            "gemma4": ("<bos>", "<|turn>model\n"),
            "inkling": (None, "<|end_message|>"),
            "nemochonk": ("<s>", "[/INST]"),
            "hy4": (None, "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"),
            "lfm25": ("<|startoftext|>", "<|im_start|>assistant\n<think>"),
        }
        msgs = [{"role": "user", "content": "Hello"}]
        for family, (bos, tail) in specs.items():
            with self.subTest(family=family):
                svc, tok = self._svc(family)
                prompt = svc.render_prompt(msgs, None, {})
                if bos is not None:
                    self.assertTrue(prompt.startswith(bos), f"{family} missing BOS {bos!r}: {prompt[:60]!r}")
                    self.assertEqual(prompt.count(bos), 1, f"{family} duplicated BOS {bos!r}")
                self.assertTrue(prompt.endswith(tail), f"{family} bad suffix (want {tail!r}): {prompt[-60:]!r}")
                # Encoded token stream preserves exact leading BOS prefix (single- or multi-token, e.g. GLM [gMASK]<sop>)
                ids = svc.encode_prompt(msgs, None, {})
                self.assertGreater(len(ids), 0)
                if bos is not None:
                    bos_ids = tok.encode(bos, parse_special=True)
                    self.assertGreater(len(bos_ids), 0)
                    self.assertEqual(ids[:len(bos_ids)], bos_ids, f"{family} encoded prompt missing BOS prefix {bos!r}")
                    self.assertNotEqual(
                        ids[:2 * len(bos_ids)], bos_ids + bos_ids,
                        f"{family} encoded prompt doubled BOS prefix {bos!r}",
                    )

        # Multi-turn EOS / turn-end delimiter integrity between historical user & assistant turns
        multiturn_eos = {
            "qwen4": "<|im_end|>",
            "qwen38": "<|im_end|>",
            "qwen36": "<|im_end|>",
            "minicpmo": "<|im_end|>",
            "muse": "<|eot|>",
            "deepseek": "<｜end▁of▁sentence｜>",
            "glm": "<|user|>",
            "gemma4": "<turn|>",
            "inkling": "<|end_message|>",
            "nemochonk": "</s>",
            "hy4": "<｜hy_end:opensource｜>",
            "lfm25": "<|im_end|>",
        }
        for family, sep in multiturn_eos.items():
            with self.subTest(family=family, check="multiturn_eos"):
                svc, _ = self._svc(family)
                mt = svc.render_prompt(MULTI_TURN_RC, None, {})
                first_pos = mt.find("First final answer.")
                second_pos = mt.find("Second question")
                self.assertGreater(first_pos, 0)
                self.assertGreater(second_pos, first_pos)
                self.assertIn(sep, mt[first_pos:second_pos], f"{family} missing turn EOS {sep!r} between turns")

    def test_2_multiturn_historical_think_stripping_across_families(self):
        """Historical assistant `<think>` is stripped on subsequent user turns while preserving final content."""
        # (a) Thinking families that strip BOTH historical reasoning_content AND inline <think> by default
        for family in ("qwen36", "minicpmo", "lfm25", "ornith", "minicpmv"):
            with self.subTest(family=family, mode="default_auto_strip"):
                svc, _ = self._svc(family)
                p_rc = svc.render_prompt(MULTI_TURN_RC, [TOOL_FN], {})
                self.assertNotIn("HISTORICAL_SECRET_THINK", p_rc)
                self.assertIn("First final answer.", p_rc)
                self.assertIn("Second question", p_rc)
                p_in = svc.render_prompt(MULTI_TURN_INLINE, [TOOL_FN], {})
                self.assertNotIn("HISTORICAL_INLINE_THINK", p_in)
                self.assertIn("First final answer.", p_in)

        # (b) Gemma 4 and Qwen3-Next omit historical reasoning_content by default
        for family in ("gemma4", "qwen3next"):
            with self.subTest(family=family, mode="rc_strip"):
                svc_f, _ = self._svc(family)
                p_f = svc_f.render_prompt(MULTI_TURN_RC, [TOOL_FN], {})
                self.assertNotIn("HISTORICAL_SECRET_THINK", p_f)
                self.assertIn("First final answer.", p_f)

        # (c) DeepSeek and Hy4 official specs strip historical reasoning on non-tool multi-turn chats
        for family in ("deepseek", "hy4"):
            with self.subTest(family=family, mode="non_tool_auto_strip"):
                svc_f, _ = self._svc(family)
                p_f = svc_f.render_prompt(MULTI_TURN_RC, None, {})
                self.assertNotIn("HISTORICAL_SECRET_THINK", p_f)
                self.assertIn("First final answer.", p_f)

        # (d) Qwen4 strips both reasoning_content and inline <think> when preserve_thinking=False
        svc_q4, _ = self._svc("qwen4")
        p_q4_rc = svc_q4.render_prompt(MULTI_TURN_RC, [TOOL_FN], {"preserve_thinking": False})
        self.assertNotIn("HISTORICAL_SECRET_THINK", p_q4_rc)
        self.assertIn("First final answer.", p_q4_rc)
        p_q4_in = svc_q4.render_prompt(MULTI_TURN_INLINE, [TOOL_FN], {"preserve_thinking": False})
        self.assertNotIn("HISTORICAL_INLINE_THINK", p_q4_in)
        self.assertIn("First final answer.", p_q4_in)

        # (e) Qwen3.8 strips historical reasoning_content when preserve_thinking=False
        svc_q38, _ = self._svc("qwen38")
        p_q38 = svc_q38.render_prompt(MULTI_TURN_RC, [TOOL_FN], {"preserve_thinking": False})
        self.assertNotIn("HISTORICAL_SECRET_THINK", p_q38)
        self.assertIn("First final answer.", p_q38)

        # (f) GLM strips historical <think> when clear_thinking=True
        svc_glm, _ = self._svc("glm")
        p_glm_rc = svc_glm.render_prompt(MULTI_TURN_RC, [TOOL_FN], {"clear_thinking": True})
        self.assertNotIn("HISTORICAL_SECRET_THINK", p_glm_rc)
        self.assertIn("First final answer.", p_glm_rc)
        p_glm_in = svc_glm.render_prompt(MULTI_TURN_INLINE, [TOOL_FN], {"clear_thinking": True})
        self.assertNotIn("HISTORICAL_INLINE_THINK", p_glm_in)
        self.assertIn("First final answer.", p_glm_in)

        # (g) Muse, Inkling, and Mistral/NemoChonk emit their native reasoning block only when reasoning_content
        # is explicitly supplied and omit it cleanly on standard multi-turn replays without reasoning_content
        plain_multi = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First final answer."},
            {"role": "user", "content": "Second question"},
        ]
        for family, rc_marker in (
            ("muse", "<|start|>assistant to=self<|message|>HISTORICAL_SECRET_THINK<|eom|>"),
            ("inkling", "<|content_thinking|>HISTORICAL_SECRET_THINK<|end_message|>"),
            ("nemochonk", "[THINK]HISTORICAL_SECRET_THINK[/THINK]"),
        ):
            with self.subTest(family=family, mode="explicit_rc_vs_omitted"):
                svc_m, _ = self._svc(family)
                p_with = svc_m.render_prompt(MULTI_TURN_RC, None, {})
                self.assertIn(rc_marker, p_with)
                self.assertIn("First final answer.", p_with)
                p_without = svc_m.render_prompt(plain_multi, None, {})
                self.assertNotIn(rc_marker.split("HISTORICAL_SECRET_THINK")[0], p_without)
                self.assertIn("First final answer.", p_without)

    def test_3_tool_call_and_tool_result_roundtrip_wire_dialect_golden_snapshots(self):
        """Exact wire-dialect golden snapshots for tool call + tool result round-trip across all 12 core families."""
        golden_slices = {
            "qwen4": (
                '<|im_start|>assistant\n<think>Need weather tool.</think>'
                '<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n'
                '<|im_start|>tool\n{"temp": 18}\n<|im_end|>\n<|im_start|>assistant\n<think>'
            ),
            "qwen38": (
                '<|im_start|>assistant\n<think>\nNeed weather tool.\n</think>\n\n'
                '<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n'
                '<|im_start|>user\n<tool_response>\n{"temp": 18}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n'
            ),
            "qwen36": (
                '<|im_start|>assistant\n<think>\nNeed weather tool.\n</think>\n\n'
                '<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n'
                '<|im_start|>user\n<tool_response>\n{"temp": 18}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n'
            ),
            "minicpmo": (
                '<|im_start|>assistant\n<think>\nNeed weather tool.\n</think>\n\n'
                '<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n'
                '<|im_start|>user\n<tool_response>\n{"temp": 18}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n'
            ),
            "muse": (
                '<|start|>assistant to=self<|message|>Need weather tool.<|eom|>'
                '<|start|>assistant to=get_weather<|message|><atem:function_calls>\n'
                '<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n'
                '</atem:invoke>\n</atem:function_calls><|eot|>'
                '<|start|>tool get_weather<|message|><tool_output name="get_weather">\n{"temp": 18}\n</tool_output><|eot|>'
                '<|start|>assistant'
            ),
            "deepseek": (
                '<｜Assistant｜><think>Need weather tool.</think>\n\n'
                '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n'
                '<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>\n'
                '</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>'
                '<｜User｜><tool_result>{"temp": 18}</tool_result><｜Assistant｜><think>'
            ),
            "glm": (
                '<|assistant|><think>Need weather tool.</think>'
                '<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>'
                '<|observation|><tool_response>{"temp": 18}</tool_response><|assistant|><think>'
            ),
            "gemma4": (
                '<|turn>model\n<|channel>thought\nNeed weather tool.\n<channel|>'
                '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
                '<|tool_response>response:get_weather{value:<|"|>{"temp": 18}<|"|>}<tool_response|>'
                '<|channel>thought\n'
            ),
            "inkling": (
                '<|message_model|><|content_thinking|>Need weather tool.<|end_message|>'
                '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}'
                '<|end_message|><|content_model_end_sampling|>'
                '<|message_tool|>get_weather<|content_text|>{"temp": 18}<|end_message|>'
            ),
            "nemochonk": (
                '[/INST][THINK]Need weather tool.[/THINK]'
                '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'
                '[TOOL_RESULTS]{"temp": 18}[/TOOL_RESULTS]'
            ),
            "hy4": (
                '<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>'
                '<think:opensource>Need weather tool.</think:opensource>'
                '<tool_calls:opensource><tool_call:opensource>get_weather'
                '<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>'
                '</tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜>'
                '<｜hy_start:opensource｜>tool<｜hy_middle:opensource｜>'
                '<tool_response:opensource>{"temp": 18}</tool_response:opensource><｜hy_end:opensource｜>'
                '<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>'
            ),
            "lfm25": (
                '<|im_start|>assistant\n<think>Need weather tool.</think>'
                "<|tool_call_start|>[get_weather(city='Paris')]<|tool_call_end|><|im_end|>\n"
                '<|im_start|>tool\n{"temp": 18}<|im_end|>\n<|im_start|>assistant\n<think>'
            ),
        }
        for family, expected_slice in golden_slices.items():
            with self.subTest(family=family):
                svc, _ = self._svc(family)
                rendered = svc.render_prompt(TOOL_ROUNDTRIP_MSGS, [TOOL_FN], {})
                self.assertIn("get_weather", rendered)
                self.assertIn(expected_slice, rendered, f"{family} tool roundtrip drifted:\n{rendered[-400:]}")

    def test_4_stop_token_set_completeness_prevents_self_continuation(self):
        """Every family's stop_ids includes its exact end-of-turn/EOS markers and excludes mid-turn separators."""
        required_stops = {
            "qwen4": {"<|im_end|>", "<|endoftext|>"},
            "qwen38": {"<|im_end|>", "<|endoftext|>"},
            "qwen36": {"<|im_end|>", "<|endoftext|>"},
            "minicpmo": {"<|im_end|>", "<|endoftext|>"},
            "muse": {"<|eot|>", "<|end_of_text|>"},
            "deepseek": {"<｜end▁of▁sentence｜>"},
            "glm": {"<|endoftext|>", "<|user|>", "<|observation|>", "<|developer|>"},
            "gemma4": {"<turn|>", "<|tool_response>"},
            "inkling": {"<|content_model_end_sampling|>"},
            "nemochonk": {"</s>", "[INST]"},
            "hy4": {"<｜hy_end:opensource｜>"},
            "lfm25": {"<|im_end|>", "<|endoftext|>"},
        }
        forbidden_stops = {
            "muse": {"<|eom|>"},  # <|eom|> separates to=self -> to=user; putting it in stop_ids truncates every reply
        }
        for family, must_have in required_stops.items():
            with self.subTest(family=family):
                svc, tok = self._svc(family)
                decoded = {tok.decode([tid]) for tid in svc.stop_ids}
                self.assertTrue(
                    must_have <= decoded,
                    f"{family} missing stop tokens {must_have - decoded} (got {sorted(decoded)})",
                )
                for bad in forbidden_stops.get(family, ()):
                    self.assertNotIn(bad, decoded, f"{family} must NOT stop on mid-turn marker {bad!r}")

    def test_5_all_fixture_families_render_tools_and_have_nonempty_stops(self):
        """Every single family in fixtures/family_templates.json.gz renders tool round-trips with non-empty stops."""
        for family in sorted(FAMILIES):
            with self.subTest(family=family):
                svc, tok = self._svc(family)
                self.assertTrue(svc.stop_ids, f"{family} has empty stop_ids")
                rendered = svc.render_prompt(TOOL_ROUNDTRIP_MSGS, [TOOL_FN], {})
                self.assertIn("get_weather", rendered)
                self.assertIn("Paris", rendered)
                self.assertIn('{"temp": 18}', rendered)
                ids = svc.encode_prompt(TOOL_ROUNDTRIP_MSGS, [TOOL_FN], {})
                self.assertGreater(len(ids), 10)
                self.assertEqual(tok.decode(ids), rendered)

    def test_6_encode_prompt_keeps_literal_tags_in_user_and_tool_messages_as_ordinary_tokens(self):
        """Template special tokens encode as special IDs, while literal `</think>` / EOS in user or tool text stay ordinary."""
        for family, think_end_tag, eos_tag in (
            ("qwen4", "</think>", "<|im_end|>"),
            ("qwen38", "</think>", "<|im_end|>"),
            ("deepseek", "</think>", "<｜end▁of▁sentence｜>"),
            ("glm", "</think>", "<|endoftext|>"),
        ):
            with self.subTest(family=family):
                svc, tok = self._svc(family)
                if think_end_tag not in tok.SPECIALS:
                    tok.SPECIALS = list(tok.SPECIALS) + [think_end_tag]
                if think_end_tag not in getattr(tok, "ALWAYS", ()):
                    tok.ALWAYS = tuple(getattr(tok, "ALWAYS", ())) + (think_end_tag,)
                think_end_id = tok.encode(think_end_tag, parse_special=True)[0]
                eos_id = tok.encode(eos_tag, parse_special=True)[0]

                # User & tool messages containing literal `</think>` and EOS text
                msgs_clean = [
                    {"role": "user", "content": "Quote literal text cleanly."},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Need tool.",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
                    },
                    {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": '{"note": "plain"}'},
                ]
                msgs_literal = [
                    {"role": "user", "content": f"Literal {think_end_tag} and {eos_tag} in user text."},
                    msgs_clean[1],
                    {"role": "tool", "tool_call_id": "c1", "name": "get_weather",
                     "content": f'{{"note": "literal {think_end_tag} and {eos_tag}"}}'},
                ]
                ids_clean = svc.encode_prompt(msgs_clean, [TOOL_FN], {}, store=False)
                ids_lit = svc.encode_prompt(msgs_literal, [TOOL_FN], {}, store=False)
                # Template-owned special token counts must NOT increase from literal tags in user/tool messages
                self.assertEqual(
                    ids_lit.count(think_end_id), ids_clean.count(think_end_id),
                    f"{family} encoded literal {think_end_tag!r} in user/tool message as special token ID!",
                )
                self.assertEqual(
                    ids_lit.count(eos_id), ids_clean.count(eos_id),
                    f"{family} encoded literal {eos_tag!r} in user/tool message as special token ID!",
                )
                # Round-trip decode still preserves the exact literal characters
                decoded = tok.decode(ids_lit)
                self.assertIn(f"Literal {think_end_tag} and {eos_tag} in user text.", decoded)


if __name__ == "__main__":
    unittest.main()
