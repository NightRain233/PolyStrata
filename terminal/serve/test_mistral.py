"""Tests for Mistral 5 Nano (NemoChonk) on the server: its bundled template, its `tekken-num3` pre-tokenizer and the
`[THINK]` / `[TOOL_CALLS]name[ARGS]` reply parser.

    python -m unittest serve.test_mistral
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve.frontend import (ChatTemplate, MistralOutputParser, anthropic_to_messages, effort_kwargs, forced_call,
                            mistral_forced_call, parser_for_template, use_family)
from strata_tokenizer import Tokenizer

TEMPLATE = ROOT / "serve" / "mistral_nemochonk.jinja"
TOOLS = [{"name": "get_weather", "description": "The weather in a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]


class Template(unittest.TestCase):
    def setUp(self):
        use_family("mistral")
        self.t = ChatTemplate(TEMPLATE)

    def test_renders_system_tools_and_reasoning_effort(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
        tools = [{"type": "function", "function": t} for t in TOOLS]
        prompt = self.t.render(msgs, tools=tools, reasoning_effort="low")
        self.assertEqual(prompt, '[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", '
                                 '"function": {"name": "get_weather", "description": "The weather in a city.", '
                                 '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]'
                                 '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
                                 '[INST]Hi[/INST]')
        self.assertTrue(self.t.caps["supports_tools"])
        self.assertTrue(self.t.caps["supports_tool_calls"])

    def test_renders_reasoning_and_tool_results(self):
        msgs = [{"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": "", "reasoning_content": "need weather",
                 "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                {"role": "tool", "content": "sunny", "tool_call_id": "c1"}]
        p = self.t.render(msgs, tools=[{"type": "function", "function": t} for t in TOOLS],
                          bos_token="<s>", eos_token="</s>")
        self.assertIn("[THINK]need weather[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>", p)
        self.assertIn("[TOOL_RESULTS]sunny[/TOOL_RESULTS]", p)

    def test_late_loaded_tools_render_as_available_tools_inline(self):
        use_family("mistral")
        t = ChatTemplate(TEMPLATE)
        mcp = "mcp__plugin_ctx__ctx_search"
        search = {"name": "ToolSearch", "description": "Load deferred tools.",
                  "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}}
        loaded = {"name": mcp, "description": "Search the index.", "defer_loading": True,
                  "input_schema": {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}}}}
        ref = [{"role": "user", "content": "find it"},
               {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "ToolSearch",
                                                  "input": {"query": "select:" + mcp}}]},
               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                             "content": [{"type": "tool_reference", "tool_name": mcp}]}]}]
        msgs, tools, _ = anthropic_to_messages({"tools": [search, loaded], "messages": ref})
        prompt = t.render(msgs, tools=[{"type": "function", "function": t} for t in tools])
        self.assertEqual(prompt.count(f'"name": "{mcp}"'), 1)
        self.assertNotIn("<tools>", prompt)
        self.assertLess(prompt.index(f'"name": "{mcp}"'), prompt.index("[TOOL_RESULTS]"))
        self.assertIn("Loaded tool: " + mcp + ".", prompt)
        # tool_addition in a system message: inline [AVAILABLE_TOOLS], no duplicate <tools> text
        add = {"role": "system", "content": [{"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
            "name": "mcp__docs__batch", "description": "Batch edits.", "input_schema": {"type": "object"}}}}]}
        msgs, tools, _ = anthropic_to_messages({"tools": [{"name": "Read", "input_schema": {"type": "object"}}],
                                                "messages": [{"role": "user", "content": "hi"}, add, {"role": "user", "content": "go"}]})
        prompt = t.render(msgs, tools=[{"type": "function", "function": t} for t in tools])
        self.assertEqual(prompt.count('"name": "mcp__docs__batch"'), 1)
        self.assertNotIn("<tools>", prompt)
        self.assertIn("[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"mcp__docs__batch\"",
                      prompt)

    def test_renders_an_image_as_the_img_marker(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]
        self.assertIn("[IMG]", self.t.render(msgs))

    def test_effort_words_and_forced_call(self):
        self.assertEqual(effort_kwargs("medium"), {"reasoning_effort": "high"})
        self.assertEqual(effort_kwargs("xhigh"), {"reasoning_effort": "max"})
        self.assertEqual(effort_kwargs(False), {"reasoning_effort": "low"})
        force = forced_call({"type": "function", "function": {"name": "get_weather"}}, TOOLS)
        self.assertEqual(mistral_forced_call(force), "[TOOL_CALLS]get_weather[ARGS]")


class Parser(unittest.TestCase):
    def parser(self, tools=TOOLS):
        return MistralOutputParser(thinking=True, tools=tools, stream_tools=True, declared_only=False,
                                   call_format="mistral")

    def feed_all(self, p, text):
        evs = []
        for ch in text:
            evs += p.feed(ch)
        return evs + p.finish("stop")

    def test_thinking_content_and_two_calls(self):
        text = ('[THINK]need the weather[/THINK]Checking. [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"} '
                '[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}')
        evs = self.feed_all(self.parser(), text)
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "need the weather")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Checking.  ")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls],
                         [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Rome"})])
        started = [e.call for e in evs if e.kind == "tool_start"]
        self.assertEqual([c.id for c in started], [c.id for c in calls])
        self.assertEqual([c.id for e in evs if e.kind == "tool_args" for c in (e.call,)], [c.id for c in calls])

    def test_undeclared_tool_and_broken_json_stay_text(self):
        evs = self.feed_all(self.parser(), '[TOOL_CALLS]other[ARGS]{"x": 1}')
        self.assertFalse([e for e in evs if e.kind == "tool_call"])
        self.assertIn('[TOOL_CALLS]other[ARGS]{"x": 1}', "".join(e.text for e in evs if e.kind == "content"))

    def test_a_missing_close_bracket_before_the_objects_closer_is_repaired(self):
        bad = ('{"op": "init", "list": [{"phase": "Investigate", "items": ["Inspect", "Write a failing test", '
               '"Run focused and full verification"}]}')
        good = ('{"op": "init", "list": [{"phase": "Investigate", "items": ["Inspect", "Write a failing test", '
                '"Run focused and full verification"]}]}')
        text = ('[TOOL_CALLS]get_weather[ARGS]' + bad +
                '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}')
        for chunked in (False, True):
            p = self.parser()
            evs = []
            if chunked:
                for ch in text:
                    evs += p.feed(ch)
                evs += p.finish("stop")
            else:
                evs = p.feed(text) + p.finish("stop")
            calls = [e.call for e in evs if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls],
                             [("get_weather", json.loads(good)), ("get_weather", {"city": "Paris"}),
                              ("get_weather", {"city": "Rome"})])

    def test_brackets_inside_strings_are_not_repaired(self):
        raw = '{"code": "x = [1, 2}", "b": "]}"}'
        evs = self.feed_all(self.parser(), "[TOOL_CALLS]get_weather[ARGS]" + raw)
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", json.loads(raw))])

    def test_a_call_still_open_at_the_next_call_is_text_and_the_next_call_runs(self):
        bad = '{"list": [{"items": ["a"], {"phase": "b"}]}'
        text = "[TOOL_CALLS]get_weather[ARGS]" + bad + '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        evs = self.feed_all(self.parser(), text)
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"})])
        content = "".join(e.text for e in evs if e.kind == "content")
        self.assertIn("[TOOL_CALLS]get_weather[ARGS]" + bad, content)

    def test_the_next_call_inside_unclosed_arguments_ends_the_broken_call(self):
        text = '[TOOL_CALLS]get_weather[ARGS]{"city": [1, 2[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        evs = self.feed_all(self.parser(), text)
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"})])
        content = "".join(e.text for e in evs if e.kind == "content")
        self.assertIn('[TOOL_CALLS]get_weather[ARGS]{"city": [1, 2', content)

    def test_parser_selected_from_template(self):
        self.assertIs(parser_for_template(TEMPLATE.read_text(encoding="utf-8")), MistralOutputParser)

    def test_incremental_json_edge_cases_and_chunk_boundaries(self):
        # Cover every incremental scanner boundary: escaped backslashes/quotes split across chunks,
        # leading whitespace before `{`, partial `[TOOL_CALLS]` / `[THINK]` / `[/THINK]` splits after `[`,
        # `[[TOOL_CALLS]`, non-object payloads followed by valid calls, and EOF mid-partial-tag.
        cases = [
            '[TOOL_CALLS]get_weather[ARGS]   \n\t {"city": "P\\"a\\\\r\\\\\\"is", "arr": [1, "[TOOL_CALLS]", 3]}',
            '[TOOL_CALLS]get_weather[ARGS]{"a": [[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}',
            '[TOOL_CALLS]get_weather[ARGS]{"a": [THINK]hmm[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Oslo"}',
            '[TOOL_CALLS]get_weather[ARGS]{"a": [TOOL',
            '[TOOL_CALLS]get_weather[ARGS]   not_json[TOOL_CALLS]get_weather[ARGS]{"city": "Lima"}',
            '[TOOL_CALLS]get_weather[ARGS]   ',
            '[TOOL_CALLS]get_weather[ARGS]{"nested": [{"x": [1, 2}]}tail text',
            '[TOOL_CALLS]get_weather[ARGS]   {"a": [1, 2[TOOL_CALLS]get_weather[ARGS]{"city": "Bern"}',
            '[THINK]abc[def]ghi[/THINK]hello[world][TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}',
            '[TOOL_CALLS]get_weather[ARGS]{"city": "a"}[TOOL_CALLS]get_weather[ARGS]{"city": "b"}',
        ]
        for text in cases:
            # Whole-buffer reference
            p_whole = self.parser()
            evs_whole = p_whole.feed(text) + p_whole.finish("stop")
            sig_whole = (
                "".join(e.text for e in evs_whole if e.kind == "reasoning"),
                "".join(e.text for e in evs_whole if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in evs_whole if e.kind == "tool_call"],
                [e.text for e in evs_whole if e.kind == "tool_args"],
            )
            for step in (1, 2, 3, 5, 7, 13):
                p = self.parser()
                evs = []
                for i in range(0, len(text), step):
                    evs += p.feed(text[i:i + step])
                    if i == 0:
                        _ = p.buf  # ensure reading p.buf mid-stream never breaks incremental state
                evs += p.finish("stop")
                sig = (
                    "".join(e.text for e in evs if e.kind == "reasoning"),
                    "".join(e.text for e in evs if e.kind == "content"),
                    [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                    [e.text for e in evs if e.kind == "tool_args"],
                )
                self.assertEqual(sig, sig_whole, f"mismatch for step={step} text={text!r}")
                self.assertTrue(p.clean)

    def test_large_streaming_tool_call_linear_time(self):
        big = "def f(x):\n    return x + 1  # [TOOL_CALLS] \"escaped\" \\\\\n" * 1200  # ~70 KB
        payload = json.dumps({"city": big})
        text = "[TOOL_CALLS]get_weather[ARGS]" + payload
        p = self.parser()
        evs = []
        for i in range(0, len(text), 6):
            evs += p.feed(text[i:i + 6])
        evs += p.finish("stop")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": big})
        self.assertTrue(p.clean)


class Pretokenizer(unittest.TestCase):
    def test_tekken_num3_digits_are_right_aligned_groups_of_three(self):
        t = Tokenizer(["a"], [], pre="tekken-num3")
        self.assertEqual(t._pieces("Hello WORLD 12345 678901 42x"),
                         ["Hello", " WORLD", " ", "12", "345", " ", "678", "901", " ", "42", "x"])
        self.assertTrue(t.ignore_merges)


if __name__ == "__main__":
    unittest.main()
