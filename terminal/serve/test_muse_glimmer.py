"""Meta Muse Glimmer 1.5 (`muse-glimmer`) behind the server: `llama4` pre-tokenizer, ATEM output parser,
disambiguation when `tokenizer.ggml.pre == "inkling2"`, `<|eom|>` stop exclusion, strict `reasoning_effort`
sanitization, OpenAI tool schema + dict argument normalization, and end-to-end streaming.

    python -m unittest serve.test_muse_glimmer
"""
import json
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import strata_tokenizer as ST  # noqa: E402
from serve import frontend, models as registry  # noqa: E402
from serve.frontend import (  # noqa: E402
    ChatTemplate, InklingOutputParser, MuseGlimmerOutputParser, openai_to_messages, parser_for_template,
)
from serve.server import ByteTokenizer, MockEngine, Service, Vision  # noqa: E402


def _write_gguf(path: Path, meta: dict) -> Path:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta)))
    for k, v in meta.items():
        out += pack_str(k)
        if isinstance(v, bool):
            out += struct.pack("<I?", 7, v)
        elif isinstance(v, int):
            out += struct.pack("<II", 4, v)
        elif isinstance(v, str):
            out += struct.pack("<I", 8) + pack_str(v)
        elif isinstance(v, list):
            if not v or isinstance(v[0], str):
                out += struct.pack("<IIQ", 9, 8, len(v))
                for s in v:
                    out += pack_str(s)
            elif isinstance(v[0], int):
                out += struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
            else:
                out += struct.pack("<IIQ", 9, 6, len(v)) + struct.pack(f"<{len(v)}f", *v)
        else:
            raise TypeError(f"unsupported metadata value: {v!r}")
    path.write_bytes(bytes(out))
    return path


def read_muse(reply: str, step: int, **kw):
    p = MuseGlimmerOutputParser(**kw)
    evs = []
    for i in range(0, len(reply), step):
        evs.extend(p.feed(reply[i:i + step]))
    evs.extend(p.finish())
    return evs


def said(evs, kind: str) -> str:
    return "".join(e.text for e in evs if e.kind == kind)


class PreTokenizerAndRegistry(unittest.TestCase):
    def test_llama4_uses_gpt4o_pattern(self):
        tk = ST.Tokenizer(["a"], [], pre="llama4")
        self.assertEqual(tk.pre_pattern, ST.GPT4O_PATTERN)
        self.assertFalse(tk.ignore_merges)
        self.assertEqual(tk._pieces("1234567 dollars"), ["123", "456", "7", " dollars"])
        self.assertEqual(tk._pieces("HTTPServer and McDonald's"), ["HTTPServer", " and", " Mc", "Donald's"])
        self.assertEqual(tk._pieces("they've  said.\n\n  x"), ["they've", " ", " said", ".\n\n", " ", " x"])

    def test_llama4_extract_round_trip(self):
        byte_tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        tokens = ["<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|eom|>", "<|eot|>"] + byte_tokens
        types = [3, 3, 3, 3, 3] + [1] * 256
        merges = [f"{ST.BYTE_TO_UNICODE[ord('h')]} {ST.BYTE_TO_UNICODE[ord('i')]}"]
        tokens.append(ST.BYTE_TO_UNICODE[ord("h")] + ST.BYTE_TO_UNICODE[ord("i")])
        types.append(1)
        with tempfile.TemporaryDirectory() as d:
            gguf = _write_gguf(Path(d) / "muse.gguf", {
                "general.architecture": "muse-glimmer",
                "tokenizer.ggml.model": "gpt2",
                "tokenizer.ggml.pre": "llama4",
                "tokenizer.ggml.tokens": tokens,
                "tokenizer.ggml.merges": merges,
                "tokenizer.ggml.token_type": types,
                "tokenizer.ggml.bos_token_id": 0,
                "tokenizer.ggml.eos_token_id": 1,
                "tokenizer.ggml.eom_token_id": 3,
                "tokenizer.ggml.eot_token_id": 4,
                "tokenizer.ggml.add_bos_token": True,
            })
            cfg = ST.extract(gguf, Path(d) / "pack")
            self.assertEqual(cfg["pre"], "llama4")
            self.assertEqual(cfg["pre_pattern"], ST.GPT4O_PATTERN)
            self.assertFalse(cfg["ignore_merges"])
            tk = ST.Tokenizer.from_dir(Path(d) / "pack" / "tokenizer")
            sample = "<|start|>assistant to=user<|message|>hi 1234<|eot|>"
            self.assertEqual(tk.decode(tk.encode(sample, parse_special=True)), sample)

    def test_models_registry_accepts_both_arch_spellings(self):
        self.assertEqual(registry.BACKENDS.get("muse-glimmer"), "muse-glimmer")
        self.assertEqual(registry.BACKENDS.get("muse_glimmer"), "muse-glimmer")


class MuseParserTests(unittest.TestCase):
    SCHEMA = [
        {
            "name": "get_weather",
            "parameters": {
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "imperial": {"type": "boolean"},
                    "tags": {"type": "array"},
                    "opts": {"type": "object"},
                }
            },
        },
        {
            "name": "write_file",
            "parameters": {
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                }
            },
        },
        {"name": "ping", "parameters": {"properties": {}}},
    ]

    def test_self_and_user_streaming_without_buffering_thought(self):
        reply = " to=self<|message|>Step 1: check math.<|eom|><|start|>assistant to=user<|message|>Answer is 42.<|eot|>"
        for step in (1, 3, 7, 10_000):
            with self.subTest(step=step):
                evs = read_muse(reply, step)
                self.assertEqual(said(evs, "reasoning"), "Step 1: check math.")
                self.assertEqual(said(evs, "content"), "Answer is 42.")

        # Verify to=self streams delta-by-delta BEFORE <|eom|> arrives
        p = MuseGlimmerOutputParser()
        pre_eom = " to=self<|message|>streaming thought"
        seen = []
        for ch in pre_eom:
            seen.extend(p.feed(ch))
        self.assertEqual(said(seen, "reasoning"), "streaming thought")

    def test_optional_leading_start_assistant_prefix(self):
        reply = "<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>done<|end_of_text|>"
        for step in (1, 5, 10_000):
            with self.subTest(step=step):
                evs = read_muse(reply, step)
                self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("plan", "done"))

    def test_commentary_and_atem_single_and_parallel_calls(self):
        reply = (
            " to=self<|message|>Need weather and ping.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking Tokyo now.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            '<atem:function_calls>'
            '<atem:invoke name="get_weather">'
            '<atem:parameter name="city">  Tokyo\n</atem:parameter>'
            '<atem:parameter name="days">3</atem:parameter>'
            '<atem:parameter name="imperial">true</atem:parameter>'
            '<atem:parameter name="tags">["rain", "wind"]</atem:parameter>'
            '<atem:parameter name="opts">{"unit": "c", "hourly": false}</atem:parameter>'
            '</atem:invoke>'
            '</atem:function_calls><|eom|>'
            "<|start|>assistant to=ping<|message|>"
            '<atem:function_calls><atem:invoke name="ping"></atem:invoke></atem:function_calls><|eot|>'
        )
        for stream_tools in (False, True):
            for step in (1, 4, 13, 10_000):
                with self.subTest(stream_tools=stream_tools, step=step):
                    evs = read_muse(reply, step, tools=self.SCHEMA, stream_tools=stream_tools)
                    self.assertEqual(said(evs, "reasoning"), "Need weather and ping.")
                    self.assertEqual(said(evs, "content"), "Checking Tokyo now.")
                    calls = [e.call for e in evs if e.kind == "tool_call"]
                    self.assertEqual(
                        [(c.name, c.arguments) for c in calls],
                        [
                            (
                                "get_weather",
                                {
                                    "city": "  Tokyo\n",
                                    "days": 3,
                                    "imperial": True,
                                    "tags": ["rain", "wind"],
                                    "opts": {"unit": "c", "hourly": False},
                                },
                            ),
                            ("ping", {}),
                        ],
                    )
                    if stream_tools:
                        starts = [e.call.id for e in evs if e.kind == "tool_start"]
                        args_ids = [e.call.id for e in evs if e.kind == "tool_args"]
                        call_ids = [e.call.id for e in evs if e.kind == "tool_call"]
                        self.assertEqual(starts, call_ids)
                        self.assertEqual(args_ids, call_ids)

    def test_multiline_code_string_preserving_whitespace_and_embedded_tags(self):
        code = "def f():\n    # literal </atem:parameter> and <|eom|>\n    return '42'\n"
        reply = (
            " to=write_file<|message|>"
            "<atem:function_calls>\n"
            '<atem:invoke name="write_file">\n'
            '<atem:parameter name="path">app.py</atem:parameter>\n'
            f'<atem:parameter name="content">{code}</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>"
        )
        for step in (1, 5, 10_000):
            with self.subTest(step=step):
                evs = read_muse(reply, step, tools=self.SCHEMA)
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].name, "write_file")
                self.assertEqual(calls[0].arguments, {"path": "app.py", "content": code})

    def test_malformed_and_undeclared_calls_fall_back_to_content(self):
        # Undeclared tool
        undeclared = (
            " to=rm_rf<|message|>"
            '<atem:function_calls><atem:invoke name="rm_rf"><atem:parameter name="p">/</atem:parameter></atem:invoke></atem:function_calls><|eot|>'
        )
        evs = read_muse(undeclared, 5, tools=self.SCHEMA)
        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
        self.assertIn("rm_rf", said(evs, "content"))

        # Unclosed / malformed ATEM XML
        broken = ' to=get_weather<|message|><atem:function_calls><atem:invoke name="get_weather"><atem:parameter name="city">Rome<|eot|>'
        evs_b = read_muse(broken, 3, tools=self.SCHEMA)
        self.assertEqual([e for e in evs_b if e.kind == "tool_call"], [])
        self.assertIn("Rome", said(evs_b, "content"))

    def test_thinking_off_still_routes_to_self_as_reasoning(self):
        reply = " to=self<|message|>brief thought<|eom|><|start|>assistant to=user<|message|>ok<|eot|>"
        evs = read_muse(reply, 2, thinking=False)
        self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("brief thought", "ok"))

    def _assert_stream_tools(self, evs, stream_tools: bool):
        calls = [e.call for e in evs if e.kind == "tool_call"]
        if stream_tools:
            starts = [e.call.id for e in evs if e.kind == "tool_start"]
            args_evs = [e for e in evs if e.kind == "tool_args"]
            call_ids = [c.id for c in calls]
            self.assertEqual(starts, call_ids)
            self.assertEqual([e.call.id for e in args_evs], call_ids)
            self.assertEqual([json.loads(e.text) for e in args_evs], [c.arguments for c in calls])
        else:
            self.assertEqual([e for e in evs if e.kind in ("tool_start", "tool_args")], [])
        return calls

    def test_dotted_namespace_normalization_and_schema_coercion(self):
        tools = self.SCHEMA + [
            {
                "name": "bash",
                "parameters": {
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                    }
                },
            }
        ]
        bash_cases = ("bash.bash", "bash.exec", "bash.exec_command", "custom_ns.bash", "tools.bash")
        for invoked in bash_cases:
            reply = (
                f" to={invoked}<|message|>"
                f'<atem:function_calls><atem:invoke name="{invoked}">'
                '<atem:parameter name="command">ls -la</atem:parameter>'
                '<atem:parameter name="timeout">30</atem:parameter>'
                "</atem:invoke></atem:function_calls><|eot|>"
            )
            for stream_tools in (False, True):
                for step in (1, 3, 7, 13, 10_000):
                    with self.subTest(invoked=invoked, stream_tools=stream_tools, step=step):
                        evs = read_muse(reply, step, tools=tools, stream_tools=stream_tools)
                        calls = self._assert_stream_tools(evs, stream_tools)
                        self.assertEqual([(c.name, c.arguments) for c in calls], [("bash", {"command": "ls -la", "timeout": 30})])
                        self.assertEqual(said(evs, "content"), "")

        # Multi-level namespace with full schema type coercion (string, integer, boolean, array, object)
        weather_reply = (
            " to=ns.sub.get_weather<|message|>"
            '<atem:function_calls><atem:invoke name="ns.sub.get_weather">'
            '<atem:parameter name="city">Kyoto</atem:parameter>'
            '<atem:parameter name="days">5</atem:parameter>'
            '<atem:parameter name="imperial">false</atem:parameter>'
            '<atem:parameter name="tags">["sun", "clear"]</atem:parameter>'
            '<atem:parameter name="opts">{"unit": "c", "hourly": true}</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>"
        )
        for stream_tools in (False, True):
            for step in (1, 3, 7, 13, 10_000):
                with self.subTest(case="ns.sub.get_weather", stream_tools=stream_tools, step=step):
                    evs = read_muse(weather_reply, step, tools=tools, stream_tools=stream_tools)
                    calls = self._assert_stream_tools(evs, stream_tools)
                    self.assertEqual(
                        [(c.name, c.arguments) for c in calls],
                        [
                            (
                                "get_weather",
                                {
                                    "city": "Kyoto",
                                    "days": 5,
                                    "imperial": False,
                                    "tags": ["sun", "clear"],
                                    "opts": {"unit": "c", "hourly": True},
                                },
                            )
                        ],
                    )
                    self.assertEqual(said(evs, "content"), "")

    def test_exact_declared_dotted_name_wins_and_head_tail_tiebreak(self):
        tools = [
            {"name": "foo.bar", "parameters": {"properties": {"x": {"type": "integer"}}}},
            {"name": "foo", "parameters": {"properties": {"x": {"type": "string"}}}},
            {"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}}},
            {"name": "exec", "parameters": {"properties": {"cmd": {"type": "string"}}}},
        ]
        # Exact declared dotted tool name `foo.bar` always wins over `foo`
        exact_reply = (
            " to=foo.bar<|message|>"
            '<atem:function_calls><atem:invoke name="foo.bar">'
            '<atem:parameter name="x">7</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>"
        )
        for stream_tools in (False, True):
            for step in (1, 3, 7, 13, 10_000):
                with self.subTest(case="exact_dotted", stream_tools=stream_tools, step=step):
                    evs = read_muse(exact_reply, step, tools=tools, stream_tools=stream_tools)
                    calls = self._assert_stream_tools(evs, stream_tools)
                    self.assertEqual([(c.name, c.arguments) for c in calls], [("foo.bar", {"x": 7})])

        # When both head (`bash`) and tail (`exec`) are declared: recipient == head picks head, otherwise tail
        for recip, want in (("bash", "bash"), ("commentary", "exec"), ("exec", "exec")):
            reply = (
                f" to={recip}<|message|>"
                '<atem:function_calls><atem:invoke name="bash.exec">'
                '<atem:parameter name="cmd">pwd</atem:parameter>'
                "</atem:invoke></atem:function_calls><|eot|>"
            )
            for stream_tools in (False, True):
                for step in (1, 3, 7, 13, 10_000):
                    with self.subTest(recip=recip, stream_tools=stream_tools, step=step):
                        evs = read_muse(reply, step, tools=tools, stream_tools=stream_tools)
                        calls = self._assert_stream_tools(evs, stream_tools)
                        self.assertEqual([(c.name, c.arguments) for c in calls], [(want, {"cmd": "pwd"})])

    def test_undeclared_dotted_names_fall_back_to_content(self):
        tools = self.SCHEMA + [{"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}}}]
        for bad in ("rm_rf.exec", "unknown.nope"):
            reply = (
                f" to={bad}<|message|>"
                f'<atem:function_calls><atem:invoke name="{bad}">'
                '<atem:parameter name="cmd">/</atem:parameter>'
                "</atem:invoke></atem:function_calls><|eot|>"
            )
            for stream_tools in (False, True):
                for step in (1, 3, 7, 13, 10_000):
                    with self.subTest(bad=bad, stream_tools=stream_tools, step=step):
                        evs = read_muse(reply, step, tools=tools, stream_tools=stream_tools)
                        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
                        self.assertIn(bad, said(evs, "content"))

    def test_commentary_with_only_atem_call_with_and_without_leading_ws(self):
        tools = self.SCHEMA + [{"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}}}]
        for prefix in ("", "\n", "  \n\t "):
            reply = (
                f" to=commentary<|message|>{prefix}"
                '<atem:function_calls><atem:invoke name="bash.exec">'
                '<atem:parameter name="cmd">echo hi</atem:parameter>'
                "</atem:invoke></atem:function_calls><|eom|>"
            )
            for stream_tools in (False, True):
                for step in (1, 3, 7, 13, 10_000):
                    with self.subTest(prefix=prefix, stream_tools=stream_tools, step=step):
                        evs = read_muse(reply, step, tools=tools, stream_tools=stream_tools)
                        calls = self._assert_stream_tools(evs, stream_tools)
                        self.assertEqual([(c.name, c.arguments) for c in calls], [("bash", {"cmd": "echo hi"})])
                        self.assertEqual(said(evs, "content"), "")

    def test_commentary_prose_streams_before_atem_call(self):
        tools = self.SCHEMA + [{"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}}}]
        prose = "Checking workspace files.\n"
        call_xml = (
            '<atem:function_calls><atem:invoke name="bash.exec">'
            '<atem:parameter name="cmd">git status</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eom|>"
        )
        reply = f" to=commentary<|message|>{prose}{call_xml}"
        for stream_tools in (False, True):
            for step in (1, 3, 7, 13, 10_000):
                with self.subTest(stream_tools=stream_tools, step=step):
                    evs = read_muse(reply, step, tools=tools, stream_tools=stream_tools)
                    calls = self._assert_stream_tools(evs, stream_tools)
                    self.assertEqual(said(evs, "content"), prose)
                    self.assertEqual([(c.name, c.arguments) for c in calls], [("bash", {"cmd": "git status"})])

        # Verify prose actually streams live BEFORE <atem:function_calls> arrives
        p = MuseGlimmerOutputParser(tools=tools)
        pre_evs = []
        for ch in f" to=commentary<|message|>{prose}":
            pre_evs.extend(p.feed(ch))
        self.assertEqual(said(pre_evs, "content"), prose)
        self.assertEqual([e for e in pre_evs if e.kind == "tool_call"], [])
        post_evs = []
        for ch in call_xml:
            post_evs.extend(p.feed(ch))
        post_evs.extend(p.finish())
        self.assertEqual([(e.call.name, e.call.arguments) for e in post_evs if e.kind == "tool_call"],
                         [("bash", {"cmd": "git status"})])

    def test_commentary_two_atem_blocks_separated_by_prose(self):
        tools = self.SCHEMA + [{"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}}}]
        reply = (
            " to=commentary<|message|>Step 1.\n"
            '<atem:function_calls><atem:invoke name="bash.exec">'
            '<atem:parameter name="cmd">ls</atem:parameter>'
            "</atem:invoke></atem:function_calls>"
            "\nStep 2.\n"
            '<atem:function_calls><atem:invoke name="write_file">'
            '<atem:parameter name="path">note.txt</atem:parameter>'
            '<atem:parameter name="content">keep literal <|eom|> safe</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eom|>"
            "<|start|>assistant to=user<|message|>All done.<|eot|>"
        )
        for stream_tools in (False, True):
            for step in (1, 3, 7, 13, 10_000):
                with self.subTest(stream_tools=stream_tools, step=step):
                    evs = read_muse(reply, step, tools=tools, stream_tools=stream_tools)
                    calls = self._assert_stream_tools(evs, stream_tools)
                    self.assertEqual(
                        [(c.name, c.arguments) for c in calls],
                        [
                            ("bash", {"cmd": "ls"}),
                            ("write_file", {"path": "note.txt", "content": "keep literal <|eom|> safe"}),
                        ],
                    )
                    self.assertEqual(said(evs, "content"), "Step 1.\n\nStep 2.\nAll done.")

    def test_commentary_malformed_or_undeclared_atem_falls_back_to_content(self):
        tools = self.SCHEMA + [{"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}}}]
        cases = [
            (
                "unclosed_eof",
                ' to=commentary<|message|>Trying.<atem:function_calls><atem:invoke name="bash"><atem:parameter name="cmd">ls<|eom|>',
                "Trying.",
                "bash",
            ),
            (
                "unclosed_next_block",
                ' to=commentary<|message|>Trying.<atem:function_calls><atem:invoke name="bash"><atem:parameter name="cmd">ls<|eom|>'
                "<|start|>assistant to=user<|message|>Recovered.<|eot|>",
                "Recovered.",
                "bash",
            ),
            (
                "undeclared_tool",
                ' to=commentary<|message|>Running.<atem:function_calls><atem:invoke name="rm_rf.exec">'
                '<atem:parameter name="cmd">/</atem:parameter></atem:invoke></atem:function_calls><|eom|>',
                "Running.",
                "rm_rf.exec",
            ),
        ]
        for label, reply, want_a, want_b in cases:
            for stream_tools in (False, True):
                for step in (1, 3, 7, 13, 10_000):
                    with self.subTest(case=label, stream_tools=stream_tools, step=step):
                        evs = read_muse(reply, step, tools=tools, stream_tools=stream_tools)
                        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
                        text = said(evs, "content")
                        self.assertIn(want_a, text)
                        self.assertIn(want_b, text)

    def test_commentary_lone_less_than_streams_without_stall(self):
        reply = " to=commentary<|message|>x < y<|eom|>"
        for stream_tools in (False, True):
            for step in (1, 3, 7, 13, 10_000):
                with self.subTest(stream_tools=stream_tools, step=step):
                    evs = read_muse(reply, step, tools=self.SCHEMA, stream_tools=stream_tools)
                    self.assertEqual(said(evs, "content"), "x < y")
                    self.assertEqual([e for e in evs if e.kind == "tool_call"], [])

        # Confirm streaming emits "x < y" before <|eom|> arrives
        p = MuseGlimmerOutputParser(tools=self.SCHEMA)
        seen = []
        for ch in " to=commentary<|message|>x < y":
            seen.extend(p.feed(ch))
        self.assertEqual(said(seen, "content"), "x < y")

    def test_to_user_literal_atem_is_not_hijacked_and_commentary_plain_content(self):
        atem_snippet = '<atem:function_calls><atem:invoke name="ping"></atem:invoke></atem:function_calls>'
        # 1) to=user with literal ATEM stays plain content
        user_reply = f" to=user<|message|>Example: {atem_snippet}<|eot|>"
        for stream_tools in (False, True):
            for step in (1, 3, 7, 13, 10_000):
                with self.subTest(case="to_user", stream_tools=stream_tools, step=step):
                    evs = read_muse(user_reply, step, tools=self.SCHEMA, stream_tools=stream_tools)
                    self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
                    self.assertEqual(said(evs, "content"), f"Example: {atem_snippet}")

        # 2) to=commentary followed by to=user with literal ATEM does NOT hijack to=user
        combo_reply = f" to=commentary<|message|>Note.<|eom|><|start|>assistant to=user<|message|>{atem_snippet}<|eot|>"
        for stream_tools in (False, True):
            for step in (1, 3, 7, 13, 10_000):
                with self.subTest(case="commentary_then_user", stream_tools=stream_tools, step=step):
                    evs = read_muse(combo_reply, step, tools=self.SCHEMA, stream_tools=stream_tools)
                    self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
                    self.assertEqual(said(evs, "content"), f"Note.{atem_snippet}")

        # 3) to=commentary with plain_content=True stays content (no ATEM interception) and strips block end tags
        commentary_reply = f" to=commentary<|message|>{atem_snippet}<|eom|>"
        for stream_tools in (False, True):
            for step in (1, 3, 7, 13, 10_000):
                with self.subTest(case="commentary_plain_content", stream_tools=stream_tools, step=step):
                    evs = read_muse(
                        commentary_reply, step, tools=self.SCHEMA, stream_tools=stream_tools, plain_content=True
                    )
                    self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
                    self.assertEqual(said(evs, "content"), atem_snippet)

        # 4) plain_content=True strips <|eom|>/<|eot|>/<|start|>assistant across commentary + user blocks
        plain_multi = ' to=commentary<|message|>{"a":1}<|eom|><|start|>assistant to=user<|message|>{"b":2}<|eot|>'
        for step in (1, 3, 7, 13, 10_000):
            with self.subTest(case="plain_content_strips_control_tags", step=step):
                evs = read_muse(plain_multi, step, tools=self.SCHEMA, plain_content=True)
                self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
                content = said(evs, "content")
                self.assertEqual(content, '{"a":1}{"b":2}')
                for tag in ("<|eom|>", "<|eot|>", "<|start|>assistant"):
                    self.assertNotIn(tag, content)

    def test_malformed_assist_start_headers_do_not_hang_and_recover(self):
        cases = [
            (
                "embedded_in_reasoning",
                "<|start|>assistant to=self<|message|>hello <|start|>assistant world",
                "hello ",
                "<|start|>assistant world",
            ),
            (
                "newline_breaks_header_prefix",
                "<|start|>assistant\nhello",
                "",
                "<|start|>assistant\nhello",
            ),
            (
                "invalid_header_before_message",
                "<|start|>assistant bogus<|message|>hi",
                "",
                "<|start|>assistant bogus<|message|>hi",
            ),
            (
                "end_tag_before_message",
                "<|start|>assistant foo<|eom|>",
                "",
                "<|start|>assistant foo",
            ),
            (
                "double_assist_start_recovers_next_block",
                "<|start|>assistant<|start|>assistant to=user<|message|>hi",
                "",
                "<|start|>assistanthi",
            ),
            (
                "truncated_header_at_eof",
                "<|start|>assistant to=foo",
                "",
                "<|start|>assistant to=foo",
            ),
            (
                "end_tag_before_message_then_valid_block",
                "<|start|>assistant to=user<|eom|><|start|>assistant to=user<|message|>ok<|eot|>",
                "",
                "<|start|>assistant to=userok",
            ),
            (
                "embedded_in_call_mode",
                "<|start|>assistant to=get_weather<|message|><|start|>assistant world",
                "",
                "<|start|>assistant world",
            ),
        ]
        for label, reply, want_reasoning, want_content in cases:
            for step in (1, 3, 7, 10_000):
                with self.subTest(case=label, step=step):
                    evs = read_muse(reply, step, tools=self.SCHEMA)
                    self.assertEqual(said(evs, "reasoning"), want_reasoning)
                    self.assertEqual(said(evs, "content"), want_content)
                    self.assertEqual([e for e in evs if e.kind == "tool_call"], [])

        # Explicitly verify double <|start|>assistant emits literal prefix then valid block separately in bulk feed()
        p = MuseGlimmerOutputParser()
        evs = p.feed("<|start|>assistant<|start|>assistant to=user<|message|>hi") + p.finish()
        self.assertEqual([e.text for e in evs if e.kind == "content"], ["<|start|>assistant", "hi"])
        self.assertTrue(p.clean)


class MuseTokensWithInkling2Pre(ByteTokenizer):
    """Mirrors real Muse-Glimmer GGUF: tokenizer.ggml.pre == 'inkling2' + <|start|>/<|message|>/<|eom|>/<|eot|>/<|end_of_text|>."""

    SPECIALS = [
        "<|begin_of_text|>",   # 256 (bos)
        "<|end_of_text|>",     # 257 (eos)
        "<|start|>",           # 258
        "<|message|>",         # 259
        "<|eom|>",             # 260 (eom -> MUST NOT stop generation!)
        "<|eot|>",             # 261 (eot -> MUST stop generation!)
        "<|patch|>",           # 262 (image pad token)
        "<|image_start|>",     # 263
        "<|image_end|>",       # 264
    ]
    pre = "inkling2"
    special_ids = {
        "tokenizer.ggml.bos_token_id": 256,
        "tokenizer.ggml.eos_token_id": 257,
        "tokenizer.ggml.eom_token_id": 260,
        "tokenizer.ggml.eot_token_id": 261,
    }


# Faithful slice of Meta Muse Glimmer 1.5's chat_template.jinja contract:
# - raises unless reasoning_effort in ('low', 'medium', 'high', 'xhigh') when defined
# - uses OpenAI tool dicts (tool.function)
# - enforces tool_call.function.arguments is mapping
# - renders ATEM <atem:function_calls><atem:invoke ...>
# - ends generation prompt with <|start|>assistant
MUSE_TEMPLATE = """{{- '<|begin_of_text|>' -}}
{%- set eff = reasoning_effort if reasoning_effort is defined else 'medium' -%}
{%- if eff not in ('low', 'medium', 'high', 'xhigh') -%}
  {{- raise_exception('Invalid reasoning_effort: ' ~ eff) -}}
{%- endif -%}
{{- '<|start|>system<|message|>Reasoning: ' ~ eff -}}
{%- if tools -%}
  {{- '\\nTools:' -}}
  {%- for tool in tools -%}
    {{- tool.function.name ~ ':' ~ (tool.function.parameters | tojson) -}}
  {%- endfor -%}
{%- endif -%}
{{- '<|eot|>' -}}
{%- for m in messages -%}
  {%- if m.role == 'user' -%}
    {{- '<|start|>user<|message|>' -}}
    {%- if m.content is string -%}
      {{- m.content -}}
    {%- else -%}
      {%- for item in m.content -%}
        {%- if item.type == 'image' -%}{{- '<|patch|>' -}}{%- elif item.type == 'text' -%}{{- item.text -}}{%- endif -%}
      {%- endfor -%}
    {%- endif -%}
    {{- '<|eot|>' -}}
  {%- elif m.role == 'tool' -%}
    {{- '<|start|>tool<|message|>' ~ m.content ~ '<|eot|>' -}}
  {%- elif m.role == 'assistant' -%}
    {%- if m.content -%}
      {{- '<|start|>assistant to=user<|message|>' ~ m.content ~ ('<|eom|>' if m.tool_calls else '<|eot|>') -}}
    {%- endif -%}
    {%- for tc in m.tool_calls or [] -%}
      {%- if tc.function.arguments is not mapping -%}
        {{- raise_exception('tool_call.function.arguments must be a dict (mapping)') -}}
      {%- endif -%}
      {{- '<|start|>assistant to=' ~ tc.function.name ~ '<|message|><atem:function_calls><atem:invoke name="' ~ tc.function.name ~ '">' -}}
      {%- for k, v in tc.function.arguments.items() -%}
        {{- '<atem:parameter name="' ~ k ~ '">' ~ (v if v is string else (v | tojson)) ~ '</atem:parameter>' -}}
      {%- endfor -%}
      {{- '</atem:invoke></atem:function_calls>' ~ ('<|eot|>' if loop.last else '<|eom|>') -}}
    {%- endfor -%}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<|start|>assistant' -}}
{%- endif -%}"""


class ServiceForMuseGlimmer(unittest.TestCase):
    def setUp(self):
        self.addCleanup(frontend.use_family, None)
        self.tok = MuseTokensWithInkling2Pre()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tpl_path = Path(self.dir.name) / "chat_template.jinja"
        self.tpl_path.write_text(MUSE_TEMPLATE, encoding="utf-8")
        self.svc = Service(MockEngine(self.tok, " to=user<|message|>hi<|eot|>"), self.tok, ChatTemplate(self.tpl_path))
        self.chat = [{"role": "user", "content": "Hello"}]

    def test_disambiguation_over_inkling2_pre_and_eom_excluded_from_stops(self):
        # CRITICAL: tokenizer.pre == "inkling2", yet ATEM template MUST pick MuseGlimmerOutputParser (NOT Inkling!).
        self.assertTrue(self.svc.muse_glimmer)
        self.assertEqual(self.svc.call_format, "muse_glimmer")
        self.assertIs(self.svc.parser_cls, MuseGlimmerOutputParser)
        self.assertIsNot(self.svc.parser_cls, InklingOutputParser)
        self.assertIs(parser_for_template(MUSE_TEMPLATE), MuseGlimmerOutputParser)
        self.assertTrue(self.svc.openai_tools)
        self.assertEqual(self.svc.turn_ids, frozenset({258}))  # <|start|>

        # CRITICAL: <|eom|> (260) MUST NOT be in stop_ids or engine.eos_ids; <|end_of_text|> (257) and <|eot|> (261) MUST be.
        self.assertIn(257, self.svc.stop_ids)
        self.assertIn(261, self.svc.stop_ids)
        self.assertNotIn(260, self.svc.stop_ids)
        self.assertEqual(self.svc.engine.eos_ids, frozenset({257, 261}))
        self.assertNotIn(260, self.svc.engine.eos_ids)

    def test_grammar_trigger_unsupported_for_muse_glimmer(self):
        prompt_ids = self.tok.encode("<|start|>assistant", parse_special=True)
        for thinking in (True, False):
            with self.subTest(thinking=thinking):
                parser = MuseGlimmerOutputParser(thinking=thinking, plain_content=True)
                self.assertEqual(self.svc._compute_grammar_trigger(parser, thinking=thinking), "UNSUPPORTED")
                self.assertFalse(self.svc._grammar_trigger_supported(prompt_ids, thinking=thinking))

    def test_read_tokenizer_falls_back_to_engine_arch_and_info_arch(self):
        # Custom template without <atem:function_calls> + tokenizer.pre == "inkling2" + svc.model_arch == None
        custom_tpl_path = Path(self.dir.name) / "custom_no_atem.jinja"
        custom_tpl_path.write_text(
            "{%- for m in messages -%}{{ m.role }}: {{ m.content }}\n{%- endfor -%}"
            "{%- if add_generation_prompt -%}assistant:{%- endif -%}",
            encoding="utf-8",
        )
        custom_tpl = ChatTemplate(custom_tpl_path)

        for label, arch_attr, info_dict in (
            ("engine.arch", "muse-glimmer", {}),
            ("engine.info.arch", None, {"arch": "muse_glimmer"}),
        ):
            with self.subTest(case=label):
                eng = MockEngine(self.tok, " to=user<|message|>hi<|eot|>")
                eng.arch = arch_attr
                eng.info = dict(info_dict)
                svc = Service(eng, self.tok, custom_tpl)
                # Cold start (__init__) already calls _read_tokenizer() with model_arch=None
                self.assertTrue(svc.muse_glimmer)
                self.assertEqual(svc.call_format, "muse_glimmer")
                self.assertIs(svc.parser_cls, MuseGlimmerOutputParser)
                self.assertNotIn(260, svc.stop_ids)
                self.assertIn(261, svc.stop_ids)
                # Explicit hot-switch _read_tokenizer() with model_arch=None must preserve the same fallback
                svc.model_arch = None
                svc._read_tokenizer(self.tok)
                self.assertTrue(svc.muse_glimmer)
                self.assertEqual(svc.call_format, "muse_glimmer")
                self.assertIs(svc.parser_cls, MuseGlimmerOutputParser)
                self.assertNotIn(260, svc.stop_ids)
                self.assertIn(261, svc.stop_ids)

    def test_reasoning_effort_sanitization(self):
        cases = [
            ({}, "Reasoning: medium"),
            ({"reasoning_effort": "low"}, "Reasoning: low"),
            ({"reasoning_effort": "medium"}, "Reasoning: medium"),
            ({"reasoning_effort": "high"}, "Reasoning: high"),
            ({"reasoning_effort": "xhigh"}, "Reasoning: xhigh"),
            ({"reasoning_effort": "none"}, "Reasoning: low"),
            ({"reasoning_effort": "off"}, "Reasoning: low"),
            ({"reasoning_effort": "minimal"}, "Reasoning: low"),
            ({"enable_thinking": False}, "Reasoning: low"),
            ({"reasoning_effort": "bogus_level"}, "Reasoning: medium"),
        ]
        for kw, want in cases:
            with self.subTest(kw=kw):
                rendered = self.svc.render_prompt(self.chat, None, kw)
                self.assertIn(want, rendered)
                self.assertTrue(rendered.endswith("<|start|>assistant"))

        # Via OpenAI request path too
        for effort_in, want in (("none", "Reasoning: low"), ("low", "Reasoning: low"), ("medium", "Reasoning: medium"),
                                ("high", "Reasoning: high"), ("xhigh", "Reasoning: xhigh"), ("max", "Reasoning: xhigh")):
            with self.subTest(openai_effort=effort_in):
                msgs, tools, kw = openai_to_messages({"messages": self.chat, "reasoning_effort": effort_in})
                rendered = self.svc.render_prompt(msgs, tools, kw)
                self.assertIn(want, rendered)

    def test_multiturn_tool_call_history_renders_dict_arguments(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        raw_msgs = [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris", "days": 2}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny 22C"},
        ]
        # Path 1: OpenAI request pipeline
        msgs, norm_tools, kw = openai_to_messages({"messages": raw_msgs, "tools": tools})
        rendered = self.svc.render_prompt(msgs, norm_tools, kw)
        self.assertIn("get_weather:", rendered)
        self.assertIn(
            '<atem:function_calls><atem:invoke name="get_weather">'
            '<atem:parameter name="city">Paris</atem:parameter>'
            '<atem:parameter name="days">2</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>",
            rendered,
        )
        # Path 2: Direct render_prompt with JSON-string arguments (must deserialize to dict, never crash Jinja)
        direct = self.svc.render_prompt(raw_msgs, [tools[0]["function"]], {})
        self.assertIn('<atem:parameter name="city">Paris</atem:parameter>', direct)

    def test_mock_engine_does_not_stop_on_eom(self):
        tools = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}]
        reply = (
            " to=self<|message|>thinking<|eom|>"
            "<|start|>assistant to=commentary<|message|>checking<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            '<atem:function_calls><atem:invoke name="get_weather">'
            '<atem:parameter name="city">Tokyo</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>"
        )
        svc = Service(MockEngine(self.tok, reply), self.tok, ChatTemplate(self.tpl_path))
        ids = svc.encode_prompt(self.chat, tools, {})
        evs = [e for kind, e in svc.run(ids, True, tools, 256, {}, threading.Event()) if kind == "event"]
        self.assertEqual(said(evs, "reasoning"), "thinking")
        self.assertEqual(said(evs, "content"), "checking")
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("get_weather", {"city": "Tokyo"})])

    def _make_vision(self, token_counts: list[int]) -> Vision:
        v = Vision.__new__(Vision)
        v.supports_shm = False
        v.max_size = None
        v.dir = Path(self.dir.name)
        paths = []
        for idx, cnt in enumerate(token_counts):
            p = v.dir / f"muse_img_{idx}.sve"
            p.write_bytes(b"SVE1" + bytes(16))
            paths.append((p, cnt))
        v.alive = lambda: True
        v.all_cached = lambda imgs: True
        v.encode_all = lambda imgs, cancel=None: paths[:len(imgs)]
        return v

    def test_image_marks_and_single_image_expansion_with_image_pad_sampling(self):
        self.assertEqual(self.svc.image_marks, ("<|patch|>", None, ("<|image_start|>", "<|image_end|>")))

        captured = {}

        class CapturingEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                captured["ids"] = list(ids)
                captured["sampling"] = dict(sampling or {})
                return super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        svc = Service(
            CapturingEngine(self.tok, " to=user<|message|>a cat<|eot|>"),
            self.tok,
            ChatTemplate(self.tpl_path),
            vision=self._make_vision([4]),
        )
        req = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "text", "text": " please"},
                ],
            }]
        }
        msgs, tools, kw = openai_to_messages(req)
        rendered = svc.render_prompt(msgs, tools, kw)
        self.assertIn("Describe <|patch|> please", rendered)

        pad_id = self.tok.encode("<|patch|>", parse_special=True)[0]
        img_start_id = self.tok.encode("<|image_start|>", parse_special=True)[0]
        img_end_id = self.tok.encode("<|image_end|>", parse_special=True)[0]

        with mock.patch("serve.server.write_temporary"):
            ids, _, _ = svc.prepare(msgs, tools, kw, 128)
            self.assertEqual(svc.embeddings.pad, pad_id)
            want_span = [img_start_id] + [pad_id] * 4 + [img_end_id]
            # Find exact wrapped span inside expanded token ids
            found = any(ids[i:i + len(want_span)] == want_span for i in range(len(ids) - len(want_span) + 1))
            self.assertTrue(found, f"expected {want_span} in {ids}")
            self.assertEqual(ids.count(pad_id), 4)
            self.assertEqual(ids.count(img_start_id), 1)
            self.assertEqual(ids.count(img_end_id), 1)
            evs = [e for kind, e in svc.run(ids, True, tools, 64, {}, threading.Event()) if kind == "event"]
        self.assertEqual(said(evs, "content"), "a cat")
        self.assertEqual(captured["sampling"].get("image_pad"), pad_id)
        self.assertEqual(captured["ids"], ids)

    def test_multi_image_and_literal_patch_marker_safety(self):
        svc = Service(
            MockEngine(self.tok, " to=user<|message|>two images<|eot|>"),
            self.tok,
            ChatTemplate(self.tpl_path),
            vision=self._make_vision([5, 3]),
        )
        req = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Literal <|patch|> before "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "text", "text": " and <|patch|> between "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
                    {"type": "text", "text": " and <|patch|> after"},
                ],
            }]
        }
        msgs, tools, kw = openai_to_messages(req)
        pad_id = self.tok.encode("<|patch|>", parse_special=True)[0]
        img_start_id = self.tok.encode("<|image_start|>", parse_special=True)[0]
        img_end_id = self.tok.encode("<|image_end|>", parse_special=True)[0]
        literal_patch = self.tok.encode("<|patch|>", parse_special=False)

        with mock.patch("serve.server.write_temporary"):
            ids, _, _ = svc.prepare(msgs, tools, kw, 128)
            svc.drop_embeddings()

        # Exactly 5 + 3 = 8 special <|patch|> tokens, 2 image_start and 2 image_end wrappers
        self.assertEqual(ids.count(pad_id), 8)
        self.assertEqual(ids.count(img_start_id), 2)
        self.assertEqual(ids.count(img_end_id), 2)
        span1 = [img_start_id] + [pad_id] * 5 + [img_end_id]
        span2 = [img_start_id] + [pad_id] * 3 + [img_end_id]
        pos1 = next(i for i in range(len(ids) - len(span1) + 1) if ids[i:i + len(span1)] == span1)
        pos2 = next(i for i in range(len(ids) - len(span2) + 1) if ids[i:i + len(span2)] == span2)
        self.assertLess(pos1, pos2)
        # All 3 literal "<|patch|>" strings survived as plain text bytes, never tokenized as special pad_id
        lit_hits = sum(
            1 for i in range(len(ids) - len(literal_patch) + 1) if ids[i:i + len(literal_patch)] == literal_patch
        )
        self.assertEqual(lit_hits, 3)

    def test_bare_and_prewrapped_templates_produce_exact_single_wrapped_spans(self):
        wrapped_tpl_path = Path(self.dir.name) / "chat_template_wrapped.jinja"
        wrapped_tpl_path.write_text(
            MUSE_TEMPLATE.replace("{{- '<|patch|>' -}}", "{{- '<|image_start|><|patch|><|image_end|>' -}}"),
            encoding="utf-8",
        )
        pad_id = self.tok.encode("<|patch|>", parse_special=True)[0]
        img_start_id = self.tok.encode("<|image_start|>", parse_special=True)[0]
        img_end_id = self.tok.encode("<|image_end|>", parse_special=True)[0]
        literal_patch = self.tok.encode("<|patch|>", parse_special=False)
        want_span = [img_start_id] + [pad_id] * 4 + [img_end_id]
        req = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look (<|patch|>): "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }]
        }
        msgs, tools, kw = openai_to_messages(req)

        cases = [
            ("bare_patch", self.tpl_path, ("<|patch|>", None, ("<|image_start|>", "<|image_end|>"))),
            ("prewrapped", wrapped_tpl_path, ("<|patch|>", "<|image_start|>", None)),
        ]
        results = {}
        for name, tpl_p, want_marks in cases:
            with self.subTest(template=name):
                svc = Service(
                    MockEngine(self.tok, " to=user<|message|>ok<|eot|>"),
                    self.tok,
                    ChatTemplate(tpl_p),
                    vision=self._make_vision([4]),
                )
                self.assertEqual(svc.image_marks, want_marks)
                with mock.patch("serve.server.write_temporary"):
                    ids, _, _ = svc.prepare(msgs, tools, kw, 128)
                    self.assertEqual(svc.embeddings.pad, pad_id)
                    svc.drop_embeddings()
                self.assertEqual(ids.count(pad_id), 4)
                self.assertEqual(ids.count(img_start_id), 1)
                self.assertEqual(ids.count(img_end_id), 1)
                self.assertTrue(
                    any(ids[i:i + len(want_span)] == want_span for i in range(len(ids) - len(want_span) + 1)),
                    f"{name}: expected single-wrapped {want_span} in {ids}",
                )
                self.assertTrue(
                    any(ids[i:i + len(literal_patch)] == literal_patch for i in range(len(ids) - len(literal_patch) + 1)),
                    f"{name}: literal <|patch|> should stay plain bytes",
                )
                results[name] = ids
        self.assertEqual(results["bare_patch"], results["prewrapped"])


class MuseServerPartsAndBcoGateTests(unittest.TestCase):
    def test_frontend_and_server_parts_reexports_and_import_order(self):
        import os
        import subprocess
        from serve.server_parts import muse_glimmer as mg

        self.assertIs(frontend.MuseGlimmerOutputParser, mg.MuseGlimmerOutputParser)
        self.assertEqual(frontend.MUSE_ATEM_OPEN, mg.MUSE_ATEM_OPEN)

        probe = (
            "from serve.server_parts import muse_glimmer as mg; "
            "from serve import frontend; "
            "assert frontend.MuseGlimmerOutputParser is mg.MuseGlimmerOutputParser; "
            "assert frontend.parser_for_template(mg.MUSE_ATEM_OPEN) is mg.MuseGlimmerOutputParser"
        )
        env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        res = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_bco_split_auto_gate_and_coalesce_shared_prefix_rollback(self):
        import os
        import types
        from serve import server

        self.assertTrue(
            {
                "coalesce_shared_prefix_auto",
                "coalesce_wait_wake_auto",
                "coalesce_wait_ms_auto",
                "shared_prefix_preindex_auto",
                "arch",
                "bco_cold_prefix_split",
            }.issubset(
                server.StrataEngine._RESTART_FRESH_INFO_KEYS
            )
        )
        eng_plain = types.SimpleNamespace(info={"arch": "museglimmer", "shared_prefix_mib": 64, "radix_prefix": 1})
        eng_qwen = types.SimpleNamespace(
            info={"arch": "qwen4exp", "bco_cold_prefix_split": 1, "shared_prefix_mib": 64, "radix_prefix": 1}
        )
        eng_auto = types.SimpleNamespace(
            info={"arch": "museglimmer", "bco_cold_prefix_split": 1, "shared_prefix_mib": 64, "radix_prefix": 1}
        )
        self.assertFalse(server.StrataEngine._muse_glimmer_bco_split_auto(eng_plain))
        self.assertFalse(server.StrataEngine._muse_glimmer_bco_split_auto(eng_qwen))
        self.assertTrue(server.StrataEngine._muse_glimmer_bco_split_auto(eng_auto))
        self.assertTrue(server.StrataEngine._muse_glimmer_bco_split_auto(types.SimpleNamespace(decode=eng_auto)))
        self.assertTrue(
            server.StrataEngine._muse_glimmer_bco_split_auto(types.SimpleNamespace(engines=[eng_auto, eng_auto]))
        )
        self.assertFalse(
            server.StrataEngine._muse_glimmer_bco_split_auto(types.SimpleNamespace(engines=[eng_auto, eng_qwen]))
        )

        with mock.patch.dict(os.environ, {"STRATA_COALESCE_WAVE_SIZE": "4"}, clear=False):
            os.environ.pop("STRATA_COALESCE_SHARED_PREFIX", None)
            muse_ns = types.SimpleNamespace(
                batch=4,
                info={
                    "co_wave": 1,
                    "co_read": 1,
                    "shared_prefix_mib": 64,
                    "radix_prefix": 1,
                    "arch": "muse-glimmer",
                    "bco_cold_prefix_split": 1,
                },
            )
            muse_no_bco = types.SimpleNamespace(
                batch=4,
                info={
                    "co_wave": 1,
                    "co_read": 1,
                    "shared_prefix_mib": 64,
                    "radix_prefix": 1,
                    "arch": "muse-glimmer",
                },
            )
            qwen_ns = types.SimpleNamespace(
                batch=4,
                info={
                    "co_wave": 1,
                    "co_read": 1,
                    "shared_prefix_mib": 64,
                    "radix_prefix": 1,
                    "arch": "qwen4exp",
                    "bco_cold_prefix_split": 1,
                },
            )
            self.assertEqual(server.StrataEngine._coalesce_wave_size_for(muse_ns), 4)
            self.assertEqual(server.StrataEngine._coalesce_wave_size_for(muse_no_bco), 0)
            self.assertEqual(server.StrataEngine._coalesce_wave_size_for(qwen_ns), 0)
            with mock.patch.dict(os.environ, {"STRATA_COALESCE_SHARED_PREFIX": "0"}):
                self.assertEqual(server.StrataEngine._coalesce_wave_size_for(muse_ns), 0)

            # Pro Muse-Glimmer (coalesce_shared_prefix_auto=1 only) keeps Ultra-only wait_wake / wait_ms_auto / preindex OFF
            pro_muse_ns = types.SimpleNamespace(
                batch=4,
                info={
                    "co_read": 1,
                    "shared_prefix_mib": 64,
                    "radix_prefix": 1,
                    "arch": "muse-glimmer",
                    "coalesce_warm_unread_auto": 1,
                    "coalesce_shared_prefix_auto": 1,
                },
            )
            os.environ.pop("STRATA_COALESCE_WAIT_WAKE", None)
            os.environ.pop("STRATA_SHARED_PREFIX_PREINDEX", None)
            self.assertFalse(server.StrataEngine._coalesce_wait_wake_enabled(pro_muse_ns))
            self.assertFalse(server._shared_prefix_preindex_enabled(pro_muse_ns))

    def test_incremental_call_parser_chunk_boundaries_and_large_payload(self):
        tools = [
            {
                "name": "write_file",
                "description": "write",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
            },
            {
                "name": "get_weather",
                "description": "w",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        ]
        cases = [
            # Multi-block ATEM + embedded <|eom|> inside parameter + subsequent call
            (
                ' to=self<|message|>plan<|eom|><|start|>assistant to=write_file<|message|>'
                '  <atem:function_calls><atem:invoke name="write_file">'
                '<atem:parameter name="path">a.py</atem:parameter>'
                '<atem:parameter name="content">x = "<|eom|> and </atem:parameter> literal"</atem:parameter>'
                '</atem:invoke></atem:function_calls>'
                '<atem:function_calls><atem:invoke name="get_weather">'
                '<atem:parameter name="city">Paris</atem:parameter>'
                '</atem:invoke></atem:function_calls><|eom|><|start|>assistant to=user<|message|>done<|eot|>'
            ),
            # Commentary transitioning into ATEM call and back
            (
                ' to=commentary<|message|>Checking... <atem:function_calls><atem:invoke name="get_weather">'
                '<atem:parameter name="city">Oslo</atem:parameter></atem:invoke></atem:function_calls><|eot|>'
            ),
            # Unclosed ATEM reaching EOF
            ' to=write_file<|message|><atem:function_calls><atem:invoke name="write_file"><atem:parameter name="path">x',
        ]
        for text in cases:
            p_whole = MuseGlimmerOutputParser(tools=tools, stream_tools=True)
            evs_whole = p_whole.feed(text) + p_whole.finish()
            sig_whole = (
                "".join(e.text for e in evs_whole if e.kind == "reasoning"),
                "".join(e.text for e in evs_whole if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in evs_whole if e.kind == "tool_call"],
            )
            for step in (1, 2, 3, 5, 11, 23):
                p = MuseGlimmerOutputParser(tools=tools, stream_tools=True)
                evs = []
                for i in range(0, len(text), step):
                    evs += p.feed(text[i:i + step])
                    if i == step * 3:
                        _ = p.buf  # reading p.buf mid-call must preserve incremental state
                evs += p.finish()
                sig = (
                    "".join(e.text for e in evs if e.kind == "reasoning"),
                    "".join(e.text for e in evs if e.kind == "content"),
                    [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                )
                self.assertEqual(sig, sig_whole, f"mismatch step={step} text={text[:60]!r}")
                self.assertTrue(p.clean)

        # Unclosed ATEM cut by hard <|eom|><|start|>assistant transition across incremental chunk splits
        hard_cut = (
            ' to=write_file<|message|><atem:function_calls><atem:invoke name="write_file">'
            '<atem:parameter name="content">broken<|eom|><|start|>assistant to=get_weather<|message|>'
            '<atem:function_calls><atem:invoke name="get_weather">'
            '<atem:parameter name="city">Rome</atem:parameter></atem:invoke></atem:function_calls><|eot|>'
        )
        for step in (1, 2, 3, 5, 11, 23):
            p = MuseGlimmerOutputParser(tools=tools, stream_tools=True)
            evs = []
            for i in range(0, len(hard_cut), step):
                evs += p.feed(hard_cut[i:i + step])
            evs += p.finish()
            self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                             [("get_weather", {"city": "Rome"})], f"hard_cut step={step}")
            self.assertTrue(p.clean)

        # 128 KB streaming ATEM tool call completes in linear time with exact payload
        big = "def f(x):\n    return x + 1  # <tag> not a closer\n" * 2600
        raw = (
            ' to=write_file<|message|><atem:function_calls><atem:invoke name="write_file">'
            '<atem:parameter name="path">big.py</atem:parameter>'
            f'<atem:parameter name="content">{big}</atem:parameter>'
            '</atem:invoke></atem:function_calls><|eot|>'
        )
        p = MuseGlimmerOutputParser(tools=tools, stream_tools=True)
        evs = []
        for i in range(0, len(raw), 6):
            evs += p.feed(raw[i:i + 6])
        evs += p.finish()
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "write_file")
        self.assertEqual(calls[0].arguments, {"path": "big.py", "content": big})
        self.assertTrue(p.clean)


if __name__ == "__main__":
    unittest.main()
