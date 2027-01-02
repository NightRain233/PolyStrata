"""serve/test_first_chunk.py - #2391: open with the first response data; emit the role exactly once.

    python -m unittest serve.test_first_chunk -v
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from serve.frontend import Event, ToolCall  # noqa: E402
from serve.server import openai_chunks, openai_collect  # noqa: E402

DONE = ("done", {"finish": "stop", "completion_tokens": 0, "prompt_tokens": 3})
ROLE = {"role": "assistant", "content": ""}


class FakeSvc:
    """Service.run's shape: PP pings while the prompt is read, then the events, then the finish."""

    def __init__(self, items, progress=None):
        self.items, self.read = items, False
        self.engine = None
        self.progress = progress

    def model_for(self, req):
        return "m"

    def run(self, ids, thinking, tools, max_new, req, cancel, force=None, declared_only=False):
        for item in self.items:
            if item == "prompt-read":
                self.read = True
                continue
            yield item


def stream(items, req=None):
    svc = FakeSvc(items)
    out = []
    for c in openai_chunks(svc, req or {}, [1, 2, 3], False, None, 16, None):
        out.append((svc.read, c))
    return out


class RoleChunkAfterPrefill(unittest.TestCase):
    def check(self, out):
        data = [(read, c) for read, c in out if c is not None]
        self.assertTrue(data)
        self.assertTrue(all(read for read, _ in data), "a data chunk went out before the prompt was read")
        self.assertEqual(data[0][1]["choices"][0]["delta"], ROLE)
        roles = [c for _, c in data if "role" in c["choices"][0]["delta"]]
        self.assertEqual(len(roles), 1)
        return [c for _, c in data]

    def test_content(self):
        chunks = self.check(stream([("ping", None), ("ping", None), "prompt-read",
                                    ("event", Event("content", "hi")), DONE]))
        self.assertEqual(chunks[1]["choices"][0]["delta"], {"content": "hi"})
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_pings_stay_comments(self):
        out = stream([("ping", None), ("ping", None), "prompt-read", ("event", Event("content", "x")), DONE])
        self.assertEqual([c for _, c in out[:2]], [None, None])

    def test_empty_events_do_not_open_stream(self):
        chunks = self.check(stream([("event", Event("content", "")),
                                    ("event", Event("reasoning", "")),
                                    ("ping", None), "prompt-read",
                                    ("event", Event("content", "hi")), DONE]))
        self.assertEqual(chunks[1]["choices"][0]["delta"], {"content": "hi"})

    def test_empty_answer(self):
        chunks = self.check(stream([("ping", None), "prompt-read", DONE]))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1]["choices"][0]["finish_reason"], "stop")

    def test_streamed_tool_call(self):
        call = ToolCall("f", {"a": 1})
        chunks = self.check(stream([("ping", None), "prompt-read", ("event", Event("tool_start", call=call)),
                                    ("event", Event("tool_args", '{"a": 1}', call=call)),
                                    ("event", Event("tool_call", call=call)), DONE]))
        self.assertEqual(chunks[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "f")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_whole_tool_call(self):
        chunks = self.check(stream([("ping", None), "prompt-read",
                                    ("event", Event("tool_call", call=ToolCall("f", {}))), DONE]))
        self.assertIn("tool_calls", chunks[1]["choices"][0]["delta"])

    def test_reasoning_opens_before_content(self):
        chunks = self.check(stream([("ping", None), "prompt-read",
                                    ("event", Event("reasoning", "Let me check.")),
                                    ("event", Event("content", "42")), DONE]))
        self.assertEqual(chunks[1]["choices"][0]["delta"], {"reasoning_content": "Let me check."})
        self.assertEqual(chunks[2]["choices"][0]["delta"], {"content": "42"})

    def test_requested_progress_opens_during_prefill(self):
        svc = FakeSvc([("ping", None), ("ping", None), "prompt-read",
                       ("event", Event("content", "hi")), DONE])
        svc.engine = SimpleNamespace(progress=(100, 1000), reused=50, progress_ms=25)
        out = [(svc.read, c) for c in openai_chunks(svc, {"return_progress": True},
                                                   [1], False, None, 16, None)]
        self.assertFalse(out[0][0])
        chunks = [c for _, c in out]
        self.assertEqual(chunks[0]["choices"][0]["delta"], ROLE)
        self.assertEqual(chunks[1]["prompt_progress"],
                         {"total": 1000, "cache": 50, "processed": 100, "time_ms": 25})
        self.assertEqual(sum("role" in c["choices"][0]["delta"] for c in chunks), 1)

    def test_unavailable_progress_keeps_stream_closed(self):
        out = stream([("ping", None), "prompt-read", DONE], {"return_progress": True})
        self.assertIsNone(out[0][1])
        self.check(out)

    def test_mcp_data_opens_stream_once_across_rounds(self):
        svc = FakeSvc([])
        events = [("ping", None), ("mcp", {"state": "calling"}), ("ping", None),
                  ("mcp", {"state": "done"}), ("event", Event("content", "ok")), DONE]
        chunks = list(openai_chunks(svc, {}, [1], False, None, 16, None, run=iter(events)))
        self.assertIsNone(chunks[0])
        self.assertEqual(chunks[1]["choices"][0]["delta"], ROLE)
        self.assertEqual(chunks[2]["strata_mcp"], {"state": "calling"})
        self.assertIsNone(chunks[3])
        self.assertEqual(chunks[4]["strata_mcp"], {"state": "done"})
        self.assertEqual(sum("role" in c["choices"][0]["delta"] for c in chunks if c), 1)

    def test_error_before_first_token(self):
        def boom():
            yield ("ping", None)
            raise ValueError("engine ERR")
        svc = FakeSvc([])
        svc.run = lambda *a, **k: boom()
        got = []
        with self.assertRaises(ValueError):
            for c in openai_chunks(svc, {}, [1], False, None, 16, None):
                got.append(c)
        self.assertEqual(got, [None])                 # no role chunk: the caller sends the error as the first data

    def test_collect_unchanged(self):
        svc = FakeSvc([("ping", None), ("event", Event("content", "hi")), DONE])
        res = openai_collect(openai_chunks(svc, {}, [1, 2, 3], False, None, 16, None))
        self.assertEqual(res["choices"][0]["message"]["content"], "hi")

    def test_anthropic_and_openai_collect_buffered_edge_cases(self):
        from serve.server import anthropic_collect

        # Anthropic: thinking, text, multi-piece tool_use, empty partial_json, invalid cut tool_use, heartbeats,
        # and trailing unclosed block flush.
        evs = [
            ("message_start", {"message": {"id": "m1", "type": "message", "role": "assistant",
                                           "content": [], "usage": {"input_tokens": 5}}}),
            None,
            ("content_block_start", {"index": 0, "content_block": {"type": "thinking", "thinking": "pre:"}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "a"}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "b"}}),
            ("content_block_stop", {"index": 0}),
            ("content_block_start", {"index": 1, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 1, "delta": {"type": "text_delta", "text": "he"}}),
            ("content_block_delta", {"index": 1, "delta": {"type": "text_delta", "text": "llo"}}),
            ("content_block_stop", {"index": 1}),
            ("content_block_start", {"index": 2, "content_block": {"type": "tool_use", "id": "t1", "name": "f", "input": {}}}),
            ("content_block_delta", {"index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"k":'}}),
            ("content_block_delta", {"index": 2, "delta": {"type": "input_json_delta", "partial_json": '123}'}}),
            ("content_block_stop", {"index": 2}),
            ("content_block_start", {"index": 3, "content_block": {"type": "tool_use", "id": "t2", "name": "empty", "input": {"old": 1}}}),
            ("content_block_delta", {"index": 3, "delta": {"type": "input_json_delta", "partial_json": ""}}),
            ("content_block_stop", {"index": 3}),
            ("content_block_start", {"index": 4, "content_block": {"type": "tool_use", "id": "t3", "name": "cut", "input": {}}}),
            ("content_block_delta", {"index": 4, "delta": {"type": "input_json_delta", "partial_json": '{"bad'}}),
            ("content_block_stop", {"index": 4}),
            ("message_delta", {"delta": {"stop_reason": "tool_use", "stop_sequence": None},
                               "usage": {"output_tokens": 9}}),
        ]
        msg = anthropic_collect(evs)
        self.assertEqual(len(msg["content"]), 4)
        self.assertEqual(msg["content"][0]["thinking"], "pre:ab")
        self.assertEqual(msg["content"][1]["text"], "hello")
        self.assertEqual(msg["content"][2]["input"], {"k": 123})
        self.assertEqual(msg["content"][3]["input"], {})

        # OpenAI: multi-piece interleaved tool calls, whitespace-only reasoning preserved, identical reasoning deduped.
        def ch(delta, finish=None):
            return {"id": "c", "created": 1, "model": "m", "usage": {},
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        o_res = openai_collect([
            None,
            ch({"reasoning_content": "  "}),
            ch({"tool_calls": [{"index": 1, "id": "c2", "function": {"name": "g", "arguments": '{"b":'}}]}),
            ch({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f", "arguments": '{"a":'}}]}),
            ch({"tool_calls": [{"index": 1, "id": "", "function": {"arguments": "2}"}}]}),
            ch({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}),
            ch({}, "tool_calls"),
        ])
        m = o_res["choices"][0]["message"]
        self.assertIsNone(m["content"])
        self.assertEqual(m["reasoning_content"], "  ")
        self.assertEqual(m["tool_calls"], [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a":1}'}},
            {"id": "c2", "type": "function", "function": {"name": "g", "arguments": '{"b":2}'}},
        ])
        dedup = openai_collect([
            ch({"reasoning_content": "same text"}),
            ch({"content": " same text "}),
            ch({}, "stop"),
        ])["choices"][0]["message"]
        self.assertNotIn("reasoning_content", dedup)


if __name__ == "__main__":
    unittest.main()
