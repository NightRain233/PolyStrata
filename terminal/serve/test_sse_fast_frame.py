"""Parity & edge-case tests for fast SSE frame encoders in serve.server_parts.http_handler."""
import json
import unittest

from serve.server_parts import http_handler as hh


class _StrSub(str):
    pass


class _IntSub(int):
    pass


class FastSseFrameParityTests(unittest.TestCase):
    SAMPLE_STRINGS = [
        "",
        "hello",
        'quote " and backslash \\ and newline \n\r\t\b\f',
        "control \x00 \x01 \x1f DEL \x7f",
        "CJK 中文测试 日本語 한국어",
        "emoji 🚀🔥🧪👨‍👩‍👧‍👦",
        "</tool_call><think>raw</think>",
        "line1\u2028line2\u2029end",
    ]

    def test_openai_sse_chunk_byte_exact_and_edge_cases(self):
        state = []
        for idx, text in enumerate(self.SAMPLE_STRINGS):
            for key in ("content", "reasoning_content"):
                chunk = {
                    "id": f"chatcmpl-{idx % 2}",
                    "object": "chat.completion.chunk",
                    "created": 1700000000 + (idx % 2),
                    "model": "qwen4-test" if idx % 2 == 0 else 'model-"quoted"',
                    "choices": [{"index": 0, "delta": {key: text}, "finish_reason": None}],
                }
                got = hh._encode_openai_sse_chunk(chunk, state, fast_ext=None)
                want = b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n"
                self.assertEqual(got, want, (key, text))

            tc_chunk = {
                "id": "chatcmpl-tc",
                "object": "chat.completion.chunk",
                "created": 1700000001,
                "model": "qwen4-test",
                "choices": [{"index": 0, "delta": {"tool_calls": [{"index": idx, "function": {"arguments": text}}]}, "finish_reason": None}],
            }
            self.assertEqual(
                hh._encode_openai_sse_chunk(tc_chunk, state, fast_ext=None),
                b"data: " + json.dumps(tc_chunk, ensure_ascii=False).encode() + b"\n\n",
            )

        # Edge cases that MUST fall back cleanly to byte-exact JSON encoding
        edge_chunks = [
            # Reordered top-level keys
            {"object": "chat.completion.chunk", "id": "x", "created": 1, "model": "m",
             "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
            # Reordered choice keys
            {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"delta": {"content": "hi"}, "index": 0, "finish_reason": None}]},
            # bool index (False == 0 in Python, must serialize as false not 0)
            {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"index": False, "delta": {"content": "hi"}, "finish_reason": None}]},
            # bool created (True == 1, must serialize as true not 1)
            {"id": "x", "object": "chat.completion.chunk", "created": True, "model": "m",
             "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
            # bool tool_call index
            {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"index": 0, "delta": {"tool_calls": [{"index": True, "function": {"arguments": "{}"}}]}, "finish_reason": None}]},
            # Non-None finish_reason
            {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]},
            # Subclass str / int values
            {"id": "x", "object": "chat.completion.chunk", "created": _IntSub(1), "model": "m",
             "choices": [{"index": 0, "delta": {"content": _StrSub("hi")}, "finish_reason": None}]},
            # Extra logprobs field in choice
            {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None, "logprobs": {"content": []}}]},
        ]
        for chunk in edge_chunks:
            with self.subTest(chunk=chunk):
                got = hh._encode_openai_sse_chunk(chunk, state, fast_ext=None)
                want = b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n"
                self.assertEqual(got, want)

    def test_anthropic_sse_event_byte_exact_and_edge_cases(self):
        state = []
        variants = [
            ("text_delta", "text"),
            ("thinking_delta", "thinking"),
            ("input_json_delta", "partial_json"),
        ]
        for idx in (0, 1, 5):
            for dt, field in variants:
                for text in self.SAMPLE_STRINGS:
                    ev = {"type": "content_block_delta", "index": idx, "delta": {"type": dt, field: text}}
                    got = hh._encode_anthropic_sse_event("content_block_delta", ev, state)
                    want = b"event: content_block_delta\ndata: " + json.dumps(ev, ensure_ascii=False).encode() + b"\n\n"
                    self.assertEqual(got, want, (idx, dt, text))

        edge_events = [
            ("content_block_delta", {"type": "content_block_delta", "index": False, "delta": {"type": "text_delta", "text": "a"}}),
            ("content_block_delta", {"index": 0, "type": "content_block_delta", "delta": {"type": "text_delta", "text": "a"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"text": "a", "type": "text_delta"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
            ("message_start", {"type": "message_start", "message": {"id": "msg_1", "role": "assistant"}}),
        ]
        for name, ev in edge_events:
            with self.subTest(name=name, ev=ev):
                got = hh._encode_anthropic_sse_event(name, ev, state)
                want = f"event: {name}\ndata: ".encode() + json.dumps(ev, ensure_ascii=False).encode() + b"\n\n"
                self.assertEqual(got, want)

    def test_responses_sse_event_byte_exact_and_edge_cases(self):
        state = []
        for seq, text in enumerate(self.SAMPLE_STRINGS):
            for item_id in ("msg_1", 'item_"quoted"\\x'):
                evs = [
                    {"type": "response.output_text.delta", "sequence_number": seq, "item_id": item_id,
                     "output_index": 0, "content_index": 0, "delta": text, "logprobs": []},
                    {"type": "response.reasoning_text.delta", "sequence_number": seq + 10, "item_id": item_id,
                     "output_index": 1, "content_index": 0, "delta": text},
                    {"type": "response.function_call_arguments.delta", "sequence_number": seq + 20, "item_id": item_id,
                     "output_index": 2, "delta": text},
                    {"type": "response.custom_tool_call_input.delta", "sequence_number": seq + 30, "item_id": item_id,
                     "output_index": 3, "delta": text},
                ]
                for ev in evs:
                    got = hh._encode_responses_sse_event(ev, state)
                    want = f"event: {ev['type']}\ndata: ".encode() + json.dumps(ev, ensure_ascii=False).encode() + b"\n\n"
                    self.assertEqual(got, want, ev)

        edge_events = [
            # Non-empty logprobs must fall back
            {"type": "response.output_text.delta", "sequence_number": 1, "item_id": "m", "output_index": 0,
             "content_index": 0, "delta": "hi", "logprobs": [{"token": "hi"}]},
            # bool sequence_number / output_index
            {"type": "response.output_text.delta", "sequence_number": True, "item_id": "m", "output_index": 0,
             "content_index": 0, "delta": "hi", "logprobs": []},
            {"type": "response.function_call_arguments.delta", "sequence_number": 1, "item_id": "m",
             "output_index": False, "delta": "{}"},
            # Reordered keys
            {"sequence_number": 1, "type": "response.reasoning_text.delta", "item_id": "m", "output_index": 0,
             "content_index": 0, "delta": "hi"},
            # Non-delta event
            {"type": "response.in_progress", "sequence_number": 0, "response": {"id": "resp_1", "status": "in_progress"}},
        ]
        for ev in edge_events:
            with self.subTest(ev=ev):
                got = hh._encode_responses_sse_event(ev, state)
                want = f"event: {ev['type']}\ndata: ".encode() + json.dumps(ev, ensure_ascii=False).encode() + b"\n\n"
                self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
