"""serve/test_restore_reasoning.py - prefix-preserving restore of dropped assistant reasoning (no GPU).

OpenAI chat clients (Cline, OpenCode, Linger, Open WebUI, etc.) strip `reasoning_content` from assistant
turns sent back in conversation history. Templates that keep prior reasoning (such as Qwen4 and Qwen3.8,
plus multi-step tool-call turns on all thinking templates) then diverge from the cached KV/GDN prefix at
the first stripped turn.

Service._remember_reasoning / _restore_reasoning restores the server's own reasoning using an exact
rolling SHA-256 of the preceding conversation prefix plus normalized assistant answer and tool calls,
with bounded LRU eviction, thread safety, and STRATA_RESTORE_REASONING=0 opt-out.

    python -m unittest serve.test_restore_reasoning -v
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend  # noqa: E402
from serve.frontend import ChatTemplate, Event, anthropic_to_messages, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, model_settings, serve  # noqa: E402


class RestoreReasoningHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "my private plan\n</think>\n\nthe answer", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()
        self.svc._prompt_conv_digests.clear()
        self.svc.restore_reasoning_enabled = True
        self.svc.recent_reasoning_max = 4096

    def chat(self, messages, stream=False, extra=None):
        payload = {"messages": messages, "stream": stream, **(extra or {})}
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_exact_match_restore_stream_and_nonstream(self):
        for stream in (False, True):
            for stripped in (None, ""):
                with self.subTest(stream=stream, stripped=stripped):
                    self.svc.recent_reasoning.clear()
                    self.svc._prompt_conv_digests.clear()
                    self.chat([{"role": "user", "content": "q1"}], stream=stream)
                    asst = {"role": "assistant", "content": "the answer"}
                    if stripped is not None:
                        asst["reasoning_content"] = stripped
                    prompt = self.chat(
                        [{"role": "user", "content": "q1"}, asst, {"role": "user", "content": "q2"}],
                        stream=stream,
                    )
                    self.assertIn("<think>\nmy private plan\n</think>\n\nthe answer", prompt)
                    self.assertNotIn("<think>\n<think>", prompt)

    def test_client_thinking_inline_thinking_and_unknown_stay(self):
        self.chat([{"role": "user", "content": "q1"}])
        prompt = self.chat([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "the answer", "reasoning_content": "theirs"},
            {"role": "user", "content": "q2"},
        ])
        self.assertIn("<think>\ntheirs\n</think>\n\nthe answer", prompt)
        self.assertNotIn("my private plan", prompt)

        prompt_inline = self.chat([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "<think>\ninline thought\n</think>\n\nthe answer"},
            {"role": "user", "content": "q2"},
        ])
        self.assertIn("inline thought", prompt_inline)
        self.assertNotIn("my private plan", prompt_inline)

        prompt_unknown = self.chat([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "another answer"},
            {"role": "user", "content": "q2"},
        ])
        self.assertIn("<think>\n\n</think>\n\nanother answer", prompt_unknown)

    def test_edited_assistant_or_prior_context_never_mismatches(self):
        self.chat([
            {"role": "system", "content": "system alpha"},
            {"role": "user", "content": "continue"},
        ])
        # Edited assistant text (even one character) must not restore stale reasoning.
        prompt_edited_ans = self.chat([
            {"role": "system", "content": "system alpha"},
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "the answer!"},
            {"role": "user", "content": "next"},
        ])
        self.assertNotIn("my private plan", prompt_edited_ans)

        # Edited preceding user message must not match.
        prompt_edited_user = self.chat([
            {"role": "system", "content": "system alpha"},
            {"role": "user", "content": "continue please"},
            {"role": "assistant", "content": "the answer"},
            {"role": "user", "content": "next"},
        ])
        self.assertNotIn("my private plan", prompt_edited_user)

        # Different system prompt with identical immediate user turn ("continue") and answer ("the answer")
        # must NEVER collide across unrelated conversations.
        prompt_other_conv = self.chat([
            {"role": "system", "content": "system beta"},
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "the answer"},
            {"role": "user", "content": "next"},
        ])
        self.assertNotIn("my private plan", prompt_other_conv)

    def test_per_request_preserve_thinking_false_opts_out(self):
        self.chat([{"role": "user", "content": "q1"}])
        prompt = self.chat(
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "the answer"},
                {"role": "user", "content": "q2"},
            ],
            extra={"chat_template_kwargs": {"preserve_thinking": False}},
        )
        self.assertNotIn("my private plan", prompt)


class RestoreReasoningMultiTurnChain(unittest.TestCase):
    """Multi-turn chain and identical-answer disambiguation with prefix-preservation verification."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(
            cls.tok,
            [
                "plan one\n</think>\n\nok",
                "plan two\n</think>\n\nok",
                "plan three\n</think>\n\nfinal answer",
            ],
            max_context=8192,
        )
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()
        self.svc._prompt_conv_digests.clear()
        self.engine.turns, self.engine.script = 0, self.engine.scripts[0]

    def chat(self, messages):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"messages": messages}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_multi_turn_chain_restores_each_turn_and_preserves_prefix(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}

        p1 = self.chat([u("first question")])
        p2 = self.chat([u("first question"), ok, u("second question")])
        p3 = self.chat([u("first question"), ok, u("second question"), ok, u("third question")])
        p4 = self.chat([
            u("first question"), ok,
            u("second question"), ok,
            u("third question"), {"role": "assistant", "content": "final answer"},
            u("fourth question"),
        ])

        # Every turn's prompt + model output is a strict byte-for-byte prefix of the next turn's prompt
        # (confirming zero KV/GDN prefix divergence even when the client strips reasoning_content).
        self.assertTrue(p2.startswith(p1 + "plan one\n</think>\n\nok<|im_end|>\n"))
        self.assertTrue(p3.startswith(p2 + "plan two\n</think>\n\nok<|im_end|>\n"))
        self.assertTrue(p4.startswith(p3 + "plan three\n</think>\n\nfinal answer<|im_end|>\n"))

        one, two, three = p4.index("plan one"), p4.index("plan two"), p4.index("plan three")
        self.assertLess(p4.index("first question"), one)
        self.assertLess(one, p4.index("second question"))
        self.assertLess(p4.index("second question"), two)
        self.assertLess(two, p4.index("third question"))
        self.assertLess(p4.index("third question"), three)

    def test_unseen_turn_with_same_answer_gets_none(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}
        self.chat([u("question x")])
        prompt = self.chat([u("question y"), ok, u("question z")])
        self.assertNotIn("plan", prompt)


class RestoreReasoningToolCalls(unittest.TestCase):
    """Tool-call turns without text restore reasoning by normalized tool calls and reject edited arguments."""

    TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "get",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                },
            },
        }
    ]

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(
            cls.tok,
            "plan the call\n</think>\n\n<tool_call>\n<function=get>\n"
            "<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>",
            max_context=8192,
        )
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()
        self.svc._prompt_conv_digests.clear()

    def chat(self, messages):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"messages": messages, "tools": self.TOOLS}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.loads(r.read())
        return body, self.tok.decode(self.engine.last_prompt)

    def test_tool_call_restores_with_reordered_args_and_new_id_but_rejects_edit(self):
        body, _ = self.chat([{"role": "user", "content": "find x"}])
        calls = body["choices"][0]["message"]["tool_calls"]
        # Reordered JSON keys + different tool_call_id must still match.
        reordered = [{
            "id": "call_different_id",
            "type": "function",
            "function": {"name": "get", "arguments": '{"b": "2", "a": "1"}'},
        }]
        _, prompt = self.chat([
            {"role": "user", "content": "find x"},
            {"role": "assistant", "content": None, "tool_calls": reordered},
            {"role": "tool", "tool_call_id": "call_different_id", "content": "x is 1"},
        ])
        self.assertIn("<think>\nplan the call\n</think>", prompt)

        # Edited tool argument must NOT restore.
        edited = [{
            "id": calls[0]["id"],
            "type": "function",
            "function": {"name": "get", "arguments": '{"a": "1", "b": "999"}'},
        }]
        _, prompt_edited = self.chat([
            {"role": "user", "content": "find x"},
            {"role": "assistant", "content": None, "tool_calls": edited},
            {"role": "tool", "tool_call_id": calls[0]["id"], "content": "x is 1"},
        ])
        self.assertNotIn("plan the call", prompt_edited)


class RestoreReasoningUnitHardening(unittest.TestCase):
    """Direct Service tests for LRU eviction, opt-out, immutability, images, cancel, sse_batch, and concurrency."""

    def _make_svc(self, script="secret\n</think>\n\nreply"):
        tok = ByteTokenizer()
        eng = MockEngine(tok, script, max_context=8192)
        return Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja")), tok

    def _turn(self, svc, messages):
        ids, thinking, max_new = svc.prepare(messages, None, {}, 64)
        list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        return ids

    def test_input_messages_not_mutated_in_place(self):
        svc, _ = self._make_svc("my thought\n</think>\n\nmy answer")
        self._turn(svc, [{"role": "user", "content": "hello"}])
        asst = {"role": "assistant", "content": "my answer"}
        msgs = [{"role": "user", "content": "hello"}, asst, {"role": "user", "content": "next"}]
        restored = svc._restore_reasoning(msgs)
        self.assertNotIn("reasoning_content", asst)
        self.assertEqual(restored[1]["reasoning_content"], "my thought")

    def test_lru_eviction_and_touch_on_hit(self):
        svc, _ = self._make_svc()
        svc.recent_reasoning_max = 3

        def put(i):
            msgs = [{"role": "user", "content": f"q{i}"}]
            ids, _, _ = svc.prepare(msgs, None, {}, 64)
            svc._remember_reasoning(ids, f"a{i}", (), f"r{i}")

        put(0)
        put(1)
        put(2)
        self.assertEqual(len(svc.recent_reasoning), 3)

        # Touch entry 0 so entry 1 becomes least-recently-used.
        hit0 = svc._restore_reasoning([{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}])
        self.assertEqual(hit0[1].get("reasoning_content"), "r0")

        # Insert entry 3 -> evicts entry 1, keeps 0, 2, 3.
        put(3)
        self.assertEqual(len(svc.recent_reasoning), 3)
        self.assertEqual(
            svc._restore_reasoning([{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}])[1].get("reasoning_content"),
            "r0",
        )
        self.assertIsNone(
            svc._restore_reasoning([{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}])[1].get("reasoning_content"),
        )
        self.assertEqual(
            svc._restore_reasoning([{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}])[1].get("reasoning_content"),
            "r2",
        )
        self.assertEqual(
            svc._restore_reasoning([{"role": "user", "content": "q3"}, {"role": "assistant", "content": "a3"}])[1].get("reasoning_content"),
            "r3",
        )

    def test_env_and_attribute_opt_out(self):
        for off_val in ("0", "false", "no", "off", "FALSE"):
            with self.subTest(off_val=off_val):
                with mock.patch.dict(os.environ, {"STRATA_RESTORE_REASONING": off_val}):
                    svc, tok = self._make_svc("hidden\n</think>\n\nanswer")
                self.assertFalse(svc.restore_reasoning_enabled)
                self._turn(svc, [{"role": "user", "content": "q1"}])
                self.assertEqual(len(svc.recent_reasoning), 0)
                ids, _, _ = svc.prepare(
                    [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "q2"}],
                    None,
                    {},
                    64,
                )
                self.assertNotIn("hidden", tok.decode(ids))

        svc2, tok2 = self._make_svc("hidden2\n</think>\n\nanswer")
        self._turn(svc2, [{"role": "user", "content": "q1"}])
        self.assertEqual(len(svc2.recent_reasoning), 1)
        svc2.restore_reasoning_enabled = False
        ids2, _, _ = svc2.prepare(
            [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "q2"}],
            None,
            {},
            64,
        )
        self.assertNotIn("hidden2", tok2.decode(ids2))

    def test_image_only_turns_disambiguate_cleanly(self):
        svc, _ = self._make_svc()
        # Use direct digest recording (no vision encoder required) to verify image-only content hashing.
        m_img1 = [{"role": "user", "content": [{"type": "image", "source": "data:image/png;base64,AAAA"}]}]
        m_img2 = [{"role": "user", "content": [{"type": "image", "source": "data:image/png;base64,BBBB"}]}]
        svc._record_prompt_digest([1, 2, 3], svc._conv_digest(m_img1))
        svc._remember_reasoning([1, 2, 3], "ok", (), "saw image A")
        svc._record_prompt_digest([4, 5, 6], svc._conv_digest(m_img2))
        svc._remember_reasoning([4, 5, 6], "ok", (), "saw image B")

        r1 = svc._restore_reasoning(m_img1 + [{"role": "assistant", "content": "ok"}])
        r2 = svc._restore_reasoning(m_img2 + [{"role": "assistant", "content": "ok"}])
        self.assertEqual(r1[1]["reasoning_content"], "saw image A")
        self.assertEqual(r2[1]["reasoning_content"], "saw image B")

    def test_cancelled_run_does_not_remember_partial_reasoning(self):
        svc, _ = self._make_svc()
        msgs = [{"role": "user", "content": "q_cancel"}]
        ids, thinking, max_new = svc.prepare(msgs, None, {}, 64)

        def fake_run(*args, **kwargs):
            yield "event", Event("reasoning", "partial secret")
            yield "event", Event("content", "partial answer")
            yield "done", {"finish": "cancel", "completion_tokens": 2}

        with mock.patch.object(svc, "_run", side_effect=fake_run):
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        self.assertEqual(len(svc.recent_reasoning), 0)

    def test_sse_batch_events_are_captured(self):
        svc, _ = self._make_svc()
        msgs = [{"role": "user", "content": "q_sse"}]
        ids, thinking, max_new = svc.prepare(msgs, None, {}, 64)

        def fake_run(*args, **kwargs):
            yield "sse_batch", ("reasoning_content", b"data: ...\n\n", "fast batch thought")
            yield "sse_batch", ("content", b"data: ...\n\n", "fast batch answer")
            yield "done", {"finish": "stop", "completion_tokens": 5}

        with mock.patch.object(svc, "_run", side_effect=fake_run):
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        restored = svc._restore_reasoning(msgs + [{"role": "assistant", "content": "fast batch answer"}])
        self.assertEqual(restored[1].get("reasoning_content"), "fast batch thought")

    def test_concurrent_requests_thread_safe_and_isolated(self):
        svc, _ = self._make_svc()
        svc.recent_reasoning_max = 128
        n_workers = 8
        n_iters = 25
        errors: list[Exception] = []

        def worker(wid: int):
            try:
                for it in range(n_iters):
                    u_msg = {"role": "user", "content": f"worker-{wid}-iter-{it}"}
                    ids, _, _ = svc.prepare([u_msg], None, {}, 64)
                    thought = f"thought-w{wid}-i{it}"
                    # Deliberately use the exact same assistant answer ("ok") across all threads!
                    svc._remember_reasoning(ids, "ok", (), thought)
                    restored = svc._restore_reasoning([u_msg, {"role": "assistant", "content": "ok"}])
                    got = restored[1].get("reasoning_content")
                    if got != thought:
                        raise AssertionError(f"worker {wid} iter {it}: expected {thought!r}, got {got!r}")
            except Exception as exc:
                errors.append(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(worker, wid) for wid in range(n_workers)]
            for f in futs:
                f.result()
        self.assertEqual(errors, [])
        self.assertLessEqual(len(svc.recent_reasoning), 128)


class RestoreReasoningPreserveThinking(unittest.TestCase):
    """preserve_thinking=True uses only prefix-keyed restore and never falls back to legacy reasoning_memory."""

    KEEPS = "{%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}"
    ASKS = "{%- if (preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index) %}"

    @classmethod
    def setUpClass(cls):
        source = (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
        assert cls.KEEPS in source
        cls.dir = tempfile.TemporaryDirectory()
        cls.tpl_path = Path(cls.dir.name) / "chat_template.jinja"
        cls.tpl_path.write_text(source.replace(cls.KEEPS, cls.ASKS), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def _make_svc(self, script="private thought A\n</think>\n\nDone.", *, restore_enabled=True):
        tok = ByteTokenizer()
        eng = MockEngine(tok, script, max_context=8192)
        env = {"STRATA_RESTORE_REASONING": "1" if restore_enabled else "0"}
        with mock.patch.dict(os.environ, env):
            svc = Service(eng, tok, ChatTemplate(self.tpl_path))
        svc.preserve_thinking = True
        return svc, tok

    def _turn(self, svc, messages, kwargs=None):
        ids, thinking, max_new = svc.prepare(messages, None, dict(kwargs or {}), 64)
        list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        return ids

    def test_cross_room_isolation_with_preserve_thinking(self):
        svc, tok = self._make_svc(restore_enabled=True)
        room_a_t1 = [
            {"role": "system", "content": "room A"},
            {"role": "user", "content": "status?"},
        ]
        self._turn(svc, room_a_t1)
        self.assertEqual(len(svc.reasoning_memory), 0)

        for stripped in (None, ""):
            with self.subTest(stripped=stripped):
                asst = {"role": "assistant", "content": "Done."}
                if stripped is not None:
                    asst["reasoning_content"] = stripped
                before = dict(asst)
                room_b = [
                    {"role": "system", "content": "room B"},
                    {"role": "user", "content": "status?"},
                    asst,
                    {"role": "user", "content": "next"},
                ]
                ids_b, _, _ = svc.prepare(room_b, None, {}, 64)
                self.assertNotIn("private thought A", tok.decode(ids_b))
                self.assertEqual(asst, before)

        # Even when legacy global reasoning_memory is seeded directly, prepare() never reads it.
        svc.remember_reasoning("Done.", "LEGACY_GLOBAL_LEAK")
        room_b_seeded = [
            {"role": "system", "content": "room B"},
            {"role": "user", "content": "status?"},
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "next"},
        ]
        ids_b_seeded, _, _ = svc.prepare(room_b_seeded, None, {}, 64)
        self.assertNotIn("LEGACY_GLOBAL_LEAK", tok.decode(ids_b_seeded))

        room_a_unseen = [
            {"role": "system", "content": "room A"},
            {"role": "user", "content": "other status?"},
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "next"},
        ]
        ids_a_unseen, _, _ = svc.prepare(room_a_unseen, None, {}, 64)
        self.assertNotIn("LEGACY_GLOBAL_LEAK", tok.decode(ids_a_unseen))

        room_a_t2 = [
            {"role": "system", "content": "room A"},
            {"role": "user", "content": "status?"},
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "next"},
        ]
        ids_a_t2, _, _ = svc.prepare(room_a_t2, None, {}, 64)
        self.assertNotIn("LEGACY_GLOBAL_LEAK", tok.decode(ids_a_t2))
        self.assertIn("<think>\nprivate thought A\n</think>\n\nDone.", tok.decode(ids_a_t2))

    def test_same_session_restore_template_passthrough_and_incomplete_stream(self):
        svc, tok = self._make_svc(restore_enabled=True)
        room_a_t1 = [
            {"role": "system", "content": "room A"},
            {"role": "user", "content": "status?"},
        ]
        self._turn(svc, room_a_t1)

        room_a_t2 = room_a_t1 + [
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "next"},
        ]
        ids_t2, _, _ = svc.prepare(room_a_t2, None, {}, 64)
        self.assertIn("<think>\nprivate thought A\n</think>\n\nDone.", tok.decode(ids_t2))

        ids_opt_out, _, _ = svc.prepare(room_a_t2, None, {"preserve_thinking": False}, 64)
        self.assertNotIn("private thought A", tok.decode(ids_opt_out))

        # An incomplete stream that exits without "done" stores nothing even with preserve_thinking=True.
        svc_inc, _ = self._make_svc(restore_enabled=True)
        ids_inc, thinking_inc, max_new_inc = svc_inc.prepare(room_a_t1, None, {}, 64)

        def fake_incomplete(*args, **kwargs):
            yield "event", Event("reasoning", "partial thought")
            yield "event", Event("content", "partial text")

        with mock.patch.object(svc_inc, "_run", side_effect=fake_incomplete):
            list(svc_inc.run(ids_inc, thinking_inc, None, max_new_inc, {}, threading.Event()))
        self.assertEqual(len(svc_inc.recent_reasoning), 0)
        self.assertEqual(len(svc_inc.reasoning_memory), 0)

    def test_restore_reasoning_disabled_never_downgrades_to_legacy_store(self):
        svc, tok = self._make_svc(restore_enabled=False)
        self.assertFalse(svc.restore_reasoning_enabled)
        room_a_t1 = [
            {"role": "system", "content": "room A"},
            {"role": "user", "content": "status?"},
        ]
        self._turn(svc, room_a_t1)
        self.assertEqual(len(svc.reasoning_memory), 0)
        self.assertEqual(len(svc.recent_reasoning), 0)

        svc.reasoning_memory["Done."] = "LEGACY_GLOBAL_LEAK"
        room_b = [
            {"role": "system", "content": "room B"},
            {"role": "user", "content": "status?"},
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "next"},
        ]
        ids_b, _, _ = svc.prepare(room_b, None, {}, 64)
        self.assertNotIn("LEGACY_GLOBAL_LEAK", tok.decode(ids_b))

        # Explicit client-supplied reasoning_content is still preserved via template forwarding.
        room_b_client = [
            {"role": "system", "content": "room B"},
            {"role": "user", "content": "status?"},
            {"role": "assistant", "content": "Done.", "reasoning_content": "client thought"},
            {"role": "user", "content": "next"},
        ]
        ids_client, _, _ = svc.prepare(room_b_client, None, {}, 64)
        self.assertIn("<think>\nclient thought\n</think>\n\nDone.", tok.decode(ids_client))


class PreserveThinkingExplicitFalse(unittest.TestCase):
    """Explicit config `"preserve_thinking": false` is honored on templates whose default is true."""

    QWEN4_TPL = ROOT / "serve/fixtures/qwen4_template.jinja"
    CHAT_TPL = ROOT / "serve/chat_template.jinja"

    def tearDown(self):
        frontend.use_family(None)

    def _make_svc(self, tpl_path: Path):
        tok = ByteTokenizer()
        is_qwen4 = tpl_path == self.QWEN4_TPL
        script = "secret plan</think>the answer" if is_qwen4 else "secret plan\n</think>\n\nthe answer"
        eng = MockEngine(tok, script, max_context=8192)
        svc = Service(eng, tok, ChatTemplate(tpl_path))
        return svc, tok

    def _turn(self, svc, messages, kwargs=None):
        ids, thinking, max_new = svc.prepare(messages, None, dict(kwargs or {}), 64)
        list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        return ids

    def test_model_settings_preserve_thinking_configured(self):
        for cfg, want_pt, want_cfg in (
            ({}, False, False),
            ({"preserve_thinking": False}, False, True),
            ({"preserve_thinking": True}, True, True),
            ({"preserve_thinking": None}, False, False),
        ):
            with self.subTest(cfg=cfg):
                st = model_settings(cfg)
                self.assertIs(st["preserve_thinking"], want_pt)
                self.assertIs(st["preserve_thinking_configured"], want_cfg)

    def test_explicit_false_honored_overridden_and_reset_on_default_true_templates(self):
        msgs_with_reasoning = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "reasoning_content": "prior thought", "content": "the answer"},
            {"role": "user", "content": "q2"},
        ]
        msgs_stripped = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "the answer"},
            {"role": "user", "content": "q2"},
        ]

        for tpl_path in (self.QWEN4_TPL, self.CHAT_TPL):
            with self.subTest(template=tpl_path.name):
                svc, tok = self._make_svc(tpl_path)

                # 1) Omitted preserve_thinking keeps template default (preserves prior <think> and restores).
                svc.apply_settings(model_settings({}))
                self.assertIs(svc.preserve_thinking, False)
                self.assertIs(svc.preserve_thinking_configured, False)
                self.assertEqual(svc._preserve_thinking_default_kw(), {})
                self.assertIs(svc._effective_preserve_thinking({}), svc.qwen4)

                p_default = svc.render_prompt(msgs_with_reasoning, None, {})
                self.assertIn("prior thought", p_default)
                ids_default = svc.encode_prompt(msgs_with_reasoning, None, {})
                self.assertIn("prior thought", tok.decode(ids_default))

                self._turn(svc, [{"role": "user", "content": "q1"}])
                ids_restored_default, _, _ = svc.prepare(msgs_stripped, None, {}, 64)
                self.assertIn("secret plan", tok.decode(ids_restored_default))

                # 2) Explicit config "preserve_thinking": false strips prior <think>, skips restore,
                #    and does not collide in _exact_prompt_cache with the omitted-config entry.
                svc.apply_settings(model_settings({"preserve_thinking": False}))
                self.assertIs(svc.preserve_thinking, False)
                self.assertIs(svc.preserve_thinking_configured, True)
                self.assertEqual(svc._preserve_thinking_default_kw(), {"preserve_thinking": False})
                self.assertIs(svc._effective_preserve_thinking({}), False)

                p_false = svc.render_prompt(msgs_with_reasoning, None, {})
                self.assertNotIn("prior thought", p_false)
                self.assertEqual(
                    p_false,
                    svc.template.render(msgs_with_reasoning, tools=None, preserve_thinking=False,
                                        enable_thinking=True, add_generation_prompt=True),
                )
                ids_false = svc.encode_prompt(msgs_with_reasoning, None, {})
                self.assertNotEqual(ids_false, ids_default)
                self.assertNotIn("prior thought", tok.decode(ids_false))

                with mock.patch.object(
                    svc, "_restore_reasoning_and_digest", wraps=svc._restore_reasoning_and_digest
                ) as restore_spy:
                    ids_prep_false, _, _ = svc.prepare(msgs_stripped, None, {}, 64)
                restore_spy.assert_not_called()
                self.assertNotIn("secret plan", tok.decode(ids_prep_false))

                # 3) Per-request override chat_template_kwargs={"preserve_thinking": True} wins over config false.
                req_msgs, req_tools, req_kw = openai_to_messages({
                    "messages": msgs_with_reasoning,
                    "chat_template_kwargs": {"preserve_thinking": True},
                })
                self.assertEqual(req_kw.get("preserve_thinking"), True)
                self.assertIs(svc._effective_preserve_thinking(req_kw), True)
                p_override = svc.render_prompt(req_msgs, req_tools, req_kw)
                self.assertIn("prior thought", p_override)

                with mock.patch.object(
                    svc, "_restore_reasoning_and_digest", wraps=svc._restore_reasoning_and_digest
                ) as restore_spy:
                    ids_prep_override, _, _ = svc.prepare(msgs_stripped, None, {"preserve_thinking": True}, 64)
                restore_spy.assert_called_once()
                self.assertIn("secret plan", tok.decode(ids_prep_override))

                # 4) Switching back to omitted config resets preserve_thinking_configured and restores defaults.
                svc.apply_settings(model_settings({}))
                self.assertIs(svc.preserve_thinking, False)
                self.assertIs(svc.preserve_thinking_configured, False)
                self.assertEqual(svc._preserve_thinking_default_kw(), {})
                self.assertIs(svc._effective_preserve_thinking({}), svc.qwen4)
                self.assertIn("prior thought", svc.render_prompt(msgs_with_reasoning, None, {}))
                self.assertEqual(svc.encode_prompt(msgs_with_reasoning, None, {}), ids_default)
                ids_prep_reset, _, _ = svc.prepare(msgs_stripped, None, {}, 64)
                self.assertIn("secret plan", tok.decode(ids_prep_reset))

    def test_explicit_false_aligns_head_prefix_and_anthropic_cache_marks(self):
        req = {
            "tools": [
                {"name": "read", "description": "Read file", "input_schema": {"type": "object", "properties": {}}},
            ],
            "system": [{"type": "text", "text": "System instructions."}],
            "messages": [
                {"role": "user", "content": "Read file A"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Very long internal reasoning " * 15},
                        {"type": "text", "text": "Reading A."},
                        {"type": "tool_use", "id": "call_a", "name": "read", "input": {"path": "A"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_a",
                            "content": "UNIQUE_TOOL_RESULT_END_MARKER",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
                {"role": "user", "content": "FINAL_USER_TURN_U2"},
            ],
        }

        for tpl_path in (self.QWEN4_TPL, self.CHAT_TPL):
            with self.subTest(template=tpl_path.name):
                svc, tok = self._make_svc(tpl_path)
                svc.apply_settings(model_settings({"preserve_thinking": False}))

                messages, tools, kw = anthropic_to_messages(req)
                self.assertNotIn("preserve_thinking", kw)

                ids = svc.encode_prompt(messages, tools, kw)
                full_text = tok.decode(ids)
                self.assertNotIn("Very long internal reasoning", full_text)

                # _head_prefix_ids must honor config preserve_thinking=False without per-request kwargs.
                head_ids = svc._head_prefix_ids(messages, tools, kw)
                head_text = tok.decode(head_ids)
                self.assertNotIn("Very long internal reasoning", head_text)
                self.assertTrue(full_text.startswith(head_text))

                # resolve_anthropic_cache_marks lands right after T1 and right before U2.
                marks = svc.resolve_anthropic_cache_marks(req, messages, tools, kw, ids, has_images=False)
                self.assertEqual(len(marks), 1)
                self.assertIn("UNIQUE_TOOL_RESULT_END_MARKER", tok.decode(ids[:marks[0]]))
                self.assertTrue(tok.decode(ids[marks[0]:]).startswith("<|im_start|>user\nFINAL_USER_TURN_U2"))

                # On Qwen4, verify _strip_past_reasoning fallback (eff_preserve=False) when turn_ids is empty.
                if svc.qwen4:
                    plain_req = {
                        "system": [{"type": "text", "text": "System instructions."}],
                        "messages": [
                            {"role": "user", "content": "First question"},
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "thinking", "thinking": "Very long internal reasoning " * 15},
                                    {"type": "text", "text": "FIRST_ANSWER_MARKER", "cache_control": {"type": "ephemeral"}},
                                ],
                            },
                            {"role": "user", "content": "SECOND_USER_TURN"},
                        ],
                    }
                    p_msgs, p_tools, p_kw = anthropic_to_messages(plain_req)
                    p_ids = svc.encode_prompt(p_msgs, p_tools, p_kw)
                    self.assertNotIn("Very long internal reasoning", tok.decode(p_ids))
                    svc.turn_ids = ()
                    p_marks = svc.resolve_anthropic_cache_marks(
                        plain_req, p_msgs, p_tools, p_kw, p_ids, has_images=False
                    )
                    self.assertEqual(len(p_marks), 1)
                    self.assertIn("FIRST_ANSWER_MARKER", tok.decode(p_ids[:p_marks[0]]))
                    self.assertTrue(tok.decode(p_ids[p_marks[0]:]).startswith("<|im_start|>user\nSECOND_USER_TURN"))


if __name__ == "__main__":
    unittest.main()
