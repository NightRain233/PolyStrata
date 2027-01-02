"""CPU-only unit tests for opt-in solo Clean-Stop zero-overshoot drain (STRATA_CLEAN_STOP_DRAIN=1).

Run from terminal/: python3 -m unittest -v serve.test_clean_stop_drain
"""
from __future__ import annotations

import collections
import os
import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import server  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    GRAMMAR_KEY,
    GRAMMAR_SPEC_KEY,
    REASONING_WRAP_UP,
    Service,
    StrataEngine,
    THINK_BUDGET_KEY,
    clean_stop_drain_enabled,
    model_settings,
)


class CleanStopTokenizer(ByteTokenizer):
    """ByteTokenizer with <think>, </think>, and token_bytes() for incremental UTF-8 Detokenizer."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")

    def token_bytes(self, token: int) -> bytes:
        return self.SPECIALS[token - 256].encode("utf-8") if token >= 256 else bytes([token])


class _StepQueue(queue.Queue):
    """Deterministic solo-engine line queue that emits exactly `in_flight_k` trailing T lines after STOP."""

    def __init__(self, engine: "FakeSoloStrataEngine"):
        super().__init__()
        self._engine = engine

    def _next_line(self):
        return self._engine._pop_next_line()

    def get(self, block: bool = True, timeout: float | None = None):
        line = self._next_line()
        if line is None:
            raise queue.Empty
        return line

    def get_nowait(self):
        return self.get(block=False)


class _FakeStdin:
    """Captures stdin writes and notifies FakeSoloStrataEngine on STOP."""

    def __init__(self, engine: "FakeSoloStrataEngine"):
        self._engine = engine
        self.writes: list[str] = []

    def write(self, s: str) -> int:
        self.writes.append(s)
        if s == "STOP\n":
            self._engine._on_stop()
        return len(s)

    def flush(self) -> None:
        pass


class _FakeProc:
    def __init__(self, engine: "FakeSoloStrataEngine"):
        self.stdin = _FakeStdin(engine)

    def poll(self):
        return None


class FakeSoloStrataEngine(StrataEngine):
    """Drives the real StrataEngine.generate / _generate_solo_once against deterministic scripted token streams.

    Models a solo hybrid GDN engine (no `hold=`, no mid-decode checkpoints):
      - After receiving `STOP\\n`, emits `in_flight_k` more `T <id>` lines before emitting `DONE ... cancel`.
      - Commits `kept_seq = prompt + emitted[:-1]` on `DONE`.
      - On the next pass, reuses `len(kept_seq)` tokens iff `kept_seq` is a strict prefix of the new prompt
        (`len(kept_seq) <= len(new_prompt) - 1 and new_prompt[:len(kept_seq)] == kept_seq`); otherwise rolls
        back 100% (`reused = 0`).
    """

    def __init__(self, tok: CleanStopTokenizer, stream_fn, *, in_flight_k: int = 7, batch: int = 0):
        # Intentionally bypass StrataEngine.__init__ (no subprocess spawned)
        self.tok = tok
        self._stream_fn = stream_fn
        self.in_flight_k = in_flight_k
        self.batch = batch
        self.multi = 0
        self.can_stop = True
        self.can_hold = False
        self.can_hold_batch = False
        self.silence_s = 0
        self.max_context = 100000
        self.info = {}
        self.last = None
        self.progress = None
        self.progress_ms = 0
        self.reused = 0
        self.prefill_tok_s_mean = None
        self._solo_live = None
        self.wlock = threading.Lock()
        self.proc = _FakeProc(self)
        self.lines = _StepQueue(self)
        self.eos_ids = frozenset(tok.encode("<|im_end|>", parse_special=True))

        self.kept_seq: list[int] = []
        self.passes: list[dict] = []
        self.recent_seq_calls: list[tuple[list[int], int]] = []
        self._cur: dict | None = None
        self._last_sampling: dict = {}

    def alive(self) -> bool:
        return True

    def exit_code(self) -> int:
        return 0

    def _activity(self):
        return None

    gpu_busy = None

    def compile_grammar(self, *args, **kwargs):
        return True, "", 0.0

    def sampling_keys(self, sampling, **kw) -> str:
        self._last_sampling = dict(sampling or {})
        return ""

    def turn_key(self, ids) -> str:
        return ""

    def prefix_key(self, sampling, ids) -> str:
        return ""

    def extra_marks_key(self, sampling, ids) -> str:
        return ""

    def _note_cvec(self, v: int) -> None:
        pass

    def _record_recent_seq(self, seq, prompt_len: int, *, proc0=None) -> None:
        self.recent_seq_calls.append((list(seq), int(prompt_len)))

    def _send_gen(self, cmd, max_new, keys, ids, embeddings=None, proc0=None, via_send=False):
        ids = list(ids)
        if self.kept_seq and len(self.kept_seq) <= len(ids) - 1 and ids[:len(self.kept_seq)] == self.kept_seq:
            reused = len(self.kept_seq)
        else:
            reused = 0
        out_ids = list(self._stream_fn(ids, len(self.passes)))[:max_new]
        row = {
            "prompt": ids,
            "max_new": max_new,
            "sampling": dict(self._last_sampling),
            "reused": reused,
            "prompt_read": len(ids) - reused,
            "emitted": [],
            "stop_count": 0,
            "stop_at_emitted": None,
            "finish": None,
        }
        self.passes.append(row)
        self._cur = {
            "row": row,
            "ids": ids,
            "remaining": collections.deque(out_ids),
            "stop_received": False,
            "in_flight_left": 0,
            "done_emitted": False,
        }

    def _on_stop(self) -> None:
        if self._cur is None:
            return
        self._cur["row"]["stop_count"] += 1
        if not self._cur["stop_received"]:
            self._cur["row"]["stop_at_emitted"] = len(self._cur["row"]["emitted"])
            self._cur["stop_received"] = True
            self._cur["in_flight_left"] = self.in_flight_k

    def _pop_next_line(self):
        cur = self._cur
        if cur is None or cur["done_emitted"]:
            return None
        row = cur["row"]
        rem = cur["remaining"]
        if cur["stop_received"]:
            if cur["in_flight_left"] > 0 and rem:
                cur["in_flight_left"] -= 1
                t = rem.popleft()
                row["emitted"].append(t)
                return f"T {t}"
            return self._finish_pass("cancel")
        if rem:
            t = rem.popleft()
            row["emitted"].append(t)
            return f"T {t}"
        fin = "stop" if (row["emitted"] and row["emitted"][-1] in self.eos_ids) else "length"
        return self._finish_pass(fin)

    def _finish_pass(self, fin: str) -> str:
        cur = self._cur
        row = cur["row"]
        cur["done_emitted"] = True
        row["finish"] = fin
        emitted = row["emitted"]
        self.kept_seq = list(cur["ids"]) + emitted[:-1] if len(emitted) > 1 else list(cur["ids"])
        return f"DONE {len(emitted)} {len(cur['ids'])} 1.0 1.0 {fin} {row['reused']}"


def _deterministic_model(tok: CleanStopTokenizer, thought: str, answer: str, *, parse_thought_special: bool = True):
    """Stateful continuation oracle matching WindowEngine's deterministic prefix semantics."""
    end = tok.encode("<|im_end|>", parse_special=True)
    wrap = tok.encode(REASONING_WRAP_UP, parse_special=True)
    if parse_thought_special:
        full = tok.encode(thought + "</think>\n\n" + answer, parse_special=True) + end
    else:
        full = (tok.encode(thought, parse_special=False, plain=[(0, len(thought))])
                + tok.encode("</think>\n\n" + answer, parse_special=True) + end)
    ans = tok.encode(answer, parse_special=True) + end
    base: list[int] | None = None

    def stream(ids: list[int], _pass_idx: int) -> list[int]:
        nonlocal base
        if base is not None and ids[:len(base)] == base:
            so_far = ids[len(base):]
            if len(so_far) >= len(wrap) and so_far[-len(wrap):] == wrap:
                return ans
            if full[:len(so_far)] == so_far:
                return full[len(so_far):]
        base = list(ids)
        return full

    return stream


def _collect_text(events) -> tuple[str, str, dict]:
    reasoning = "".join(e.text or "" for k, e in events if k == "event" and e.kind == "reasoning")
    content = "".join(e.text or "" for k, e in events if k == "event" and e.kind == "content")
    done = events[-1][1]
    return reasoning, content, done


class CleanStopDrainFlagTests(unittest.TestCase):
    def test_clean_stop_drain_enabled_parsing(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_CLEAN_STOP_DRAIN", None)
            self.assertFalse(clean_stop_drain_enabled())
        for val in ("", "0", "false", "False", "no", "off", "2"):
            with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": val}):
                self.assertFalse(clean_stop_drain_enabled(), val)
        for val in ("1", "true", "TRUE", "yes", "on", "  On  "):
            with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": val}):
                self.assertTrue(clean_stop_drain_enabled(), val)


class CleanStopDrainTests(unittest.TestCase):
    def setUp(self):
        self.tok = CleanStopTokenizer()
        self.prompt = self.tok.encode(
            "<|im_start|>user\nSolve 2+2<|im_end|>\n<|im_start|>assistant\n<think>\n",
            parse_special=True,
        )
        self.wrap_ids = self.tok.encode(REASONING_WRAP_UP, parse_special=True)
        self._patches = [
            mock.patch.object(server.bias_api, "validate_request", lambda *a, **k: None),
            mock.patch.object(server, "refuse_for_split", lambda *a, **k: None),
            mock.patch.object(server, "ENGINE_STALL_S", 0),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

    def _make_service(self, stream_fn, *, in_flight_k: int = 7, answer_room: bool = False,
                      loop_recovery=False, batch: int = 0):
        eng = FakeSoloStrataEngine(self.tok, stream_fn, in_flight_k=in_flight_k, batch=batch)
        svc = Service(eng, self.tok, None)
        svc.answer_room = answer_room
        svc.reasoning_loop_recovery = loop_recovery
        return svc, eng

    def test_default_off_drops_in_flight_tokens_and_stays_byte_identical(self):
        thought = "Let me carefully analyze every step of two plus two. " * 6
        answer = "The answer is 4."
        for env_val in (None, "0"):
            with self.subTest(env=env_val):
                env_patch = {} if env_val is None else {"STRATA_CLEAN_STOP_DRAIN": env_val}
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    if env_val is None:
                        os.environ.pop("STRATA_CLEAN_STOP_DRAIN", None)
                    svc, eng = self._make_service(_deterministic_model(self.tok, thought, answer), in_flight_k=7)
                    cancel = threading.Event()
                    events = list(svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 20}, cancel))
                    reasoning, content, done = _collect_text(events)
                    self.assertEqual(done["finish"], "stop")
                    self.assertEqual(content, answer)
                    self.assertEqual(reasoning, thought[:20] + REASONING_WRAP_UP.split("</think>")[0])
                    self.assertEqual(len(eng.passes), 2)
                    # Pass 1 cut at 20, engine overshot by 7 in-flight tokens -> Pass 2 prompt is exact cut at 20
                    self.assertEqual(len(eng.passes[0]["emitted"]), 27)
                    self.assertEqual(eng.passes[0]["stop_count"], 1)
                    self.assertEqual(eng.passes[1]["prompt"],
                                     self.prompt + self.tok.encode(thought[:20]) + self.wrap_ids)
                    # Without Clean-Stop Drain, engine kept_seq (len + 26) mismatches Pass 2 -> 0% reuse
                    self.assertEqual(eng.passes[1]["reused"], 0)
                    self.assertIsNone(getattr(cancel, "_strata_send_clean_stop", None))

    def test_opt_in_budget_drains_all_in_flight_tokens_for_k_1_7_15_with_zero_rollback(self):
        thought = "Let me carefully analyze every step of two plus two. " * 6
        answer = "The answer is 4."
        for k in (1, 7, 15):
            with self.subTest(in_flight_k=k), mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
                svc, eng = self._make_service(_deterministic_model(self.tok, thought, answer), in_flight_k=k)
                cancel = threading.Event()
                events = list(svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 20}, cancel))
                reasoning, content, done = _collect_text(events)
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(content, answer)
                self.assertEqual(reasoning, thought[:20 + k] + REASONING_WRAP_UP.split("</think>")[0])
                self.assertEqual(len(eng.passes), 2)
                # STOP sent exactly once at budget=20, then all K in-flight tokens drained cleanly (never 2 STOPs)
                self.assertEqual(eng.passes[0]["stop_count"], 1)
                self.assertEqual(eng.passes[0]["stop_at_emitted"], 20)
                self.assertEqual(eng.passes[1]["stop_count"], 1)
                self.assertEqual(len(eng.passes[0]["emitted"]), 20 + k)
                # Pass 2 prompt preserves 100% of in-flight tokens -> exact prefix match with kept_seq!
                expected_reused = len(self.prompt) + 20 + k - 1
                self.assertEqual(eng.passes[1]["reused"], expected_reused)
                self.assertEqual(eng.passes[1]["prompt_read"], 1 + len(self.wrap_ids))
                # _record_recent_seq received the full sequence including in-flight tokens
                self.assertEqual(eng.recent_seq_calls[0][0],
                                 self.prompt + eng.passes[0]["emitted"][:-1])
                self.assertIsNone(getattr(cancel, "_strata_send_clean_stop", None))

    def test_opt_in_answer_room_and_wrap_loop_drain_with_zero_rollback(self):
        # (a) answer_room auto-budget (max_new=1024 -> auto budget=768)
        long_thought = "Checking intermediate constraint carefully. " * 40
        answer = "Answer ready."
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, long_thought, answer),
                                          in_flight_k=7, answer_room=True)
            events = list(svc.run(self.prompt, True, [], 1024, {}, threading.Event()))
            _, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(content, answer)
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertEqual(eng.passes[1]["reused"], len(self.prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1 + len(self.wrap_ids))

        # (b) reasoning_loop_recovery="wrap" with Chinese verbatim loop + Clean-Stop Drain
        unit = "让我再仔细核对一次刚才的中间步骤是否有遗漏或者偏差，确认逻辑链路完整无误。"
        cjk_loop = unit * 15
        cjk_ans = "最终结论是42。"
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, cjk_loop, cjk_ans),
                                          in_flight_k=6, answer_room=False, loop_recovery="wrap")
            events = list(svc.run(self.prompt, True, [], 4096, {}, threading.Event()))
            _, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(done["reasoning_recoveries"], 1)
            self.assertEqual(content, cjk_ans)
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertEqual(eng.passes[1]["reused"], len(self.prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1 + len(self.wrap_ids))

    def test_natural_think_close_during_drain_cancels_wrap_and_continues_seamlessly(self):
        # Budget=20; thinking ends naturally at byte 23, followed by </think>\n\nThe answer is 42.
        # With in_flight_k=10, the in-flight window crosses </think>\n\n and starts answering!
        thought = "Step one two three four"  # 23 bytes
        answer = "The answer is 42."
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, thought, answer), in_flight_k=10)
            events = list(svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 20}, threading.Event()))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(reasoning, thought)
            self.assertNotIn("I have thought about this long enough", reasoning)
            self.assertNotIn("</think>", content)
            self.assertEqual(content, answer)
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertEqual(eng.passes[0]["stop_at_emitted"], 20)
            self.assertEqual(eng.passes[1]["stop_count"], 1)
            # Pass 2 continues directly from prompt + seg with zero wrap-up inserted and 100% prefix reuse
            self.assertEqual(eng.passes[1]["reused"], len(self.prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1)

    def test_split_utf8_cjk_at_drain_boundary_triggers_one_aligned_continuation_no_fffd(self):
        # Budget=20 lands right before '中' (3 bytes: E4 B8 AD).
        # in_flight_k=1 emits only byte 0xE4 -> detok.pending() is True!
        # Server must NOT inject REASONING_WRAP_UP mid-character (no U+FFFD); instead it runs 1 aligned
        # continuation pass, completes '中', breaks directly at the clean boundary (no second drain), and wraps.
        thought = "Checking prefix now." + "中" + " and continuing reasoning safely." * 4
        answer = "回答正确。"
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, thought, answer), in_flight_k=1)
            events = list(svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 20}, threading.Event()))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertNotIn("\ufffd", reasoning)
            self.assertNotIn("\ufffd", content)
            self.assertEqual(reasoning, "Checking prefix now.中" + REASONING_WRAP_UP.split("</think>")[0])
            self.assertEqual(content, answer)
            # Pass 0: hit budget, drained 0xE4 (unclean) -> Pass 1: completed '中', broke directly on wrap_pending
            # -> Pass 2: wrapped cleanly and produced final answer
            self.assertEqual(len(eng.passes), 3)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertEqual(eng.passes[0]["stop_at_emitted"], 20)
            self.assertEqual(eng.passes[1]["stop_count"], 1)
            self.assertEqual(eng.passes[1]["stop_at_emitted"], 2)  # completed remaining 2 bytes of '中'
            self.assertEqual(eng.passes[2]["stop_count"], 1)
            # Zero rollback into Pass 1 (the alignment pass)!
            self.assertEqual(eng.passes[1]["reused"], len(self.prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1)

    def test_pure_cjk_split_utf8_at_drain_boundary_emits_zero_fffd(self):
        # Pure Chinese thought (no trailing ASCII at all) with in_flight_k=1:
        # Pass 0 hits budget=21 (7 Chinese chars = 21 bytes), drains byte 0 of char 8 (0xE4 -> detok.pending()).
        # Pass 1 completes bytes 1..2 of char 8 and breaks directly (no second drain that would split char 9),
        # so REASONING_WRAP_UP lands on a 100% clean UTF-8 boundary with ZERO U+FFFD!
        thought = "让我仔细思考一下这个问题的每一个边界细节。" * 4
        answer = "最终结果是正确的。"
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, thought, answer), in_flight_k=1)
            events = list(svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 21}, threading.Event()))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertNotIn("\ufffd", reasoning)
            self.assertNotIn("\ufffd", content)
            self.assertEqual(reasoning, thought[:8] + REASONING_WRAP_UP.split("</think>")[0])
            self.assertEqual(content, answer)
            self.assertEqual(len(eng.passes), 3)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertEqual(eng.passes[1]["stop_count"], 1)
            self.assertEqual(eng.passes[1]["stop_at_emitted"], 2)
            self.assertEqual(eng.passes[1]["reused"], len(self.prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1)

    def test_rcall_inside_think_during_drain_does_not_cancel_wrap_or_splice_mid_rcall(self):
        # An embedded <tool_call> inside <think> enters parser.state == "rcall" during drain.
        # Entering "rcall" must NOT cancel wrap/budget, and post-drain must align past </tool_call>
        # instead of splicing REASONING_WRAP_UP inside the unclosed <tool_call> block.
        tools = [{"name": "lookup", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        prefix = "Checking tool idea:\n"  # 20 bytes; puts <tool_call> at line start so rbare=False
        embedded_call = "<tool_call>\n<function=lookup>\n<parameter=q>\nhi\n</parameter>\n</function>\n</tool_call>"
        thought = prefix + embedded_call + " more thinking afterwards. " * 3
        answer = "Final answer after embedded rcall."
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, thought, answer), in_flight_k=15)
            events = list(svc.run(self.prompt, True, tools, 600, {"reasoning_budget_tokens": 20}, threading.Event()))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(content, answer)
            # Wrap-up was injected AFTER </tool_call>, never spliced inside the rcall block
            self.assertIn(embedded_call + REASONING_WRAP_UP.split("</think>")[0], reasoning)
            self.assertEqual(len(eng.passes), 3)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertEqual(eng.passes[0]["stop_at_emitted"], 20)
            # Pass 1 aligned from mid-rcall with 100% prefix reuse, finished </tool_call>, then broke directly
            self.assertEqual(eng.passes[1]["reused"], len(self.prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1)
            self.assertEqual(eng.passes[1]["stop_count"], 1)

    def test_non_tool_json_schema_grammar_disables_clean_stop_drain(self):
        # With non-tool constrained decoding (JSON Schema grammar_spec), Clean-Stop Drain must stay OFF so
        # in-flight tokens cannot cross </think> into JSON output where Pass 2 cannot replay grammar state.
        thought = "Step one two three four"  # 23 bytes
        answer = '{"answer": 4}'
        gspec = ("g_json_1", "json_schema", False, '{"type":"object"}')
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, thought, answer), in_flight_k=12)
            eng.info = {"grammar": 1}
            events = list(svc.run(
                self.prompt, True, [], 400,
                {"reasoning_budget_tokens": 20, GRAMMAR_SPEC_KEY: gspec},
                threading.Event(),
            ))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(content, answer)
            # Clean-Stop Drain stayed OFF -> Pass 0 cut at exact budget=20 and dropped the 12 in-flight tokens
            self.assertEqual(reasoning, thought[:20] + REASONING_WRAP_UP.split("</think>")[0])
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[0]["stop_at_emitted"], 20)
            self.assertEqual(eng.passes[0]["sampling"].get(GRAMMAR_KEY), "g_json_1")
            self.assertEqual(eng.passes[1]["prompt"],
                             self.prompt + self.tok.encode(thought[:20]) + self.wrap_ids)
            self.assertEqual(eng.passes[1]["reused"], 0)

    def test_forced_tool_call_disables_clean_stop_drain_for_inflight_eos_and_wrong_tool(self):
        tools = [
            {"name": "lookup", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}},
            {"name": "other", "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}},
        ]
        force = "<tool_call>\n<function=lookup>\n"
        forced_body = "<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>"
        end = self.tok.encode("<|im_end|>", parse_special=True)
        forced_ids = self.tok.encode(forced_body, parse_special=True) + end

        # (a) In-flight EOS right after </think> when budget hits at byte 20:
        # Clean-Stop Drain is OFF when force is set -> Pass 0 breaks at byte 20, injects wrap + force,
        # and Pass 1 produces the forced `lookup` call (never prematurely terminating on in-flight EOS).
        pass0_eos = self.tok.encode("Short reasoning text</think>\n\nNo tool.", parse_special=True) + end
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(lambda ids, idx: pass0_eos if idx == 0 else forced_ids, in_flight_k=20)
            events = list(svc.run(self.prompt, True, tools, 400,
                                  {"reasoning_budget_tokens": 20}, threading.Event(), force=force))
            calls = [e.call for k, e in events if k == "event" and e.kind == "tool_call"]
            self.assertEqual(events[-1][1]["finish"], "stop")
            self.assertEqual([(c.name, c.arguments) for c in calls], [("lookup", {"q": "hello"})])
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[0]["stop_at_emitted"], 20)
            self.assertEqual(eng.passes[1]["reused"], 0)

        # (b) Thinking ends naturally -> `opens` fires -> model emits a WRONG tool (`other`) in-flight:
        # Because Clean-Stop Drain is OFF for `force` / `opens`, `opens` breaks immediately, drops the
        # in-flight wrong tool, and Pass 1 opens the forced `lookup` tool call.
        pass0_wrong = self.tok.encode(
            "Done thinking.</think>\n\nSure. <tool_call>\n<function=other>\n<parameter=x>\nbad\n</parameter>\n</function>\n</tool_call>",
            parse_special=True,
        ) + end
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(lambda ids, idx: pass0_wrong if idx == 0 else forced_ids, in_flight_k=60)
            events = list(svc.run(self.prompt, True, tools, 400, {}, threading.Event(), force=force))
            calls = [e.call for k, e in events if k == "event" and e.kind == "tool_call"]
            self.assertEqual(events[-1][1]["finish"], "stop")
            self.assertEqual([(c.name, c.arguments) for c in calls], [("lookup", {"q": "hello"})])
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[1]["reused"], 0)

    def test_script_unlocked_drains_without_force_and_breaks_immediately_with_force(self):
        # English prompt + script_filter="auto" + logit_bias=1: emitting two CJK chars ("你好") inside
        # SCRIPT_UNLOCK_WINDOW unlocks CJK and sets script_unlocked=True.
        end = self.tok.encode("<|im_end|>", parse_special=True)
        # (a) Without force: script_unlocked uses Clean-Stop Drain -> zero rollback into Pass 1
        full_plain = self.tok.encode("Let me check 你好 and finish.</think>\n\nDone.", parse_special=True) + end
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(
                lambda ids, _idx: full_plain[len(ids) - len(self.prompt):],
                in_flight_k=5,
            )
            eng.info = {"logit_bias": 1}
            events = list(svc.run(self.prompt, True, [], 400, {"script_filter": "auto"}, threading.Event()))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(reasoning, "Let me check 你好 and finish.")
            self.assertEqual(content, "Done.")
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertEqual(eng.passes[1]["reused"], len(self.prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1)

        # (b) With force: clean_stop_ok is False -> script_unlocked breaks immediately (drops in-flight tokens)
        tools = [{"name": "lookup", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        force = "<tool_call>\n<function=lookup>\n"
        forced_body = self.tok.encode("<parameter=q>\nok\n</parameter>\n</function>\n</tool_call>", parse_special=True) + end
        full_force = self.tok.encode("Let me check 你好 ok.</think>\n\n", parse_special=True) + end
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            def stream_force(ids, idx):
                so_far = ids[len(self.prompt):]
                if force in self.tok.decode(so_far):
                    return forced_body
                return full_force[len(so_far):]

            svc, eng = self._make_service(stream_force, in_flight_k=5)
            eng.info = {"logit_bias": 1}
            events = list(svc.run(self.prompt, True, tools, 400,
                                  {"script_filter": "auto"}, threading.Event(), force=force))
            calls = [e.call for k, e in events if k == "event" and e.kind == "tool_call"]
            self.assertEqual(events[-1][1]["finish"], "stop")
            self.assertEqual([(c.name, c.arguments) for c in calls], [("lookup", {"q": "ok"})])
            self.assertGreaterEqual(len(eng.passes), 2)
            # Pass 0 cut at script_unlocked without draining -> Pass 1 had 0 reuse
            self.assertEqual(eng.passes[1]["reused"], 0)

    def test_native_think_budget_omits_think_budget_key_on_wrap_pending_alignment_pass(self):
        # STRATA_NATIVE_THINK_BUDGET=1 + STRATA_CLEAN_STOP_DRAIN=1:
        # Native backstop is budget + len(inject_ids) + 4.
        # Compute exact backstop so Pass 0 triggers Python backstop right before 3-byte '中', drains byte 0xE4
        # (detok.pending() == True), and enters wrap_pending=True.
        # Pass 1 (alignment pass) MUST omit THINK_BUDGET_KEY so the engine cannot force </think> mid-UTF-8!
        end = self.tok.encode("<|im_end|>", parse_special=True)
        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1", "STRATA_CLEAN_STOP_DRAIN": "1"}):
            probe_eng = FakeSoloStrataEngine(self.tok, lambda ids, idx: end, in_flight_k=1)
            probe_eng.info = {"think_budget": 1}
            probe_svc = Service(probe_eng, self.tok, None)
            probe_parser = probe_svc.parser_cls(thinking=True, opened=True)
            cfg = probe_svc._native_think_budget_spec(probe_parser, 20, elapsed=0)
            self.assertIsNotNone(cfg)
            backstop = 20 + len(cfg.get("inject_ids") or cfg["end_ids"]) + 4

            # Prefix of exact length `backstop` tokens (contains literal quoted `</think>` text, not the special token),
            # immediately followed by pure CJK '中文测试' so byte 0 of '中' is the 1 in-flight token!
            quoted = 'Saw "`</think>`" here. '
            pad_len = backstop - len(self.tok.encode(quoted, parse_special=False, plain=[(0, len(quoted))]))
            self.assertGreater(pad_len, 0)
            thought = quoted + ("x" * pad_len) + "中文测试继续思考。" * 3
            answer = "最终回答。"

            svc, eng = self._make_service(_deterministic_model(self.tok, thought, answer, parse_thought_special=False),
                                          in_flight_k=1)
            eng.info = {"think_budget": 1}
            events = list(svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 20}, threading.Event()))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertNotIn("\ufffd", reasoning)
            self.assertNotIn("\ufffd", content)
            self.assertIn("x" * pad_len + "中" + REASONING_WRAP_UP.split("</think>")[0], reasoning)
            self.assertEqual(content, answer)
            self.assertEqual(len(eng.passes), 3)
            # Pass 0 had THINK_BUDGET_KEY; Pass 1 (wrap_pending alignment) MUST omit THINK_BUDGET_KEY!
            self.assertIn(THINK_BUDGET_KEY, eng.passes[0]["sampling"])
            self.assertNotIn(THINK_BUDGET_KEY, eng.passes[1]["sampling"])
            self.assertNotIn(THINK_BUDGET_KEY, eng.passes[2]["sampling"])
            self.assertEqual(eng.passes[1]["reused"], len(self.prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1)

    def test_partial_tag_at_drain_boundary_then_natural_think_close_cancels_wrap_pending(self):
        # Use plain ByteTokenizer where `</think>` is byte-by-byte so `<` can land alone at the drain boundary.
        plain_tok = ByteTokenizer()
        plain_tok.token_bytes = lambda t: plain_tok.SPECIALS[t - 256].encode("utf-8") if t >= 256 else bytes([t])
        prompt = plain_tok.encode("<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n", parse_special=True)
        thought = "Checking prefix now."  # 20 bytes; next byte is '<' of '</think>'
        answer = "4"
        end = plain_tok.encode("<|im_end|>", parse_special=True)
        full = plain_tok.encode(thought + "</think>\n\n" + answer, parse_special=False) + end

        def stream(ids, _pass_idx):
            so_far = ids[len(prompt):]
            return full[len(so_far):]

        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            eng = FakeSoloStrataEngine(plain_tok, stream, in_flight_k=1)
            svc = Service(eng, plain_tok, None)
            svc.answer_room = False
            events = list(svc.run(prompt, True, [], 400, {"reasoning_budget_tokens": 20}, threading.Event()))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(reasoning, thought)
            self.assertNotIn("I have thought about this long enough", reasoning)
            self.assertEqual(content, answer)
            # Pass 0 drained '<' (parser.clean=False) -> wrap_pending; Pass 1 finished '/think>\n\n4' directly!
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertEqual(eng.passes[0]["stop_at_emitted"], 20)
            self.assertEqual(eng.passes[1]["stop_count"], 1)
            self.assertEqual(eng.passes[1]["reused"], len(prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1)

    def test_in_flight_eos_stop_string_and_mid_drain_cancel_terminate_cleanly(self):
        # (a) In-flight EOS (<|im_end|>) during drain -> single pass, finish="stop", STOP sent once
        short_thought = "Short reasoning text"  # 20 bytes
        short_answer = "4"
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, short_thought, short_answer),
                                          in_flight_k=15)
            events = list(svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 20}, threading.Event()))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(reasoning, short_thought)
            self.assertEqual(content, short_answer)
            self.assertEqual(len(eng.passes), 1)
            self.assertEqual(eng.passes[0]["stop_count"], 1)

        # (b) In-flight user stop string during drain -> single pass, finish="stop", STOP sent once
        stop_answer = "OK STOP_HERE extra trailing text"
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, short_thought, stop_answer), in_flight_k=25)
            events = list(svc.run(self.prompt, True, [], 400,
                                  {"reasoning_budget_tokens": 20, "stop": ["STOP_HERE"]}, threading.Event()))
            _, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(done["stop_sequence"], "STOP_HERE")
            self.assertEqual(content, "OK ")
            self.assertEqual(len(eng.passes), 1)
            self.assertEqual(eng.passes[0]["stop_count"], 1)

        # (c) Mid-drain client cancel.set() -> single pass, finish="cancel", STOP sent once (no duplicate STOP)
        long_thought = "Keep thinking step by step for a while longer. " * 5
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, long_thought, "Unused"), in_flight_k=12)
            cancel = threading.Event()
            events = []
            seen_chars = 0
            for item in svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 20}, cancel):
                events.append(item)
                if item[0] == "event" and item[1].kind == "reasoning":
                    seen_chars += len(item[1].text or "")
                    # Cancel mid-drain (after budget=20 + 3 in-flight chars, before all 12 arrive)
                    if seen_chars >= 23:
                        cancel.set()
            _, _, done = _collect_text(events)
            self.assertEqual(done["finish"], "cancel")
            self.assertEqual(len(eng.passes), 1)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertIsNone(getattr(cancel, "_strata_send_clean_stop", None))

    def test_batch_engine_unaffected_by_clean_stop_drain(self):
        # On a --batch engine (batch=2), clean_stop_ok is False -> uses immediate break even when env var is 1.
        thought = "Let me carefully analyze every step of two plus two. " * 6
        answer = "The answer is 4."

        class BatchRecordingEngine:
            def __init__(self, tok, stream_fn):
                self.tok = tok
                self._stream_fn = stream_fn
                self.batch = 2
                self.can_stop = True
                self.can_hold = False
                self.can_hold_batch = False
                self.max_context = 100000
                self.info = {}
                self.last = None
                self.passes = []
                self.stop_hook_called = False

            def alive(self):
                return True

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                ids = list(ids)
                self.passes.append(ids)
                def _hook():
                    self.stop_hook_called = True
                cancel._strata_send_clean_stop = _hook
                try:
                    for t in self._stream_fn(ids, len(self.passes) - 1)[:max_new]:
                        yield t
                finally:
                    cancel._strata_send_clean_stop = None
                    self.last = {"finish": "stop", "reused": 0, "prompt_read": len(ids), "generated": 0}

        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            eng = BatchRecordingEngine(self.tok, _deterministic_model(self.tok, thought, answer))
            svc = Service(eng, self.tok, None)
            svc.answer_room = False
            events = list(svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 20}, threading.Event()))
            reasoning, content, done = _collect_text(events)
            self.assertFalse(eng.stop_hook_called)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(content, answer)
            self.assertEqual(reasoning, thought[:20] + REASONING_WRAP_UP.split("</think>")[0])
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[1], self.prompt + self.tok.encode(thought[:20]) + self.wrap_ids)

    def test_clean_stop_drain_from_batched_yields_disables_batching_and_preserves_all_tokens(self):
        # Simulate _strata_yield_batches=True (as set by fast SSE streaming): Pass 0 yields a tuple burst
        # crossing budget=20; Clean-Stop Drain must flip _strata_yield_batches=False, finish the burst,
        # drain all remaining in-flight tokens 1-by-1, and achieve 100% prefix reuse in Pass 1.
        thought = "Let me carefully analyze every step of two plus two. " * 6
        answer = "The answer is 4."
        with mock.patch.dict(os.environ, {"STRATA_CLEAN_STOP_DRAIN": "1"}):
            svc, eng = self._make_service(_deterministic_model(self.tok, thought, answer), in_flight_k=5)
            cancel = threading.Event()
            cancel._strata_yield_batches = True
            orig_gen = eng.generate
            saw_batch_flipped_false = []

            def spy_gen(*args, **kwargs):
                for item in orig_gen(*args, **kwargs):
                    saw_batch_flipped_false.append(getattr(cancel, "_strata_yield_batches", False))
                    yield item

            eng.generate = spy_gen
            events = list(svc.run(self.prompt, True, [], 400, {"reasoning_budget_tokens": 20}, cancel))
            reasoning, content, done = _collect_text(events)
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(content, answer)
            self.assertIn(False, saw_batch_flipped_false)
            self.assertEqual(len(eng.passes), 2)
            self.assertEqual(eng.passes[0]["stop_count"], 1)
            self.assertEqual(eng.passes[1]["reused"], len(self.prompt) + len(eng.passes[0]["emitted"]) - 1)
            self.assertEqual(eng.passes[1]["prompt_read"], 1 + len(self.wrap_ids))
            self.assertEqual(reasoning, thought[:len(eng.passes[0]["emitted"])] + REASONING_WRAP_UP.split("</think>")[0])


if __name__ == "__main__":
    unittest.main()
