"""Zero-GPU contract tests for token-ID OutputParser and full-phase UnifiedLoopGuard:
  1. Token-ID aware OutputParser (literal `</think>` immunity + unconditional special close + plain-text fallback).
  2. Stray `<tool_call>` opener recovery when thinking=off.
  3. Full-phase `UnifiedLoopGuard` (L1/L2/L3/L4, fast_path_ok/feed_plain_batch coverage, phase-stratified thresholds).
  4. Zero-false-positive (`FP == 0%`) 6-category realistic high-repetition stress suite + micro-controls.
  5. Default upgrades (`reasoning_loop_recovery="wrap"`, `reasoning_close_retry=True`), opt-out, `pen_from`, and telemetry.

    python3 -m unittest terminal/serve/test_unified_loop_and_parser.py -v
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path

TERMINAL_DIR = Path(__file__).resolve().parent.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve.frontend import (
    Hy4OutputParser,
    InklingOutputParser,
    JsonOutputParser,
    MistralOutputParser,
    MuseGlimmerOutputParser,
    OutputParser,
)
from serve.server import (
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    model_settings,
)
from serve.server_parts.loop_guard import (
    CHECK_STRIDE,
    CONTENT_CYCLE_MIN_CYCLES,
    CONTENT_CYCLE_MIN_SPAN,
    REASONING_CYCLE_MIN_CYCLES,
    REASONING_CYCLE_MIN_SPAN,
    LoopHit,
    UnifiedLoopGuard,
    format_loop_hit_log,
    resolve_think_end_id,
)


class _SpecialThinkTokenizer(ByteTokenizer):
    """ByteTokenizer with single special `<think>` and `</think>` token IDs (like real Qwen packs)."""

    SPECIALS = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
    ]


class _VocabTok:
    """Minimal deterministic tokenizer mapping token IDs -> string pieces."""

    def __init__(self, pieces: list[str]):
        self.pieces = list(pieces)

    def decode(self, ids) -> str:
        return "".join(self.pieces[i % len(self.pieces)] for i in ids)

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        return [ord(c) for c in text]


class _WordTokenizer:
    """Lightweight word/line tokenizer for realistic multi-category FP==0% stress specimens."""

    def __init__(self):
        self._s2i: dict[str, int] = {}
        self._i2s: list[str] = []

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        import re
        out = []
        for piece in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[\u3400-\u9fff\u3040-\u30ff]|\s+|.", text):
            tid = self._s2i.get(piece)
            if tid is None:
                tid = len(self._i2s)
                self._s2i[piece] = tid
                self._i2s.append(piece)
            out.append(tid)
        return out

    def decode(self, ids) -> str:
        return "".join(self._i2s[i] for i in ids)


class _RawTokenEngine:
    """Mock engine yielding exact pre-built token-ID sequences across passes."""

    def __init__(self, tok, passes: list[list[int]]):
        self.tok = tok
        self._passes = [list(p) for p in passes]
        self.prompts: list[list[int]] = []
        self.pen_from_orig_lens: list[int | None] = []
        self.max_context = 32768
        self.eos_ids = frozenset(tok.encode("<|im_end|>", parse_special=True))
        self.last = None
        self.info = {"engine": "0.1.66"}

    def alive(self) -> bool:
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        idx = len(self.prompts)
        self.prompts.append(list(ids))
        self.pen_from_orig_lens.append(getattr(cancel, "_strata_pen_from_orig_len", None))
        seq = self._passes[idx] if idx < len(self._passes) else self._passes[-1]
        emitted = 0
        for tid in seq[:max_new]:
            if cancel.is_set():
                break
            emitted += 1
            yield tid
        self.last = {
            "generated": emitted,
            "prompt": len(ids),
            "prompt_ms": 1.0,
            "decode_ms": 2.0,
            "finish": "stop" if seq and emitted == len(seq) and seq[-1] in self.eos_ids else "length",
            "reused": 0,
            "prompt_read": len(ids),
        }


def _collect_events(evs):
    reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
    content = "".join(e.text for e in evs if e.kind == "content")
    calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
    return reasoning, content, calls


# ------------------------------------------------------------------ 1. Token-ID OutputParser
class TokenIdOutputParserTests(unittest.TestCase):
    THINK_END_ID = 99999

    def test_literal_think_end_ordinary_tokens_stay_in_reasoning_single_and_split(self):
        """Literal `</think>` spelled by ordinary token IDs never closes reasoning; genuine think_end_id does."""
        cases = [
            # Single-piece ordinary token spelling literal `</think>`
            [
                (10, "The closing tag is "),
                (11, "</think>"),
                (12, " and must not split reasoning.\n"),
                (self.THINK_END_ID, "</think>"),
                (13, "Compact final answer."),
            ],
            # Split ordinary tokens `</` + `think` + `>` + bare line
            [
                (10, "Check tag:\n"),
                (20, "</"),
                (21, "think"),
                (22, ">"),
                (23, "\nStill thinking here."),
                (self.THINK_END_ID, "</think>"),
                (24, "42"),
            ],
            # Unclosed code fence + unclosed backtick inside reasoning + genuine think_end_id
            [
                (10, "Draft:\n```python\ndef f():\n    return '</think>'\n"),
                (11, "also `unclosed backtick"),
                (self.THINK_END_ID, "</think>"),
                (12, "Final clean answer."),
            ],
            # Compact Qwen4 answer glued directly to closing quote after genuine think_end_id
            [
                (10, 'I will quote "</think>" and answer "yes"'),
                (self.THINK_END_ID, "</think>"),
                (11, '"yes"'),
            ],
        ]
        expected = [
            ("The closing tag is </think> and must not split reasoning.\n", "Compact final answer."),
            ("Check tag:\n</think>\nStill thinking here.", "42"),
            ("Draft:\n```python\ndef f():\n    return '</think>'\nalso `unclosed backtick", "Final clean answer."),
            ('I will quote "</think>" and answer "yes"', '"yes"'),
        ]
        for compact in (False, True):
            for seq, (want_r, want_c) in zip(cases, expected):
                with self.subTest(compact=compact, want_c=want_c):
                    p = OutputParser(thinking=True, compact_think=compact, think_end_id=self.THINK_END_ID)
                    evs = []
                    for tid, piece in seq:
                        evs += p.feed(piece, token_id=tid)
                    evs += p.finish("stop")
                    r, c, _ = _collect_events(evs)
                    self.assertEqual(r, want_r)
                    self.assertEqual(c, want_c)
                    self.assertNotIn("</think>", c)

    def test_unclosed_fence_in_reasoning_still_allows_tool_call_after_genuine_think_end_id(self):
        tools = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
        p = OutputParser(thinking=True, tools=tools, recover=True, think_end_id=self.THINK_END_ID)
        evs = []
        evs += p.feed("Scratch:\n```sh\necho </think>\n", token_id=10)
        evs += p.feed("</think>", token_id=self.THINK_END_ID)
        evs += p.feed("<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>", token_id=11)
        evs += p.finish("stop")
        r, c, calls = _collect_events(evs)
        self.assertEqual(r, "Scratch:\n```sh\necho </think>\n")
        self.assertEqual(c, "")
        self.assertEqual(calls, [("bash", {"command": "ls"})])

    def test_plain_text_fallback_protects_backticks_quotes_and_unclosed_fences(self):
        cases = [
            ("Use `</think>` in prose.\n</think>\nFinal.", "Use `</think>` in prose.\n", "Final."),
            ('Return "</think>" here.\n</think>\nFinal.', 'Return "</think>" here.\n', "Final."),
            ("Return '</think>' here.\n</think>\nFinal.", "Return '</think>' here.\n", "Final."),
            ("Example:\n```xml\n</think>\n```\nDone.\n</think>\nFinal.", "Example:\n```xml\n</think>\n```\nDone.\n", "Final."),
            ("Simple plan.\n</think>\nFinal.", "Simple plan.\n", "Final."),
        ]
        for raw, want_r, want_c in cases:
            for step in (1, 3, 7, 10000):
                with self.subTest(raw=raw[:28], step=step):
                    p = OutputParser(thinking=True)  # think_end_id=None, token_id=None
                    evs = []
                    for i in range(0, len(raw), step):
                        evs += p.feed(raw[i:i + step])
                    evs += p.finish("stop")
                    r, c, _ = _collect_events(evs)
                    self.assertEqual((r, c), (want_r, want_c))

    def test_all_parser_subclasses_accept_think_end_id_and_token_id(self):
        for cls in (
            OutputParser,
            JsonOutputParser,
            InklingOutputParser,
            Hy4OutputParser,
            MistralOutputParser,
            MuseGlimmerOutputParser,
        ):
            with self.subTest(cls=cls.__name__):
                p = cls(thinking=True, think_end_id=777)
                evs = p.feed("hello", token_id=1) + p.finish("stop")
                self.assertIsInstance(evs, list)

        # MistralOutputParser also honors token_id for [/THINK]
        mp = MistralOutputParser(thinking=True, think_end_id=888)
        evs = []
        evs += mp.feed("[THINK]", token_id=887)
        evs += mp.feed("literal [/THINK] stays thinking", token_id=10)
        evs += mp.feed("[/THINK]", token_id=888)
        evs += mp.feed("Final Mistral answer.", token_id=11)
        evs += mp.finish("stop")
        r, c, _ = _collect_events(evs)
        self.assertEqual(r, "literal [/THINK] stays thinking")
        self.assertEqual(c, "Final Mistral answer.")

    def test_finish_does_not_leak_literal_think_end_inside_rcall_or_held_buf(self):
        """P0-3: finish('length') in token-ID mode never closes reasoning on literal `</think>` inside rcall or buf."""
        tools = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
        # (a) Unclosed rcall containing ordinary-token `</think>` followed by finish("length")
        p = OutputParser(thinking=True, tools=tools, recover=True, think_end_id=self.THINK_END_ID)
        evs = []
        evs += p.feed("Draft:\n<tool_call>\n<function=bash>\n<parameter=command>\necho </think>\n", token_id=10)
        evs += p.finish("length")
        r, c, calls = _collect_events(evs)
        self.assertIn("</think>", r)
        self.assertEqual(c, "")
        self.assertEqual(calls, [])

        # (b) Ordinary-token literal `</think>` sitting alone in parser.buf at finish("stop")
        p2 = OutputParser(thinking=True, think_end_id=self.THINK_END_ID)
        p2.buf = "</think>"
        evs2 = p2.finish("stop")
        r2, c2, _ = _collect_events(evs2)
        self.assertEqual(r2, "</think>")
        self.assertEqual(c2, "")
        self.assertEqual(p2.state, "reasoning")

        # (c) MistralOutputParser finish() in token-ID mode keeps literal `[/THINK]` in reasoning
        mp = MistralOutputParser(thinking=True, think_end_id=888)
        evs3 = mp.feed("[THINK]", token_id=887) + mp.feed("literal [/THINK] tail", token_id=10) + mp.finish("length")
        r3, c3, _ = _collect_events(evs3)
        self.assertIn("[/THINK]", r3)
        self.assertEqual(c3, "")

    def test_service_wires_think_end_id_automatically_and_blocks_literal_split_leak(self):
        tok = _SpecialThinkTokenizer()
        think_end_id = tok.encode("</think>", parse_special=True)[0]
        eos_id = tok.encode("<|im_end|>", parse_special=True)[0]
        self.assertEqual(resolve_think_end_id(tok, "</think>"), think_end_id)

        # Reasoning contains byte-spelled literal `</think>` (ordinary tokens != think_end_id),
        # followed by genuine special `think_end_id`, followed by answer.
        literal_bytes = [ord(c) for c in "Check literal </think> inside thought."]
        answer_bytes = [ord(c) for c in "Exact final answer."]
        seq = literal_bytes + [think_end_id] + answer_bytes + [eos_id]

        eng = _RawTokenEngine(tok, [seq])
        svc = Service(eng, tok, None)
        svc.answer_room = False
        prompt = tok.encode("<|im_start|>user\nTest<|im_end|>\n<|im_start|>assistant\n<think>", parse_special=True)
        out = [ev for kind, ev in svc.run(prompt, True, [], 256, {}, threading.Event()) if kind == "event"]
        r, c, _ = _collect_events(out)
        self.assertEqual(r, "Check literal </think> inside thought.")
        self.assertEqual(c, "Exact final answer.")
        self.assertEqual(len(eng.prompts), 1)


# ------------------------------------------------------------------ 2. Stray Opener (thinking=off)
class StrayOpenerThinkingOffIntegration(unittest.TestCase):
    def test_isolated_tool_call_prose_recovery_with_thinking_off(self):
        tools = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
        raw = (
            "<tool_call>Let me inspect the repository first.</think>"
            "<tool_call>\n<function=bash>\n<parameter=command>\ngit status\n</parameter>\n</function>\n</tool_call>"
        )
        p = OutputParser(thinking=False, tools=tools, recover=True)
        evs = p.feed(raw) + p.finish("stop")
        r, c, calls = _collect_events(evs)
        self.assertEqual(p.stray_open, 1)
        self.assertEqual(r, "Let me inspect the repository first.")
        self.assertEqual(c, "")
        self.assertEqual(calls, [("bash", {"command": "git status"})])

        # Also verify Service.totals["stray_call_openers"] increments
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, raw, max_context=8192), tok, None)
        svc.answer_room = False
        prompt = tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>", parse_special=True)
        list(svc.run(prompt, False, tools, 512, {}, threading.Event()))
        self.assertEqual(svc.totals.get("stray_call_openers"), 1)

    def test_malformed_tool_opener_stays_on_call_path_while_stray_prose_still_recovers(self):
        """P0-4: `<tool_call>bash>\\n` stays content/call so L3 catches malformed tag storms; real stray prose recovers."""
        tools = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}},
                 {"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}]
        # Malformed tool opener `<tool_call>bash>\n` -> NOT stray prose (`stray_open == 0`)
        for split in (1, 3, 1000):
            with self.subTest(case="malformed_bash", split=split):
                raw = "<tool_call>bash>\n</reasoning>\n</think>\n"
                p = OutputParser(thinking=False, tools=tools, recover=True)
                evs = []
                for i in range(0, len(raw), split):
                    evs += p.feed(raw[i:i + split])
                evs += p.finish("stop")
                r, c, _ = _collect_events(evs)
                self.assertEqual(p.stray_open, 0)
                self.assertEqual(r, "")
                self.assertIn("<tool_call>bash>", c)

        # Real stray prose specimens MUST still recover (`stray_open == 1`)
        for specimen in (
            "<tool_call>s>read the file. Let me check.</think>Final.",
            "<tool_call>read the file>\n\n<tool_call>\n<function=read>\n<parameter=path>\n/x\n</parameter>\n</function>\n</tool_call>",
        ):
            with self.subTest(case=specimen[:24]):
                p = OutputParser(thinking=False, tools=tools, recover=True)
                evs = p.feed(specimen) + p.finish("stop")
                self.assertEqual(p.stray_open, 1)
                self.assertTrue(any(e.kind == "reasoning" for e in evs))

        # CJK stray prose without spaces decides immediately on the first CJK char (never stalls waiting 40 chars)
        p_cjk = OutputParser(thinking=False, tools=tools, recover=True)
        evs_open = p_cjk.feed("<tool_call>")
        self.assertEqual(evs_open, [])
        evs_first = p_cjk.feed("让")
        self.assertEqual(p_cjk.stray_open, 1)
        self.assertEqual([(e.kind, e.text) for e in evs_first], [("reasoning", "让")])
        evs_rest = p_cjk.feed("我先思考一下二加二等于四。</think>4") + p_cjk.finish("stop")
        r_cjk, c_cjk, _ = _collect_events(evs_first + evs_rest)
        self.assertEqual(r_cjk, "让我先思考一下二加二等于四。")
        self.assertEqual(c_cjk, "4")


# ------------------------------------------------------------------ 3. UnifiedLoopGuard (L1/L2/L3/L4)
class UnifiedLoopGuardSignalTests(unittest.TestCase):
    def test_l1_single_token_run_in_reasoning_and_content(self):
        tok = _VocabTok(["!"])
        for phase in ("reasoning", "content"):
            with self.subTest(phase=phase):
                g = UnifiedLoopGuard(tok)
                hit = None
                for _ in range(256):
                    hit = g.feed(0, "!", state=phase)
                    if hit is not None:
                        break
                self.assertIsNotNone(hit)
                self.assertEqual((hit.level, hit.kind, hit.phase, hit.period, hit.span), ("L1", "single_token_run", phase, 1, 256))
                self.assertEqual(g.telemetry["hits_by_level"]["L1"], 1)
                self.assertEqual(g.telemetry["hits_by_phase"][phase], 1)

    def test_l2_phase_stratified_thresholds_reasoning_vs_content(self):
        # Period p=64: 3 cycles (192 tokens) triggers early wrap in reasoning, but NOT premature abort in content;
        # 4 cycles (256 tokens >= max(192, 4*64)) triggers conservative L2 abort in content.
        pieces = [f"tokenWord{i} " for i in range(64)]
        tok = _VocabTok(pieces)
        unit_ids = list(range(64))

        # Reasoning: 3 cycles = 192 tokens -> hit!
        g_r = UnifiedLoopGuard(tok)
        hit_r = None
        for tid in unit_ids * REASONING_CYCLE_MIN_CYCLES:
            hit_r = g_r.feed(tid, pieces[tid], state="reasoning")
            if hit_r is not None:
                break
        self.assertIsNotNone(hit_r)
        self.assertEqual((hit_r.level, hit_r.kind, hit_r.phase, hit_r.period), ("L2", "exact_token_cycle", "reasoning", 64))

        # Content: 3 cycles = 192 tokens -> NO hit (conservative!)
        g_c = UnifiedLoopGuard(tok)
        for tid in unit_ids * 3:
            self.assertIsNone(g_c.feed(tid, pieces[tid], state="content"))

        # Content: 4th cycle (total 256 tokens) -> hit!
        hit_c = None
        for tid in unit_ids:
            hit_c = g_c.feed(tid, pieces[tid], state="content")
            if hit_c is not None:
                break
        self.assertIsNotNone(hit_c)
        self.assertEqual((hit_c.level, hit_c.kind, hit_c.phase, hit_c.period), ("L2", "exact_token_cycle", "content", 64))
        self.assertGreaterEqual(hit_c.span, max(CONTENT_CYCLE_MIN_SPAN, CONTENT_CYCLE_MIN_CYCLES * 64))

    def test_l2_catches_pure_text_and_code_content_loops_via_feed_plain_batch_no_fast_path_blindspot(self):
        """Eliminates fast_path_ok() blind spot: pure text/code with NO `<` or `[|` caught in feed_plain_batch!"""
        tok = _WordTokenizer()
        for label, unit in (
            ("plain_english", "The calculation confirms that we should recompute the exact value now. "),
            ("plain_code", "def compute_result(value):\n    return value * 2 + 1\n"),
            ("plain_cjk", "我们需要再次核实这个最终答案是否完全符合要求。"),
        ):
            with self.subTest(label=label):
                self.assertNotIn("<", unit)
                self.assertNotIn("[|", unit)
                ids = tok.encode(unit)
                self.assertGreaterEqual(len(ids), 2)
                g = UnifiedLoopGuard(tok)
                self.assertTrue(g.fast_path_ok())
                # Feed in plain SSE batches (simulating fast_path_ok() batching!)
                repeated_ids = ids * max(8, (CONTENT_CYCLE_MIN_SPAN // len(ids)) + 5)
                hit = None
                for off in range(0, len(repeated_ids), 24):
                    chunk = repeated_ids[off:off + 24]
                    hit = g.feed_plain_batch(chunk, tok.decode(chunk), state="content")
                    if hit is not None:
                        break
                self.assertIsNotNone(hit, f"plain batch loop missed for {label}")
                self.assertEqual(hit.level, "L2")
                self.assertEqual(hit.kind, "exact_token_cycle")
                self.assertEqual(hit.phase, "content")
                self.assertEqual(hit.period, len(ids))
                log_line = format_loop_hit_log(hit, len(repeated_ids), action="abort")
                self.assertIn(f"level=L2 kind=exact_token_cycle phase=content period={len(ids)}", log_line)

    def test_l3_structural_tag_storms_orphan_and_nested_malformed(self):
        tok = ByteTokenizer()
        # (a) >= 8 consecutive orphan structural tags
        g1 = UnifiedLoopGuard(tok)
        hit1 = None
        for piece in ["</think>"] * 8:
            for b in piece.encode():
                hit1 = g1.feed(b, chr(b), state="content")
                if hit1 is not None:
                    break
            if hit1 is not None:
                break
        self.assertIsNotNone(hit1)
        self.assertEqual((hit1.level, hit1.kind, hit1.phase, hit1.period), ("L3", "structural_tag_storm", "content", 0))

        # (b) malformed tool call with >= 4 nested </think> and >= 4 nested <tool_call>
        g2 = UnifiedLoopGuard(tok)
        hit2 = None
        payload = "<tool_call>bash>" + ("</think> retry <tool_call> " * 5)
        for i, ch in enumerate(payload):
            hit2 = g2.feed(ord(ch), ch, state="call", malformed_tool=(i == 0))
            if hit2 is not None:
                break
        self.assertIsNotNone(hit2)
        self.assertEqual((hit2.level, hit2.kind, hit2.phase, hit2.period), ("L3", "structural_tag_storm", "call", 0))

    def test_l4_reasoning_prose_loop_hesitation_and_passages(self):
        tok = ByteTokenizer()
        g = UnifiedLoopGuard(tok)
        hesitation = "Wait.\nLet me check.\n" * 12
        hit, cov, hes = g.check_reasoning_prose(hesitation, wrap_mode=True)
        self.assertIsNotNone(hit)
        self.assertEqual((hit.level, hit.kind, hit.phase, hit.period), ("L4", "reasoning_prose_loop", "reasoning", 0))
        self.assertGreaterEqual(hes, 0.65)
        self.assertEqual(g.telemetry["hits_by_level"]["L4"], 1)
        self.assertEqual(g.telemetry["hits_by_phase"]["reasoning"], 1)
        self.assertIn("level=L4 kind=reasoning_prose_loop phase=reasoning period=0", format_loop_hit_log(hit, 256, action="wrap"))


# ------------------------------------------------------------------ 4. Zero-False-Positive Stress Suite (FP == 0%)
class ZeroFalsePositiveStressSuite(unittest.TestCase):
    """Hard FP == 0% contract across micro-controls AND all 6 realistic high-repetition categories."""

    def _assert_zero_fp(self, text: str, *, phases=("content", "call")):
        tok = _WordTokenizer()
        ids = tok.encode(text)
        self.assertGreaterEqual(len(ids), 180, "specimen must be large enough to stress ring window")
        for phase in phases:
            # Per-token mode
            g1 = UnifiedLoopGuard(tok, check_stride=CHECK_STRIDE)
            for tid in ids:
                hit = g1.feed(tid, tok.decode([tid]), state=phase)
                self.assertIsNone(hit, f"FALSE POSITIVE (per-token, phase={phase}): {hit}")
            # Batched fast-path mode (content)
            if phase == "content":
                g2 = UnifiedLoopGuard(tok, check_stride=CHECK_STRIDE)
                for off in range(0, len(ids), 24):
                    chunk = ids[off:off + 24]
                    hit = g2.feed_plain_batch(chunk, tok.decode(chunk), state="content")
                    self.assertIsNone(hit, f"FALSE POSITIVE (plain-batch): {hit}")

    def test_micro_controls_zero_fp(self):
        controls = {
            "numeric_markdown_table": "| 1 | 2 | 3 |\n" * 60,
            "json_numeric_array": "[" + ", ".join(str((i % 9) + 1) for i in range(260)) + "]",
            "json_boolean_array": "[" + ", ".join("true" if i % 2 == 0 else "false" for i in range(240)) + "]",
            "json_null_bool_array": "[" + ", ".join(("true", "false", "null")[i % 3] for i in range(240)) + "]",
            "repeated_dashes_and_braces": ("--- " + "{}" + " [] " + "    \n") * 80,
            "short_two_cycle_prose": ("This paragraph explains the architecture in clear technical detail. " * 2) + "Done.",
            "repeated_assert_prefixes": "\n".join(
                f"self.assertEqual(parse_token_value(input_{i}), expected_output_{i})" for i in range(40)
            ),
        }
        tok = _WordTokenizer()
        for name, text in controls.items():
            with self.subTest(control=name):
                ids = tok.encode(text)
                g = UnifiedLoopGuard(tok)
                for tid in ids:
                    self.assertIsNone(g.feed(tid, tok.decode([tid]), state="content"), f"FP on {name}")
                g_b = UnifiedLoopGuard(tok)
                self.assertIsNone(g_b.feed_plain_batch(ids, text, state="content"), f"batch FP on {name}")

    def test_category_1_sql_migration_25_statements_fp_zero(self):
        stmts = [
            f"ALTER TABLE user_events ADD COLUMN metric_field_{i:02d} BIGINT NOT NULL DEFAULT 0;\n"
            f"CREATE INDEX idx_user_events_metric_{i:02d} ON user_events (tenant_id, metric_field_{i:02d});"
            for i in range(1, 26)
        ]
        self._assert_zero_fp("\n".join(stmts))

    def test_category_2_boilerplate_unit_tests_25_methods_fp_zero(self):
        methods = [
            f"    def test_case_{i:02d}(self):\n"
            f"        raw = 'item_{i:02d}:value_{i * 3}'\n"
            f"        self.assertEqual(parse_record(raw), {{'key': 'item_{i:02d}', 'val': {i * 3}}})\n"
            for i in range(1, 26)
        ]
        self._assert_zero_fp("class TestParserCases(unittest.TestCase):\n" + "\n".join(methods))

    def test_category_3_large_json_array_40_objects_fp_zero(self):
        rows = [
            {
                "id": i,
                "service": f"worker-{i:02d}",
                "region": ("us-east", "eu-west", "ap-northeast")[i % 3],
                "status": "healthy",
                "replicas": 3,
                "enabled": True,
            }
            for i in range(1, 41)
        ]
        self._assert_zero_fp(json.dumps(rows, indent=2))

    def test_category_4_large_enum_40_members_fp_zero(self):
        members = [f"    ERR_CODE_{i:02d} = {1000 + i}  # validation error {i:02d}" for i in range(1, 41)]
        self._assert_zero_fp("class ErrorCode(IntEnum):\n" + "\n".join(members))

    def test_category_5_wide_markdown_table_30x8_fp_zero(self):
        header = "| Service | Region | Tier | Status | SLA | Replicas | Owner | Notes |\n"
        sep = "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        rows = [
            f"| svc-{i:02d} | us-east-1 | prod | healthy | 99.95% | 4 | platform | active release v1.{i} |"
            for i in range(1, 31)
        ]
        self._assert_zero_fp(header + sep + "\n".join(rows))

    def test_category_6_multilingual_parallel_glossary_30_rows_fp_zero(self):
        terms = [
            ("cache", "缓存", "キャッシュ"), ("token", "词元", "トークン"), ("batch", "批处理", "バッチ"),
            ("queue", "队列", "キュー"), ("graph", "计算图", "グラフ"), ("layer", "网络层", "レイヤー"),
            ("state", "状态", "ステート"), ("index", "索引", "インデックス"), ("shard", "分片", "シャード"),
            ("frame", "帧", "フレーム"), ("probe", "探针", "プローブ"), ("guard", "护栏", "ガード"),
            ("trace", "追踪", "トレース"), ("clock", "时钟", "クロック"), ("limit", "上限", "上限値"),
        ]
        header = "| ID | English Term | Chinese Translation | Japanese Translation | Category |\n| --- | --- | --- | --- | --- |\n"
        rows = [
            f"| {i + 1:02d} | {terms[i % len(terms)][0]}_{i + 1} | {terms[i % len(terms)][1]}项{i + 1} | "
            f"{terms[i % len(terms)][2]}項目{i + 1} | inference-runtime |"
            for i in range(30)
        ]
        self._assert_zero_fp(header + "\n".join(rows))

    def test_verbatim_repeated_json_and_markdown_placeholder_rows_fp_zero(self):
        """P0-1: non-numbered verbatim repeated JSON arrays & Markdown placeholder tables have FP == 0% in content & call."""
        repeated_json_content = "[\n" + '  {"ok": true, "value": 0},\n' * 40 + '  {"ok": true, "value": 0}\n]'
        repeated_json_call = "[\n" + '  {"status": "pending", "retries": 0},\n' * 25 + '  {"status": "pending", "retries": 0}\n]'
        repeated_md_table = "| A | B | C |\n| --- | --- | --- |\n" + ("| TBD | TBD | TBD |\n" * 25)

        for name, text, state in (
            ("verbatim_json_content", repeated_json_content, "content"),
            ("verbatim_json_call", repeated_json_call, "call"),
            ("verbatim_md_content", repeated_md_table, "content"),
            ("verbatim_md_call", repeated_md_table, "call"),
        ):
            for tok_name, tok in (("byte", ByteTokenizer()), ("subword", _WordTokenizer())):
                with self.subTest(name=name, tok=tok_name):
                    g = UnifiedLoopGuard(tok)
                    ids = tok.encode(text, parse_special=True)
                    for tid in ids:
                        self.assertIsNone(g.feed(tid, tok.decode([tid]), state=state))
                    g_b = UnifiedLoopGuard(tok)
                    self.assertIsNone(g_b.feed_plain_batch(ids, text, state=state))

        # Meanwhile, genuine verbatim prose/code loops in content MUST still abort!
        prose_loop = "We must repeat this exact sentence forever without making progress. " * 12
        tok = _WordTokenizer()
        g_real = UnifiedLoopGuard(tok)
        hit = g_real.feed_plain_batch(tok.encode(prose_loop), prose_loop, state="content")
        self.assertIsNotNone(hit)
        self.assertEqual((hit.level, hit.kind, hit.phase), ("L2", "exact_token_cycle", "content"))


# ------------------------------------------------------------------ 5. Defaults, Opt-Out, pen_from & Telemetry
class DefaultsPenFromAndTelemetryTests(unittest.TestCase):
    def test_default_policy_upgrades_and_explicit_opt_outs(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, None)
        self.assertEqual(svc.reasoning_loop_recovery, "wrap")
        self.assertIs(svc.reasoning_close_retry, True)

        ms_default = model_settings({})
        self.assertEqual(ms_default["reasoning_loop_recovery"], "wrap")
        self.assertIs(ms_default["reasoning_close_retry"], True)

        # Explicit opt-outs and aliases
        self.assertIs(model_settings({"reasoning_loop_recovery": False})["reasoning_loop_recovery"], False)
        self.assertIs(model_settings({"reasoning_loop_recovery": "off"})["reasoning_loop_recovery"], False)
        self.assertEqual(model_settings({"reasoning_loop_recovery": "abort"})["reasoning_loop_recovery"], "stop")
        self.assertEqual(model_settings({"reasoning_loop_recovery": "stop"})["reasoning_loop_recovery"], "stop")
        self.assertEqual(model_settings({"reasoning_loop_recovery": "recover"})["reasoning_loop_recovery"], "recover")
        self.assertEqual(model_settings({"reasoning_loop_recovery": True})["reasoning_loop_recovery"], "recover")
        self.assertEqual(model_settings({"reasoning_loop_recovery": "wrap"})["reasoning_loop_recovery"], "wrap")
        self.assertIs(model_settings({"reasoning_close_retry": False})["reasoning_close_retry"], False)

        svc.apply_settings(model_settings({"reasoning_loop_recovery": False, "reasoning_close_retry": False}))
        self.assertIs(svc.reasoning_loop_recovery, False)
        self.assertIs(svc.reasoning_close_retry, False)

    def test_wrap_and_close_retry_pass_pen_from_and_increment_telemetry(self):
        tok = ByteTokenizer()
        prompt = tok.encode("<|im_start|>user\nSolve<|im_end|>\n<|im_start|>assistant\n<think>\n", parse_special=True)
        eos = tok.encode("<|im_end|>", parse_special=True)

        # 1) reasoning_loop_recovery="wrap" (default) -> Pass 2 receives orig_len for pen_from + increments wrap telemetry
        unit = "Let me re-verify this exact intermediate derivation step carefully. "
        loop_ids = tok.encode(unit * 10) + eos
        ans_ids = tok.encode("Final wrapped answer.") + eos
        eng1 = _RawTokenEngine(tok, [loop_ids, ans_ids])
        svc1 = Service(eng1, tok, None)
        svc1.answer_room = False
        evs1 = [ev for k, ev in svc1.run(prompt, True, [], 2048, {}, threading.Event()) if k == "event"]
        _, content1, _ = _collect_events(evs1)
        self.assertEqual(content1, "Final wrapped answer.")
        self.assertEqual(len(eng1.prompts), 2)
        self.assertIsNone(eng1.pen_from_orig_lens[0])
        self.assertEqual(eng1.pen_from_orig_lens[1], len(prompt))
        lg1 = svc1.totals["loop_guard"]
        self.assertEqual(lg1["wraps"], 1)
        self.assertGreaterEqual(lg1["hits_by_level"]["L2"], 1)
        self.assertGreaterEqual(lg1["hits_by_phase"]["reasoning"], 1)
        self.assertEqual(svc1.metrics()["totals"]["loop_guard"]["wraps"], 1)
        self.assertIn("strata:loop_guard_wraps_total 1", svc1.prometheus())

        # 2) reasoning_close_retry=True (default) -> Pass 2 receives orig_len for pen_from + increments close_retries
        thought_only = tok.encode("Two plus two equals four.") + eos
        ans2 = tok.encode("4") + eos
        eng2 = _RawTokenEngine(tok, [thought_only, ans2])
        svc2 = Service(eng2, tok, None)
        svc2.answer_room = False
        evs2 = [ev for k, ev in svc2.run(prompt, True, [], 512, {}, threading.Event()) if k == "event"]
        _, content2, _ = _collect_events(evs2)
        self.assertEqual(content2, "4")
        self.assertEqual(len(eng2.prompts), 2)
        self.assertIsNone(eng2.pen_from_orig_lens[0])
        self.assertEqual(eng2.pen_from_orig_lens[1], len(prompt))
        self.assertEqual(svc2.totals["loop_guard"]["close_retries"], 1)
        self.assertIn("strata:loop_guard_close_retries_total 1", svc2.prometheus())

        # 3) Verify StrataEngine.pen_from_key formatting (poly/strata vs split/hy4)
        poly_eng = StrataEngine.__new__(StrataEngine)
        poly_eng.split_engine = False
        poly_eng.hy4_engine = False
        self.assertEqual(poly_eng.pen_from_key(len(prompt), len(eng2.prompts[1])), f" pen_from={len(prompt) - 1}")
        poly_eng.poly_engine = True
        self.assertEqual(poly_eng.pen_from_key(len(prompt), len(eng2.prompts[1])), f" pen_from={len(prompt)}")
        poly_eng.poly_engine = False
        poly_eng.split_engine = True
        self.assertEqual(poly_eng.pen_from_key(len(prompt), len(eng2.prompts[1])), "")
        poly_eng.split_engine = False
        poly_eng.hy4_engine = True
        self.assertEqual(poly_eng.pen_from_key(len(prompt), len(eng2.prompts[1])), "")

    def test_content_l2_abort_updates_service_telemetry_and_metrics(self):
        tok = ByteTokenizer()
        prompt = tok.encode("<|im_start|>user\nGo<|im_end|>\n<|im_start|>assistant\n<think></think>", parse_special=True)
        unit = "This output sentence is stuck repeating verbatim forever. "
        content_loop = tok.encode(unit * 12) + tok.encode("<|im_end|>", parse_special=True)
        eng = _RawTokenEngine(tok, [content_loop])
        svc = Service(eng, tok, None)
        svc.answer_room = False
        out = list(svc.run(prompt, False, [], 2048, {}, threading.Event()))
        done = out[-1][1]
        self.assertEqual(done["finish"], "length")
        self.assertEqual(svc.totals["degenerate_loop_aborts"], 1)
        lg = svc.totals["loop_guard"]
        self.assertEqual(lg["aborts"], 1)
        self.assertEqual(lg["hits_by_level"]["L2"], 1)
        self.assertEqual(lg["hits_by_phase"]["content"], 1)
        self.assertIn("strata:loop_guard_aborts_total 1", svc.prometheus())

    def test_multifamily_wrap_and_close_retry_inkling_muse_hy4(self):
        """P0-2: Inkling, Muse Glimmer, and Hy4 emit native close sequences on wrap and reasoning_close_retry."""
        from serve.frontend import (
            INK_END,
            INK_MSG,
            INK_TEXT_OPEN,
            MUSE_ASSIST_START,
            MUSE_EOM,
            MUSE_EOT,
            MUSE_MESSAGE,
        )

        # 1) Inkling
        class _InkTok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + [
                INK_MSG, "<|content_thinking|>", "<|content_text|>", INK_END, "<|content_model_end_sampling|>",
            ]

        ink_tok = _InkTok()
        ink_eos = ink_tok.encode("<|content_model_end_sampling|>", parse_special=True)
        ink_prompt = ink_tok.encode("<|message_user|><|content_text|>Hi<|end_message|>", parse_special=True)
        ink_loop_thought = ink_tok.encode(
            INK_MSG + "<|content_thinking|>" + ("Let me re-verify this exact intermediate step carefully. " * 8),
            parse_special=True,
        ) + ink_eos
        ink_ans = ink_tok.encode("<|content_text|>Inkling final answer." + INK_END, parse_special=True) + ink_eos

        for mode, pass0 in (("wrap", ink_loop_thought), ("close_retry", ink_tok.encode(INK_MSG + "<|content_thinking|>Short thought.", parse_special=True) + ink_eos)):
            with self.subTest(family="inkling", mode=mode):
                eng = _RawTokenEngine(ink_tok, [pass0, ink_ans])
                svc = Service(eng, ink_tok, None)
                svc.answer_room = False
                svc.call_format = "inkling"
                svc.parser_cls = InklingOutputParser
                svc.stop_ids = set(ink_eos)
                evs = [ev for k, ev in svc.run(ink_prompt, True, [], 2048, {}, threading.Event()) if k == "event"]
                r, c, _ = _collect_events(evs)
                self.assertEqual(c, "Inkling final answer.")
                self.assertNotIn("</think>", r)
                self.assertEqual(len(eng.prompts), 2)
                self.assertIn(INK_END + INK_MSG, ink_tok.decode(eng.prompts[1]))

        # 2) Muse Glimmer
        class _MuseTok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<|start|>", MUSE_MESSAGE, MUSE_EOM, MUSE_EOT, "<|end_of_text|>"]

        muse_tok = _MuseTok()
        muse_eos = muse_tok.encode(MUSE_EOT, parse_special=True)
        muse_prompt = muse_tok.encode(MUSE_ASSIST_START, parse_special=True)
        muse_loop_thought = muse_tok.encode(
            " to=self" + MUSE_MESSAGE + ("Let me re-verify this exact intermediate step carefully. " * 8),
            parse_special=True,
        ) + muse_eos
        muse_short_thought = muse_tok.encode(" to=self" + MUSE_MESSAGE + "Short muse thought.", parse_special=True) + muse_eos
        muse_ans = muse_tok.encode("Muse final answer.", parse_special=True) + muse_eos

        for mode, pass0 in (("wrap", muse_loop_thought), ("close_retry", muse_short_thought)):
            with self.subTest(family="muse_glimmer", mode=mode):
                eng = _RawTokenEngine(muse_tok, [pass0, muse_ans])
                svc = Service(eng, muse_tok, None)
                svc.answer_room = False
                svc.call_format = "muse_glimmer"
                svc.muse_glimmer = True
                svc.parser_cls = MuseGlimmerOutputParser
                svc.stop_ids = set(muse_eos)
                evs = [ev for k, ev in svc.run(muse_prompt, True, [], 2048, {}, threading.Event()) if k == "event"]
                r, c, _ = _collect_events(evs)
                self.assertEqual(c, "Muse final answer.")
                self.assertNotIn("</think>", r)
                self.assertEqual(len(eng.prompts), 2)
                self.assertIn(MUSE_EOM + MUSE_ASSIST_START + " to=user" + MUSE_MESSAGE, muse_tok.decode(eng.prompts[1]))

        # 3) Hy4
        class _Hy4Tok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<think:opensource>", "</think:opensource>", "<｜hy_end:opensource｜>"]

        hy4_tok = _Hy4Tok()
        hy4_eos = hy4_tok.encode("<｜hy_end:opensource｜>", parse_special=True)
        hy4_prompt = hy4_tok.encode("user\n<think:opensource>", parse_special=True)
        hy4_loop_thought = hy4_tok.encode("Let me re-verify this exact intermediate step carefully. " * 8) + hy4_eos
        hy4_short_thought = hy4_tok.encode("Short hy4 thought.") + hy4_eos
        hy4_ans = hy4_tok.encode("Hy4 final answer.") + hy4_eos

        for mode, pass0 in (("wrap", hy4_loop_thought), ("close_retry", hy4_short_thought)):
            with self.subTest(family="hy4", mode=mode):
                eng = _RawTokenEngine(hy4_tok, [pass0, hy4_ans])
                eng.hy4_engine = True
                svc = Service(eng, hy4_tok, None)
                svc.answer_room = False
                svc.hy4 = True
                svc.parser_cls = Hy4OutputParser
                svc.stop_ids = set(hy4_eos)
                evs = [ev for k, ev in svc.run(hy4_prompt, True, [], 2048, {}, threading.Event()) if k == "event"]
                r, c, _ = _collect_events(evs)
                self.assertEqual(c, "Hy4 final answer.")
                self.assertNotIn("</think>", r)
                self.assertEqual(len(eng.prompts), 2)
                self.assertIn("</think:opensource>", hy4_tok.decode(eng.prompts[1]))
                self.assertNotIn("</think>\n", hy4_tok.decode(eng.prompts[1]))

    def test_close_retry_preserves_forced_tool_choice_in_two_passes_zero_leak(self):
        """P1-1: reasoning_close_retry appends `force` once, clears `force`, completes in 2 passes with 0 content leak."""
        tok = _SpecialThinkTokenizer()
        eos = tok.encode("<|im_end|>", parse_special=True)
        prompt = tok.encode("<|im_start|>user\nRun ls<|im_end|>\n<|im_start|>assistant\n<think>\n", parse_special=True)
        tools = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
        force = "<tool_call>\n<function=bash>\n"

        pass0 = tok.encode("Need to run ls.") + eos
        pass1 = tok.encode("<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>") + eos
        eng = _RawTokenEngine(tok, [pass0, pass1])
        svc = Service(eng, tok, None)
        svc.answer_room = False
        evs = [ev for k, ev in svc.run(prompt, True, tools, 512, {}, threading.Event(), force=force) if k == "event"]
        _, content, calls = _collect_events(evs)
        self.assertEqual(len(eng.prompts), 2)
        self.assertEqual(content, "")
        self.assertEqual(calls, [("bash", {"command": "ls"})])
        self.assertTrue(tok.decode(eng.prompts[1]).endswith(force))

    def test_loop_guard_resets_across_phase_transitions_and_single_token_run(self):
        """P1-2 & P1-3: guard resets across reasoning<->content transitions & check_cycles=False suppresses L2 telemetry."""
        tok = _WordTokenizer()
        g = UnifiedLoopGuard(tok, repeat_stop_tokens=8)
        # 6 identical tokens in reasoning + 6 identical tokens in content must NOT carry _run_len across phase boundary
        for _ in range(6):
            self.assertIsNone(g.check_single_token_run(42, state="reasoning"))
        for _ in range(6):
            self.assertIsNone(g.check_single_token_run(42, state="content"))
        self.assertEqual(g.run_len, 6)

        # Transition content -> reasoning (stray_open path) resets _ids cleanly
        g2 = UnifiedLoopGuard(tok)
        self.assertIsNone(g2.feed(10, "foo", state="content"))
        self.assertEqual(len(g2._ids), 1)
        self.assertIsNone(g2.feed(11, "bar", state="reasoning"))
        self.assertEqual(g2._ids, [11])

        # P1-3: feed_plain_batch(..., state="reasoning", check_cycles=False) never increments L2 telemetry, still catches L1
        g3 = UnifiedLoopGuard(tok, repeat_stop_tokens=20)
        unit = "Let me check this step again carefully. "
        ids = tok.encode(unit * 12)
        self.assertIsNone(g3.feed_plain_batch(ids, unit * 12, state="reasoning", check_cycles=False))
        self.assertEqual(g3.telemetry["hits_total"], 0)
        self.assertEqual(g3.telemetry["hits_by_level"]["L2"], 0)
        l1 = g3.feed_plain_batch([77] * 20, "x" * 20, state="reasoning", check_cycles=False)
        self.assertIsNotNone(l1)
        self.assertEqual(l1.level, "L1")

    def test_recover_mode_sets_pen_from_on_continuation_leg(self):
        """P2-2: reasoning_loop_recovery='recover' passes orig_len for pen_from on continuation."""
        from serve.server_parts.base import HIGH_EFFORT
        tok = ByteTokenizer()
        eos = tok.encode("<|im_end|>", parse_special=True)
        prompt = tok.encode(
            "<|im_start|>system\n" + HIGH_EFFORT + "<|im_end|>\n"
            "<|im_start|>user\nSolve<|im_end|>\n<|im_start|>assistant\n<think>\n",
            parse_special=True,
        )
        loop_text = "Need maybe Agent support agent seven b. " * 700
        pass0 = tok.encode(loop_text) + eos
        pass1 = tok.encode("Verified.\n</think>\nRecovered ok.") + eos
        eng = _RawTokenEngine(tok, [pass0, pass1])
        svc = Service(eng, tok, None)
        svc.answer_room = False
        svc.reasoning_loop_recovery = "recover"
        evs = [ev for k, ev in svc.run(prompt, True, [], 40000, {}, threading.Event()) if k == "event"]
        _, content, _ = _collect_events(evs)
        self.assertEqual(content, "Recovered ok.")
        self.assertEqual(len(eng.prompts), 2)
        self.assertIsNone(eng.pen_from_orig_lens[0])
        self.assertIsNotNone(eng.pen_from_orig_lens[1])
        self.assertLess(eng.pen_from_orig_lens[1], len(eng.prompts[1]))

    def test_unclosed_code_fence_in_reasoning_wrap_and_close_retry_plain_and_hy4(self):
        """Unclosed ```python fence in reasoning never swallows synthetic wrap/close_retry bridges (plain & Hy4)."""
        # 1) Plain-text fallback tokenizer (`think_end_id=None`, ByteTokenizer without </think> special)
        tok = ByteTokenizer()
        eos = tok.encode("<|im_end|>", parse_special=True)
        prompt = tok.encode("<|im_start|>user\nCode<|im_end|>\n<|im_start|>assistant\n<think>\n", parse_special=True)
        self.assertIsNone(resolve_think_end_id(tok, "</think>"))

        fence_loop = "```python\n" + ("# checking exact loop iteration state carefully\n" * 10)
        fence_short = "```python\ndef solve():\n    return 42\n"
        for mode, pass0 in (("wrap", tok.encode(fence_loop) + eos), ("close_retry", tok.encode(fence_short) + eos)):
            with self.subTest(family="qwen_plain", mode=mode):
                eng = _RawTokenEngine(tok, [pass0, tok.encode("Clean final answer.") + eos])
                svc = Service(eng, tok, None)
                svc.answer_room = False
                evs = [ev for k, ev in svc.run(prompt, True, [], 2048, {}, threading.Event()) if k == "event"]
                r, c, _ = _collect_events(evs)
                self.assertEqual(len(eng.prompts), 2)
                self.assertEqual(c, "Clean final answer.")
                self.assertNotIn("</think>", r)

        # 2) Hy4 with both dedicated token-ID `</think:opensource>` AND plain-text fallback (`think_end_id=None`)
        class _Hy4SpecialTok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<think:opensource>", "</think:opensource>", "<｜hy_end:opensource｜>"]

        class _Hy4PlainTok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<｜hy_end:opensource｜>"]

        for tok_kind, hy4_tok in (("token_id", _Hy4SpecialTok()), ("plain", _Hy4PlainTok())):
            hy4_eos = hy4_tok.encode("<｜hy_end:opensource｜>", parse_special=True)
            hy4_prompt = hy4_tok.encode("user\n<think:opensource>", parse_special=True)
            for mode, raw0 in (("wrap", fence_loop), ("close_retry", fence_short)):
                with self.subTest(family=f"hy4_{tok_kind}", mode=mode):
                    eng = _RawTokenEngine(hy4_tok, [hy4_tok.encode(raw0) + hy4_eos, hy4_tok.encode("Hy4 fence answer.") + hy4_eos])
                    eng.hy4_engine = True
                    svc = Service(eng, hy4_tok, None)
                    svc.answer_room = False
                    svc.hy4 = True
                    svc.parser_cls = Hy4OutputParser
                    svc.stop_ids = set(hy4_eos)
                    evs = [ev for k, ev in svc.run(hy4_prompt, True, [], 2048, {}, threading.Event()) if k == "event"]
                    r, c, _ = _collect_events(evs)
                    self.assertEqual(len(eng.prompts), 2)
                    self.assertEqual(c, "Hy4 fence answer.")
                    self.assertNotIn("</think>", r)
                    self.assertNotIn("</think:opensource>", r)

    def test_hy4_token_id_closes_after_unclosed_fence_and_ignores_literal_ordinary_tokens(self):
        """Hy4OutputParser token-ID `</think:opensource>` closes unconditionally and resists literal ordinary tokens."""
        HY4_END_ID = 77777
        # 1) Single-piece & split ordinary tokens spelling literal `</think:opensource>` inside unclosed fence stay reasoning
        p = Hy4OutputParser(thinking=True, think_end_id=HY4_END_ID)
        evs = []
        evs += p.feed("Draft:\n```python\n", token_id=10)
        evs += p.feed("tag = '</think:opensource>'\n", token_id=11)
        evs += p.feed("split = '</", token_id=12)
        evs += p.feed("think", token_id=13)
        evs += p.feed(":opensource>'\n", token_id=14)
        evs += p.feed("partial <", token_id=15)
        evs += p.feed("</think:opensource>", token_id=HY4_END_ID)
        evs += p.feed("Hy4 exact final answer.", token_id=16)
        evs += p.finish("stop")
        r, c, _ = _collect_events(evs)
        self.assertIn("tag = '</think:opensource>'", r)
        self.assertIn("split = '</think:opensource>'", r)
        self.assertIn("partial <", r)
        self.assertNotIn("</think>", r)
        self.assertEqual(c, "Hy4 exact final answer.")

        # 2) Truncated inside reasoning with literal `</think:opensource>` -> finish("length") never leaks to content
        p2 = Hy4OutputParser(thinking=True, think_end_id=HY4_END_ID)
        evs2 = p2.feed("Literal </think:opensource> tail", token_id=10) + p2.finish("length")
        r2, c2, _ = _collect_events(evs2)
        self.assertEqual(r2, "Literal </think:opensource> tail")
        self.assertEqual(c2, "")

        # 3) resolve_think_end_id resolves Hy4 `</think:opensource>` when single special token
        class _Hy4Tok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["</think:opensource>"]

        htok = _Hy4Tok()
        want_id = htok.encode("</think:opensource>", parse_special=True)[0]
        self.assertEqual(
            resolve_think_end_id(htok, "</think:opensource>", call_format="function", parser_cls=Hy4OutputParser),
            want_id,
        )


if __name__ == "__main__":
    unittest.main()
