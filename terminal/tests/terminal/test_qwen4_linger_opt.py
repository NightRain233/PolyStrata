"""Focused tests for Qwen4 / Linger server defaults, thinking-budget safety guard,
Apple Silicon <= 24 GiB metal_poly_setup presets, and the portable run-qwen4.sh launcher.

    python -m pytest terminal/tests/terminal/test_qwen4_linger_opt.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import server as S  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    DegenerateLoopGuard,
    MockEngine,
    Service,
    StrataEngine,
    effective_effort_position,
    effort_end_args,
    model_settings,
    resolve_effort_end,
    serve,
)
from tools import metal_poly_setup as P  # noqa: E402
from tools import test_setup_mac as H  # noqa: E402

QWEN4_TPL = TERMINAL / "serve" / "fixtures" / "qwen4_template.jinja"
RUN_QWEN4_SH = TERMINAL / "tools" / "run-qwen4.sh"


class _SysTok:
    def encode(self, text, parse_special=False):
        return [8678] if text == "system" else [1, 2]


class _ThinkingEngine(MockEngine):
    """Produces a long <think> stream on pass 1 and a final answer once the wrap-up closes thinking."""

    THOUGHT = "step-by-step reasoning " * 120
    ANSWER = "Final concise answer."

    def __init__(self, tok):
        super().__init__(tok, "", max_context=32768)
        self.prompts: list[list[int]] = []

    def generate(self, prompt, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(prompt))
        prompt_text = self.tok.decode(prompt)
        if prompt_text.endswith("<think></think>"):
            reply = self.ANSWER
        elif "</think>" in prompt_text.split("<|im_start|>assistant\n")[-1]:
            reply = self.ANSWER
        else:
            reply = self.THOUGHT + "</think>" + self.ANSWER
        ids = self.tok.encode(reply, parse_special=True)
        for t in ids[:max_new]:
            if cancel.is_set():
                break
            yield t


class TestQwen4EffortPositionEnd(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate(QWEN4_TPL)
        self.svc = Service(MockEngine(self.tok, "ok", max_context=32768), self.tok, self.tpl,
                           model_name="qwen4-35b-a3b")

    def test_effective_effort_position_defaults_and_overrides(self):
        # Plain config with no arch and no prefix/conversation cache stays "start"
        self.assertEqual(effective_effort_position({}), "start")
        # Qwen4 (qwen4exp) defaults to "end"
        self.assertEqual(effective_effort_position({"arch": "qwen4exp"}), "end")
        # Shared-prefix or conversation cache defaults to "end"
        self.assertEqual(effective_effort_position({"shared_prefix_mib": 512}), "end")
        self.assertEqual(effective_effort_position({"args": ["--shared-prefix-mib", "512"]}), "end")
        self.assertEqual(effective_effort_position({"args": ["--conversation-cache-mib", "1024"]}), "end")
        self.assertEqual(effective_effort_position({"args": ["--conversation-cache-mib", "auto"]}), "end")
        self.assertEqual(effective_effort_position({"args": ["--conversation-cache-mib", "0"]}), "start")
        # Explicit "start" ALWAYS overrides even on qwen4exp + caching
        self.assertEqual(
            effective_effort_position({
                "arch": "qwen4exp",
                "shared_prefix_mib": 512,
                "args": ["--conversation-cache-mib", "1024"],
                "effort_position": "start",
            }),
            "start",
        )
        with self.assertRaises(ValueError):
            effective_effort_position({"effort_position": "middle"})

    def test_strata_poly_enables_effort_end_without_tail_role_cli_flag(self):
        q4_poly = {
            "exe": "/opt/bin/strata-poly",
            "arch": "qwen4exp",
            "args": ["--model", "qwen4.gguf", "--conversation-cache-mib", "1024"],
        }
        # strata-poly must NEVER receive --tail-role-token (it uses Python turn_at=POS instead)
        self.assertIsNone(effort_end_args(q4_poly, "/opt/bin/strata-poly", _SysTok()))
        with contextlib.redirect_stdout(io.StringIO()):
            enabled, cli = resolve_effort_end(q4_poly, "/opt/bin/strata-poly", _SysTok())
        self.assertTrue(enabled)
        self.assertIsNone(cli)

        # Explicit effort_position="start" disables it cleanly
        explicit_start = {**q4_poly, "effort_position": "start"}
        self.assertEqual(resolve_effort_end(explicit_start, "/opt/bin/strata-poly", _SysTok(), announce=False),
                         (False, None))

        # Strata's own engine with --tail-role-token support still receives the CLI flag
        with tempfile.TemporaryDirectory() as td:
            eng_bin = Path(td) / "strata"
            eng_bin.write_bytes(b"\x7fELF ... --tail-role-token ... --serve ...")
            with contextlib.redirect_stdout(io.StringIO()):
                enabled_s, cli_s = resolve_effort_end({"arch": "qwen4exp"}, str(eng_bin), _SysTok())
            self.assertTrue(enabled_s)
            self.assertEqual(cli_s, ["--tail-role-token", "8678"])

    def test_qwen4_effort_end_keeps_system_and_history_prefix_identical(self):
        self.svc.effort_end = True
        long_sys = "You are Linger local agent. " + ("Policy rule alpha beta gamma. " * 40)
        tools = [{
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }]
        msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "hi"},
        ]

        cases = (
            ("omit", {}),
            ("high", {"reasoning_effort": "high"}),
            ("medium", {"reasoning_effort": "medium"}),
            ("none", {"reasoning_effort": "none"}),
            ("off", {"enable_thinking": False}),
            ("low", {"reasoning_effort": "low"}),
            ("xhigh", {"reasoning_effort": "xhigh"}),
        )
        prompts = {label: self.svc.render_prompt(msgs, tools, kw) for label, kw in cases}

        # Top of prompt NEVER starts with Qwen4's Turn-0 effort header for ANY effort when effort_end=True
        for label, prompt in prompts.items():
            self.assertFalse(
                prompt.startswith("<|im_start|>system\nReasoning effort is set to"),
                f"top effort header leaked for {label}: {prompt[:120]!r}",
            )
            self.assertTrue(prompt.startswith("<|im_start|>system\n# Tools\n"), f"{label}: {prompt[:80]!r}")

        # omit/high/medium are identical and end with Qwen4's native high trailing turn + open <think>
        self.assertEqual(prompts["omit"], prompts["high"])
        self.assertEqual(prompts["omit"], prompts["medium"])
        self.assertTrue(
            prompts["omit"].endswith(
                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>assistant\n<think>"
            ),
            prompts["omit"][-160:],
        )

        # low has NO "Reasoning effort is set to high." anywhere and uses exact Qwen4 native sentence (no Qwen3.8 text)
        self.assertNotIn("Reasoning effort is set to high.", prompts["low"])
        self.assertNotIn("Keep your thinking brief", prompts["low"])
        self.assertTrue(
            prompts["low"].endswith(
                "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>assistant\n<think>"
            ),
            prompts["low"][-160:],
        )

        # xhigh has NO "Reasoning effort is set to high." anywhere and uses exact Qwen4 native sentence
        self.assertNotIn("Reasoning effort is set to high.", prompts["xhigh"])
        self.assertNotIn("Please think carefully", prompts["xhigh"])
        self.assertTrue(
            prompts["xhigh"].endswith(
                "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n<|im_start|>assistant\n<think>"
            ),
            prompts["xhigh"][-160:],
        )

        # none/off have NO "Reasoning effort is set to" anywhere and end with closed <think></think>
        self.assertEqual(prompts["none"], prompts["off"])
        self.assertNotIn("Reasoning effort is set to", prompts["none"])
        self.assertTrue(prompts["none"].endswith("<|im_start|>assistant\n<think></think>"))

        # Token-for-token KV prefix alignment across ALL efforts (system turn, turn_key, and _head_prefix_ids)
        encoded = {label: self.svc.encode_prompt(msgs, tools, kw) for label, kw in cases}
        ids_omit = encoded["omit"]
        sys_end = self.svc._system_turn_end(ids_omit)
        self.assertIsNotNone(sys_end)
        self.assertGreater(sys_end, 256)

        eng = StrataEngine("strata-poly", [], lazy=True)
        eng.turn_ids = self.svc.turn_ids
        eng.effort_tail_ids = self.svc.engine.effort_tail_ids
        self.assertTrue(eng.effort_tail_ids)
        at_omit = int(eng.turn_key(ids_omit).split("=")[1])

        h_omit = self.svc._head_prefix_ids(msgs[:1], tools, {})
        self.assertEqual(h_omit, ids_omit[:len(h_omit)])
        self.assertEqual(len(h_omit), sys_end)

        marker_msgs = [{"role": "system", "content": long_sys[:80] + Service.PREFIX_END + long_sys[80:]}]
        hm_omit = self.svc._head_prefix_ids(marker_msgs, tools, {})
        self.assertEqual(hm_omit, ids_omit[:len(hm_omit)])
        self.assertLess(len(hm_omit), sys_end)

        for label, kw in cases:
            ids = encoded[label]
            self.assertEqual(self.svc._system_turn_end(ids), sys_end, label)
            self.assertEqual(ids[:sys_end], ids_omit[:sys_end], f"system prefix diverged for {label}")
            at = int(eng.turn_key(ids).split("=")[1])
            self.assertEqual(at, at_omit, f"turn_key position diverged for {label}")
            self.assertEqual(ids[:at], ids_omit[:at_omit], f"turn_key prefix diverged for {label}")
            self.assertEqual(self.svc._head_prefix_ids(msgs[:1], tools, kw), h_omit, label)
            self.assertEqual(self.svc._head_prefix_ids(marker_msgs, tools, kw), hm_omit, label)

    def test_qwen4_effort_end_toolless_prompts_and_alignment(self):
        self.svc.effort_end = True
        eng = StrataEngine("strata-poly", [], lazy=True)
        eng.turn_ids = self.svc.turn_ids
        eng.effort_tail_ids = self.svc.engine.effort_tail_ids

        effort_cases = (
            ("none", {"reasoning_effort": "none"}, "<|im_start|>assistant\n<think></think>"),
            ("low", {"reasoning_effort": "low"},
             "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>assistant\n<think>"),
            ("high", {"reasoning_effort": "high"},
             "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>assistant\n<think>"),
            ("xhigh", {"reasoning_effort": "xhigh"},
             "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n<|im_start|>assistant\n<think>"),
        )

        # 1) Tool-less system + user
        sys_user = [
            {"role": "system", "content": "Be concise and accurate. " * 15},
            {"role": "user", "content": "What is 2 + 2?"},
        ]
        ref_ids = self.svc.encode_prompt(sys_user, None, {"reasoning_effort": "none"})
        ref_sys_end = self.svc._system_turn_end(ref_ids)
        self.assertIsNotNone(ref_sys_end)
        self.assertTrue(self.tok.decode(ref_ids[ref_sys_end:]).startswith("<|im_start|>user\n"))
        ref_at = int(eng.turn_key(ref_ids).split("=")[1])
        ref_head = self.svc._head_prefix_ids(sys_user[:1], None, {})
        self.assertEqual(ref_head, ref_ids[:ref_sys_end])

        for label, kw, want_tail in effort_cases:
            p = self.svc.render_prompt(sys_user, None, kw)
            self.assertNotIn("<|im_start|>system\n<|im_end|>\n", p, label)
            self.assertTrue(p.startswith("<|im_start|>system\nBe concise and accurate."), label)
            self.assertTrue(p.endswith(want_tail), f"{label}: {p[-120:]!r}")
            ids = self.svc.encode_prompt(sys_user, None, kw)
            self.assertEqual(self.svc._system_turn_end(ids), ref_sys_end, label)
            self.assertEqual(ids[:ref_sys_end], ref_ids[:ref_sys_end], label)
            at = int(eng.turn_key(ids).split("=")[1])
            self.assertEqual(at, ref_at, label)
            self.assertEqual(ids[:at], ref_ids[:ref_at], label)
            self.assertEqual(self.svc._head_prefix_ids(sys_user[:1], None, kw), ref_head, label)

        # 2) Tool-less user-only
        user_only = [{"role": "user", "content": "Just a quick question about prefix caching."}]
        u_ref = self.svc.encode_prompt(user_only, None, {"reasoning_effort": "none"})
        u_at = int(eng.turn_key(u_ref).split("=")[1])
        u_marker = [{"role": "user", "content": "Just a quick " + Service.PREFIX_END + "question about prefix caching."}]
        u_head = self.svc._head_prefix_ids(u_marker, None, {})
        self.assertEqual(u_head, u_ref[:len(u_head)])
        for label, kw, want_tail in effort_cases:
            p = self.svc.render_prompt(user_only, None, kw)
            self.assertNotIn("<|im_start|>system\n<|im_end|>\n", p, label)
            self.assertTrue(p.startswith("<|im_start|>user\nJust a quick"), label)
            self.assertTrue(p.endswith(want_tail), f"{label}: {p[-120:]!r}")
            ids = self.svc.encode_prompt(user_only, None, kw)
            self.assertIsNone(self.svc._system_turn_end(ids), label)
            at = int(eng.turn_key(ids).split("=")[1])
            self.assertEqual(at, u_at, label)
            self.assertEqual(ids[:at], u_ref[:u_at], label)
            self.assertEqual(self.svc._head_prefix_ids(u_marker, None, kw), u_head, label)

        # 3) Tool-less system-only
        sys_only = [{"role": "system", "content": "Only system warmup prompt. " * 20}]
        s_ref = self.svc.encode_prompt(sys_only, None, {"reasoning_effort": "none"})
        s_end = self.svc._system_turn_end(s_ref)
        self.assertIsNotNone(s_end)
        self.assertTrue(self.tok.decode(s_ref[s_end:]).startswith("<|im_start|>assistant\n"))
        s_at = int(eng.turn_key(s_ref).split("=")[1])
        self.assertEqual(s_at, s_end)
        s_head = self.svc._head_prefix_ids(sys_only, None, {})
        self.assertEqual(s_head, s_ref[:s_end])
        for label, kw, want_tail in effort_cases:
            p = self.svc.render_prompt(sys_only, None, kw)
            self.assertNotIn("<|im_start|>system\n<|im_end|>\n", p, label)
            self.assertTrue(p.startswith("<|im_start|>system\nOnly system warmup prompt."), label)
            self.assertTrue(p.endswith(want_tail), f"{label}: {p[-120:]!r}")
            ids = self.svc.encode_prompt(sys_only, None, kw)
            self.assertEqual(self.svc._system_turn_end(ids), s_end, label)
            self.assertEqual(ids[:s_end], s_ref[:s_end], label)
            at = int(eng.turn_key(ids).split("=")[1])
            self.assertEqual(at, s_at, label)
            self.assertEqual(ids[:at], s_ref[:s_at], label)
            self.assertEqual(self.svc._head_prefix_ids(sys_only, None, kw), s_head, label)

    def test_qwen4_effort_end_agp_false_start_mode_and_user_system_literal(self):
        tools = [{
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }]
        msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hello"},
        ]

        # 1) add_generation_prompt=False under effort_end=True returns neutralized history with no tail or gen prompt
        self.svc.effort_end = True
        hist_default = self.svc.render_prompt(msgs, tools, {"add_generation_prompt": False})
        for kw in (
            {"add_generation_prompt": False, "reasoning_effort": "low"},
            {"add_generation_prompt": False, "reasoning_effort": "high"},
            {"add_generation_prompt": False, "reasoning_effort": "xhigh"},
            {"add_generation_prompt": False, "reasoning_effort": "none"},
            {"add_generation_prompt": False, "enable_thinking": False},
        ):
            hist = self.svc.render_prompt(msgs, tools, kw)
            self.assertEqual(hist, hist_default, kw)
            self.assertNotIn("Reasoning effort is set to", hist, kw)
            self.assertNotIn("<|im_start|>assistant", hist, kw)
            self.assertTrue(hist.startswith("<|im_start|>system\n# Tools\n"), kw)
            self.assertTrue(hist.endswith("<|im_start|>user\nhello<|im_end|>\n"), kw)

        # Tool-less add_generation_prompt=False also drops the Turn-0 header cleanly
        hist_notools = self.svc.render_prompt(msgs, None, {"add_generation_prompt": False, "reasoning_effort": "low"})
        self.assertEqual(
            hist_notools,
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n",
        )

        # 2) effort_end=False (effort_position="start") on Qwen4 remains untouched (top header preserved)
        self.svc.effort_end = False
        for kw, want_top in (
            ({}, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"),
            ({"reasoning_effort": "low"}, "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"),
            ({"reasoning_effort": "xhigh"}, "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"),
            ({"reasoning_effort": "none"}, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"),
        ):
            p_start = self.svc.render_prompt(msgs, None, kw)
            self.assertTrue(p_start.startswith(want_top), f"{kw}: {p_start[:100]!r}")

        # 3) A user system message containing "Reasoning effort is set to high." is NOT stripped under effort_end=True
        self.svc.effort_end = True
        literal_msgs = [
            {"role": "system", "content": "Reasoning effort is set to high."},
            {"role": "user", "content": "hi"},
        ]
        p_lit_none = self.svc.render_prompt(literal_msgs, None, {"reasoning_effort": "none"})
        self.assertEqual(
            p_lit_none,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>",
        )
        p_lit_low = self.svc.render_prompt(literal_msgs, None, {"reasoning_effort": "low"})
        self.assertEqual(
            p_lit_low,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
            "<|im_start|>assistant\n<think>",
        )
        p_lit_tools = self.svc.render_prompt(literal_msgs, tools, {"reasoning_effort": "none"})
        self.assertTrue(p_lit_tools.startswith("<|im_start|>system\n# Tools\n"))
        self.assertIn("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n", p_lit_tools)

    def test_qwen4_effort_end_single_jinja_render_via_agp_const_tail(self):
        self.assertTrue(self.tpl._agp_const_tail)
        self.svc.effort_end = True
        tools = [{
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }]
        msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hello"},
        ]
        cases = (
            ("omit", {}),
            ("high", {"reasoning_effort": "high"}),
            ("medium", {"reasoning_effort": "medium"}),
            ("low", {"reasoning_effort": "low"}),
            ("xhigh", {"reasoning_effort": "xhigh"}),
            ("none", {"reasoning_effort": "none"}),
            ("off", {"enable_thinking": False}),
        )

        # Reference outputs from the generic full/mine fallback path
        refs = {}
        with mock.patch.object(self.tpl, "_agp_const_tail", False):
            for label, kw in cases:
                refs[label] = self.svc.render_prompt(msgs, tools, kw)

        # Warm _qwen_const_parts cache once per effort, then verify steady-state render_prompt calls render() once
        for label, kw in cases:
            warm = self.svc.render_prompt(msgs, tools, kw)
            self.assertEqual(warm, refs[label], label)

        orig_render = self.tpl.render
        for label, kw in cases:
            calls = []

            def counted_render(*args, **rkw):
                calls.append((args, rkw))
                return orig_render(*args, **rkw)

            with mock.patch.object(self.tpl, "render", side_effect=counted_render):
                got = self.svc.render_prompt(msgs, tools, kw)
            self.assertEqual(got, refs[label], label)
            self.assertEqual(len(calls), 1, f"{label}: expected 1 template.render call, got {len(calls)}")

    def test_qwen4_system_turn_end_few_shot_assistant_after_effort_like_system_msg(self):
        self.svc.effort_end = True
        tools = [{
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }]
        scenarios = (
            (
                "with_tools",
                tools,
                [
                    {"role": "system", "content": "Reasoning effort is set to low."},
                    {"role": "assistant", "content": "Acknowledged."},
                    {"role": "user", "content": "Hello"},
                ],
                1,
            ),
            (
                "toolless_two_system_msgs",
                None,
                [
                    {"role": "system", "content": "Policy."},
                    {"role": "system", "content": "Reasoning effort is set to low."},
                    {"role": "assistant", "content": "Acknowledged."},
                    {"role": "user", "content": "Hello"},
                ],
                2,
            ),
        )
        for name, sc_tools, msgs, n_sys in scenarios:
            leading_sys = msgs[:n_sys]
            for kw in ({}, {"reasoning_effort": "low"}, {"reasoning_effort": "high"},
                       {"reasoning_effort": "xhigh"}, {"reasoning_effort": "none"}):
                with self.subTest(scenario=name, kw=kw):
                    ids = self.svc.encode_prompt(msgs, sc_tools, kw)
                    sys_end = self.svc._system_turn_end(ids)
                    head_ids = self.svc._head_prefix_ids(leading_sys, sc_tools, kw)
                    self.assertEqual(sys_end, len(head_ids))
                    self.assertEqual(ids[:sys_end], head_ids)
                    self.assertTrue(self.tok.decode(ids[sys_end:]).startswith("<|im_start|>assistant\n"))

    def test_turn_key_preserves_checkpoint_for_system_only_prompt(self):
        self.svc.effort_end = True
        msgs = [{"role": "system", "content": "Only system warmup prompt. " * 20}]
        ids = self.svc.encode_prompt(msgs, None, {"reasoning_effort": "none"})
        eng = StrataEngine("strata-poly", [], lazy=True)
        eng.turn_ids = self.svc.turn_ids
        eng.effort_tail_ids = self.svc.engine.effort_tail_ids
        at = int(eng.turn_key(ids).split("=")[1])
        # Must checkpoint right before <|im_start|>assistant, NOT step back over the user's real system turn
        self.assertTrue(self.tok.decode(ids[at:]).startswith("<|im_start|>assistant\n"))

    def test_non_chatml_templates_ignore_effort_end_even_when_caching_enabled(self):
        # GLM / Gemma configs with --conversation-cache-mib must NEVER get ChatML <|im_start|>system injected
        # or lose their own thinking-off handling.
        with tempfile.TemporaryDirectory() as td:
            glm_tpl = Path(td) / "glm.jinja"
            glm_tpl.write_text(
                "{%- for m in messages -%}<|{{ m.role }}|>\n{{ m.content }}{%- endfor -%}"
                "{%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}",
                encoding="utf-8",
            )
            tok = ByteTokenizer()
            tok.pre = "glm5"
            eng = MockEngine(tok, "ok", max_context=8192)
            svc = Service(eng, tok, ChatTemplate(glm_tpl), model_name="glm-5.3-flash")
            svc.effort_end = True
            self.assertEqual(svc.call_format, "glm")
            self.assertEqual(eng.effort_tail_ids, ())
            p_off = svc.render_prompt([{"role": "user", "content": "hi"}], None, {"reasoning_effort": "none"})
            self.assertTrue(p_off.endswith("<|assistant|><think></think>"), p_off)
            self.assertNotIn("<|im_start|>", p_off)
            p_low = svc.render_prompt([{"role": "user", "content": "hi"}], None, {"reasoning_effort": "low"})
            self.assertTrue(p_low.endswith("<|assistant|><think>"), p_low)
            self.assertNotIn("<|im_start|>", p_low)


class TestReasoningBudgetSafetyGuard(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate(QWEN4_TPL)
        self.engine = _ThinkingEngine(self.tok)
        self.svc = Service(self.engine, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        self.svc.effort_end = True
        self.svc.reasoning_budget_tokens = 32
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_config_budget_caps_omitted_effort_but_respects_none_and_caller_budget(self):
        # 1) Client omits reasoning_effort & budget -> Qwen4 thinks, but config budget caps it at 32 tokens + answers!
        status, body = self._post("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["content"], _ThinkingEngine.ANSWER)
        self.assertTrue(msg["reasoning_content"].startswith(_ThinkingEngine.THOUGHT[:32]))
        self.assertLess(len(msg["reasoning_content"]), len(_ThinkingEngine.THOUGHT))
        self.assertEqual(len(self.engine.prompts), 2)

        # 2) Client explicitly sends reasoning_effort="none" -> skips thinking cleanly (1 engine pass, no reasoning)
        self.engine.prompts.clear()
        status, body = self._post("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["content"], _ThinkingEngine.ANSWER)
        self.assertFalse(msg.get("reasoning_content"))
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertTrue(self.tok.decode(self.engine.prompts[0]).endswith("<|im_start|>assistant\n<think></think>"))

        # 3) Client explicitly overrides with reasoning_budget_tokens=0 (unlimited) -> full thinking runs in 1 pass
        self.engine.prompts.clear()
        status, body = self._post("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": 0,
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["reasoning_content"], _ThinkingEngine.THOUGHT)
        self.assertEqual(len(self.engine.prompts), 1)

        # 4) Client explicitly passes larger caller budget (100) -> caller budget wins over config 32
        self.engine.prompts.clear()
        status, body = self._post("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": 100,
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        self.assertTrue(body["choices"][0]["message"]["reasoning_content"].startswith(_ThinkingEngine.THOUGHT[:100]))
        self.assertEqual(len(self.engine.prompts), 2)

        # 5) Anthropic /v1/messages honors config budget when omitted AND honors thinking.budget_tokens & disabled
        self.engine.prompts.clear()
        status, body = self._post("/v1/messages", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        thinking_text = "".join(b.get("thinking", "") for b in body["content"] if b["type"] == "thinking")
        self.assertTrue(thinking_text.startswith(_ThinkingEngine.THOUGHT[:32]))
        self.assertEqual(len(self.engine.prompts), 2)

        self.engine.prompts.clear()
        status, body = self._post("/v1/messages", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
            "thinking": {"type": "disabled"},
        })
        self.assertEqual(status, 200)
        self.assertFalse([b for b in body["content"] if b["type"] == "thinking"])
        self.assertEqual(len(self.engine.prompts), 1)

        self.engine.prompts.clear()
        status, body = self._post("/v1/messages", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
            "thinking": {"type": "enabled", "budget_tokens": 90},
        })
        self.assertEqual(status, 200)
        thinking_text = "".join(b.get("thinking", "") for b in body["content"] if b["type"] == "thinking")
        self.assertTrue(thinking_text.startswith(_ThinkingEngine.THOUGHT[:90]))
        self.assertEqual(len(self.engine.prompts), 2)

    def test_cli_reasoning_budget_tokens_override_and_validation(self):
        st = model_settings({"reasoning_budget_tokens": 1024})
        self.assertEqual(st["reasoning_budget_tokens"], 1024)
        self.assertTrue(st["reasoning_budget_configured"])
        # CLI override wins over config (including 0 to disable)
        st_zero = model_settings({"reasoning_budget_tokens": 1024}, overrides={"reasoning_budget_tokens": 0})
        self.assertEqual(st_zero["reasoning_budget_tokens"], 0)
        self.assertTrue(st_zero["reasoning_budget_configured"])
        # Negative CLI value is rejected with exit code 2
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            S.main(["--engine", "mock", "--reasoning-budget-tokens", "-5"])
        self.assertEqual(cm.exception.code, 2)

    def test_reasoning_budget_alias_precedence_and_validation(self):
        self.svc.reasoning_budget_tokens = 256
        # Recognized alias when reasoning_budget_tokens is omitted
        self.assertEqual(self.svc.reasoning_budget({"reasoning_budget": 64}), 64)
        # Precedence: reasoning_budget_tokens > reasoning_budget > thinking_token_budget > thinking_budget > thinking_budget_tokens
        self.assertEqual(
            self.svc.reasoning_budget({
                "reasoning_budget_tokens": 100,
                "reasoning_budget": 50,
                "thinking_token_budget": 25,
            }),
            100,
        )
        self.assertEqual(
            self.svc.reasoning_budget({
                "reasoning_budget": 50,
                "thinking_token_budget": 25,
                "thinking_budget": 15,
                "thinking_budget_tokens": 10,
            }),
            50,
        )
        # 0 disables configured default
        self.assertIsNone(self.svc.reasoning_budget({"reasoning_budget": 0}))
        # None falls through to later aliases, then to config default
        self.assertEqual(
            self.svc.reasoning_budget({
                "reasoning_budget_tokens": None,
                "reasoning_budget": None,
                "thinking_token_budget": 40,
            }),
            40,
        )
        self.assertEqual(
            self.svc.reasoning_budget({"reasoning_budget_tokens": None, "reasoning_budget": None}),
            256,
        )
        # Invalid types raise ValueError
        for bad in ("64", True, 12.5, [64], {"tokens": 64}):
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                self.svc.reasoning_budget({"reasoning_budget": bad})

    def test_shared_settings_overridden_by_request_reasoning_budget_and_anthropic_near_limit(self):
        # 1) Shared POST /settings reasoning_budget_tokens=512 is overridden by request "reasoning_budget"
        #    (both positive and 0), while None falls back to 512.
        prev_cfg_budget = self.svc.reasoning_budget_tokens
        prev_shared = dict(self.svc.shared)
        try:
            self.svc.reasoning_budget_tokens = 0
            self.svc.shared = {"reasoning_budget_tokens": 512}

            self.engine.prompts.clear()
            status, body = self._post("/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_budget": 64,
                "max_tokens": 4096,
            })
            self.assertEqual(status, 200)
            rc64 = body["choices"][0]["message"]["reasoning_content"]
            self.assertTrue(rc64.startswith(_ThinkingEngine.THOUGHT[:64]))
            self.assertLess(len(rc64), 200)
            self.assertEqual(len(self.engine.prompts), 2)

            self.engine.prompts.clear()
            status, body = self._post("/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_budget": 0,
                "max_tokens": 4096,
            })
            self.assertEqual(status, 200)
            self.assertEqual(body["choices"][0]["message"]["reasoning_content"], _ThinkingEngine.THOUGHT)
            self.assertEqual(len(self.engine.prompts), 1)

            self.engine.prompts.clear()
            status, body = self._post("/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_budget": None,
                "max_tokens": 4096,
            })
            self.assertEqual(status, 200)
            rc512 = body["choices"][0]["message"]["reasoning_content"]
            self.assertTrue(rc512.startswith(_ThinkingEngine.THOUGHT[:512]))
            self.assertLess(len(rc512), len(_ThinkingEngine.THOUGHT))
            self.assertEqual(len(self.engine.prompts), 2)

            # 2) Anthropic /v1/messages near context limit (>= 85% of 32768):
            #    omitting thinking/budget auto-disables thinking, while "reasoning_budget": 128 counts as asked_thinking.
            self.svc.shared = {}
            big_msg = "x" * 28200
            self.engine.prompts.clear()
            status, body = self._post("/v1/messages", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": big_msg}],
                "max_tokens": 1024,
            })
            self.assertEqual(status, 200)
            self.assertFalse([b for b in body["content"] if b["type"] == "thinking"])
            self.assertEqual(len(self.engine.prompts), 1)

            self.engine.prompts.clear()
            status, body = self._post("/v1/messages", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": big_msg}],
                "reasoning_budget": 128,
                "max_tokens": 1024,
            })
            self.assertEqual(status, 200)
            thinking_text = "".join(b.get("thinking", "") for b in body["content"] if b["type"] == "thinking")
            self.assertTrue(thinking_text.startswith(_ThinkingEngine.THOUGHT[:128]))
            self.assertLess(len(thinking_text), len(_ThinkingEngine.THOUGHT))
            self.assertEqual(len(self.engine.prompts), 2)
        finally:
            self.svc.reasoning_budget_tokens = prev_cfg_budget
            self.svc.shared = prev_shared


class TestLoadSavedPins(unittest.TestCase):
    def _make_mock_engine(self, tok, *, args=None):
        eng = MockEngine(tok, "ok", max_context=8192)
        eng.info = {"pinned_tokens": 0, "pinned_slots": 0}
        eng.loaded: list[tuple[str, str]] = []
        if args is not None:
            eng.args = args

        def _pin_load(name, path):
            eng.loaded.append((name, path))
            return {"tokens": 16, "bytes": 1024}

        eng.pin_load = _pin_load
        return eng

    def test_load_saved_pins_skips_when_cli_pin_dir_present_and_reloads_when_absent(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(QWEN4_TPL)
        with tempfile.TemporaryDirectory() as td:
            pins_dir = Path(td) / "pins"
            pins_dir.mkdir()
            pin_file = pins_dir / "sys.bin"
            pin_file.write_bytes(b"pin-bytes")

            # 1) Exact "--pin-dir" or "--pin-dir=..." in engine.args skips PIN_LOAD even when pinned_slots == 0.
            for cli_args in (
                ["--model", "m.gguf", "--pin-dir", str(pins_dir)],
                ["--model", "m.gguf", f"--pin-dir={pins_dir}"],
            ):
                eng = self._make_mock_engine(tok, args=cli_args)
                svc = Service(eng, tok, tpl, model_name="qwen4-35b-a3b")
                svc.pin_dir = str(pins_dir)
                svc.load_saved_pins()
                self.assertEqual(eng.loaded, [], f"expected skip for engine.args={cli_args!r}")

            # 2) Real StrataEngine stores CLI args in engine.spawn[1]: "--pin-dir" / "--pin-dir=..." also skips.
            for cli_args in (
                ["--model", "m.gguf", "--pin-dir", str(pins_dir)],
                ["--model", "m.gguf", f"--pin-dir={pins_dir}"],
            ):
                eng = StrataEngine("strata-poly", cli_args, lazy=True)
                eng.info = {"pinned_tokens": 0, "pinned_slots": 0}
                loaded: list[tuple[str, str]] = []
                eng.pin_load = lambda name, p, _l=loaded: (_l.append((name, p)) or {"tokens": 16, "bytes": 1024})
                svc = Service(eng, tok, tpl, model_name="qwen4-35b-a3b")
                svc.pin_dir = str(pins_dir)
                svc.load_saved_pins()
                self.assertEqual(loaded, [], f"expected skip for StrataEngine spawn args={cli_args!r}")

            # 3) When --pin-dir is absent (no engine.args, empty args, or unrelated flags), saved pins reload.
            for cli_args in (None, [], ["--model", "m.gguf", "--pins"]):
                eng = self._make_mock_engine(tok, args=cli_args)
                svc = Service(eng, tok, tpl, model_name="qwen4-35b-a3b")
                svc.pin_dir = str(pins_dir)
                with contextlib.redirect_stdout(io.StringIO()):
                    svc.load_saved_pins()
                self.assertEqual(eng.loaded, [("sys", str(pin_file))], f"expected reload for args={cli_args!r}")


class TestMetalPolySetupAndLauncher(unittest.TestCase):
    def setUp(self):
        H.no_feed(self)
        self.qwen4_spec = H.M.S.family_models("qwen4")["UD-IQ2_XS"]
        self.qwen4_q4_spec = H.M.S.family_models("qwen4")["UD-Q4_K_XL"]

    def test_16gb_and_24gb_qwen4_presets_and_48gb_lossless_preserved(self):
        # 16 GB Apple Silicon fast preset includes full Linger-safe flags + persistent shared-prefix dir
        cfg_16 = {
            "args": ["--metal-optimize", "--metal-memory", "balanced"],
            "tokenizer": "/tmp/qwen4-pack/tokenizer",
        }
        ns_fast = type("A", (), {"poly_profile": "fast"})()
        plan_16 = P.apply_auto_profile(
            cfg_16, ns_fast, {},
            info={"chip": "Apple M4", "ram_gb": 16.0, "perf_cores": 4},
            family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
            context=24576, parallel=1, draft=True,
        )
        args_16 = cfg_16["args"]
        self.assertEqual(P.flag_value(args_16, "--shared-prefix-mib"), "512")
        self.assertEqual(Path(P.flag_value(args_16, "--shared-prefix-dir")), Path("/tmp/qwen4-pack/shared-prefix"))
        self.assertEqual(P.flag_value(args_16, "--conversation-cache-mib"), "1024")
        self.assertEqual(P.flag_value(args_16, "--conversation-cache-min-free-mib"), "1024")
        self.assertEqual(P.flag_value(args_16, "--prefill-cache-bias"), "1.0")
        self.assertEqual(P.flag_value(args_16, "--prefill-cache-bias-max"), "2048")
        self.assertIn("--prefill-prefetch", args_16)
        self.assertEqual(P.flag_value(args_16, "--snap-dtype"), "fp16")
        self.assertEqual(args_16.count("--snap-dtype"), 1)
        self.assertEqual(cfg_16["effort_position"], "end")
        self.assertNotIn("reasoning_budget_tokens", cfg_16)
        self.assertEqual(plan_16["profile"], "fast")

        # 24 GB single-stream lossless also enables --snap-dtype fp16 when caches are active,
        # while disabling BOTH caches (--shared-prefix-mib 0 & --conversation-cache-mib 0) suppresses auto --snap-dtype
        cfg_24 = {"args": ["--metal-optimize", "--metal-memory", "balanced"]}
        ns_ll = type("A", (), {"poly_profile": "lossless"})()
        P.apply_auto_profile(
            cfg_24, ns_ll, {},
            info={"chip": "Apple M4", "ram_gb": 24.0, "perf_cores": 4},
            family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
            context=16384, parallel=1, draft=True,
        )
        self.assertEqual(P.flag_value(cfg_24["args"], "--snap-dtype"), "fp16")

        cfg_no_cache = {
            "args": ["--metal-optimize", "--metal-memory", "balanced",
                     "--shared-prefix-mib", "0", "--conversation-cache-mib", "0"],
        }
        P.apply_auto_profile(
            cfg_no_cache, ns_ll, {},
            info={"chip": "Apple M4", "ram_gb": 16.0, "perf_cores": 4},
            family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
            context=16384, parallel=1, draft=True,
        )
        self.assertNotIn("--snap-dtype", cfg_no_cache["args"])

        # Turning profile off cleans up unmodified auto cfg defaults, while preserving explicit user edits
        cfg_off = {"args": ["--metal-optimize", "--metal-memory", "balanced"]}
        ns_off = type("A", (), {"poly_profile": "off"})()
        plan_off = P.apply_auto_profile(
            cfg_off, ns_off, cfg_16,
            info={"chip": "Apple M4", "ram_gb": 16.0, "perf_cores": 4},
            family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
            context=24576, parallel=1, draft=True,
        )
        done = {**cfg_16, **cfg_off}
        P.reconcile_carried_config(done, plan_off, cfg_16)
        self.assertNotIn("effort_position", done)
        self.assertNotIn("reasoning_budget_tokens", done)
        self.assertNotIn("poly_auto_cfg_defaults", done)

        # User hand-edits reasoning_budget_tokens=0 and effort_position="start" -> rerun must preserve both
        edited_old = {**cfg_16, "reasoning_budget_tokens": 0, "effort_position": "start"}
        cfg_rerun = {"args": ["--metal-optimize", "--metal-memory", "balanced"]}
        P.apply_auto_profile(
            cfg_rerun, ns_fast, edited_old,
            info={"chip": "Apple M4", "ram_gb": 16.0, "perf_cores": 4},
            family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
            context=24576, parallel=1, draft=True,
        )
        self.assertNotIn("effort_position", cfg_rerun)
        self.assertNotIn("reasoning_budget_tokens", cfg_rerun)

        # >= 48 GB Mac lossless behavior must NOT regress (no fast bias/requant/forced budget cap),
        # while enabling --kv-whole, proportional conversation cache, and effort_position=end on all_cached.
        for ram_gb, exp_conv in ((48.0, "2048"), (96.0, "8192"), (256.0, "8192")):
            plan_hi = P.recommend_poly_args(
                {"chip": "Apple M5 Ultra" if ram_gb >= 96.0 else "Apple M4 Max", "ram_gb": ram_gb, "perf_cores": 12},
                family="qwen4", model="UD-Q4_K_XL", model_spec=self.qwen4_q4_spec,
                context=16384, parallel=1, draft=True, profile="fast",
            )
            self.assertEqual(plan_hi["regime"], "all_cached")
            self.assertIn("--kv-whole", plan_hi["args"])
            self.assertEqual(P.flag_value(plan_hi["args"], "--conversation-cache-mib"), exp_conv)
            self.assertEqual(plan_hi["cfg_updates"].get("effort_position"), "end")
            for forbidden in ("--dense-requant", "--cache-bias", "--prefill-cache-bias",
                              "--prefill-cache-bias-max", "--snap-dtype", "--basinkv"):
                self.assertNotIn(forbidden, plan_hi["args"])
            self.assertNotIn("reasoning_budget_tokens", plan_hi["cfg_updates"])

    @unittest.skipIf(sys.platform == "win32", "run-qwen4.sh is a macOS Apple Silicon bash launcher")
    def test_run_qwen4_launcher_flags_are_all_parsed_by_strata_poly(self):
        """Every engine flag the launcher passes, in every mode and RAM tier, is one strata-poly's main.cpp parses.
        --basinkv-pool-mib is the one exception: the launcher drops it when the engine's --help does not list it."""
        import re
        main_cpp = (TERMINAL.parent / "engine" / "src" / "poly" / "main.cpp").read_text(encoding="utf-8")
        parsed = set(re.findall(r'a == "(--[a-z0-9-]+)"', main_cpp))
        self.assertIn("--ple-direct", parsed)
        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "Qwen4-35B-A3B-00001-of-00002.gguf"
            model_file.write_bytes(b"GGUF")
            (Path(td) / "df2").mkdir()
            (Path(td) / "mm.gguf").write_bytes(b"GGUF")
            seen = set()
            extras = ((), ("--batch", "1"), ("--lossless",), ("--force-fast",), ("--basinkv",), ("--trace",),
                      ("--dflash2", str(Path(td) / "df2")), ("--ple-mmap", "--window", "4", "--mtp-window", "6"),
                      ("--checkpoint-dtype", "bf16"), ("--draft-vocab",))
            for ram_gb in (16, 24, 32, 48, 96):
                for mode in ("multi", "linger", "linger-batch2", "single", "single-lossless"):
                    for extra in extras:
                        env = {**os.environ, "POLYSTRATA_TEST_RAM_GB": str(ram_gb),
                               "POLYSTRATA_BIN": str(Path(td) / "no-engine")}
                        out = subprocess.run(
                            ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir",
                             str(Path(td) / "cache"), "--dry-run", "--mode", mode, *extra],
                            capture_output=True, text=True, check=True, env=env).stdout
                        cfg = json.loads(out[out.index("\n", out.index("Config JSON (")) + 1:])
                        seen.update(a for a in cfg["args"] if a.startswith("--"))
        self.assertIn("--ple-mmap", seen)
        self.assertEqual(sorted(seen - parsed - {"--basinkv-pool-mib"}), [])

    @unittest.skipIf(sys.platform == "win32", "run-qwen4.sh is a macOS Apple Silicon bash launcher")
    def test_run_qwen4_launcher_dry_run_modes_and_ram_scaling(self):
        self.assertTrue(RUN_QWEN4_SH.is_file(), f"missing launcher: {RUN_QWEN4_SH}")
        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "Qwen4-35B-A3B-00001-of-00002.gguf"
            model_file.write_bytes(b"GGUF")
            cache_dir = Path(td) / "cache"

            def dry_run_full(
                ram_gb: int,
                *extra: str,
                chip: str = "Apple M4",
                extra_env: dict[str, str] | None = None,
            ) -> tuple[str, dict]:
                env = {**os.environ, "POLYSTRATA_TEST_RAM_GB": str(ram_gb), "POLYSTRATA_TEST_CHIP": chip}
                for k in (
                    "STRATA_METAL_AUTOTUNE",
                    "STRATA_METAL_IQ3S_K1",
                    "STRATA_NEON_DOT_ROWS",
                    "STRATA_METAL_GR_FUSED",
                    "STRATA_METAL_STAGE_SORT",
                    "STRATA_METAL_STAGERS",
                    "STRATA_METAL_MUL_AT",
                    "STRATA_METAL_ZERO_COPY_RES",
                    "STRATA_METAL_GDN_CHUNK",
                    "STRATA_METAL_DQ_CACHE",
                    "STRATA_METAL_DQ_CACHE_I8",
                    "STRATA_METAL_DENSE_I8",
                    "STRATA_METAL_DENSE_I8_MIN_N",
                    "STRATA_METAL_DENSE_I8_MIN_K",
                    "STRATA_METAL_GDN_MPP",
                    "STRATA_METAL_QSA_SCORE_MPP",
                    "STRATA_METAL_QSA_DECODE_FAST",
                    "STRATA_METAL_QSA_SCORE_FAST",
                    "STRATA_METAL_QSA_TOPK_FAST",
                    "STRATA_METAL_QSA_ATTEND_FAST",
                    "STRATA_METAL_BASINKV_QSA_PREFILL",
                    "STRATA_METAL_Q4_PREFILL_F16",
                    "STRATA_METAL_PREFILL_FUSE",
                    "STRATA_METAL_MOE_AGG_WINDOW",
                    "STRATA_METAL_MOE_DQ_MIN_ROWS",
                    "STRATA_METAL_MOE_I8",
                    "STRATA_METAL_MOE_I8_MIN_ROWS",
                    "STRATA_POLY_MTP_WINDOW",
                    "STRATA_POLY_PREFILL_COLD_MIN_WEIGHT",
                    "STRATA_POLY_SME_PREFILL",
                    "STRATA_POLY_SME_DISK_CAP",
                    "STRATA_POLY_SME_MAX_REQ",
                    "STRATA_METAL_DMTP_FAST",
                    "STRATA_METAL_DMTP_MMA",
                    "STRATA_METAL_DMTP_ZERO_BLIT",
                    "STRATA_METAL_DF2_MMA",
                    "STRATA_METAL_DF2_ZERO_BLIT",
                    "STRATA_METAL_MTP_CHAIN",
                    "STRATA_POLY_TREE",
                    "STRATA_TRACE_EVENTS",
                    "USE_DRAFT_VOCAB",
                ):
                    env.pop(k, None)
                if extra_env:
                    env.update(extra_env)
                proc = subprocess.run(
                    ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                     "--dry-run", *extra],
                    capture_output=True, text=True, check=True, env=env,
                )
                marker = "Config JSON ("
                idx = proc.stdout.index(marker)
                json_text = proc.stdout[proc.stdout.index("\n", idx) + 1:].strip()
                # --dry-run must never create cache directories on disk
                self.assertFalse(cache_dir.exists())
                return proc.stdout, json.loads(json_text)

            def dry_run(ram_gb: int, *extra: str) -> dict:
                return dry_run_full(ram_gb, *extra)[1]

            for mode, exp_conv in (("linger", "512"), ("linger-batch2", "1024"), ("multi", "1024"), ("single", "1024")):
                cfg = dry_run(16, "--mode", mode)
                args = cfg["args"]
                self.assertEqual(cfg["arch"], "qwen4exp")
                self.assertEqual(cfg["effort_position"], "end")
                self.assertEqual(cfg["reasoning_budget_tokens"], 0)
                self.assertEqual(cfg["shared_prefix_mib"], 512)
                self.assertEqual(P.flag_value(args, "--shared-prefix-mib"), "512")
                self.assertIsNotNone(P.flag_value(args, "--shared-prefix-dir"))
                self.assertEqual(P.flag_value(args, "--conversation-cache-mib"), exp_conv)
                self.assertEqual(P.flag_value(args, "--conversation-cache-min-free-mib"), "1024")
                self.assertEqual(P.flag_value(args, "--prefill-cache-bias"), "1.0")
                self.assertEqual(P.flag_value(args, "--prefill-cache-bias-max"), "2048")
                self.assertEqual(P.flag_value(args, "--snap-dtype"), "fp16")
                self.assertEqual(args.count("--snap-dtype"), 1)
                self.assertIn("--prefill-prefetch", args)

            # Explicit --reasoning-budget override remains opt-in and renders directly into config JSON
            cfg_budget = dry_run(16, "--mode", "linger", "--reasoning-budget", "2048")
            self.assertEqual(cfg_budget["effort_position"], "end")
            self.assertEqual(cfg_budget["reasoning_budget_tokens"], 2048)

            # Auto-tiered --mode linger matrix across 16 / 18 / 24 / 32 / 36 / 48 / 64 / 96 / 128 / 256 GB Macs,
            # matching metal_poly_setup.recommend_linger_tier() 1-to-1 and removing <=24 GB crutches on >=32 GB Macs
            for ram_gb in (16, 18, 24, 32, 36, 48, 64, 96, 128, 256):
                with self.subTest(linger_auto_ram_gb=ram_gb):
                    tier = P.recommend_linger_tier(ram_gb)
                    stdout, cfg = dry_run_full(ram_gb, "--mode", "linger")
                    args = cfg["args"]
                    self.assertIn(f"Tier: {tier['tier']}", stdout)
                    self.assertIn(f"Mode: {tier['mode']}", stdout)
                    self.assertEqual(cfg["arch"], "qwen4exp")
                    self.assertEqual(cfg["effort_position"], tier["effort_position"])
                    self.assertEqual(cfg["reasoning_budget_tokens"], tier["reasoning_budget_tokens"])
                    self.assertEqual(cfg["shared_prefix_mib"], tier["shared_prefix_mib"])
                    self.assertEqual(P.flag_value(args, "--shared-prefix-mib"), str(tier["shared_prefix_mib"]))
                    self.assertEqual(P.flag_value(args, "--conversation-cache-mib"), str(tier["conversation_cache_mib"]))
                    self.assertEqual(P.flag_value(args, "--conversation-cache-min-free-mib"), str(tier["min_free_mib"]))
                    self.assertEqual(P.flag_value(args, "--max-context"), str(tier["context"]))
                    self.assertEqual(cfg["parallel"], tier["parallel"])
                    self.assertEqual(cfg["max_active_decode"], tier["max_active_decode"])
                    self.assertEqual(cfg["decode_quantum"], tier["decode_quantum"])
                    self.assertEqual(P.flag_value(args, "--batch-mtp"), "auto")
                    if ram_gb < 32:
                        self.assertIn("--ple-direct", args)
                        self.assertNotIn("--ple-mmap", args)
                        self.assertEqual(P.flag_value(args, "--prompt-batch"), "256")
                        self.assertEqual(P.flag_value(args, "--defer-rank"), "0")
                        if ram_gb <= 24:
                            self.assertEqual(P.flag_value(args, "--partial-window"), "4")
                            self.assertNotIn("--window", args)
                        else:
                            self.assertEqual(P.flag_value(args, "--window"), "2")
                    else:
                        self.assertIn("--ple-mmap", args)
                        self.assertNotIn("--ple-direct", args)
                        self.assertEqual(P.flag_value(args, "--prompt-batch"), "1024")
                        self.assertNotIn("--defer-rank", args)
                        self.assertNotIn("--window", args)
                    if tier["kv"] == "basinkv":
                        self.assertIn("--basinkv", args)
                        self.assertIn("--basinkv-qsa", args)
                        self.assertEqual(P.flag_value(args, "--basinkv-index"), "sphere")
                        self.assertEqual(P.flag_value(args, "--basinkv-kv-quant"), "wht_int4")
                        self.assertEqual(P.flag_value(args, "--basinkv-hot-quant"), "q8_0")
                        self.assertEqual(P.flag_value(args, "--basinkv-pool-mib"), str(tier["basinkv_pool_mib"]))
                        self.assertEqual(P.flag_value(args, "--consensus-bias"), "0.8")
                        self.assertNotIn("--kv", args)
                        self.assertNotIn("--kv-whole", args)
                    else:
                        self.assertEqual(P.flag_value(args, "--kv"), "q8_0")
                        self.assertEqual("--kv-whole" in args, bool(tier["kv_whole"]))
                        self.assertNotIn("--basinkv", args)
                    if tier["snap_dtype"] is not None:
                        self.assertEqual(P.flag_value(args, "--snap-dtype"), tier["snap_dtype"])
                        self.assertEqual(args.count("--snap-dtype"), 1)
                    else:
                        self.assertNotIn("--snap-dtype", args)
                    self.assertEqual("--swap-adaptive" in args, tier["swap_adaptive"])
                    if tier["lossless"]:
                        for approx in ("--dense-requant", "--skip-weight", "--cache-bias",
                                       "--prefill-cache-bias", "--prefill-cache-bias-max", "--consensus-bias"):
                            self.assertNotIn(approx, args)
                    else:
                        self.assertEqual(P.flag_value(args, "--prefill-cache-bias-max"), "2048")
                        self.assertIn("--prefill-prefetch", args)

            # Explicit --ple-direct / --prompt-batch / --window / --reasoning-budget overrides work on >= 96 GB Mac
            cfg_ovr = dry_run(
                128, "--mode", "linger", "--ple-direct", "--prompt-batch", "512",
                "--window", "4", "--reasoning-budget", "2048",
            )
            a_ovr = cfg_ovr["args"]
            self.assertIn("--ple-direct", a_ovr)
            self.assertNotIn("--ple-mmap", a_ovr)
            self.assertEqual(P.flag_value(a_ovr, "--prompt-batch"), "512")
            self.assertEqual(P.flag_value(a_ovr, "--window"), "4")
            self.assertEqual(cfg_ovr["reasoning_budget_tokens"], 2048)

            # --no-swap-adaptive cleanly disables --swap-adaptive on <= 24 GB Macs, and multi/single leave it off
            cfg_no_sa = dry_run(16, "--mode", "linger", "--no-swap-adaptive")
            self.assertNotIn("--swap-adaptive", cfg_no_sa["args"])
            self.assertNotIn("--swap-adaptive", dry_run(16, "--mode", "multi")["args"])
            self.assertNotIn("--swap-adaptive", dry_run(16, "--mode", "single")["args"])

            # Slim launcher: verified lossless Apple Silicon Metal optimizations now default ON inside strata-poly,
            # so run-qwen4.sh exports only the two Qwen4 FP16-GR optimizations (STRATA_METAL_GR_FUSED=1 and
            # STRATA_METAL_Q4_PREFILL_F16=1, both overridable via =0) without redundant STRATA_METAL_*=1 /
            # STRATA_NEON_DOT_ROWS=1 defaults, and leaves --stage-fit / --moe-agg to the engine (so
            # STRATA_METAL_AUTOTUNE=0 rolls auto-tuning back cleanly).
            # --radix-prefix + config "radix_prefix": true default ON in agent/coding multi-turn modes and OFF in single modes.
            for m in ("linger", "linger-batch2", "multi", "single", "single-lossless"):
                out_m, cfg_m = dry_run_full(16, "--mode", m)
                self.assertIn("ENV: STRATA_METAL_GR_FUSED=1 STRATA_METAL_Q4_PREFILL_F16=1\n", out_m, m)
                for redundant_env in (
                    "STRATA_METAL_AUTOTUNE",
                    "STRATA_METAL_IQ3S_K1",
                    "STRATA_NEON_DOT_ROWS",
                    "STRATA_METAL_STAGE_SORT",
                    "STRATA_METAL_STAGERS",
                    "STRATA_METAL_MUL_AT",
                    "STRATA_METAL_ZERO_COPY_RES",
                    "STRATA_METAL_GDN_CHUNK",
                    "STRATA_METAL_DQ_CACHE",
                    "STRATA_METAL_DQ_CACHE_I8",
                    "STRATA_METAL_PREFILL_FUSE",
                    "STRATA_METAL_MOE_AGG_WINDOW",
                    "STRATA_METAL_MOE_DQ_MIN_ROWS",
                    "STRATA_METAL_MOE_I8",
                    "STRATA_METAL_MOE_I8_MIN_ROWS",
                ):
                    self.assertNotIn(redundant_env, out_m, (m, redundant_env))
                self.assertNotIn("--trace-events", cfg_m["args"], m)
                self.assertNotIn("--stage-mib", cfg_m["args"], m)
                self.assertNotIn("--stage-fit", cfg_m["args"], m)
                self.assertNotIn("--no-stage-fit", cfg_m["args"], m)
                self.assertNotIn("--moe-agg", cfg_m["args"], m)
                self.assertNotIn("--no-moe-agg", cfg_m["args"], m)
                if m in ("linger", "linger-batch2", "multi"):
                    self.assertIn("--radix-prefix", cfg_m["args"], m)
                    self.assertIs(cfg_m.get("radix_prefix"), True, m)
                else:
                    self.assertNotIn("--radix-prefix", cfg_m["args"], m)
                    self.assertNotIn("radix_prefix", cfg_m, m)

            out_linger, cfg_linger_def = dry_run_full(16, "--mode", "linger")
            self.assertIn("ENV: STRATA_METAL_GR_FUSED=1 STRATA_METAL_Q4_PREFILL_F16=1\n", out_linger)
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--partial-window"), "4")
            self.assertNotIn("--window", cfg_linger_def["args"])
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--prefill-skip-weight"), "0.04")
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--dense-requant"), "q4_k+head")
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--checkpoint-dtype"), "q8_0")
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--park-checkpoints"), "2")
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--conversation-cache-disk-mib"), "512")
            self.assertTrue(P.flag_value(cfg_linger_def["args"], "--conversation-cache-dir").endswith("/conv-disk"))

            # Tiered --dense-requant: q4_k+head on <=24 GB, q4_k on 32-36 GB, absent on >=48 GB / --lossless
            for ram_dq, want_dq in ((16, "q4_k+head"), (18, "q4_k+head"), (24, "q4_k+head"),
                                    (32, "q4_k"), (36, "q4_k")):
                cfg_dq = dry_run(ram_dq, "--mode", "linger")
                self.assertEqual(P.flag_value(cfg_dq["args"], "--dense-requant"), want_dq, ram_dq)
                if ram_dq <= 24:
                    self.assertEqual(P.flag_value(cfg_dq["args"], "--checkpoint-dtype"), "q8_0", ram_dq)
                else:
                    self.assertNotIn("--checkpoint-dtype", cfg_dq["args"], ram_dq)

            # Explicit --checkpoint-dtype CLI override works cleanly (f32 / bf16 / q8_0)
            for ck_fmt in ("f32", "bf16", "q8_0"):
                cfg_ck = dry_run(16, "--mode", "linger", "--checkpoint-dtype", ck_fmt)
                self.assertEqual(P.flag_value(cfg_ck["args"], "--checkpoint-dtype"), ck_fmt)
                self.assertEqual(cfg_ck["args"].count("--checkpoint-dtype"), 1)
            cfg_ck64 = dry_run(64, "--mode", "linger", "--checkpoint-dtype", "bf16")
            self.assertEqual(P.flag_value(cfg_ck64["args"], "--checkpoint-dtype"), "bf16")

            # P1-B opt-in env vars stay unset by default and pass through verbatim when explicitly provided
            for p1b_k in (
                "STRATA_POLY_PREFILL_COLD_MIN_WEIGHT",
                "STRATA_POLY_SME_PREFILL",
                "STRATA_POLY_SME_DISK_CAP",
                "STRATA_POLY_SME_MAX_REQ",
            ):
                self.assertNotIn(p1b_k, out_linger)
            p1b_env = {
                "STRATA_POLY_PREFILL_COLD_MIN_WEIGHT": "0.02",
                "STRATA_POLY_SME_PREFILL": "auto",
                "STRATA_POLY_SME_DISK_CAP": "16",
                "STRATA_POLY_SME_MAX_REQ": "1024",
            }
            out_p1b, _ = dry_run_full(16, "--mode", "linger", extra_env=p1b_env)
            for p1b_k, p1b_v in p1b_env.items():
                self.assertIn(f"{p1b_k}={p1b_v}", out_p1b)

            # Wave 5 speculative opt-in env vars stay unset by default and pass through verbatim when explicitly set
            w5_env = {
                "STRATA_METAL_DMTP_FAST": "1",
                "STRATA_METAL_DMTP_MMA": "2",
                "STRATA_METAL_DMTP_ZERO_BLIT": "1",
                "STRATA_METAL_DF2_MMA": "0",
                "STRATA_METAL_DF2_ZERO_BLIT": "1",
                "STRATA_METAL_MTP_CHAIN": "1",
                "STRATA_POLY_TREE": "1",
            }
            for w5_k in w5_env:
                self.assertNotIn(w5_k, out_linger)
            out_w5, _ = dry_run_full(16, "--mode", "linger", extra_env=w5_env)
            for w5_k, w5_v in w5_env.items():
                self.assertIn(f"{w5_k}={w5_v}", out_w5)

            out_gr0, cfg_tr = dry_run_full(
                16, "--mode", "linger", "--trace",
                extra_env={
                    "STRATA_METAL_AUTOTUNE": "0",
                    "STRATA_METAL_GR_FUSED": "0",
                    "STRATA_METAL_STAGE_SORT": "0",
                    "STRATA_METAL_STAGERS": "4",
                    "STRATA_METAL_MUL_AT": "0",
                    "STRATA_METAL_ZERO_COPY_RES": "0",
                    "STRATA_METAL_GDN_CHUNK": "0",
                    "STRATA_METAL_DQ_CACHE": "0",
                    "STRATA_METAL_DQ_CACHE_I8": "0",
                    "STRATA_METAL_Q4_PREFILL_F16": "0",
                    "STRATA_METAL_PREFILL_FUSE": "0",
                    "STRATA_METAL_MOE_AGG_WINDOW": "16384",
                    "STRATA_METAL_MOE_I8": "row",
                    "STRATA_METAL_MOE_I8_MIN_ROWS": "128",
                },
            )
            for want_kv in (
                "STRATA_METAL_AUTOTUNE=0",
                "STRATA_METAL_GR_FUSED=0",
                "STRATA_METAL_STAGE_SORT=0",
                "STRATA_METAL_STAGERS=4",
                "STRATA_METAL_MUL_AT=0",
                "STRATA_METAL_ZERO_COPY_RES=0",
                "STRATA_METAL_GDN_CHUNK=0",
                "STRATA_METAL_DQ_CACHE=0",
                "STRATA_METAL_DQ_CACHE_I8=0",
                "STRATA_METAL_Q4_PREFILL_F16=0",
                "STRATA_METAL_PREFILL_FUSE=0",
                "STRATA_METAL_MOE_AGG_WINDOW=16384",
                "STRATA_METAL_MOE_I8=row",
                "STRATA_METAL_MOE_I8_MIN_ROWS=128",
            ):
                self.assertIn(want_kv, out_gr0)
            self.assertEqual(out_gr0.count("STRATA_METAL_Q4_PREFILL_F16="), 1)
            self.assertEqual(out_gr0.count("STRATA_METAL_PREFILL_FUSE="), 1)
            self.assertIn("--trace-events", cfg_tr["args"])

            # No Apple M5 Ultra chip-model whitelist in run-qwen4.sh: STRATA_METAL_MOE_DQ_MIN_ROWS and
            # STRATA_METAL_GDN_CHUNK are never auto-forced by chip string (engine hardware topology selects GDN_MPP on
            # Apple10 / GDN_CHUNK on Apple9), while explicit user env overrides pass through cleanly.
            self.assertNotIn("Apple M5 Ultra", RUN_QWEN4_SH.read_text(encoding="utf-8"))
            for ovr_val in ("0", "512"):
                out_ovr, _ = dry_run_full(
                    256, "--mode", "linger", chip="Apple M5 Ultra",
                    extra_env={"STRATA_METAL_MOE_DQ_MIN_ROWS": ovr_val},
                )
                self.assertIn(f"STRATA_METAL_MOE_DQ_MIN_ROWS={ovr_val}", out_ovr)

            for gdn_val in ("0", "1"):
                out_gdn, _ = dry_run_full(
                    16, "--mode", "linger",
                    extra_env={"STRATA_METAL_GDN_CHUNK": gdn_val},
                )
                self.assertIn(f"STRATA_METAL_GDN_CHUNK={gdn_val}", out_gdn)

            # Apple M5 family Wave 4 auto-preset: enables ONLY Qwen4-specific Wave 4 opt-ins not auto-enabled in engine
            # (QSA_DECODE_FAST=1, DENSE_I8_MIN_N=256, DENSE_I8_MIN_K=512, STRATA_POLY_MTP_WINDOW=4, and --prompt-batch 2048
            # at >=64 GB); engine handles Apple10 MPP/DenseI8/DQ_CACHE_I8/GDN_MPP/QSA_SCORE_MPP natively, and lossless
            # MOE_MPP + W=8192 stays default (no forced MOE_I8 / MOE_AGG_WINDOW / MOE_DQ_MIN_ROWS). Strictly M5 family only.
            m5_common_env = (
                "STRATA_METAL_GR_FUSED=1",
                "STRATA_METAL_Q4_PREFILL_F16=1",
                "STRATA_METAL_DENSE_I8_MIN_N=256",
                "STRATA_METAL_DENSE_I8_MIN_K=512",
                "STRATA_METAL_QSA_DECODE_FAST=1",
                "STRATA_POLY_MTP_WINDOW=4",
            )
            m5_not_forced = (
                "STRATA_METAL_DQ_CACHE_I8",
                "STRATA_METAL_DENSE_I8=",
                "STRATA_METAL_GDN_MPP",
                "STRATA_METAL_QSA_SCORE_MPP",
                "STRATA_METAL_GDN_CHUNK",
                "STRATA_METAL_PREFILL_FUSE",
                "STRATA_METAL_MOE_I8",
                "STRATA_METAL_MOE_I8_MIN_ROWS",
                "STRATA_METAL_MOE_AGG_WINDOW",
                "STRATA_METAL_MOE_DQ_MIN_ROWS",
            )
            m5_only_keys = (
                "STRATA_METAL_DENSE_I8_MIN_N",
                "STRATA_METAL_DENSE_I8_MIN_K",
                "STRATA_METAL_QSA_DECODE_FAST",
                "STRATA_POLY_MTP_WINDOW",
                *m5_not_forced,
            )

            # 1) Apple M5 16/24/32/48 GB (<64 GB): Wave 4 M5 opt-ins + standard --prompt-batch (256 / 1024)
            for chip_m5, ram_gb, exp_pb in (
                ("Apple M5", 16, "256"),
                ("Apple M5", 24, "256"),
                ("Apple M5 Pro", 32, "1024"),
                ("Apple M5 Pro", 48, "1024"),
            ):
                with self.subTest(m5_small=(chip_m5, ram_gb)):
                    out_s, cfg_s = dry_run_full(ram_gb, "--mode", "linger", chip=chip_m5)
                    for kv in m5_common_env:
                        self.assertIn(kv, out_s, (chip_m5, ram_gb, kv))
                    for nf in m5_not_forced:
                        self.assertNotIn(nf, out_s, (chip_m5, ram_gb, nf))
                    self.assertNotIn("--moe-agg", cfg_s["args"])
                    self.assertNotIn("--no-moe-agg", cfg_s["args"])
                    self.assertEqual(P.flag_value(cfg_s["args"], "--prompt-batch"), exp_pb)

            # 2) Apple M5 Max/Ultra 64/96/128/256 GB (>=64 GB): Wave 4 M5 opt-ins + --prompt-batch 2048
            for chip_m5, ram_gb in (
                ("Apple M5 Max", 64),
                ("Apple M5 Max", 96),
                ("Apple M5 Ultra", 128),
                ("Apple M5 Ultra", 256),
            ):
                with self.subTest(m5_hi=(chip_m5, ram_gb)):
                    out_hi, cfg_hi = dry_run_full(ram_gb, "--mode", "linger", chip=chip_m5)
                    for kv in m5_common_env:
                        self.assertIn(kv, out_hi, (chip_m5, ram_gb, kv))
                    for nf in m5_not_forced:
                        self.assertNotIn(nf, out_hi, (chip_m5, ram_gb, nf))
                    self.assertEqual(P.flag_value(cfg_hi["args"], "--prompt-batch"), "2048")

            # --no-moe-agg on M5 Ultra forwards --no-moe-agg while keeping Wave 4 QSA/DenseI8-min/MTP/pb preset
            out_m5u_noagg, cfg_m5u_noagg = dry_run_full(256, "--mode", "linger", "--no-moe-agg", chip="Apple M5 Ultra")
            self.assertIn("--no-moe-agg", cfg_m5u_noagg["args"])
            for kv in m5_common_env:
                self.assertIn(kv, out_m5u_noagg, kv)
            for nf in m5_not_forced:
                self.assertNotIn(nf, out_m5u_noagg, nf)
            self.assertEqual(P.flag_value(cfg_m5u_noagg["args"], "--prompt-batch"), "2048")

            # Explicit CLI --prompt-batch and --mtp-window overrides win on Apple M5 Ultra
            out_m5u_cli, cfg_m5u_cli = dry_run_full(
                256, "--mode", "linger", "--prompt-batch", "1024", "--mtp-window", "8", chip="Apple M5 Ultra"
            )
            self.assertEqual(P.flag_value(cfg_m5u_cli["args"], "--prompt-batch"), "1024")
            self.assertEqual(P.flag_value(cfg_m5u_cli["args"], "--mtp-window"), "8")
            self.assertNotIn("STRATA_POLY_MTP_WINDOW", out_m5u_cli)

            # 3) Apple M1-M4 + Apple M50: ENV: GR_FUSED + Q4_PREFILL_F16 only, ZERO M5-only env vars, existing --prompt-batch unchanged
            for old_chip, ram_gb, exp_pb in (
                ("Apple M4", 16, "256"),
                ("Apple M4 Max", 64, "1024"),
                ("Apple M3 Ultra", 256, "1024"),
                ("Apple M1 Max", 64, "1024"),
                ("Apple M50", 64, "1024"),
            ):
                with self.subTest(non_m5=(old_chip, ram_gb)):
                    out_old, cfg_old = dry_run_full(ram_gb, "--mode", "linger", chip=old_chip)
                    self.assertIn("ENV: STRATA_METAL_GR_FUSED=1 STRATA_METAL_Q4_PREFILL_F16=1\n", out_old, (old_chip, ram_gb))
                    for key in m5_only_keys:
                        self.assertNotIn(key, out_old, (old_chip, ram_gb, key))
                    self.assertEqual(P.flag_value(cfg_old["args"], "--prompt-batch"), exp_pb)

            # 4) Explicit external env overrides on Apple M5 Ultra strictly win (including =0 and Wave 4 sub-flags)
            m5_overrides = {
                "STRATA_METAL_DQ_CACHE_I8": "0",
                "STRATA_METAL_DENSE_I8": "0",
                "STRATA_METAL_DENSE_I8_MIN_N": "1024",
                "STRATA_METAL_DENSE_I8_MIN_K": "1024",
                "STRATA_METAL_GDN_MPP": "0",
                "STRATA_METAL_QSA_SCORE_MPP": "0",
                "STRATA_METAL_QSA_DECODE_FAST": "0",
                "STRATA_METAL_QSA_SCORE_FAST": "0",
                "STRATA_METAL_QSA_TOPK_FAST": "0",
                "STRATA_METAL_QSA_ATTEND_FAST": "0",
                "STRATA_METAL_BASINKV_QSA_PREFILL": "1",
                "STRATA_METAL_PREFILL_FUSE": "0",
                "STRATA_METAL_MOE_I8": "0",
                "STRATA_METAL_MOE_I8_MIN_ROWS": "0",
                "STRATA_METAL_MOE_AGG_WINDOW": "8192",
                "STRATA_POLY_MTP_WINDOW": "8",
            }
            out_m5_ovr, _ = dry_run_full(
                256, "--mode", "linger", chip="Apple M5 Ultra", extra_env=m5_overrides
            )
            for k_ovr, v_ovr in m5_overrides.items():
                self.assertIn(f"{k_ovr}={v_ovr}", out_m5_ovr, (k_ovr, v_ovr))
            self.assertEqual(out_m5_ovr.count("STRATA_METAL_PREFILL_FUSE="), 1)
            self.assertNotIn("STRATA_METAL_QSA_DECODE_FAST=1", out_m5_ovr)
            self.assertNotIn("STRATA_METAL_DENSE_I8_MIN_N=256", out_m5_ovr)
            self.assertNotIn("STRATA_METAL_DENSE_I8_MIN_K=512", out_m5_ovr)
            self.assertNotIn("STRATA_POLY_MTP_WINDOW=4", out_m5_ovr)

            # --stage-mib overrides auto --stage-fit; explicit --stage-fit / --no-stage-fit / --moe-agg / --no-moe-agg
            # and --radix-prefix / --no-radix-prefix forward verbatim.
            cfg_smib = dry_run(16, "--mode", "multi", "--stage-mib", "384")
            self.assertEqual(P.flag_value(cfg_smib["args"], "--stage-mib"), "384")
            self.assertNotIn("--stage-fit", cfg_smib["args"])
            self.assertNotIn("--no-stage-fit", cfg_smib["args"])
            self.assertNotIn("--moe-agg", cfg_smib["args"])
            self.assertIn("--radix-prefix", cfg_smib["args"])
            self.assertIs(cfg_smib.get("radix_prefix"), True)

            cfg_no_all = dry_run(16, "--mode", "linger", "--no-stage-fit", "--no-moe-agg", "--no-radix-prefix")
            self.assertNotIn("--stage-fit", cfg_no_all["args"])
            self.assertIn("--no-stage-fit", cfg_no_all["args"])
            self.assertNotIn("--stage-mib", cfg_no_all["args"])
            self.assertNotIn("--moe-agg", cfg_no_all["args"])
            self.assertIn("--no-moe-agg", cfg_no_all["args"])
            self.assertNotIn("--radix-prefix", cfg_no_all["args"])
            self.assertNotIn("radix_prefix", cfg_no_all)

            cfg_multi_no_radix = dry_run(16, "--mode", "multi", "--no-radix-prefix")
            self.assertNotIn("--radix-prefix", cfg_multi_no_radix["args"])
            self.assertNotIn("radix_prefix", cfg_multi_no_radix)
            self.assertNotIn("--stage-fit", cfg_multi_no_radix["args"])
            self.assertNotIn("--moe-agg", cfg_multi_no_radix["args"])

            cfg_sfit_only = dry_run(16, "--mode", "linger", "--stage-fit", "--no-moe-agg")
            self.assertIn("--stage-fit", cfg_sfit_only["args"])
            self.assertNotIn("--stage-mib", cfg_sfit_only["args"])
            self.assertNotIn("--moe-agg", cfg_sfit_only["args"])
            self.assertIn("--no-moe-agg", cfg_sfit_only["args"])

            for single_mode in ("single", "single-lossless"):
                cfg_s_radix = dry_run(16, "--mode", single_mode, "--radix-prefix")
                self.assertIn("--radix-prefix", cfg_s_radix["args"], single_mode)
                self.assertIs(cfg_s_radix.get("radix_prefix"), True, single_mode)
                self.assertNotIn("--stage-fit", cfg_s_radix["args"], single_mode)
                self.assertNotIn("--moe-agg", cfg_s_radix["args"], single_mode)

            cfg_pbm0 = dry_run(16, "--mode", "linger", "--prefill-bias-max", "0")
            self.assertEqual(P.flag_value(cfg_pbm0["args"], "--prefill-cache-bias-max"), "0")

            cfg_pbm8k = dry_run(16, "--mode", "linger", "--prefill-bias-max", "8192")
            self.assertEqual(P.flag_value(cfg_pbm8k["args"], "--prefill-cache-bias-max"), "8192")

            env16 = {**os.environ, "POLYSTRATA_TEST_RAM_GB": "16"}
            for bad_args, err_substr in (
                (["--stage-mib", "0"], "--stage-mib"),
                (["--stage-mib", "-8"], "--stage-mib"),
                (["--stage-mib", "abc"], "--stage-mib"),
                (["--stage-mib", "256", "--stage-fit"], "--stage-fit"),
                (["--prefill-bias-max", "16"], "--prefill-bias-max"),
                (["--prefill-bias-max", "1048577"], "--prefill-bias-max"),
                (["--mtp-window", "0"], "--mtp-window"),
                (["--mtp-window", "-2"], "--mtp-window"),
                (["--mtp-window", "abc"], "--mtp-window"),
                (["--checkpoint-dtype", "fp16"], "--checkpoint-dtype"),
                (["--checkpoint-dtype", "bogus"], "--checkpoint-dtype"),
            ):
                proc_bad = subprocess.run(
                    ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                     "--dry-run", "--mode", "linger", *bad_args],
                    capture_output=True, text=True, env=env16,
                )
                self.assertEqual(proc_bad.returncode, 2, (bad_args, proc_bad.stdout, proc_bad.stderr))
                self.assertIn(err_substr, proc_bad.stderr, (bad_args, proc_bad.stderr))

            # Explicit --mode linger --batch 1 escape hatch on 16 / 18 / 24 / 48 / 96 GB switches cleanly to 1-slot Q8_0 KV
            for ram_gb, exp_ctx, exp_conv, exp_sp, exp_snap, exp_budget in (
                (16, "24576", "1024", 512, "fp16", 0),
                (18, "24576", "1024", 512, "fp16", 0),
                (24, "24576", "1024", 512, "fp16", 0),
                (48, "65536", "2048", 2048, None, 0),
                (96, "131072", "8192", 8192, None, 0),
            ):
                with self.subTest(linger_batch1_ram_gb=ram_gb):
                    cfg_b1 = dry_run(ram_gb, "--mode", "linger", "--batch", "1")
                    a_b1 = cfg_b1["args"]
                    self.assertNotIn("parallel", cfg_b1)
                    self.assertEqual(P.flag_value(a_b1, "--max-context"), exp_ctx)
                    self.assertEqual(P.flag_value(a_b1, "--kv"), "q8_0")
                    self.assertEqual("--kv-whole" in a_b1, ram_gb >= 48)
                    self.assertNotIn("--basinkv", a_b1)
                    self.assertNotIn("--consensus-bias", a_b1)
                    self.assertEqual(P.flag_value(a_b1, "--conversation-cache-mib"), exp_conv)
                    self.assertEqual(cfg_b1["shared_prefix_mib"], exp_sp)
                    self.assertEqual(P.flag_value(a_b1, "--snap-dtype"), exp_snap)
                    self.assertEqual(cfg_b1["reasoning_budget_tokens"], exp_budget)

            # --mode multi bug fix: <48 GB uses BasinKV + fp16 snapshots; >=48 GB stays on lossless --kv-whole --kv q8_0
            # (unless explicit --basinkv is passed)
            for ram_gb in (16, 24, 36):
                cfg_m_lo = dry_run(ram_gb, "--mode", "multi")
                self.assertIn("--basinkv", cfg_m_lo["args"], ram_gb)
                self.assertEqual(P.flag_value(cfg_m_lo["args"], "--snap-dtype"), "fp16", ram_gb)
                self.assertNotIn("--kv-whole", cfg_m_lo["args"], ram_gb)
            for ram_gb in (48, 64, 96, 256):
                cfg_m_hi = dry_run(ram_gb, "--mode", "multi")
                a_m_hi = cfg_m_hi["args"]
                self.assertEqual(P.flag_value(a_m_hi, "--max-context"), "32768", ram_gb)
                self.assertIn("--kv-whole", a_m_hi, ram_gb)
                self.assertEqual(P.flag_value(a_m_hi, "--kv"), "q8_0", ram_gb)
                self.assertNotIn("--basinkv", a_m_hi, ram_gb)
                self.assertNotIn("--snap-dtype", a_m_hi, ram_gb)
                self.assertEqual(cfg_m_hi["parallel"], 2, ram_gb)
            cfg_m_bkv = dry_run(64, "--mode", "multi", "--basinkv")
            self.assertIn("--basinkv", cfg_m_bkv["args"])
            self.assertEqual(P.flag_value(cfg_m_bkv["args"], "--snap-dtype"), "fp16")
            self.assertNotIn("--kv-whole", cfg_m_bkv["args"])

            # --draft-vocab-file defaults ON on Metal (5f58fada), with opt-out via --no-draft-vocab or USE_DRAFT_VOCAB=0
            vocab_bin = str((RUN_QWEN4_SH.parent.parent / "data" / "draft_vocab.bin").resolve())
            for ram_gb in (16, 48):
                for mode in ("linger", "multi", "single"):
                    default_args = dry_run(ram_gb, "--mode", mode)["args"]
                    self.assertEqual(str(Path(P.flag_value(default_args, "--draft-vocab-file")).resolve()),
                                     vocab_bin, (ram_gb, mode))
                    self.assertEqual(default_args.count("--draft-vocab-file"), 1, (ram_gb, mode))
                    self.assertNotIn("--draft-vocab-file",
                                     dry_run(ram_gb, "--mode", mode, "--no-draft-vocab")["args"], (ram_gb, mode))
                    self.assertNotIn(
                        "--draft-vocab-file",
                        dry_run_full(ram_gb, "--mode", mode, extra_env={"USE_DRAFT_VOCAB": "0"})[1]["args"],
                        (ram_gb, mode),
                    )
                    re_on = dry_run_full(
                        ram_gb, "--mode", mode, "--draft-vocab", extra_env={"USE_DRAFT_VOCAB": "0"}
                    )[1]["args"]
                    self.assertEqual(str(Path(P.flag_value(re_on, "--draft-vocab-file")).resolve()), vocab_bin)
                    self.assertEqual(re_on.count("--draft-vocab-file"), 1)

            # --api-monitor is opt-in (default off, sets cfg["api_monitor"] = True when passed, documented in --help)
            out_base, cfg_base_mon = dry_run_full(16, "--mode", "linger")
            self.assertNotIn("api_monitor", cfg_base_mon)
            self.assertNotIn("STRATA_TRACE_EVENTS=", out_base)
            cfg_mon = dry_run(16, "--mode", "linger", "--api-monitor")
            self.assertIs(cfg_mon.get("api_monitor"), True)
            help_out = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--help"], capture_output=True, text=True, check=True
            ).stdout
            self.assertIn("--api-monitor", help_out)

            # STRATA_TRACE_EVENTS is passed through cleanly in --dry-run ENV summary when set
            out_te, _ = dry_run_full(16, "--mode", "linger", extra_env={"STRATA_TRACE_EVENTS": "1"})
            self.assertIn("STRATA_TRACE_EVENTS=1", out_te)
            out_te0, _ = dry_run_full(16, "--mode", "linger", extra_env={"STRATA_TRACE_EVENTS": "0"})
            self.assertIn("STRATA_TRACE_EVENTS=0", out_te0)

            # --dflash2 and --mmproj support
            dflash_dir = Path(td) / "qwen4-dflash2"
            dflash_dir.mkdir()
            mmproj_file = Path(td) / "mmproj-BF16.gguf"
            mmproj_file.write_bytes(b"GGUF")

            # --dflash2 without --batch (or with --batch 0) disables batch for full 7-draft solo window
            for extra_b in ((), ("--batch", "0")):
                cfg_df = dry_run(256, "--mode", "linger", "--dflash2", str(dflash_dir), *extra_b)
                self.assertNotIn("parallel", cfg_df)
                self.assertNotIn("--batch-mtp", cfg_df["args"])
                self.assertNotIn("--window", cfg_df["args"])
                self.assertEqual(P.flag_value(cfg_df["args"], "--dflash2"), str(dflash_dir.resolve()))
                self.assertEqual(cfg_df.get("drafting"), "dflash2")
                self.assertIn("--kv-whole", cfg_df["args"])
                self.assertEqual(P.flag_value(cfg_df["args"], "--max-context"), "131072")

            # --dflash2 combined with explicit --batch > 0 prints a clear note on stderr and passes both through
            env_df = {**os.environ, "POLYSTRATA_TEST_RAM_GB": "256"}
            proc_df = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                 "--dry-run", "--mode", "linger", "--dflash2", str(dflash_dir), "--batch", "4"],
                capture_output=True, text=True, check=True, env=env_df,
            )
            self.assertIn("--dflash2", proc_df.stderr)
            self.assertIn("--batch 4", proc_df.stderr)
            idx_df = proc_df.stdout.index("Config JSON (")
            cfg_df_b4 = json.loads(proc_df.stdout[proc_df.stdout.index("\n", idx_df) + 1:].strip())
            self.assertEqual(cfg_df_b4["parallel"], 4)
            self.assertEqual(P.flag_value(cfg_df_b4["args"], "--dflash2"), str(dflash_dir.resolve()))

            # --mmproj populates serve.server's "vision" config block
            env_mm = {**os.environ, "POLYSTRATA_TEST_RAM_GB": "96", "POLYSTRATA_VISION_BIN": "/opt/bin/strata-vision"}
            proc_mm = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                 "--dry-run", "--mode", "linger", "--mmproj", str(mmproj_file)],
                capture_output=True, text=True, check=True, env=env_mm,
            )
            idx_mm = proc_mm.stdout.index("Config JSON (")
            cfg_mm = json.loads(proc_mm.stdout[proc_mm.stdout.index("\n", idx_mm) + 1:].strip())
            self.assertEqual(cfg_mm["vision"]["exe"], "/opt/bin/strata-vision")
            self.assertEqual(Path(cfg_mm["vision"]["mmproj"]).resolve(), mmproj_file.resolve())
            self.assertEqual(Path(cfg_mm["vision"]["model"]).resolve(), model_file.resolve())
            self.assertTrue(cfg_mm["vision"]["gpu"])
            self.assertEqual(cfg_mm["vision"]["max_tokens"], 1024)

            cfg_24_ll = dry_run(24, "--mode", "linger", "--lossless")
            for approx in ("--dense-requant", "--skip-weight", "--cache-bias", "--consensus-bias"):
                self.assertNotIn(approx, cfg_24_ll["args"])
            self.assertEqual(cfg_24_ll["parallel"], 2)

            cfg_64_fast = dry_run(64, "--mode", "linger", "--force-fast")
            self.assertEqual(P.flag_value(cfg_64_fast["args"], "--dense-requant"), "q4_k")
            self.assertEqual(P.flag_value(cfg_64_fast["args"], "--consensus-bias"), "0.8")

            # Explicit --mode linger-batch2 on 16 GB still yields full 32K 2-slot BasinKV QSA (pool 384, conv 1024)
            cfg_lb2 = dry_run(16, "--mode", "linger-batch2")
            a_lb2 = cfg_lb2["args"]
            self.assertEqual(P.flag_value(a_lb2, "--max-context"), "32768")
            self.assertEqual(cfg_lb2["parallel"], 2)
            self.assertEqual(cfg_lb2["max_active_decode"], 2)
            self.assertEqual(cfg_lb2["decode_quantum"], 8)
            self.assertIn("--basinkv", a_lb2)
            self.assertIn("--basinkv-qsa", a_lb2)
            self.assertEqual(P.flag_value(a_lb2, "--basinkv-index"), "sphere")
            self.assertEqual(P.flag_value(a_lb2, "--basinkv-kv-quant"), "wht_int4")
            self.assertEqual(P.flag_value(a_lb2, "--basinkv-hot-quant"), "q8_0")
            self.assertEqual(P.flag_value(a_lb2, "--basinkv-pool-mib"), "384")
            self.assertEqual(P.flag_value(a_lb2, "--conversation-cache-mib"), "1024")
            self.assertEqual(P.flag_value(a_lb2, "--batch-mtp"), "auto")
            self.assertEqual(P.flag_value(a_lb2, "--consensus-bias"), "0.8")
            self.assertEqual(P.flag_value(a_lb2, "--snap-dtype"), "fp16")
            self.assertEqual(a_lb2.count("--snap-dtype"), 1)

            # --save-profile passes exact strata-poly --expert-profile flag (and dry-run creates no dirs)
            profile_target = Path(td) / "new-profiles" / "expert-profile-linger.txt"
            cfg_prof = dry_run(16, "--mode", "linger", "--save-profile", str(profile_target))
            self.assertEqual(P.flag_value(cfg_prof["args"], "--expert-profile"), str(profile_target.resolve()))
            self.assertFalse(profile_target.parent.exists())

            cfg_multi = dry_run(16, "--mode", "multi")
            self.assertEqual(P.flag_value(cfg_multi["args"], "--max-context"), "32768")
            self.assertEqual(cfg_multi["parallel"], 2)
            self.assertIn("--basinkv", cfg_multi["args"])

            # single-lossless (16 GB) and >=48 GB linger disable approximation flags while keeping lossless KV caches
            for ram_gb, extra, exp_conv, exp_sp in (
                (16, ("--mode", "single-lossless"), "1024", "512"),
                (64, ("--mode", "linger"), "2048", "2048"),
                (256, ("--mode", "linger"), "8192", "8192"),
            ):
                cfg_ll = dry_run(ram_gb, *extra)
                for approx in ("--dense-requant", "--skip-weight", "--cache-bias",
                               "--prefill-cache-bias", "--prefill-cache-bias-max", "--consensus-bias"):
                    self.assertNotIn(approx, cfg_ll["args"])
                self.assertEqual(P.flag_value(cfg_ll["args"], "--conversation-cache-mib"), exp_conv)
                self.assertEqual(P.flag_value(cfg_ll["args"], "--shared-prefix-mib"), exp_sp)
                self.assertEqual(cfg_ll["effort_position"], "end")
                if ram_gb <= 24:
                    self.assertEqual(P.flag_value(cfg_ll["args"], "--snap-dtype"), "fp16")
                else:
                    self.assertNotIn("--snap-dtype", cfg_ll["args"])

    @unittest.skipIf(sys.platform == "win32", "run-qwen4.sh is a macOS Apple Silicon bash launcher")
    def test_run_qwen4_launcher_forwards_pin_dir_to_config_json(self):
        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "Qwen4-35B-A3B-00001-of-00002.gguf"
            model_file.write_bytes(b"GGUF")
            cache_dir = Path(td) / "cache"
            work_cwd = Path(td) / "caller-cwd"
            work_cwd.mkdir()
            env = {**os.environ, "POLYSTRATA_TEST_RAM_GB": "16", "POLYSTRATA_TEST_CHIP": "Apple M4"}

            def render_cfg(*extra: str, cwd: Path | None = None) -> tuple[str, dict]:
                proc = subprocess.run(
                    ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                     "--dry-run", "--mode", "linger", *extra],
                    capture_output=True, text=True, check=True, env=env,
                    cwd=str(cwd) if cwd is not None else None,
                )
                idx = proc.stdout.index("Config JSON (")
                raw = proc.stdout[proc.stdout.index("\n", idx) + 1:].strip()
                self.assertFalse(cache_dir.exists())
                return raw, json.loads(raw)

            def assert_canonical_pin_dir(cfg: dict, expected: str) -> None:
                args = cfg["args"]
                self.assertEqual(cfg.get("pin_dir"), expected)
                self.assertEqual(P.flag_value(args, "--pin-dir"), expected)
                self.assertEqual(args.count("--pin-dir"), 1, args)
                self.assertFalse(any(a.startswith("--pin-dir=") for a in args), args)

            # 1) Omitting --pin-dir leaves "pin_dir" absent from runtime JSON and engine args (opt-in preserved).
            _, cfg_base = render_cfg()
            self.assertNotIn("pin_dir", cfg_base)
            self.assertNotIn("--pin-dir", cfg_base["args"])
            self.assertFalse(any(a.startswith("--pin-dir=") for a in cfg_base["args"]))

            # 2) First-class `--pin-dir /custom/pins` emits matching JSON pin_dir and single two-token --pin-dir.
            _, cfg_first_class = render_cfg("--pin-dir", "/custom/pins")
            assert_canonical_pin_dir(cfg_first_class, "/custom/pins")

            # 3) Space-separated `-- --pin-dir /path/to/pins` populates cfg["pin_dir"] and keeps single canonical flag.
            _, cfg_space = render_cfg("--", "--pin-dir", "/path/to/pins")
            assert_canonical_pin_dir(cfg_space, "/path/to/pins")

            # 4) Equals form `-- --pin-dir=/path/to/eq-pins` is normalized to two-token `--pin-dir <path>`
            #    (strata-poly rejects `--pin-dir=` as unknown option).
            _, cfg_eq = render_cfg("--", "--pin-dir=/path/to/eq-pins")
            assert_canonical_pin_dir(cfg_eq, "/path/to/eq-pins")

            # 5) Relative `--pin-dir ./rel-pins` and `-- --pin-dir=./rel-eq-pins` resolve against caller cwd.
            _, cfg_rel_fc = render_cfg("--pin-dir", "./rel-pins", cwd=work_cwd)
            assert_canonical_pin_dir(cfg_rel_fc, str(work_cwd.resolve() / "rel-pins"))
            _, cfg_rel_eq = render_cfg("--", "--pin-dir=./rel-eq-pins", cwd=work_cwd)
            assert_canonical_pin_dir(cfg_rel_eq, str(work_cwd.resolve() / "rel-eq-pins"))

            # 6) Combined `--pin-dir /a/pins -- --pin-dir /b/pins`: last non-empty wins, single two-token flag.
            _, cfg_both = render_cfg("--pin-dir", "/a/pins", "--", "--pin-dir", "/b/pins")
            assert_canonical_pin_dir(cfg_both, "/b/pins")

            # 7) Combined `--pin-dir /a/pins -- --pin-dir ""`: trailing empty does not clobber earlier non-empty.
            _, cfg_keep = render_cfg("--pin-dir", "/a/pins", "--", "--pin-dir", "")
            assert_canonical_pin_dir(cfg_keep, "/a/pins")

            # 8) Multiple occurrences: last non-empty value wins, all raw --pin-dir[=] tokens normalized away.
            _, cfg_multi = render_cfg(
                "--", "--pin-dir", "/first/pins", "--pin-dir=/second/pins", "--pin-dir=", "--pin-dir", ""
            )
            assert_canonical_pin_dir(cfg_multi, "/second/pins")

            # 9) Empty/dangling `-- --pin-dir= --pin-dir` leaves "pin_dir" absent and strips broken tokens from args.
            _, cfg_empty = render_cfg("--", "--pin-dir=", "--pin-dir")
            self.assertNotIn("pin_dir", cfg_empty)
            self.assertNotIn("--pin-dir", cfg_empty["args"])
            self.assertFalse(any(a.startswith("--pin-dir=") for a in cfg_empty["args"]))


class _SubwordTok(ByteTokenizer):
    """Word/punctuation-level stand-in tokenizer (~3-4 chars/token) for testing realistic BPE-period
    repeating cycles (e.g. 65-85 token prose + structural-tag loops)."""

    _CHUNK_RE = re.compile(r"</?[A-Za-z_]+(?:=[A-Za-z_]+)?>|[A-Za-z0-9_]+|\s+|[^\sA-Za-z0-9_]+")

    def __init__(self):
        self._s2id: dict[str, int] = {}
        self._id2s: dict[int, str] = {}
        self._next = 1000

    def _intern(self, piece: str) -> int:
        tid = self._s2id.get(piece)
        if tid is None:
            tid = self._next
            self._next += 1
            self._s2id[piece] = tid
            self._id2s[tid] = piece
        return tid

    def encode_marked(self, text, parse_special=False, plain=()):
        out, marks, i = [], [], 0
        while i < len(text):
            matched_special = False
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    marks.append((i, len(out)))
                    matched_special = True
                    break
            if matched_special:
                continue
            nxt = len(text)
            for s in self.SPECIALS:
                if parse_special or s in self.ALWAYS:
                    pos = text.find(s, i)
                    if pos >= 0 and pos < nxt:
                        nxt = pos
            seg = text[i:nxt]
            for m in self._CHUNK_RE.finditer(seg):
                out.append(self._intern(m.group(0)))
            i = nxt
        return out, marks

    def decode(self, ids, errors="replace"):
        parts = []
        for t in ids:
            if t >= 1000:
                parts.append(self._id2s[t])
            elif t >= 256:
                parts.append(self.SPECIALS[t - 256])
            else:
                parts.append(bytes([t]).decode("utf-8", errors=errors))
        return "".join(parts)


class TestDegenerateLoopCircuitBreaker(unittest.TestCase):
    """Phase B: 3-bit malformed tool-call / orphan structural-tag loop guard + zero false-positive suite."""

    BASH_TOOLS = [{
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    }]
    WRITE_TOOLS = [{
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    }]

    def _serve_scripted(self, reply: str, *, thinking: bool = False, tok=None):
        tok = tok or ByteTokenizer()
        tpl = ChatTemplate(QWEN4_TPL)
        eng = MockEngine(tok, reply, max_context=32768)
        svc = Service(eng, tok, tpl, model_name="qwen4-35b-a3b")
        svc.effort_end = True
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        return svc, httpd, port

    def _post_raw(self, port: int, path: str, body: dict) -> tuple[int, str]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _get_text(self, port: int, path: str) -> str:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
            return resp.read().decode("utf-8")

    def test_malformed_tool_call_and_orphan_tag_loop_breaks_early_across_apis(self):
        # Exact Phase 3 live 3-bit IQ3_XXS failure: `<tool_call>bash>` followed by `</reasoning>`/`</think>` loop
        runaway = "<tool_call>bash>\n" + ("</reasoning>\n</think>\n" * 400)
        svc, httpd, port = self._serve_scripted(runaway)
        try:
            # 1) OpenAI Chat non-streaming -> stops cleanly well below 128 repeated tokens, finish_reason='length'
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                st, raw = self._post_raw(port, "/v1/chat/completions", {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": self.BASH_TOOLS,
                    "reasoning_effort": "none",
                    "max_tokens": 6144,
                })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertLessEqual(body["usage"]["completion_tokens"], 128)
            self.assertIn("[strata] degenerate loop guard triggered", out.getvalue())

            # 2) OpenAI Chat SSE streaming -> emits valid finish_reason='length' chunk and ends with [DONE]
            st, sse = self._post_raw(port, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 6144,
                "stream": True,
            })
            self.assertEqual(st, 200)
            self.assertIn("data: [DONE]", sse)
            chunks = [json.loads(line[6:]) for line in sse.splitlines()
                      if line.startswith("data: {")]
            self.assertTrue(any(c["choices"][0].get("finish_reason") == "length" for c in chunks), chunks)

            # 3) Anthropic /v1/messages -> clean max_tokens stop_reason (no crash)
            st, raw_anth = self._post_raw(port, "/v1/messages", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
                "max_tokens": 6144,
            })
            self.assertEqual(st, 200)
            anth = json.loads(raw_anth)
            self.assertEqual(anth["stop_reason"], "max_tokens")
            self.assertLessEqual(anth["usage"]["output_tokens"], 128)

            # 4) OpenAI /v1/responses -> clean incomplete status (max_output_tokens)
            st, raw_resp = self._post_raw(port, "/v1/responses", {
                "model": "qwen4-35b-a3b",
                "input": "hi",
                "reasoning": {"effort": "none"},
                "max_output_tokens": 6144,
            })
            self.assertEqual(st, 200)
            resp_obj = json.loads(raw_resp)
            self.assertEqual(resp_obj["status"], "incomplete")
            self.assertEqual(resp_obj["incomplete_details"]["reason"], "max_output_tokens")

            # 5) /metrics JSON and /metrics/prometheus expose degenerate_loop_aborts counter
            metrics = json.loads(self._get_text(port, "/metrics"))
            self.assertEqual(metrics["totals"]["degenerate_loop_aborts"], 4)
            prom = self._get_text(port, "/metrics/prometheus")
            self.assertIn("strata:degenerate_loop_aborts_total 4", prom)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_repeating_ngram_tag_loop_and_open_tool_call_loop_break_within_128_tokens(self):
        # A) Interstitial text between repeating tags (bypasses consecutive-tag check -> caught by 128-tok n-gram rule)
        tag_ngram_loop = "oops </reasoning> ok </think>\n" * 60   # 30-byte cycle -> 128 bytes in ByteTokenizer
        svc, httpd, port = self._serve_scripted(tag_ngram_loop)
        try:
            st, raw = self._post_raw(port, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertEqual(body["usage"]["completion_tokens"], 128)
            self.assertEqual(svc.totals["degenerate_loop_aborts"], 1)
        finally:
            httpd.shutdown()
            httpd.server_close()

        # B) Malformed `<tool_call>bash>` followed by non-tag repeating text -> caught within 128 repeated tokens
        malformed_prefix = "<tool_call>bash>\n"
        malformed_loop = malformed_prefix + ("echo hello && " * 80)
        svc2, httpd2, port2 = self._serve_scripted(malformed_loop)
        try:
            st, raw = self._post_raw(port2, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "run"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertLessEqual(body["usage"]["completion_tokens"], len(malformed_prefix) + 128)
            self.assertEqual(svc2.totals["degenerate_loop_aborts"], 1)
        finally:
            httpd2.shutdown()
            httpd2.server_close()

        # C) Realistic Phase 3 Turn 1 P0 failure: 65-85 token prose + `</reasoning>` + `<tool_call><function=bash>`
        #    repeating cycle WITHOUT prior malformed `<tool_call>bash>` -> caught by extended p<=128 rule at 3x period
        sw_tok = _SubwordTok()
        phase3_cycle = (
            "<tool_call>\n<function=bash>\n<parameter=command>\n"
            'teamhub message send --room general --text "Hello! How can I help you today?"\n'
            "</reasoning>The user said \"hi\" so I should greet them warmly and send a friendly message "
            "via teamhub right away without extra delay.\n\n"
        )
        cycle_len = len(sw_tok.encode(phase3_cycle, parse_special=True))
        self.assertTrue(65 <= cycle_len <= 85, f"expected 65..85 token cycle, got {cycle_len}")
        svc_p3, httpd_p3, port_p3 = self._serve_scripted(phase3_cycle * 30, tok=sw_tok)
        try:
            st, raw = self._post_raw(port_p3, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertEqual(body["usage"]["completion_tokens"], 3 * cycle_len)
            self.assertEqual(svc_p3.totals["degenerate_loop_aborts"], 1)
        finally:
            httpd_p3.shutdown()
            httpd_p3.server_close()

        # D) Realistic Phase 3 Turn 1 P0 failure with initial `<tool_call>bash>` AND alternating non-verbatim prose
        #    (so it never locks into a verbatim period) -> caught early by nested malformed tool-loop guard
        sw_tok2 = _SubwordTok()
        alt_a = (
            "<tool_call>\n<function=bash>\n<parameter=command>\n"
            'teamhub message send --text "Hi there, version A"\n'
            "</reasoning>The user greeted me with hi so let me reply cleanly via bash.\n"
        )
        alt_b = (
            "<tool_call>\n<function=bash>\n<parameter=command>\n"
            'teamhub message send --text "Hello again, version B"\n'
            "</reasoning>I noticed the user said hello so I will send a quick response now.\n"
        )
        non_verbatim_p3 = "<tool_call>bash>\n" + "".join(
            f"{alt_a if i % 2 == 0 else alt_b}note_{i}\n" for i in range(20)
        )
        svc_p3b, httpd_p3b, port_p3b = self._serve_scripted(non_verbatim_p3, tok=sw_tok2)
        try:
            st, raw = self._post_raw(port_p3b, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertLess(body["usage"]["completion_tokens"], 400)
            self.assertEqual(svc_p3b.totals["degenerate_loop_aborts"], 1)
        finally:
            httpd_p3b.shutdown()
            httpd_p3b.server_close()

        # E) Repeated reasoning inside `<think>...</think>` must NOT trigger the answering/tool-call loop guard
        #    and normal answer after `</think>` completes with finish_reason='stop'
        thinking_then_answer = ("step </reasoning> check\n" * 20) + "</think>All good, here is the answer."
        svc3, httpd3, port3 = self._serve_scripted(thinking_then_answer)
        try:
            st, raw = self._post_raw(port3, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "think"}],
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "stop")
            self.assertEqual(body["choices"][0]["message"]["content"], "All good, here is the answer.")
            self.assertEqual(svc3.totals["degenerate_loop_aborts"], 0)
        finally:
            httpd3.shutdown()
            httpd3.server_close()

    def test_zero_false_positives_on_valid_code_json_tables_assertions_and_prose(self):
        tok = ByteTokenizer()

        nested_code = (
            "function buildConfig(items: Array<Record<string, unknown>>): Record<string, unknown> {\n"
            + "".join(f"    if (items.length > {i}) {{\n" for i in range(12))
            + "        const nested = {{{{{{{{ value: 42 }}}}}}}};\n"
            + "        return nested;\n"
            + ("    }\n" * 12)
            + "}\n"
            + "def check_matrix():\n"
            + "".join(f"    assert compute_row({i}, {i + 1}) == {2 * i + 1}\n" for i in range(40))
            + "func handle(w http.ResponseWriter, r *http.Request) {\n"
            + "".join(f'    if r.Header.Get("X-Key-{i}") != "" {{\n        w.WriteHeader(200)\n    }}\n' for i in range(20))
            + "}\n"
        )
        long_json = json.dumps(
            [{"id": i, "name": f"worker_{i}", "status": "ok", "tags": ["a", "b"], "meta": {"n": i * 3}}
             for i in range(80)],
            indent=2,
        )
        # Even a JSON array with repeated identical entries in normal content must NEVER trigger
        repeated_json_content = "[\n" + '  {"ok": true, "value": 0},\n' * 40 + '  {"ok": true, "value": 0}\n]'
        markdown_table = (
            "| Metric | Before | After | Delta | Status |\n"
            "| --- | --- | --- | --- | --- |\n"
            + "".join(f"| Turn {i} latency | {10 + i}.2s | {1 + i % 5}.4s | -{80 + i % 10}% | PASS |\n"
                      for i in range(60))
        )
        html_and_prose = (
            "<div>" * 12 + "Hello world" + "</div>" * 12 + "\n\n"
            + "这是一段正常的中文技术说明，用于验证循环检测器不会误伤中文段落与技术文档。" * 3
            + "\nIn English, mentioning <tool_call> or </think> once in documentation is completely valid.\n"
        )
        valid_multi_tools = "".join(
            f"<tool_call>\n<function=bash>\n<parameter=command>ls -la /tmp/dir_{i}</parameter>\n</function>\n</tool_call>\n"
            for i in range(5)
        )

        # Valid repetitive JSON and markdown payloads inside a well-formed `write` tool call (`state="call"`)
        repetitive_json_fixture = "[\n" + '  {"status": "pending", "retries": 0},\n' * 25 + '  {"status": "pending", "retries": 0}\n]'
        repetitive_md_table = "| A | B | C |\n| --- | --- | --- |\n" + ("| TBD | TBD | TBD |\n" * 25)
        docs_with_tags_in_write = "\n".join(
            f"Example {i}: the parser ignores stray </reasoning> before a valid <tool_call> block for tool_{i}."
            for i in range(6)
        )

        # 1) Direct DegenerateLoopGuard stress test across all valid payloads (both byte and subword tokenizers)
        for tok_name, active_tok in (("byte", tok), ("subword", _SubwordTok())):
            for name, payload, state in (
                ("nested_code_and_assertions", nested_code, "content"),
                ("long_json_array", long_json, "content"),
                ("repeated_json_content", repeated_json_content, "content"),
                ("markdown_table", markdown_table, "content"),
                ("html_and_zh_en_prose", html_and_prose, "content"),
                ("valid_multi_tools", valid_multi_tools, "content"),
                ("braces_and_indent_in_tool", ("    " * 60) + ("}" * 160) + ("|---" * 50), "call"),
                ("valid_code_in_tool_call", nested_code, "call"),
                ("valid_json_in_tool_call", long_json, "call"),
                ("valid_table_in_tool_call", markdown_table, "call"),
                ("valid_write_25_repeated_json_rows", repetitive_json_fixture, "call"),
                ("valid_write_25_repeated_md_rows", repetitive_md_table, "call"),
                ("valid_write_docs_with_tag_examples", docs_with_tags_in_write, "call"),
            ):
                guard = DegenerateLoopGuard(active_tok)
                ids = active_tok.encode(payload, parse_special=True)
                for t in ids:
                    hit = guard.feed(t, active_tok.decode([t]), state=state)
                    self.assertIsNone(hit, f"false positive ({tok_name}) on {name}: {hit}")

        # 2) End-to-end HTTP checks for valid `write` tool calls with 25 repeated JSON objects,
        #    25 repeated markdown rows, and docs mentioning </reasoning>/<tool_call> -> finish_reason='tool_calls'
        for filename, content_body in (
            ("fixtures.json", repetitive_json_fixture),
            ("table.md", repetitive_md_table),
            ("docs/prompt.md", docs_with_tags_in_write),
        ):
            write_reply = (
                "<tool_call>\n<function=write>\n"
                f"<parameter=path>{filename}</parameter>\n"
                f"<parameter=content>\n{content_body}\n</parameter>\n"
                "</function>\n</tool_call>"
            )
            svc_w, httpd_w, port_w = self._serve_scripted(write_reply, tok=_SubwordTok())
            try:
                st, raw = self._post_raw(port_w, "/v1/chat/completions", {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": f"write {filename}"}],
                    "tools": self.WRITE_TOOLS,
                    "reasoning_effort": "none",
                    "max_tokens": 4096,
                })
                self.assertEqual(st, 200)
                body = json.loads(raw)
                self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls", f"false abort on {filename}")
                self.assertEqual(len(body["choices"][0]["message"]["tool_calls"]), 1)
                self.assertEqual(svc_w.totals["degenerate_loop_aborts"], 0)
            finally:
                httpd_w.shutdown()
                httpd_w.server_close()

        # 3) End-to-end HTTP check with valid bash tool call containing real code/JSON/table -> finish_reason='tool_calls'
        valid_call_reply = (
            "<tool_call>\n<function=bash>\n<parameter=command>\n"
            "cat <<'EOF'\n" + markdown_table[:800] + "\nEOF\n"
            "</parameter>\n</function>\n</tool_call>"
        )
        svc, httpd, port = self._serve_scripted(valid_call_reply)
        try:
            st, raw = self._post_raw(port, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "write table"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(len(body["choices"][0]["message"]["tool_calls"]), 1)
            self.assertEqual(svc.totals["degenerate_loop_aborts"], 0)
        finally:
            httpd.shutdown()
            httpd.server_close()

        # 3) An earlier unreadable <tool_call> followed by a valid tool call must not poison
        # subsequent normal repeated JSON content in `content` state.
        recovered_reply = (
            "<tool_call>\n<function=nonexistent_tool>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=bash>\n<parameter=command>echo ok</parameter>\n</function>\n</tool_call>\n"
            + repeated_json_content
        )
        svc, httpd, port = self._serve_scripted(recovered_reply)
        try:
            st, raw = self._post_raw(port, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "check"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(svc.totals["degenerate_loop_aborts"], 0)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
