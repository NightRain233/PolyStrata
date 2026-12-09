"""Focused tests for Qwen4 / Linger server defaults, thinking-budget safety guard,
Apple Silicon <= 24 GiB metal_poly_setup presets, and the portable run-qwen4.sh launcher.

    python -m pytest terminal/tests/terminal/test_qwen4_linger_opt.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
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

        p_omit = self.svc.render_prompt(msgs, tools, {})
        p_high = self.svc.render_prompt(msgs, tools, {"reasoning_effort": "high"})
        p_med = self.svc.render_prompt(msgs, tools, {"reasoning_effort": "medium"})
        p_none = self.svc.render_prompt(msgs, tools, {"reasoning_effort": "none"})
        p_off = self.svc.render_prompt(msgs, tools, {"enable_thinking": False})
        p_low = self.svc.render_prompt(msgs, tools, {"reasoning_effort": "low"})
        p_xhigh = self.svc.render_prompt(msgs, tools, {"reasoning_effort": "xhigh"})

        # Default/high/medium are identical and end with open <think>
        self.assertEqual(p_omit, p_high)
        self.assertEqual(p_omit, p_med)
        self.assertTrue(p_omit.startswith("<|im_start|>system\nReasoning effort is set to high."))
        self.assertTrue(p_omit.endswith("<|im_start|>assistant\n<think>"))

        # none/off share the EXACT SAME leading system + history prefix and end with closed <think></think>
        self.assertEqual(p_none, p_off)
        self.assertTrue(p_none.endswith("<|im_start|>assistant\n<think></think>"))

        # low and xhigh keep the EXACT SAME leading system + history prefix and place effort in trailing turn
        self.assertIn("<|im_start|>system\nReasoning effort is set to low.", p_low)
        self.assertTrue(p_low.endswith("<|im_start|>assistant\n<think>"))
        self.assertIn("<|im_start|>system\nReasoning effort is set to xhigh.", p_xhigh)
        self.assertTrue(p_xhigh.endswith("<|im_start|>assistant\n<think>"))

        # Token-for-token KV prefix alignment across ALL efforts up to the conversation boundary!
        ids_omit = self.svc.encode_prompt(msgs, tools, {})
        ids_none = self.svc.encode_prompt(msgs, tools, {"reasoning_effort": "none"})
        ids_low = self.svc.encode_prompt(msgs, tools, {"reasoning_effort": "low"})
        ids_xhigh = self.svc.encode_prompt(msgs, tools, {"reasoning_effort": "xhigh"})

        sys_end = self.svc._system_turn_end(ids_omit)
        self.assertIsNotNone(sys_end)
        self.assertGreater(sys_end, 256)
        for label, ids in (("none", ids_none), ("low", ids_low), ("xhigh", ids_xhigh)):
            self.assertEqual(self.svc._system_turn_end(ids), sys_end, label)
            self.assertEqual(ids[:sys_end], ids_omit[:sys_end], f"system prefix diverged for {label}")

        # Verify StrataEngine.turn_key() checkpoints BEFORE the trailing effort turn on strata-poly!
        eng = StrataEngine("strata-poly", [], lazy=True)
        eng.turn_ids = self.svc.turn_ids
        eng.effort_tail_ids = self.svc.engine.effort_tail_ids
        self.assertTrue(eng.effort_tail_ids)

        at_omit = int(eng.turn_key(ids_omit).split("=")[1])
        at_none = int(eng.turn_key(ids_none).split("=")[1])
        at_low = int(eng.turn_key(ids_low).split("=")[1])
        at_xhigh = int(eng.turn_key(ids_xhigh).split("=")[1])
        self.assertEqual((at_none, at_low, at_xhigh), (at_omit, at_omit, at_omit))
        self.assertEqual(ids_none[:at_none], ids_omit[:at_omit])
        self.assertEqual(ids_low[:at_low], ids_omit[:at_omit])
        self.assertEqual(ids_xhigh[:at_xhigh], ids_omit[:at_omit])

        # _head_prefix_ids (used by strata_prefix) stays aligned when effort_end=True and reasoning_effort='none'
        h_omit = self.svc._head_prefix_ids(msgs[:1], tools, {})
        h_none = self.svc._head_prefix_ids(msgs[:1], tools, {"reasoning_effort": "none"})
        h_low = self.svc._head_prefix_ids(msgs[:1], tools, {"reasoning_effort": "low"})
        self.assertEqual(h_none, h_omit)
        self.assertEqual(h_low, h_omit)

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
        self.assertEqual(P.flag_value(args_16, "--shared-prefix-dir"), "/tmp/qwen4-pack/shared-prefix")
        self.assertEqual(P.flag_value(args_16, "--conversation-cache-mib"), "1024")
        self.assertEqual(P.flag_value(args_16, "--conversation-cache-min-free-mib"), "1024")
        self.assertEqual(P.flag_value(args_16, "--prefill-cache-bias"), "1.0")
        self.assertEqual(P.flag_value(args_16, "--prefill-cache-bias-max"), "2048")
        self.assertIn("--prefill-prefetch", args_16)
        self.assertEqual(cfg_16["effort_position"], "end")
        self.assertEqual(cfg_16["reasoning_budget_tokens"], 1024)
        self.assertEqual(plan_16["profile"], "fast")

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

        # >= 48 GB Mac lossless behavior must NOT regress (no fast bias/requant/forced budget cap)
        plan_48 = P.recommend_poly_args(
            {"chip": "Apple M4 Max", "ram_gb": 48.0, "perf_cores": 12},
            family="qwen4", model="UD-Q4_K_XL", model_spec=self.qwen4_q4_spec,
            context=16384, parallel=1, draft=True, profile="fast",
        )
        self.assertEqual(plan_48["regime"], "all_cached")
        for forbidden in ("--dense-requant", "--cache-bias", "--prefill-cache-bias",
                          "--prefill-cache-bias-max", "--conversation-cache-mib", "--basinkv"):
            self.assertNotIn(forbidden, plan_48["args"])
        self.assertNotIn("reasoning_budget_tokens", plan_48["cfg_updates"])

    def test_run_qwen4_launcher_dry_run_modes_and_ram_scaling(self):
        self.assertTrue(RUN_QWEN4_SH.is_file(), f"missing launcher: {RUN_QWEN4_SH}")
        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "Qwen4-35B-A3B-00001-of-00002.gguf"
            model_file.write_bytes(b"GGUF")
            cache_dir = Path(td) / "cache"

            def dry_run(ram_gb: int, *extra: str) -> dict:
                env = {**os.environ, "POLYSTRATA_TEST_RAM_GB": str(ram_gb)}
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
                return json.loads(json_text)

            for mode in ("linger", "multi", "single"):
                cfg = dry_run(16, "--mode", mode)
                args = cfg["args"]
                self.assertEqual(cfg["arch"], "qwen4exp")
                self.assertEqual(cfg["effort_position"], "end")
                self.assertEqual(cfg["reasoning_budget_tokens"], 1024)
                self.assertEqual(cfg["shared_prefix_mib"], 512)
                self.assertEqual(P.flag_value(args, "--shared-prefix-mib"), "512")
                self.assertIsNotNone(P.flag_value(args, "--shared-prefix-dir"))
                self.assertEqual(P.flag_value(args, "--conversation-cache-mib"), "1024")
                self.assertEqual(P.flag_value(args, "--conversation-cache-min-free-mib"), "1024")
                self.assertEqual(P.flag_value(args, "--prefill-cache-bias"), "1.0")
                self.assertEqual(P.flag_value(args, "--prefill-cache-bias-max"), "2048")
                self.assertIn("--prefill-prefetch", args)

            # linger mode defaults to 24K Q8_0 KV; multi mode defaults to 32K BasinKV + parallel=2
            cfg_linger = dry_run(16, "--mode", "linger")
            self.assertEqual(P.flag_value(cfg_linger["args"], "--max-context"), "24576")
            self.assertEqual(P.flag_value(cfg_linger["args"], "--kv"), "q8_0")
            self.assertNotIn("--basinkv", cfg_linger["args"])

            cfg_multi = dry_run(16, "--mode", "multi")
            self.assertEqual(P.flag_value(cfg_multi["args"], "--max-context"), "32768")
            self.assertEqual(cfg_multi["parallel"], 2)
            self.assertIn("--basinkv", cfg_multi["args"])

            # single-lossless & 64 GB Mac disable 16 GB approximation flags while keeping lossless KV caches
            for ram_gb, extra in ((16, ("--mode", "single-lossless")), (64, ("--mode", "linger"))):
                cfg_ll = dry_run(ram_gb, *extra)
                for approx in ("--dense-requant", "--skip-weight", "--cache-bias",
                               "--prefill-cache-bias", "--prefill-cache-bias-max"):
                    self.assertNotIn(approx, cfg_ll["args"])
                self.assertEqual(P.flag_value(cfg_ll["args"], "--conversation-cache-mib"), "1024")
                self.assertEqual(P.flag_value(cfg_ll["args"], "--shared-prefix-mib"), "512")
                self.assertEqual(cfg_ll["effort_position"], "end")


if __name__ == "__main__":
    unittest.main()
