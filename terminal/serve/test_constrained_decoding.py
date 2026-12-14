"""Constrained decoding (grammar-guided JSON output) protocol, incremental SSE streaming, /v1/status,
thinking-mode trigger handoffs, Inkling 2 / Flint / Qwen4 support, /v1/responses, ReplicaEngine, and
StrataEngine subprocess wire-protocol tests."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_REAL_POPEN = subprocess.Popen

from serve import frontend, structured  # noqa: E402
from serve.frontend import (  # noqa: E402
    INK_END,
    INK_MSG,
    INK_STOP,
    INK_TEXT_OPEN,
    ChatTemplate,
    InklingOutputParser,
    JsonOutputParser,
    OutputParser,
)
from serve.replicas import ReplicaEngine  # noqa: E402
from serve.server import (  # noqa: E402
    GRAMMAR_BAN_KEY,
    GRAMMAR_KEY,
    GRAMMAR_SPEC_KEY,
    GRAMMAR_TRIG_KEY,
    REASONING_WRAP_UP,
    ByteTokenizer,
    ClientGone,
    EngineDied,
    EngineSilent,
    GpuBusy,
    QueueWaitExpired,
    Service,
    StrataEngine,
    serve,
)
from serve.test_inkling import FullInklingTokens, model_template as inkling_template  # noqa: E402
from serve.test_thinking_hold import ThinkTokenizer  # noqa: E402

SCHEMA_SIMPLE = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "count": {"type": "integer"},
    },
    "required": ["answer", "count"],
    "additionalProperties": False,
}
FORMAT_SIMPLE = {
    "type": "json_schema",
    "json_schema": {"name": "simple", "strict": True, "schema": SCHEMA_SIMPLE},
}
EXEC_TOOL = [{
    "type": "function",
    "function": {
        "name": "exec_command",
        "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    },
}]


class GrammarMockEngine:
    """In-process engine stub advertising `grammar=1` and recording GSTOP / GCOMP / GEN sampling keys."""

    def __init__(self, tok, script: str | list[str], *, max_context: int = 16384, grammar: int = 1,
                 fail_reason: str | None = None, compile_ms: float = 4.2, stop_token: str = "<|im_end|>",
                 multi_pass_fn=None):
        self.tok = tok
        self.max_context = max_context
        self.info = {"grammar": grammar, "engine": "0.1.66"} if grammar is not None else {"engine": "0.1.66"}
        self.gen = 1
        self.fail_reason = fail_reason
        self.compile_ms = compile_ms
        self.multi_pass_fn = multi_pass_fn
        end = tok.encode(stop_token, parse_special=True)
        self.end_ids = end
        self.scripts = [tok.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str) else script)]
        self.turns = 0
        self.gstop_calls: list[tuple[int, ...]] = []
        self.gcomp_calls: list[tuple[str, str, bool, str]] = []
        self.compiled: dict[str, str] = {}
        self.synced_stops: tuple[int, ...] = ()
        self.gen_calls: list[dict] = []
        self.last: dict = {}

    def alive(self) -> bool:
        return True

    def is_grammar_compiled(self, gid: str, stop_ids=None) -> bool:
        if stop_ids:
            norm = tuple(sorted({int(i) for i in stop_ids}))
            if self.synced_stops != norm:
                return False
        return gid in self.compiled

    def touch_compiled_grammar(self, gid: str) -> None:
        pass

    def sync_grammar_stops(self, stop_ids) -> bool:
        ids = tuple(sorted({int(i) for i in stop_ids}))
        if self.synced_stops and self.synced_stops != ids:
            self.compiled.clear()
        self.synced_stops = ids
        self.gstop_calls.append(ids)
        return True

    def compile_grammar(self, gid: str, kind: str, strict: bool | int, schema_json: str, stop_ids=None):
        if (self.info or {}).get("grammar") != 1:
            return False, "grammar disabled", 0.0
        if stop_ids:
            self.sync_grammar_stops(stop_ids)
        if gid in self.compiled:
            return True, None, 0.0
        self.gcomp_calls.append((gid, kind, bool(strict), schema_json))
        if self.fail_reason is not None:
            return False, self.fail_reason, 0.0
        self.compiled[gid] = schema_json
        return True, None, self.compile_ms

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        s = dict(sampling or {})
        self.gen_calls.append({
            "ids": list(ids),
            "max_new": int(max_new),
            "sampling": s,
            "grammar": s.get(GRAMMAR_KEY),
            "gtrig": s.get(GRAMMAR_TRIG_KEY),
            "gban": s.get(GRAMMAR_BAN_KEY),
            "spec": s.get(GRAMMAR_SPEC_KEY),
            "keys": StrataEngine.sampling_keys(s),
        })
        if self.multi_pass_fn is not None:
            seq = self.multi_pass_fn(list(ids), s, len(self.gen_calls) - 1)
        else:
            seq = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        sent = 0
        finish = "length"
        for t in seq[:max_new]:
            if cancel.is_set():
                finish = "cancel"
                break
            sent += 1
            if t in self.end_ids:
                finish = "stop"
                yield t
                break
            yield t
        self.last = {"generated": sent, "prompt_tokens": len(ids), "prompt_ms": 1.0, "decode_ms": 2.0, "finish": finish}


def _http_request(base: str, path: str, body=None, headers=None):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8") if body is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=15)
    except urllib.error.HTTPError as err:
        resp = err
    with resp:
        raw = resp.read().decode("utf-8")
        ctype = resp.headers.get("Content-Type", "")
        return resp.status, raw if "event-stream" in ctype else json.loads(raw)


def _parse_openai_sse(raw: str) -> list[dict]:
    out = []
    for line in raw.splitlines():
        if line.startswith("data: ") and line[6:] != "[DONE]":
            out.append(json.loads(line[6:]))
    return out


def _parse_responses_sse(raw: str) -> list[dict]:
    out = []
    for line in raw.splitlines():
        if line.startswith("data: {"):
            out.append(json.loads(line[6:]))
    return out


# ---------------------------------------------------------------------------------------------- fake engine script
FAKE_GRAMMAR_ENGINE = r"""
import json, os, sys, threading, time

args = sys.argv[1:]
log_path = args[args.index("--log") + 1]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
miss_once_file = args[args.index("--miss-once") + 1] if "--miss-once" in args else ""
hang_gstop = "--hang-gstop" in args
hang_gcomp = "--hang-gcomp" in args
step_s = float(args[args.index("--step") + 1]) if "--step" in args else 0.0
reply_text = args[args.index("--reply") + 1] if "--reply" in args else '{"ok":true}'
reply_toks = list(reply_text.encode("utf-8")) + [257]

log = open(log_path, "a", encoding="utf-8")
wlock = threading.Lock()
stdin = sys.stdin.buffer

def emit(line):
    with wlock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

def note(msg):
    log.write(msg + "\n")
    log.flush()

info = "INFO engine=0.1.66 grammar=1" + (f" batch_slots={slots}" if slots else "")
emit(info)
emit("READY 4096 stop")

grammars = {}
stop_tokens = None
miss_done = set()
active = {}
active_lock = threading.Lock()
stop_ev = threading.Event()
slot_stopped = set()

def check_miss_once(gid):
    if not miss_once_file or not os.path.exists(miss_once_file):
        return False
    want = open(miss_once_file, "r", encoding="utf-8").read().strip()
    if want == gid and gid not in miss_done:
        miss_done.add(gid)
        grammars.pop(gid, None)
        return True
    return False

def parse_kv(parts):
    kv = {}
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            kv[k] = v
    return kv

def batch_loop():
    while True:
        time.sleep(max(0.005, step_s))
        with active_lock:
            keys = list(active.keys())
        for b in keys:
            with active_lock:
                st = active.get(b)
                if st is None:
                    continue
                if b in slot_stopped:
                    slot_stopped.discard(b)
                    del active[b]
                    emit(f"BDONE {b} {st['out']} cancel 1 1 0 0")
                    continue
                rem = st["rem"]
                if not rem or st["out"] >= st["max_new"]:
                    del active[b]
                    emit(f"BDONE {b} {st['out']} length 1 1 0 0")
                    continue
                t = rem.pop(0)
                st["out"] += 1
                emit(f"BT {b} {t}")
                if t == 257 or st["out"] >= st["max_new"]:
                    fin = "stop" if t == 257 else "length"
                    del active[b]
                    emit(f"BDONE {b} {st['out']} {fin} 1 1 0 0")

if slots:
    threading.Thread(target=batch_loop, daemon=True).start()

while True:
    raw_line = stdin.readline()
    if not raw_line:
        break
    line = raw_line.decode("utf-8", "replace").strip()
    if not line:
        continue
    parts = line.split()
    cmd = parts[0]
    if cmd == "GSTOP":
        raw_stops = parts[1] if len(parts) > 1 else ""
        if stop_tokens is not None and stop_tokens != raw_stops:
            grammars.clear()
        stop_tokens = raw_stops
        note(f"GSTOP {raw_stops}")
        if hang_gstop:
            time.sleep(60)
        emit("GSTOP_OK")
    elif cmd == "GCOMP":
        gid, kind, strict, blen = parts[1], parts[2], parts[3], int(parts[4])
        payload = bytearray()
        while len(payload) < blen:
            chunk = stdin.read(blen - len(payload))
            if not chunk:
                break
            payload.extend(chunk)
        text = bytes(payload).decode("utf-8")
        obj = json.loads(text)
        note(f"GCOMP {gid} {kind} {strict} {len(payload)} {text}")
        if hang_gcomp:
            time.sleep(60)
        if "patternProperties" in obj:
            emit(f"GCOMP_ERR {gid} unsupported patternProperties")
        else:
            grammars[gid] = text
            emit(f"GCOMP_OK {gid} 2.5")
    elif cmd == "STOP":
        stop_ev.set()
    elif cmd == "BSTOP":
        with active_lock:
            slot_stopped.add(int(parts[1]))
    elif cmd == "GEN":
        max_new = int(parts[1])
        kv = parse_kv(parts[2:-1])
        gid = kv.get("grammar")
        note(f"GEN grammar={gid} gtrig={kv.get('gtrig')} gban={kv.get('gban')}")
        if gid and (check_miss_once(gid) or gid not in grammars):
            emit(f"ERR grammar_miss {gid}")
            continue
        stop_ev.clear()
        out = 0
        fin = "length"
        for t in reply_toks[:max_new]:
            if stop_ev.is_set():
                fin = "cancel"
                break
            emit(f"T {t}")
            out += 1
            if t == 257:
                fin = "stop"
                break
            if step_s:
                time.sleep(step_s)
        emit(f"DONE {out} 4 1.0 2.0 {fin} 0 0 0")
    elif cmd == "BGEN":
        slot = int(parts[1])
        max_new = int(parts[2])
        kv = parse_kv(parts[3:-1])
        gid = kv.get("grammar")
        note(f"BGEN slot={slot} grammar={gid} gtrig={kv.get('gtrig')} gban={kv.get('gban')}")
        if gid and (check_miss_once(gid) or gid not in grammars):
            emit(f"ERR grammar_miss {gid}")
            continue
        toks = list(reply_toks[:max_new])
        if not toks:
            emit("DONE 0 4 1.0 1.0 length 0 0 0")
            emit(f"BADM {slot} 0")
            continue
        first = toks.pop(0)
        emit(f"T {first}")
        cont = 1 if (first != 257 and max_new > 1 and toks) else 0
        fin = "stop" if first == 257 else ("length" if not cont else "admit")
        if cont:
            with active_lock:
                active[slot] = {"rem": toks, "max_new": max_new, "out": 1}
        emit(f"DONE 1 4 1.0 1.0 {fin} 0 0 0")
        emit(f"BADM {slot} {cont}")
"""


# ---------------------------------------------------------------------------------------------- 1. structured.py
class StructuredMetadataTests(unittest.TestCase):
    def test_json_object_and_schema_metadata_and_repairing_propagation(self):
        msgs = [{"role": "user", "content": "hi"}]
        _, v_obj = structured.prepare_format({"type": "json_object"}, msgs)
        want_obj_json = '{"type":"object"}'
        want_obj_gid = hashlib.sha256(f"json_object:0:{want_obj_json}".encode("utf-8")).hexdigest()[:16]
        self.assertEqual(v_obj.grammar_kind, "json_object")
        self.assertEqual(v_obj.grammar_schema, {"type": "object"})
        self.assertEqual(v_obj.grammar_schema_json, want_obj_json)
        self.assertFalse(v_obj.grammar_strict)
        self.assertEqual(v_obj.grammar_gid, want_obj_gid)
        self.assertFalse(v_obj.repair_escapes)

        uni_schema = {
            "type": "object",
            "properties": {"label": {"type": "string", "description": "温度℃"}},
            "required": ["label"],
            "additionalProperties": False,
        }
        fmt_strict = {"type": "json_schema", "json_schema": {"name": "u", "strict": True, "schema": uni_schema}}
        fmt_loose = {"type": "json_schema", "json_schema": {"name": "u", "strict": False, "schema": uni_schema}}
        _, v_strict = structured.prepare_format(fmt_strict, msgs)
        _, v_loose = structured.prepare_format(fmt_loose, msgs)
        want_json = json.dumps(uni_schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self.assertEqual(v_strict.grammar_schema_json, want_json)
        self.assertIn("温度℃", v_strict.grammar_schema_json)
        self.assertTrue(v_strict.grammar_strict)
        self.assertFalse(v_loose.grammar_strict)
        self.assertNotEqual(v_strict.grammar_gid, v_loose.grammar_gid)
        self.assertEqual(
            v_strict.grammar_gid,
            hashlib.sha256(f"json_schema:1:{want_json}".encode("utf-8")).hexdigest()[:16],
        )

        # _Repairing wrapper propagates every grammar_* attribute cleanly
        _, v_rep = structured.prepare_format({**fmt_strict, "repair_latex_escapes": True}, msgs)
        self.assertTrue(v_rep.repair_escapes)
        self.assertEqual(v_rep.grammar_kind, "json_schema")
        self.assertEqual(v_rep.grammar_strict, True)
        self.assertEqual(v_rep.grammar_schema_json, want_json)
        self.assertEqual(v_rep.grammar_gid, v_strict.grammar_gid)

        # Works identically when jsonschema is unavailable (_ObjectOnly fallback)
        with mock.patch.object(structured, "_jsonschema", False):
            _, v_no_js = structured.prepare_format(fmt_strict, msgs)
            self.assertEqual(v_no_js.grammar_gid, v_strict.grammar_gid)
            self.assertEqual(v_no_js.grammar_kind, "json_schema")
            self.assertTrue(v_no_js.grammar_strict)

        # Slotted third-party jsonschema validator object is wrapped cleanly without monkey-patching
        class _SlottedValidator:
            __slots__ = ("schema",)

            def __init__(self, schema, registry=None):
                self.schema = schema

            @staticmethod
            def check_schema(schema):
                pass

            def iter_errors(self, value):
                return iter(())

        class _FakeValidators:
            @staticmethod
            def validator_for(schema):
                return _SlottedValidator

        fake_modules = (_FakeValidators, ValueError, lambda retrieve=None: None, KeyError)
        with mock.patch.object(structured, "_jsonschema", fake_modules):
            _, v_slotted = structured.prepare_format(fmt_strict, msgs)
            self.assertEqual(v_slotted.grammar_gid, v_strict.grammar_gid)
            self.assertEqual(list(v_slotted.iter_errors({"label": "ok"})), [])
            self.assertFalse(hasattr(v_slotted.inner, "grammar_gid"))


# ---------------------------------------------------------------------------------------------- 2. OutputParser(plain_content)
class PlainContentParserTests(unittest.TestCase):
    def test_emits_tool_and_think_tags_verbatim_with_zero_holdback(self):
        payload = '{"html":"<tool_call><function=x></think><invoke name=\\"a\\">","nl":"a\\nb"}\n'
        p = OutputParser(thinking=False, tools=None, plain_content=True)
        emitted = []
        for ch in payload:
            evs = p.feed(ch)
            # Zero holdback: every character after leading-newline state clears emits immediately
            self.assertEqual(len(evs), 1, f"held back on {ch!r}")
            self.assertEqual(evs[0].kind, "content")
            self.assertEqual(evs[0].text, ch)
            emitted.append(evs[0].text)
        self.assertEqual(p.finish(), [])
        self.assertEqual("".join(emitted), payload)

    def test_still_processes_opening_and_leading_newlines_after_think_end(self):
        # Thinking -> </think>\n\n -> JSON containing literal </think> and <tool_call>
        p = OutputParser(thinking=True, plain_content=True)
        stream = 'plan</think>\n\n{"tag":"</think><tool_call>"}'
        got_r, got_c = [], []
        for ch in stream:
            for ev in p.feed(ch):
                (got_r if ev.kind == "reasoning" else got_c).append(ev.text)
        for ev in p.finish():
            (got_r if ev.kind == "reasoning" else got_c).append(ev.text)
        self.assertEqual("".join(got_r), "plan")
        self.assertEqual("".join(got_c), '{"tag":"</think><tool_call>"}')

        # Flint opening <think>...</think> + JSON
        pf = OutputParser(thinking=True, call_format="glm", opened=False, plain_content=True)
        got_r, got_c = [], []
        for ch in '<think>thought</think>\n{"k":"<tool_call>"}':
            for ev in pf.feed(ch):
                (got_r if ev.kind == "reasoning" else got_c).append(ev.text)
        for ev in pf.finish():
            (got_r if ev.kind == "reasoning" else got_c).append(ev.text)
        self.assertEqual("".join(got_r), "thought")
        self.assertEqual("".join(got_c), '{"k":"<tool_call>"}')

        # Flint direct JSON (model skips <think>)
        pf2 = OutputParser(thinking=True, call_format="glm", opened=False, plain_content=True)
        evs = [ev for ch in '{"direct":true}' for ev in pf2.feed(ch)] + pf2.finish()
        self.assertEqual("".join(ev.text for ev in evs if ev.kind == "content"), '{"direct":true}')

    def test_fast_path_ok_and_subclass_init_accepts_plain_content(self):
        p = OutputParser(thinking=False, tools=[{"name": "x"}], recover=True, plain_content=True)
        self.assertFalse(p.fast_path_ok("content"))  # self.lead is True initially
        p.feed("{")
        self.assertTrue(p.fast_path_ok("content"))   # fast_path_ok even with recover+schemas

        jp = JsonOutputParser(thinking=False, plain_content=True)
        self.assertTrue(jp.plain_content)
        evs = jp.feed('{"x":"<tool_call>"}') + jp.finish()
        self.assertEqual("".join(e.text for e in evs), '{"x":"<tool_call>"}')

        ip = InklingOutputParser(thinking=False, opened=True, plain_content=True)
        self.assertTrue(ip.plain_content)
        self.assertEqual(ip.state, "text")

    def test_plain_content_disables_quotes_end_so_unclosed_quote_or_backtick_never_swallows_json(self):
        # Finding 2: non-compact function models (Qwen3.5/3.6) with unclosed quote or odd backtick before
        # `</think>{"answer":"ok"}` must transition cleanly to content under constrained decoding.
        for stream, want_r in (
            ('say "hello</think>{"answer":"ok"}', 'say "hello'),
            ('use `x</think>{"answer":"ok"}', 'use `x'),
            ('check `code\n</think>{"answer":"ok"}', 'check `code\n'),
        ):
            for step in (1, 5, len(stream)):
                with self.subTest(stream=stream, step=step):
                    p = OutputParser(thinking=True, call_format="function", compact_think=False, plain_content=True)
                    self.assertFalse(p.quotes_end)
                    evs = [e for i in range(0, len(stream), step) for e in p.feed(stream[i:i + step])] + p.finish()
                    got_r = "".join(e.text for e in evs if e.kind == "reasoning")
                    got_c = "".join(e.text for e in evs if e.kind == "content")
                    self.assertEqual(got_r, want_r)
                    self.assertEqual(got_c, '{"answer":"ok"}')

    def test_inkling_plain_content_preserves_literal_control_tags_with_zero_holdback(self):
        # Finding 3: literal Inkling tags inside JSON strings are never stripped or split into reasoning
        payload = '{"doc":"uses <|end_message|> and <|message_model|><|content_thinking|>oops"}'
        # 1) opened=True (thinking OFF): char-by-char zero holdback (even on '<')
        p_off = InklingOutputParser(thinking=False, opened=True, plain_content=True)
        emitted = []
        for ch in payload:
            evs = p_off.feed(ch)
            self.assertEqual(len(evs), 1, f"held back on {ch!r}")
            self.assertEqual(evs[0].kind, "content")
            self.assertEqual(evs[0].text, ch)
            emitted.append(evs[0].text)
        self.assertEqual(p_off.finish(), [])
        self.assertEqual("".join(emitted), payload)

        # 2) opened=False (thinking ON): transitions from reasoning -> <|content_text|> -> verbatim JSON
        full = f"{INK_MSG}<|content_thinking|>plan{INK_END}{INK_MSG}<|content_text|>{payload}"
        for step in (1, 7, len(full)):
            with self.subTest(step=step):
                p_on = InklingOutputParser(thinking=True, opened=False, plain_content=True)
                evs = [e for i in range(0, len(full), step) for e in p_on.feed(full[i:i + step])] + p_on.finish()
                got_r = "".join(e.text for e in evs if e.kind == "reasoning")
                got_c = "".join(e.text for e in evs if e.kind == "content")
                self.assertEqual(got_r, "plan")
                self.assertEqual(got_c, payload)


# ---------------------------------------------------------------------------------------------- 3. HTTP / Service integration
class ConstrainedDecodingHTTPTests(unittest.TestCase):
    def start_server(self, engine, tok=None, template_path=None):
        tok = tok or ThinkTokenizer()
        tpl = template_path or (Path(__file__).parent / "chat_template.jinja")
        tpl_obj = tpl if isinstance(tpl, ChatTemplate) else ChatTemplate(tpl)
        svc = Service(engine, tok, tpl_obj)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return svc, f"http://127.0.0.1:{httpd.server_address[1]}"

    def test_v1_status_and_kill_switch_and_split_hy4_guards(self):
        tok = ThinkTokenizer()
        eng_on = GrammarMockEngine(tok, '{"answer":"ok","count":1}', grammar=1)
        svc, base = self.start_server(eng_on, tok)
        code, st = _http_request(base, "/v1/status")
        self.assertEqual(code, 200)
        self.assertEqual(st["structured_output"], {
            "formats": ["json_object", "json_schema"],
            "method": "constrained_decoding",
            "constrained_decoding": True,
            "stream_buffered": False,
        })

        # Env kill switch disables constrained decoding immediately (0 / false / off / no)
        for off_val in ("0", "false", "FALSE", " off ", "no"):
            with self.subTest(env=off_val), mock.patch.dict(os.environ, {"STRATA_CONSTRAINED_DECODING": off_val}):
                _, st_off = _http_request(base, "/v1/status")
                self.assertEqual(st_off["structured_output"], {
                    "formats": ["json_object", "json_schema"],
                    "method": "prompt_and_validate",
                    "constrained_decoding": False,
                    "stream_buffered": True,
                })

        # grammar=0 and absent grammar report prompt_and_validate
        for gval in (0, None):
            eng = GrammarMockEngine(tok, '{"answer":"ok","count":1}', grammar=gval)
            svc.engine = eng
            _, st_g = _http_request(base, "/v1/status")
            self.assertEqual(st_g["structured_output"]["method"], "prompt_and_validate")
            self.assertFalse(st_g["structured_output"]["constrained_decoding"])
            self.assertTrue(st_g["structured_output"]["stream_buffered"])

        # split_engine / hy4_engine NEVER enable constrained decoding or emit grammar keys
        for flag in ("split_engine", "hy4_engine"):
            eng = GrammarMockEngine(tok, '{"answer":"ok","count":1}', grammar=1)
            setattr(eng, flag, True)
            svc.engine = eng
            self.assertFalse(svc.supports_constrained_decoding())
            _, st_f = _http_request(base, "/v1/status")
            self.assertFalse(st_f["structured_output"]["constrained_decoding"])

        sample = {GRAMMAR_KEY: "0123456789abcdef", GRAMMAR_TRIG_KEY: "258", GRAMMAR_BAN_KEY: "259"}
        self.assertIn("grammar=0123456789abcdef", StrataEngine.sampling_keys(sample))
        self.assertIn("gtrig=258", StrataEngine.sampling_keys(sample))
        self.assertIn("gban=259", StrataEngine.sampling_keys(sample))
        self.assertNotIn("grammar=", StrataEngine.sampling_keys(sample, hy4=True))
        self.assertNotIn("grammar=", StrataEngine.sampling_keys(sample, split=True))
        self.assertNotIn("gtrig=", StrataEngine.sampling_keys(sample, split=True))
        self.assertNotIn("gban=", StrataEngine.sampling_keys(sample, split=True))

    def test_true_incremental_sse_streaming_usage_and_max_tokens_truncation(self):
        tok = ThinkTokenizer()
        payload = '{"answer":"streaming works token by token","count":42}'
        eng = GrammarMockEngine(tok, payload, grammar=1)
        svc, base = self.start_server(eng, tok)

        # 1) Streaming with stream_options.include_usage: true -> multiple incremental delta.content chunks!
        req = {
            "messages": [{"role": "user", "content": "Give JSON"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        code, raw = _http_request(base, "/v1/chat/completions", req)
        self.assertEqual(code, 200)
        self.assertIn("data: [DONE]", raw)
        chunks = _parse_openai_sse(raw)
        content_chunks = [c["choices"][0]["delta"]["content"] for c in chunks
                          if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        self.assertGreater(len(content_chunks), 5, f"expected incremental deltas, got {content_chunks!r}")
        self.assertEqual("".join(content_chunks), payload)
        # Separate final usage chunk with choices: []
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertIn("usage", chunks[-1])
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("usage", chunks[-2])
        # Wire check: GCOMP once, no gtrig when thinking=False
        self.assertEqual(len(eng.gcomp_calls), 1)
        self.assertEqual(len(eng.gen_calls), 1)
        self.assertIsNotNone(eng.gen_calls[0]["grammar"])
        self.assertIsNone(eng.gen_calls[0]["gtrig"])

        # 2) Second identical schema hits cache (no second GCOMP)
        code2, reply2 = _http_request(base, "/v1/chat/completions", {**req, "stream": False})
        self.assertEqual(code2, 200)
        self.assertEqual(json.loads(reply2["choices"][0]["message"]["content"]), json.loads(payload))
        self.assertEqual(reply2["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(eng.gcomp_calls), 1)

        # 3) max_tokens truncation mid-JSON -> finish_reason="length" in BOTH streaming and non-streaming!
        code_s, raw_trunc = _http_request(base, "/v1/chat/completions", {**req, "max_tokens": 8})
        self.assertEqual(code_s, 200)
        tchunks = _parse_openai_sse(raw_trunc)
        self.assertNotIn("structured_output_failed", raw_trunc)
        t_content = "".join(c["choices"][0]["delta"].get("content", "") for c in tchunks if c.get("choices"))
        self.assertEqual(t_content, payload[:8])
        self.assertEqual(tchunks[-2]["choices"][0]["finish_reason"], "length")
        self.assertEqual(tchunks[-1]["choices"], [])
        self.assertIn("usage", tchunks[-1])

        code_ns, reply_trunc = _http_request(base, "/v1/chat/completions", {**req, "stream": False, "max_tokens": 8})
        self.assertEqual(code_ns, 200)
        self.assertEqual(reply_trunc["choices"][0]["finish_reason"], "length")
        self.assertEqual(reply_trunc["choices"][0]["message"]["content"], payload[:8])

    def test_gcomp_err_degrades_safely_to_prompt_and_validate_per_request(self):
        tok = ThinkTokenizer()
        # First request fails GCOMP -> falls back to prompt_and_validate (invalid text -> 502, valid JSON -> 200)
        eng = GrammarMockEngine(tok, "not json at all", grammar=1, fail_reason="unsupported patternProperties")
        svc, base = self.start_server(eng, tok)
        req = {
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
        }
        code, body = _http_request(base, "/v1/chat/completions", req)
        self.assertEqual(code, 502)
        self.assertEqual(body["error"]["code"], "structured_output_failed")
        self.assertIsNone(eng.gen_calls[-1]["grammar"])

        code_s, raw_s = _http_request(base, "/v1/chat/completions", {**req, "stream": True})
        self.assertEqual(code_s, 200)
        self.assertIn('"structured_output_failed"', raw_s)
        self.assertNotIn('"delta"', raw_s)

        # Valid JSON still succeeds through prompt_and_validate fallback
        eng.scripts = [tok.encode('{"answer":"ok","count":2}', parse_special=True) + eng.end_ids]
        eng.turns = 0
        code_ok, body_ok = _http_request(base, "/v1/chat/completions", req)
        self.assertEqual(code_ok, 200)
        self.assertEqual(json.loads(body_ok["choices"][0]["message"]["content"]), {"answer": "ok", "count": 2})

        # Next request with GCOMP succeeding runs constrained decoding again
        eng.fail_reason = None
        code_cd, raw_cd = _http_request(base, "/v1/chat/completions", {**req, "stream": True})
        self.assertEqual(code_cd, 200)
        self.assertIsNotNone(eng.gen_calls[-1]["grammar"])
        deltas = [c["choices"][0]["delta"]["content"] for c in _parse_openai_sse(raw_cd)
                  if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        self.assertGreater(len(deltas), 3)

    def test_qwen_thinking_trigger_and_wrap_up_pass2_drops_gtrig(self):
        tok = ThinkTokenizer()
        think_end_id = tok.encode("</think>", parse_special=True)[0]
        json_ans = '{"answer":"Paris","count":1}'

        # 1) Single-pass thinking -> gtrig=<think_end_id>, streams reasoning then incremental JSON content
        eng1 = GrammarMockEngine(tok, "Let me think.</think>\n" + json_ans, grammar=1)
        _, base1 = self.start_server(eng1, tok)
        code, raw = _http_request(base1, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "low",
            "stream": True,
        })
        self.assertEqual(code, 200)
        chunks = _parse_openai_sse(raw)
        r_parts = [c["choices"][0]["delta"]["reasoning_content"] for c in chunks
                   if c.get("choices") and c["choices"][0].get("delta", {}).get("reasoning_content")]
        c_parts = [c["choices"][0]["delta"]["content"] for c in chunks
                   if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        self.assertEqual("".join(r_parts), "Let me think.")
        self.assertEqual("".join(c_parts), json_ans)
        self.assertGreater(len(c_parts), 5)
        self.assertEqual(eng1.gen_calls[0]["gtrig"], str(think_end_id))

        # 2) Forced wrap-up via reasoning_budget_tokens: Pass 1 has gtrig, Pass 2 has grammar WITHOUT gtrig!
        wrap_ids = tok.encode(REASONING_WRAP_UP, parse_special=True)
        end_ids = tok.encode("<|im_end|>", parse_special=True)

        def two_pass(ids, sampling, pass_idx):
            if ids[-len(wrap_ids):] == wrap_ids:
                return tok.encode(json_ans, parse_special=True) + end_ids
            return tok.encode("Long thought " * 20 + "</think>\n" + json_ans, parse_special=True) + end_ids

        eng2 = GrammarMockEngine(tok, "", grammar=1, multi_pass_fn=two_pass)
        _, base2 = self.start_server(eng2, tok)
        code2, reply2 = _http_request(base2, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "high",
            "reasoning_budget_tokens": 12,
            "max_tokens": 256,
        })
        self.assertEqual(code2, 200)
        self.assertEqual(len(eng2.gen_calls), 2)
        self.assertIsNotNone(eng2.gen_calls[0]["grammar"])
        self.assertEqual(eng2.gen_calls[0]["gtrig"], str(think_end_id))
        self.assertEqual(eng2.gen_calls[1]["grammar"], eng2.gen_calls[0]["grammar"])
        self.assertIsNone(eng2.gen_calls[1]["gtrig"])
        self.assertEqual(json.loads(reply2["choices"][0]["message"]["content"]), json.loads(json_ans))

        # 3) Multi-token </think> tokenizer falls back safely to prompt_and_validate BEFORE SSE headers
        plain_tok = ByteTokenizer()  # "</think>" is 8 byte tokens, not 1
        eng3 = GrammarMockEngine(plain_tok, "thought</think>\n" + json_ans, grammar=1)
        _, base3 = self.start_server(eng3, plain_tok)
        code3, raw3 = _http_request(base3, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "low",
            "stream": True,
        })
        self.assertEqual(code3, 200)
        self.assertIsNone(eng3.gen_calls[0]["grammar"])
        self.assertEqual(eng3.gcomp_calls, [])

        # 4) reasoning_close_retry: Pass 1 ends on stop token inside <think> -> Pass 2 has grammar WITHOUT gtrig
        def close_retry_fn(ids, sampling, pass_idx):
            if pass_idx == 0:
                return tok.encode("Unfinished thought", parse_special=True) + end_ids
            return tok.encode(json_ans, parse_special=True) + end_ids

        eng4 = GrammarMockEngine(tok, "", grammar=1, multi_pass_fn=close_retry_fn)
        svc4, base4 = self.start_server(eng4, tok)
        svc4.reasoning_close_retry = True
        code4, reply4 = _http_request(base4, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "low",
            "max_tokens": 256,
        })
        self.assertEqual(code4, 200)
        self.assertEqual(len(eng4.gen_calls), 2)
        self.assertEqual(eng4.gen_calls[0]["gtrig"], str(think_end_id))
        self.assertEqual(eng4.gen_calls[1]["grammar"], eng4.gen_calls[0]["grammar"])
        self.assertIsNone(eng4.gen_calls[1]["gtrig"])
        self.assertEqual(json.loads(reply4["choices"][0]["message"]["content"]), json.loads(json_ans))

    def test_flint_open_end_gtrig_and_thinking_off_immediate_active(self):
        class FlintThinkTokenizer(ByteTokenizer):
            SPECIALS = [
                "<|end_of_text|>", "<|system|>", "<|user|>", "<|assistant|>",
                "<|observation|>", "<|developer|>", "<think>", "</think>",
            ]
            ALWAYS = ("<think>", "</think>")
            pre = "flint"
            special_ids = {"tokenizer.ggml.eos_token_id": 256, "tokenizer.ggml.bos_token_id": 256}

        tok = FlintThinkTokenizer()
        open_id = tok.encode("<think>", parse_special=True)[0]
        end_id = tok.encode("</think>", parse_special=True)[0]
        json_ans = '{"answer":"Flint","count":5}'
        with tempfile.TemporaryDirectory() as d:
            tpl_path = Path(d) / "chat_template.jinja"
            tpl_path.write_text("<|assistant|>", encoding="utf-8")
            eng = GrammarMockEngine(tok, "<think>hmm</think>\n" + json_ans, grammar=1, stop_token="<|end_of_text|>")
            _, base = self.start_server(eng, tok, tpl_path)
            # Thinking ON: prompt does not open <think> -> gtrig=<open_id>:<end_id>
            code, reply = _http_request(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "go"}],
                "response_format": FORMAT_SIMPLE,
                "reasoning_effort": "low",
            })
            self.assertEqual(code, 200)
            self.assertEqual(eng.gen_calls[0]["gtrig"], f"{open_id}:{end_id}")
            self.assertEqual(json.loads(reply["choices"][0]["message"]["content"]), json.loads(json_ans))
            # Thinking OFF: immediate ACTIVE (no gtrig!) even though parser.opening is True
            eng.scripts = [tok.encode(json_ans, parse_special=True) + eng.end_ids]
            eng.turns = 0
            code_off, reply_off = _http_request(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "go"}],
                "response_format": FORMAT_SIMPLE,
                "reasoning_effort": "none",
            })
            self.assertEqual(code_off, 200)
            self.assertIsNotNone(eng.gen_calls[1]["grammar"])
            self.assertIsNone(eng.gen_calls[1]["gtrig"])
            self.assertEqual(json.loads(reply_off["choices"][0]["message"]["content"]), json.loads(json_ans))

    def test_inkling2_thinking_gtrig_gban_and_wrap_up_pass2(self):
        self.addCleanup(frontend.use_family, None)
        tok = FullInklingTokens()
        ct_id = tok.encode("<|content_text|>", parse_special=True)[0]
        ban_id = tok.encode("<|content_invoke_tool_json|>", parse_special=True)[0]
        json_ans = '{"answer":"Rome","count":3}'

        # 1) Thinking ON: Pass 1 receives gtrig=<content_text> and gban=<invoke_tool_json>
        # Constrained Inkling JSON ends directly on INK_STOP (non-stop INK_END is masked by grammar)
        reply = f"{INK_MSG}<|content_thinking|>checking{INK_END}{INK_MSG}<|content_text|>{json_ans}"
        eng = GrammarMockEngine(tok, reply, grammar=1, stop_token=INK_STOP)
        _, base = self.start_server(eng, tok, inkling_template())
        code, raw = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "low",
            "stream": True,
        })
        self.assertEqual(code, 200)
        self.assertEqual(eng.gen_calls[0]["gtrig"], str(ct_id))
        self.assertEqual(eng.gen_calls[0]["gban"], str(ban_id))
        chunks = _parse_openai_sse(raw)
        c_parts = [c["choices"][0]["delta"]["content"] for c in chunks
                   if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        r_parts = [c["choices"][0]["delta"]["reasoning_content"] for c in chunks
                   if c.get("choices") and c["choices"][0].get("delta", {}).get("reasoning_content")]
        self.assertEqual("".join(r_parts), "checking")
        self.assertEqual("".join(c_parts), json_ans)
        self.assertGreater(len(c_parts), 5)

        # 2) Thinking OFF: prompt ends with INK_TEXT_OPEN -> immediate ACTIVE (no gtrig, no gban)
        eng_off = GrammarMockEngine(tok, json_ans, grammar=1, stop_token=INK_STOP)
        _, base_off = self.start_server(eng_off, tok, inkling_template())
        code_off, reply_off = _http_request(base_off, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
        })
        self.assertEqual(code_off, 200)
        self.assertIsNotNone(eng_off.gen_calls[0]["grammar"])
        self.assertIsNone(eng_off.gen_calls[0]["gtrig"])
        self.assertIsNone(eng_off.gen_calls[0]["gban"])
        self.assertEqual(json.loads(reply_off["choices"][0]["message"]["content"]), json.loads(json_ans))

        # 3) Thinking budget wrap-up on Inkling 2 -> appends INK_END + INK_TEXT_OPEN -> Pass 2 has no gtrig/gban!
        text_open_ids = tok.encode(INK_TEXT_OPEN, parse_special=True)
        stop_ids = tok.encode(INK_STOP, parse_special=True)

        def ink_two_pass(ids, sampling, pass_idx):
            if ids[-len(text_open_ids):] == text_open_ids:
                return tok.encode(json_ans, parse_special=True) + stop_ids
            return tok.encode(f"{INK_MSG}<|content_thinking|>" + ("step " * 25) + INK_END, parse_special=True) + stop_ids

        eng_w = GrammarMockEngine(tok, "", grammar=1, stop_token=INK_STOP, multi_pass_fn=ink_two_pass)
        _, base_w = self.start_server(eng_w, tok, inkling_template())
        code_w, reply_w = _http_request(base_w, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "high",
            "reasoning_budget_tokens": 12,
            "max_tokens": 256,
        })
        self.assertEqual(code_w, 200)
        self.assertEqual(len(eng_w.gen_calls), 2)
        self.assertEqual(eng_w.gen_calls[0]["gtrig"], str(ct_id))
        self.assertEqual(eng_w.gen_calls[0]["gban"], str(ban_id))
        self.assertEqual(eng_w.gen_calls[1]["grammar"], eng_w.gen_calls[0]["grammar"])
        self.assertIsNone(eng_w.gen_calls[1]["gtrig"])
        self.assertIsNone(eng_w.gen_calls[1]["gban"])
        self.assertEqual(json.loads(reply_w["choices"][0]["message"]["content"]), json.loads(json_ans))

    def test_tools_keeps_legacy_buffered_contract_and_tool_choice_none_uses_constrained_decoding(self):
        tok = ThinkTokenizer()
        call_script = (
            "Checking.\n\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\n"
            "ls\n</parameter>\n</function>\n</tool_call>"
        )
        eng = GrammarMockEngine(tok, call_script, grammar=1)
        svc, base = self.start_server(eng, tok)

        # 1) tools + response_format -> tool_calls pass through, NO grammar sent
        code, body = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "list files"}],
            "tools": EXEC_TOOL,
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
        })
        self.assertEqual(code, 200)
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertIsNone(eng.gen_calls[-1]["grammar"])

        # 2) tools + response_format + invalid final answer -> 502 structured_output_failed
        eng.scripts = [tok.encode('{"answer":"missing count"}', parse_special=True) + eng.end_ids]
        eng.turns = 0
        code_bad, body_bad = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "done"}],
            "tools": EXEC_TOOL,
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
        })
        if structured.jsonschema_modules() is not None:
            self.assertEqual(code_bad, 502)
            self.assertEqual(body_bad["error"]["code"], "structured_output_failed")

        # 3) tools + tool_choice: "none" + response_format -> constrained decoding activates!
        eng.scripts = [tok.encode('{"answer":"ok","count":7}', parse_special=True) + eng.end_ids]
        eng.turns = 0
        code_none, raw_none = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "done"}],
            "tools": EXEC_TOOL,
            "tool_choice": "none",
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
            "stream": True,
        })
        self.assertEqual(code_none, 200)
        self.assertIsNotNone(eng.gen_calls[-1]["grammar"])
        deltas = [c["choices"][0]["delta"]["content"] for c in _parse_openai_sse(raw_none)
                  if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        self.assertGreater(len(deltas), 5)

        # 4) Client-spoofed internal grammar keys are stripped when no response_format is requested
        code_sp, _ = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            GRAMMAR_KEY: "deadbeefdeadbeef",
            GRAMMAR_TRIG_KEY: "258",
            GRAMMAR_BAN_KEY: "259",
            GRAMMAR_SPEC_KEY: ["deadbeefdeadbeef", "json_object", 0, '{"type":"object"}'],
        })
        self.assertEqual(code_sp, 200)
        self.assertIsNone(eng.gen_calls[-1]["grammar"])

    def test_responses_endpoint_streams_output_text_deltas_incrementally(self):
        tok = ThinkTokenizer()
        payload = '{"answer":"responses streaming","count":9}'
        eng = GrammarMockEngine(tok, payload, grammar=1)
        _, base = self.start_server(eng, tok)

        fmt = {"type": "json_schema", "name": "simple", "strict": True, "schema": SCHEMA_SIMPLE}
        code, raw = _http_request(base, "/v1/responses", {
            "model": "m",
            "input": "Give JSON",
            "reasoning": {"effort": "none"},
            "text": {"format": fmt},
            "stream": True,
        })
        self.assertEqual(code, 200)
        events = _parse_responses_sse(raw)
        deltas = [e["delta"] for e in events if e.get("type") == "response.output_text.delta"]
        self.assertGreater(len(deltas), 5, f"expected incremental output_text deltas, got {deltas!r}")
        self.assertEqual("".join(deltas), payload)
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertIsNotNone(eng.gen_calls[0]["grammar"])

        # max_output_tokens truncation ends cleanly as response.incomplete
        code_t, raw_t = _http_request(base, "/v1/responses", {
            "model": "m",
            "input": "Give JSON",
            "reasoning": {"effort": "none"},
            "text": {"format": fmt},
            "max_output_tokens": 10,
            "stream": True,
        })
        self.assertEqual(code_t, 200)
        tevents = _parse_responses_sse(raw_t)
        self.assertEqual(tevents[-1]["type"], "response.incomplete")
        self.assertEqual(tevents[-1]["response"]["incomplete_details"], {"reason": "max_output_tokens"})

        # tools + text.format stays buffered; tool_choice: "none" enables constrained decoding
        resp_tools = [{"type": "function", "name": "exec_command", "parameters": {"type": "object", "properties": {}}}]
        code_tl, _ = _http_request(base, "/v1/responses", {
            "model": "m",
            "input": "Give JSON",
            "reasoning": {"effort": "none"},
            "tools": resp_tools,
            "text": {"format": fmt},
        })
        self.assertEqual(code_tl, 200)
        self.assertIsNone(eng.gen_calls[-1]["grammar"])

        code_tn, _ = _http_request(base, "/v1/responses", {
            "model": "m",
            "input": "Give JSON",
            "reasoning": {"effort": "none"},
            "tools": resp_tools,
            "tool_choice": "none",
            "text": {"format": fmt},
        })
        self.assertEqual(code_tn, 200)
        self.assertIsNotNone(eng.gen_calls[-1]["grammar"])

    def test_solo_prepare_constrained_grammar_honors_queue_timeout_and_ensure_loaded(self):
        # Finding 6: solo prepare_constrained_grammar respects queue_timeout_s and calls ensure_loaded()
        tok = ThinkTokenizer()
        eng = GrammarMockEngine(tok, '{"answer":"ok","count":1}', grammar=1)
        svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])

        # 1) Holding self.fifo expires queue_timeout_s -> raises QueueWaitExpired and increments queue_timeouts
        svc.queue_timeout_s = 0.08
        svc.fifo.acquire()
        try:
            with self.assertRaises(QueueWaitExpired):
                svc.prepare_constrained_grammar(validator)
            self.assertEqual(svc.queue_timeouts, 1)
        finally:
            svc.fifo.release()

        # 2) Once fifo is acquired, ensure_loaded() is called before compiling
        with mock.patch.object(svc, "ensure_loaded", wraps=svc.ensure_loaded) as ensure_spy:
            spec = svc.prepare_constrained_grammar(validator)
            self.assertIsNotNone(spec)
            ensure_spy.assert_called_once()

    def test_service_run_fails_closed_when_constrained_spec_cannot_be_enforced(self):
        # Fix 1: once constrained_spec is committed (structured_chunks skipped), Service._run() MUST fail closed
        # with EngineDied instead of silently streaming unconstrained non-JSON text as HTTP 200.
        tok = ThinkTokenizer()
        eng = GrammarMockEngine(tok, "NOT VALID JSON AT ALL", grammar=1)
        svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        spec = svc.prepare_constrained_grammar(validator)
        self.assertIsNotNone(spec)
        ids = tok.encode("hi", parse_special=True)

        # (a) Engine loses grammar capability between preflight and Service.run() -> EngineDied, 0 gen calls
        eng.info["grammar"] = 0
        with self.assertRaises(EngineDied):
            list(svc.run(ids, False, None, 64, {GRAMMAR_SPEC_KEY: spec}, threading.Event()))
        self.assertEqual(len(eng.gen_calls), 0)

        # HTTP /v1/chat/completions: simulate capability loss right after prepare_constrained_grammar() commits
        eng.info["grammar"] = 1
        eng_http = GrammarMockEngine(tok, "NOT VALID JSON AT ALL", grammar=1)
        svc_http, base = self.start_server(eng_http, tok)
        orig_prep = svc_http.prepare_constrained_grammar

        def _prep_then_downgrade(*args, **kwargs):
            res = orig_prep(*args, **kwargs)
            eng_http.info["grammar"] = 0
            return res

        with mock.patch.object(svc_http, "prepare_constrained_grammar", side_effect=_prep_then_downgrade):
            code, raw = _http_request(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Give JSON"}],
                "response_format": FORMAT_SIMPLE,
                "reasoning_effort": "none",
                "stream": False,
            })
        self.assertEqual(code, 503)
        self.assertEqual(len(eng_http.gen_calls), 0)

        # (b) _compute_grammar_trigger() returning "UNSUPPORTED" inside Service._run() -> EngineDied, 0 gen calls
        eng.info["grammar"] = 1
        with mock.patch.object(svc, "_compute_grammar_trigger", return_value="UNSUPPORTED"):
            with self.assertRaises(EngineDied):
                list(svc.run(ids, True, None, 64, {GRAMMAR_SPEC_KEY: spec}, threading.Event()))
        self.assertEqual(len(eng.gen_calls), 0)

        # (c) Malformed/non-4-tuple value in GRAMMAR_SPEC_KEY still degrades to grammar_spec = None cleanly
        events = list(svc.run(ids, False, None, 64, {GRAMMAR_SPEC_KEY: "not-a-4-tuple"}, threading.Event()))
        self.assertTrue(any(k == "done" for k, _ in events))
        self.assertIsNone(eng.gen_calls[-1]["grammar"])


# ---------------------------------------------------------------------------------------------- 4. ReplicaEngine
class ReplicaConstrainedDecodingTests(unittest.TestCase):
    def test_replica_info_and_per_replica_compilation(self):
        tok = ThinkTokenizer()
        r0 = GrammarMockEngine(tok, '{"answer":"r0","count":0}', grammar=1)
        r1 = GrammarMockEngine(tok, '{"answer":"r1","count":1}', grammar=1)
        rep = ReplicaEngine([r0, r1])
        self.assertEqual(rep.info.get("grammar"), 1)

        svc = Service(rep, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertTrue(svc.supports_constrained_decoding())
        self.assertTrue(svc.v1_status()["structured_output"]["constrained_decoding"])

        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        spec = svc.prepare_constrained_grammar(validator)
        self.assertIsNotNone(spec)
        self.assertEqual(len(r0.gcomp_calls), 1)
        self.assertEqual(len(r1.gcomp_calls), 0)

        # Two sequential requests with different prompts spread across replica 0 and replica 1;
        # replica 1 automatically compiles the grammar before generating!
        ids1 = tok.encode("first prompt", parse_special=True)
        ids2 = tok.encode("second prompt", parse_special=True)
        sampling = {GRAMMAR_KEY: spec[0], GRAMMAR_SPEC_KEY: spec}
        list(rep.generate(ids1, 64, sampling, threading.Event()))
        list(rep.generate(ids2, 64, sampling, threading.Event()))
        self.assertEqual(len(r0.gen_calls) + len(r1.gen_calls), 2)
        self.assertEqual(len(r1.gcomp_calls), 1)
        self.assertEqual(len(r1.gstop_calls), 1)

        # If one alive replica lacks grammar=1, ReplicaEngine.info reflects grammar=0
        r1.info["grammar"] = 0
        self.assertEqual(rep.info.get("grammar"), 0)
        self.assertFalse(svc.supports_constrained_decoding())

    def test_replica_compile_skips_busy_replica0_uses_warm_cache_and_honors_cancel(self):
        # Finding 4: ReplicaEngine.compile_grammar never stalls on busy Replica 0 for warm hits or idle Replica 1
        tok = ThinkTokenizer()
        r0 = GrammarMockEngine(tok, '{"answer":"r0","count":0}', grammar=1)
        r1 = GrammarMockEngine(tok, '{"answer":"r1","count":1}', grammar=1)
        rep = ReplicaEngine([r0, r1])
        _, v1 = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        stops = {256, 257}

        # Pre-warm schema 1 on Replica 0
        ok, _, _ = rep.compile_grammar(v1.grammar_gid, v1.grammar_kind, v1.grammar_strict, v1.grammar_schema_json, stop_ids=stops)
        self.assertTrue(ok)
        self.assertEqual(len(r0.gcomp_calls), 1)

        # Hold Replica 0's run_lock (simulating a long request on Replica 0)
        rep.run_locks[0].acquire()
        try:
            # 1) Warm cache hit returns immediately without blocking on Replica 0
            t0 = time.monotonic()
            ok_warm, err_warm, ms_warm = rep.compile_grammar(
                v1.grammar_gid, v1.grammar_kind, v1.grammar_strict, v1.grammar_schema_json, stop_ids=stops,
            )
            self.assertTrue(ok_warm, err_warm)
            self.assertEqual(ms_warm, 0.0)
            self.assertLess(time.monotonic() - t0, 1.0)

            # 2) Cold compile for a new schema picks idle Replica 1 instead of stalling on Replica 0
            _, v2 = structured.prepare_format({"type": "json_object"}, [{"role": "user", "content": "hi"}])
            ok_cold, err_cold, _ = rep.compile_grammar(
                v2.grammar_gid, v2.grammar_kind, v2.grammar_strict, v2.grammar_schema_json, stop_ids=stops,
            )
            self.assertTrue(ok_cold, err_cold)
            self.assertEqual(len(r1.gcomp_calls), 1)
            self.assertEqual(len(r0.gcomp_calls), 1)

            # 3) If ALL replicas are busy, cancelling while waiting raises ClientGone
            rep.run_locks[1].acquire()
            try:
                cancel = threading.Event()
                threading.Timer(0.1, cancel.set).start()
                _, v3 = structured.prepare_format(
                    {"type": "json_schema", "json_schema": {"name": "s3", "schema": {"type": "object", "properties": {"z": {"type": "integer"}}}}},
                    [{"role": "user", "content": "hi"}],
                )
                with self.assertRaises(ClientGone):
                    rep.compile_grammar(
                        v3.grammar_gid, v3.grammar_kind, v3.grammar_strict, v3.grammar_schema_json,
                        stop_ids=stops, cancel=cancel,
                    )
            finally:
                rep.run_locks[1].release()
        finally:
            rep.run_locks[0].release()

    def test_replica_non_grammar_child_or_compile_failure_raises_engine_died_not_400(self):
        # Finding 7: routing a constrained request to a replica without grammar=1 or failing compile raises EngineDied (503)
        tok = ThinkTokenizer()
        r0 = GrammarMockEngine(tok, '{"answer":"r0","count":0}', grammar=1)
        r1 = GrammarMockEngine(tok, '{"answer":"r1","count":1}', grammar=1)
        rep = ReplicaEngine([r0, r1])
        _, v = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        spec = (v.grammar_gid, v.grammar_kind, v.grammar_strict, v.grammar_schema_json)
        sampling = {GRAMMAR_KEY: v.grammar_gid, GRAMMAR_SPEC_KEY: spec}

        # Case A: routed child lacks grammar=1 -> raises EngineDied and never calls child.generate()
        r0.info["grammar"] = 0
        r1.info["grammar"] = 0
        with self.assertRaises(EngineDied):
            list(rep.generate(tok.encode("hi", parse_special=True), 32, sampling, threading.Event()))
        self.assertEqual(len(r0.gen_calls), 0)
        self.assertEqual(len(r1.gen_calls), 0)

        # Case B: child has grammar=1 but compile_grammar fails at runtime -> raises EngineDied (not ValueError)
        r0.info["grammar"] = 1
        r1.info["grammar"] = 1
        r0.fail_reason = "oom"
        r1.fail_reason = "oom"
        with self.assertRaises(EngineDied):
            list(rep.generate(tok.encode("hi", parse_special=True), 32, sampling, threading.Event()))
        self.assertEqual(len(r0.gen_calls), 0)
        self.assertEqual(len(r1.gen_calls), 0)

        # Verify HTTP /v1/chat/completions maps runtime EngineDied to 503 (never 400)
        r0.fail_reason = None
        r1.fail_reason = "runtime compile failure"
        svc = Service(rep, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        # Preflight succeeds on idle r0; then force routing to r1 where compile fails -> HTTP 503
        with mock.patch.object(rep, "route", return_value=1):
            code, body = _http_request(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": FORMAT_SIMPLE,
                "reasoning_effort": "none",
            })
        self.assertEqual(code, 503, body)


# ---------------------------------------------------------------------------------------------- 5. StrataEngine subprocess IPC
class StrataEngineSubprocessProtocolTests(unittest.TestCase):
    def _write_fake_engine(self, tmpdir: Path) -> Path:
        script = tmpdir / "fake_engine.py"
        script.write_text(FAKE_GRAMMAR_ENGINE, encoding="utf-8")
        return script

    def _start_engine(self, script: Path, log_file: Path, *, batch: int = 0,
                      miss_once: Path | None = None, step: float = 0.0, reply: str = '{"ok":true}',
                      extra_args: list[str] | None = None) -> StrataEngine:
        import serve.server as server
        args = ["--log", str(log_file), "--reply", reply]
        if batch:
            args += ["--batch", str(batch)]
        if miss_once is not None:
            args += ["--miss-once", str(miss_once)]
        if step:
            args += ["--step", str(step)]
        if extra_args:
            args += list(extra_args)
        patcher = mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: _REAL_POPEN([sys.executable, str(script), *cmd[1:]], **kw),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        eng = StrataEngine("strata-poly", args)
        self.addCleanup(eng.close)
        return eng

    def test_solo_wire_protocol_gstop_gcomp_utf8_cache_restart_and_grammar_miss_retry(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "wire.log"
            miss_file = tmp / "miss.txt"
            eng = self._start_engine(script, log_file, miss_once=miss_file, reply='{"temp":"20℃"}')
            self.assertEqual(eng.info.get("grammar"), 1)

            # UTF-8 schema (multi-byte char verifies byte_len != char_len!)
            schema = {"type": "object", "properties": {"temp": {"type": "string", "description": "温度℃"}}}
            schema_json = json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            self.assertGreater(len(schema_json.encode("utf-8")), len(schema_json))
            gid = hashlib.sha256(f"json_schema:1:{schema_json}".encode("utf-8")).hexdigest()[:16]

            # 1) Cold compile sends GSTOP once + GCOMP once
            ok, err, ms = eng.compile_grammar(gid, "json_schema", True, schema_json, stop_ids={257, 256})
            self.assertTrue(ok, err)
            self.assertIsNone(err)
            self.assertGreater(ms, 0.0)

            # 2) Second compile is a local cache hit (no extra GSTOP / GCOMP on the wire)
            ok2, err2, ms2 = eng.compile_grammar(gid, "json_schema", True, schema_json, stop_ids={257, 256})
            self.assertTrue(ok2)
            self.assertEqual(ms2, 0.0)
            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual([ln for ln in lines if ln.startswith("GSTOP ")], ["GSTOP 256,257"])
            self.assertEqual(len([ln for ln in lines if ln.startswith("GCOMP ")]), 1)
            self.assertIn(f" {len(schema_json.encode('utf-8'))} {schema_json}", lines[1])

            # 3) GCOMP_ERR returns (False, reason, 0.0) without caching
            bad_schema = '{"type":"object","patternProperties":{"^a":{"type":"string"}}}'
            bad_gid = hashlib.sha256(f"json_schema:1:{bad_schema}".encode("utf-8")).hexdigest()[:16]
            ok_bad, reason_bad, _ = eng.compile_grammar(bad_gid, "json_schema", True, bad_schema)
            self.assertFalse(ok_bad)
            self.assertIn("patternProperties", reason_bad or "")

            # 4) ERR grammar_miss on GEN triggers transparent local eviction + re-GCOMP + single GEN retry!
            miss_file.write_text(gid, encoding="utf-8")
            spec = (gid, "json_schema", True, schema_json)
            sampling = {GRAMMAR_KEY: gid, GRAMMAR_TRIG_KEY: "258", GRAMMAR_SPEC_KEY: spec}
            out = [t for t in eng.generate([65, 66], 64, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(out[:-1]).decode("utf-8"), '{"temp":"20℃"}')
            self.assertEqual(out[-1], 257)
            lines_after = log_file.read_text(encoding="utf-8").splitlines()
            gen_lines = [ln for ln in lines_after if ln.startswith("GEN ")]
            self.assertEqual(len(gen_lines), 2)
            self.assertEqual(gen_lines[0], f"GEN grammar={gid} gtrig=258 gban=None")
            self.assertEqual(len([ln for ln in lines_after if ln.startswith(f"GCOMP {gid} ")]), 2)

            # 5) Engine restart bumps gen -> invalidates _gstop_gen & _compiled_grammars, re-sends both!
            gen_before = eng.gen
            eng.restart()
            self.assertGreater(eng.gen, gen_before)
            miss_file.write_text("", encoding="utf-8")
            out2 = [t for t in eng.generate([65, 66], 64, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(out2[:-1]).decode("utf-8"), '{"temp":"20℃"}')
            lines_restart = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len([ln for ln in lines_restart if ln.startswith("GSTOP ")]), 2)
            self.assertEqual(len([ln for ln in lines_restart if ln.startswith(f"GCOMP {gid} ")]), 3)

            # 6) Local LRU cache is bounded at 64 entries
            for i in range(70):
                s_i = json.dumps({"type": "object", "properties": {f"k{i}": {"type": "integer"}}}, separators=(",", ":"))
                g_i = hashlib.sha256(f"json_schema:0:{s_i}".encode("utf-8")).hexdigest()[:16]
                ok_i, err_i, _ = eng.compile_grammar(g_i, "json_schema", False, s_i)
                self.assertTrue(ok_i, err_i)
            self.assertLessEqual(len(eng._compiled_grammars), 64)

    def test_parallel_batch_slots_bgen_and_grammar_miss_retry(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "batch_wire.log"
            miss_file = tmp / "miss.txt"
            eng = self._start_engine(script, log_file, batch=2, miss_once=miss_file, step=0.01,
                                     reply='{"slot":"parallel"}')
            self.assertEqual(eng.batch, 2)
            self.assertEqual(eng.info.get("grammar"), 1)

            schema_json = '{"type":"object"}'
            gid = hashlib.sha256(f"json_object:0:{schema_json}".encode("utf-8")).hexdigest()[:16]
            ok, err, _ = eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={257})
            self.assertTrue(ok, err)

            # 1) BGEN ERR grammar_miss recovers transparently
            miss_file.write_text(gid, encoding="utf-8")
            spec = (gid, "json_object", False, schema_json)
            sampling = {GRAMMAR_KEY: gid, GRAMMAR_SPEC_KEY: spec}
            out = [t for t in eng.generate([65, 66], 64, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(out[:-1]).decode("utf-8"), '{"slot":"parallel"}')
            self.assertEqual(out[-1], 257)
            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len([ln for ln in lines if ln.startswith("BGEN ")]), 2)
            self.assertEqual(len([ln for ln in lines if ln.startswith(f"GCOMP {gid} ")]), 2)

            # 2) Two concurrent constrained requests run in parallel via BGEN on slots 0 and 1
            miss_file.write_text("", encoding="utf-8")
            results = [None, None]
            errors = []

            def worker(idx):
                try:
                    toks = [t for t in eng.generate([65 + idx, 66], 64, sampling, threading.Event()) if t is not None]
                    results[idx] = bytes(toks[:-1]).decode("utf-8")
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t0 = threading.Thread(target=worker, args=(0,))
            t1 = threading.Thread(target=worker, args=(1,))
            t0.start()
            t1.start()
            t0.join(timeout=15)
            t1.join(timeout=15)
            self.assertEqual(errors, [])
            self.assertEqual(results, ['{"slot":"parallel"}', '{"slot":"parallel"}'])

    def test_stop_ids_change_same_gen_resyncs_gstop_and_invalidates_grammar_cache(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "stops_wire.log"
            eng = self._start_engine(script, log_file, reply='{"ok":true}')
            gen0 = eng.gen

            schema_json = '{"type":"object"}'
            gid = hashlib.sha256(f"json_object:0:{schema_json}".encode("utf-8")).hexdigest()[:16]

            # Initial sync + compile with stop_ids={256, 257}
            ok1, err1, ms1 = eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={257, 256})
            self.assertTrue(ok1, err1)
            self.assertGreater(ms1, 0.0)
            self.assertTrue(eng.is_grammar_compiled(gid, stop_ids={256, 257}))
            self.assertEqual(eng._gstop_gen, gen0)
            self.assertEqual(eng._gstop_ids, (256, 257))

            # Same stop_ids -> cache hit (no new GSTOP or GCOMP)
            ok2, _, ms2 = eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={256, 257})
            self.assertTrue(ok2)
            self.assertEqual(ms2, 0.0)

            # Different stop_ids on the SAME engine generation -> is_grammar_compiled is False,
            # sync_grammar_stops sends a new GSTOP, clears _compiled_grammars, and forces GCOMP!
            self.assertFalse(eng.is_grammar_compiled(gid, stop_ids={256, 257, 258}))
            self.assertTrue(eng.sync_grammar_stops({258, 256, 257}))
            self.assertEqual(eng.gen, gen0)
            self.assertEqual(eng._gstop_ids, (256, 257, 258))
            self.assertEqual(len(eng._compiled_grammars), 0)
            self.assertFalse(eng.is_grammar_compiled(gid, stop_ids={256, 257, 258}))

            ok3, err3, ms3 = eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={256, 257, 258})
            self.assertTrue(ok3, err3)
            self.assertGreater(ms3, 0.0)
            self.assertTrue(eng.is_grammar_compiled(gid, stop_ids={256, 257, 258}))

            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual([ln for ln in lines if ln.startswith("GSTOP ")], ["GSTOP 256,257", "GSTOP 256,257,258"])
            self.assertEqual(len([ln for ln in lines if ln.startswith(f"GCOMP {gid} ")]), 2)

    def test_oversized_schema_rejected_before_stdin_and_degrades_to_prompt_and_validate(self):
        # Finding 1: schema > 4 MiB is rejected in Python before touching stdin and never kills the engine
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "oversize_wire.log"
            eng = self._start_engine(script, log_file, reply='{"ok":true}')
            huge_schema = '{"type":"object","description":"' + ("x" * (4 * 1024 * 1024 + 64)) + '"}'
            gid = hashlib.sha256(f"json_schema:1:{huge_schema}".encode("utf-8")).hexdigest()[:16]
            ok, reason, ms = eng.compile_grammar(gid, "json_schema", True, huge_schema, stop_ids={257})
            self.assertFalse(ok)
            self.assertIn("4 MiB", reason or "")
            self.assertEqual(ms, 0.0)
            self.assertTrue(eng.alive())
            self.assertEqual(log_file.read_text(encoding="utf-8"), "")

            # Engine stays healthy and serves normal schemas right afterwards
            small = '{"type":"object"}'
            sgid = hashlib.sha256(f"json_object:0:{small}".encode("utf-8")).hexdigest()[:16]
            ok2, err2, _ = eng.compile_grammar(sgid, "json_object", False, small, stop_ids={257})
            self.assertTrue(ok2, err2)

    def test_gstop_and_gcomp_timeout_kills_desynced_engine_via_silent(self):
        # Finding 5: timeout on GSTOP or GCOMP kills the engine process via _silent() -> EngineSilent (EngineDied)
        for flag, mode in (("--hang-gstop", "gstop"), ("--hang-gcomp", "gcomp")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                tmp = Path(d)
                script = self._write_fake_engine(tmp)
                log_file = tmp / f"{mode}.log"
                eng = self._start_engine(script, log_file, extra_args=[flag])
                proc = eng.proc
                schema_json = '{"type":"object"}'
                gid = hashlib.sha256(f"json_object:0:{schema_json}".encode("utf-8")).hexdigest()[:16]
                with self.assertRaises(EngineSilent):
                    if mode == "gstop":
                        eng.sync_grammar_stops({257}, timeout=0.2)
                    else:
                        eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={257}, timeout=0.2)
                self.assertTrue(eng.ended)
                self.assertFalse(eng.alive())
                self.assertIsNotNone(proc.poll())

    def test_exclusive_control_busy_and_runtime_compile_failure_raise_503_errors(self):
        # Finding 7: ctl contention during grammar IPC raises GpuBusy (503), runtime compile failure raises EngineDied (503)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "err503.log"
            eng = self._start_engine(script, log_file, batch=2, reply='{"ok":true}')
            eng.CONTROL_WAIT_S = 0.05
            eng.ctl.acquire()
            try:
                with self.assertRaises(GpuBusy) as ctx:
                    eng.sync_grammar_stops({257})
                self.assertEqual(ctx.exception.retry_after, 5)
            finally:
                eng.ctl.release()

            # Runtime compile_grammar failure inside generate() raises EngineDied (503), not ValueError (400)
            bad_schema = '{"type":"object","patternProperties":{"^a":{"type":"string"}}}'
            bad_gid = hashlib.sha256(f"json_schema:1:{bad_schema}".encode("utf-8")).hexdigest()[:16]
            bad_spec = (bad_gid, "json_schema", True, bad_schema)
            with self.assertRaises(EngineDied):
                list(eng.generate([65, 66], 16, {GRAMMAR_KEY: bad_gid, GRAMMAR_SPEC_KEY: bad_spec}, threading.Event()))

    def test_single_exclusive_control_for_gstop_and_gcomp_across_restart(self):
        # Fix 2: cold compile_grammar acquires _exclusive_control ONCE for both GSTOP and GCOMP, and if
        # the engine restarts right before compile_grammar acquires ctl, GSTOP+GCOMP run atomically on the new gen.
        import contextlib

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "atomic_ctl.log"
            eng = self._start_engine(script, log_file, batch=2, reply='{"ok":true}')

            ctl_entries = 0
            orig_excl = eng._exclusive_control

            @contextlib.contextmanager
            def _counting_excl(*args, **kwargs):
                nonlocal ctl_entries
                with orig_excl(*args, **kwargs):
                    ctl_entries += 1
                    yield

            eng._exclusive_control = _counting_excl

            s1 = '{"type":"object","properties":{"a":{"type":"integer"}}}'
            g1 = hashlib.sha256(f"json_schema:1:{s1}".encode("utf-8")).hexdigest()[:16]
            s2 = '{"type":"object","properties":{"b":{"type":"string"}}}'
            g2 = hashlib.sha256(f"json_schema:1:{s2}".encode("utf-8")).hexdigest()[:16]

            # 1) Cold compile with stop_ids acquires _exclusive_control ONCE for GSTOP + GCOMP
            ok1, err1, ms1 = eng.compile_grammar(g1, "json_schema", True, s1, stop_ids={257, 256})
            self.assertTrue(ok1, err1)
            self.assertGreater(ms1, 0.0)
            self.assertEqual(ctl_entries, 1)

            # 2) Changing stop_ids directly via compile_grammar acquires _exclusive_control ONCE for GSTOP + GCOMP
            ok2, err2, ms2 = eng.compile_grammar(g1, "json_schema", True, s1, stop_ids={256, 257, 258})
            self.assertTrue(ok2, err2)
            self.assertGreater(ms2, 0.0)
            self.assertEqual(ctl_entries, 2)

            # 3) Hold ctl while a second thread enters compile_grammar(g2), restart engine while ctl is held,
            # then release ctl -> thread acquires ctl ONCE and atomically sends GSTOP + GCOMP on the new gen!
            gen_before = eng.gen
            eng.ctl.acquire()
            res_box: list = []
            err_box: list = []

            def _waiter():
                try:
                    res_box.append(eng.compile_grammar(g2, "json_schema", True, s2, stop_ids={256, 257, 258}))
                except BaseException as exc:  # noqa: BLE001
                    err_box.append(exc)

            th = threading.Thread(target=_waiter)
            th.start()
            time.sleep(0.05)
            eng.restart()
            self.assertGreater(eng.gen, gen_before)
            eng.ctl.release()
            th.join(timeout=15)

            self.assertEqual(err_box, [])
            self.assertEqual(len(res_box), 1)
            self.assertTrue(res_box[0][0], res_box[0][1])
            self.assertEqual(ctl_entries, 3)
            self.assertEqual(eng._gstop_gen, eng.gen)
            self.assertEqual(eng._gstop_ids, (256, 257, 258))
            lines = log_file.read_text(encoding="utf-8").splitlines()
            # Exactly 3 GSTOPs (initial, stop-ID change, post-restart) and 3 GCOMPs in strict GSTOP->GCOMP pairs
            self.assertEqual([ln for ln in lines if ln.startswith("GSTOP ")],
                             ["GSTOP 256,257", "GSTOP 256,257,258", "GSTOP 256,257,258"])
            gstop_idx = [i for i, ln in enumerate(lines) if ln.startswith("GSTOP ")]
            gcomp_idx = [i for i, ln in enumerate(lines) if ln.startswith("GCOMP ")]
            self.assertEqual(len(gcomp_idx), 3)
            self.assertTrue(all(gs + 1 == gc for gs, gc in zip(gstop_idx, gcomp_idx)), lines)

    def test_batch_and_replica_compile_grammar_honor_cancel_and_queue_timeout(self):
        # Fix 2: --batch StrataEngine and ReplicaEngine forwarding to a batched child honor cancel (ClientGone)
        # and queue_timeout_s (QueueWaitExpired) while ctl is held by a long prefill.
        tok = ThinkTokenizer()
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "cancel_timeout.log"
            eng = self._start_engine(script, log_file, batch=2, reply='{"ok":true}')
            eng.CONTROL_WAIT_S = 30.0  # must NOT wait 30s when cancel or queue_timeout_s fires!

            eng.ctl.acquire()
            try:
                # 1) Batched StrataEngine: cancel fires while waiting on ctl -> ClientGone promptly
                ev = threading.Event()
                threading.Timer(0.08, ev.set).start()
                t0 = time.monotonic()
                with self.assertRaises(ClientGone):
                    eng.compile_grammar(validator.grammar_gid, validator.grammar_kind,
                                        validator.grammar_strict, validator.grammar_schema_json,
                                        stop_ids={257}, cancel=ev)
                self.assertLess(time.monotonic() - t0, 2.0)
                self.assertTrue(eng.ctl.locked())

                # 2) Batched StrataEngine via Service.prepare_constrained_grammar: honors queue_timeout_s
                svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
                svc.queue_timeout_s = 0.12
                t0 = time.monotonic()
                with self.assertRaises(QueueWaitExpired):
                    svc.prepare_constrained_grammar(validator)
                self.assertLess(time.monotonic() - t0, 2.0)
                self.assertEqual(svc.queue_timeouts, 1)
                self.assertTrue(eng.ctl.locked())

                # 3) ReplicaEngine wrapping two batched children: forwards cancel and deadline to child compile_grammar
                log_file2 = tmp / "cancel_timeout_r1.log"
                eng2 = self._start_engine(script, log_file2, batch=2, reply='{"ok":true}')
                eng2.CONTROL_WAIT_S = 30.0
                eng2.ctl.acquire()
                try:
                    rep = ReplicaEngine([eng, eng2])
                    ev2 = threading.Event()
                    threading.Timer(0.08, ev2.set).start()
                    t0 = time.monotonic()
                    with self.assertRaises(ClientGone):
                        rep.compile_grammar(validator.grammar_gid, validator.grammar_kind,
                                            validator.grammar_strict, validator.grammar_schema_json,
                                            stop_ids={257}, cancel=ev2)
                    self.assertLess(time.monotonic() - t0, 2.0)

                    svc_rep = Service(rep, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
                    svc_rep.queue_timeout_s = 0.12
                    t0 = time.monotonic()
                    with self.assertRaises(QueueWaitExpired):
                        svc_rep.prepare_constrained_grammar(validator)
                    self.assertLess(time.monotonic() - t0, 2.0)
                    self.assertEqual(svc_rep.queue_timeouts, 1)
                finally:
                    eng2.ctl.release()
            finally:
                eng.ctl.release()

        # 4) Solo ReplicaEngine with all run_locks held also honors queue_timeout_s (QueueWaitExpired)
        r0 = GrammarMockEngine(tok, '{"answer":"r0","count":0}', grammar=1)
        r1 = GrammarMockEngine(tok, '{"answer":"r1","count":1}', grammar=1)
        rep_solo = ReplicaEngine([r0, r1])
        svc_solo = Service(rep_solo, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        svc_solo.queue_timeout_s = 0.12
        rep_solo.run_locks[0].acquire()
        rep_solo.run_locks[1].acquire()
        try:
            t0 = time.monotonic()
            with self.assertRaises(QueueWaitExpired):
                svc_solo.prepare_constrained_grammar(validator)
            self.assertLess(time.monotonic() - t0, 2.0)
            self.assertEqual(svc_solo.queue_timeouts, 1)
        finally:
            rep_solo.run_locks[1].release()
            rep_solo.run_locks[0].release()


if __name__ == "__main__":
    unittest.main()
