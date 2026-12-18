"""Unit tests for non-evicting ephemeral Layer-2 warm-ups, /v1/status capability flags, and fast-poll STOP."""
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import server  # noqa: E402
from serve.test_server import ByteTokenizer, CTX  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

FAKE_ENGINE = r'''import queue, sys, threading, time
from pathlib import Path

args = sys.argv[1:]
def arg_val(flag, default=""):
    return args[args.index(flag) + 1] if flag in args else default

info_line = arg_val("--info", "")
log_path = arg_val("--log", "")
started_path = arg_val("--started", "")
would_evict = "--would-evict" in args
slow_prefill = "--slow-prefill" in args

def record(msg):
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()

cmds, stop = queue.Queue(), threading.Event()
def reader():
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        record(line)
        if line == "STOP":
            stop.set()
        else:
            cmds.put(line)
    cmds.put("QUIT")

threading.Thread(target=reader, daemon=True).start()
if info_line:
    print("INFO " + info_line, flush=True)
print("READY 4096 stop", flush=True)

req_no = 0
while True:
    line = cmds.get()
    if line == "QUIT":
        break
    if not line.startswith("GEN "):
        continue
    req_no += 1
    stop.clear()
    parts = line.split()
    is_prefill = "prefill=1" in parts
    is_ephemeral = "ephemeral=1" in parts
    if would_evict and is_ephemeral:
        print("ERR ephemeral_would_evict", flush=True)
        continue
    if is_prefill:
        if slow_prefill:
            if started_path:
                Path(started_path).write_text(str(req_no), encoding="utf-8")
            got_stop = stop.wait(5.0)
            finish = "cancel" if got_stop else "stop"
            print(f"DONE 0 5 1 1 {finish} 0 0 0", flush=True)
        else:
            print("RESUME 0", flush=True)
            print("DONE 0 5 1 1 stop 0 0 0", flush=True)
        continue
    marker = 100 + req_no
    print(f"T {marker}", flush=True)
    print(f"T {marker}", flush=True)
    print("DONE 2 5 1 1 stop 0 0 0", flush=True)
'''


class _FastCancel:
    """Cancel event with `_fast_poll = True`, mirroring `Service.pin_prefix._CombinedCancel`."""

    _fast_poll = True

    def __init__(self):
        self._ev = threading.Event()

    def set(self):
        self._ev.set()

    def is_set(self) -> bool:
        return self._ev.is_set()


class EphemeralWarmupTests(unittest.TestCase):
    def _spawn_engine(self, *, info: str = "", extra_args: list[str] | None = None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_engine.py"
        script.write_text(FAKE_ENGINE, encoding="utf-8")
        log_file = Path(tmp.name) / "wire.log"
        started_file = Path(tmp.name) / "started.txt"
        cmd_args = ["--log", str(log_file), "--started", str(started_file)]
        if info:
            cmd_args += ["--info", info]
        if extra_args:
            cmd_args += list(extra_args)
        real_popen = server.subprocess.Popen
        with mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real_popen([sys.executable, str(script), *cmd[1:]], **kw),
        ):
            eng = server.StrataEngine("strata-poly", cmd_args)
        self.addCleanup(eng.close)
        return eng, log_file, started_file

    def _start_http(self, eng):
        tok = ByteTokenizer()
        svc = server.Service(eng, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = server.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        return svc, base

    def _post(self, base: str, body: dict):
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def _post_sse(self, base: str, body: dict):
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            status = r.status
            raw = r.read().decode("utf-8")
        events = []
        for line in raw.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[6:]))
        return status, raw, events

    def _get(self, base: str, path: str):
        with urllib.request.urlopen(base + path, timeout=15) as r:
            return r.status, json.loads(r.read())

    def test_cache_pin_emits_ephemeral_when_advertised_and_omits_for_legacy(self):
        # 1. Engine advertising ephemeral_prefill=1 receives ephemeral=1 on resident="cache" warm-up.
        eng_new, log_new, _ = self._spawn_engine(
            info="all_cached=1 ephemeral_prefill=1 engine=0.1.66"
        )
        _, base_new = self._start_http(eng_new)
        st, body = self._post(base_new, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Room Layer-2 context for ephemeral warm-up."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st, 200, body)
        self.assertEqual(body["strata_pin"]["resident"], "cache")
        self.assertIs(body["strata_pin"]["skipped"], False)

        # Non-ephemeral prefill_only call on the same engine must NOT emit ephemeral=1.
        list(eng_new.generate([1, 2, 3, 4], 0, {}, threading.Event(), prefill_only=True, ephemeral=False))

        gen_lines_new = [ln for ln in log_new.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines_new), 2)
        self.assertIn(" prefill=1 ", gen_lines_new[0])
        self.assertIn(" ephemeral=1 ", gen_lines_new[0])
        self.assertIn(" prefill=1 ", gen_lines_new[1])
        self.assertNotIn("ephemeral=1", gen_lines_new[1])

        # 2. Legacy engine without ephemeral_prefill in INFO must NOT receive ephemeral=1.
        eng_old, log_old, _ = self._spawn_engine(info="all_cached=0 engine=0.1.65")
        _, base_old = self._start_http(eng_old)
        st_old, body_old = self._post(base_old, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Legacy engine cache warm-up."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st_old, 200, body_old)
        self.assertIs(body_old["strata_pin"]["skipped"], False)

        # Direct ephemeral=True call on legacy engine also omits ephemeral=1.
        list(eng_old.generate([1, 2, 3, 4], 0, {}, threading.Event(), prefill_only=True, ephemeral=True))

        gen_lines_old = [ln for ln in log_old.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines_old), 2)
        for ln in gen_lines_old:
            self.assertIn(" prefill=1 ", ln)
            self.assertNotIn("ephemeral=", ln)

    def test_ephemeral_would_evict_returns_http_200_skipped_and_keeps_engine_in_step(self):
        eng, log_file, _ = self._spawn_engine(
            info="all_cached=1 ephemeral_prefill=1 engine=0.1.66",
            extra_args=["--would-evict"],
        )
        svc, base = self._start_http(eng)

        # Non-streaming warm-up refused by engine -> HTTP 200 with skipped=True, reason="would_evict"
        # and no 300 ms _swallow_trailing_done stall.
        t0 = time.monotonic()
        st, body = self._post(base, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Warm-up that would evict a long dialog."}],
            "strata_pin": {"name": "room-l2", "resident": "cache"},
        })
        non_stream_elapsed_s = time.monotonic() - t0
        self.assertEqual(st, 200, body)
        self.assertLess(
            non_stream_elapsed_s,
            0.15,
            f"ERR ephemeral_would_evict stalled unexpectedly: {non_stream_elapsed_s:.3f}s",
        )
        self.assertEqual(body["choices"][0]["message"]["content"], "")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"], {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0},
        })
        self.assertEqual(body["strata_pin"]["resident"], "cache")
        self.assertIs(body["strata_pin"]["skipped"], True)
        self.assertEqual(body["strata_pin"]["reason"], "would_evict")
        self.assertEqual(body["strata_pin"]["tokens"], 0)
        self.assertEqual(body["strata_pin"]["preempted"], 0)
        self.assertFalse(svc._pin_lock.locked())
        self.assertFalse(svc.fifo.locked())

        # Streaming warm-up refused by engine -> HTTP 200 SSE with skipped=True, reason="would_evict".
        t1 = time.monotonic()
        st_s, raw_s, evs_s = self._post_sse(base, {
            "model": "x",
            "max_tokens": 1,
            "stream": True,
            "messages": [{"role": "system", "content": "Streaming warm-up that would evict."}],
            "strata_pin": {"name": "room-l2", "resident": "cache"},
        })
        stream_elapsed_s = time.monotonic() - t1
        self.assertEqual(st_s, 200)
        self.assertLess(
            stream_elapsed_s,
            0.15,
            f"Streaming ERR ephemeral_would_evict stalled unexpectedly: {stream_elapsed_s:.3f}s",
        )
        self.assertIn("data: [DONE]", raw_s)
        pin_ev = next(e["strata_pin"] for e in evs_s if e.get("strata_pin") is not None)
        self.assertIs(pin_ev["skipped"], True)
        self.assertEqual(pin_ev["reason"], "would_evict")
        self.assertFalse(svc._pin_lock.locked())
        self.assertFalse(svc.fifo.locked())

        # Subsequent normal generation still gets its own answer (engine stays in step).
        got = list(eng.generate([10, 20, 30], 4, {}, threading.Event()))
        self.assertEqual(got, [103, 103])
        gen_lines = [ln for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines), 3)
        self.assertIn(" ephemeral=1 ", gen_lines[0])
        self.assertIn(" ephemeral=1 ", gen_lines[1])
        self.assertNotIn("ephemeral=1", gen_lines[2])

    def test_v1_status_reports_all_cached_and_ephemeral_non_evicting(self):
        cases = [
            ("all_cached=1 ephemeral_prefill=1 engine=0.1.66", True, True),
            ("all_cached=0 ephemeral_prefill=1 engine=0.1.66", False, True),
            ("all_cached=1 engine=0.1.65", True, False),
            ("engine=0.1.64", False, False),
        ]
        for info_str, want_cached, want_eph in cases:
            with self.subTest(info=info_str):
                eng, _, _ = self._spawn_engine(info=info_str)
                _, base = self._start_http(eng)
                st, status = self._get(base, "/v1/status")
                self.assertEqual(st, 200)
                self.assertIs(status["all_cached"], want_cached)
                self.assertIs(status["ephemeral_non_evicting"], want_eph)

        # Unloaded / missing info engine reports booleans cleanly without raising.
        tok = ByteTokenizer()
        mock_eng = server.MockEngine(tok, "</think>ok", max_context=CTX)
        svc = server.Service(mock_eng, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"))
        status_none = svc.v1_status()
        self.assertIs(status_none["all_cached"], False)
        self.assertIs(status_none["ephemeral_non_evicting"], False)

        mock_eng.info = {}
        status_empty = svc.v1_status()
        self.assertIs(status_empty["all_cached"], False)
        self.assertIs(status_empty["ephemeral_non_evicting"], False)

    def test_v1_status_wrapper_forwarding_info_without_ephemeral_generate_reports_false(self):
        tok = ByteTokenizer()

        # Wrapper like ReplicaPool / SplitEngine forwarding info={"ephemeral_prefill": 1, "all_cached": 1}
        # while its generate() does not accept prefill_only or ephemeral.
        class _WrapperNoPrefill(server.MockEngine):
            def __init__(self):
                super().__init__(tok, "</think>ok", max_context=CTX)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1}

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                return super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        # Wrapper accepting prefill_only but NOT ephemeral.
        class _WrapperPrefillOnly(server.MockEngine):
            def __init__(self):
                super().__init__(tok, "</think>ok", max_context=CTX)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1}

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                return super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        for cls in (_WrapperNoPrefill, _WrapperPrefillOnly):
            with self.subTest(wrapper=cls.__name__):
                _, base = self._start_http(cls())
                st, status = self._get(base, "/v1/status")
                self.assertEqual(st, 200)
                self.assertIs(status["all_cached"], True)
                self.assertIs(status["ephemeral_non_evicting"], False)

    def test_fast_poll_cancel_sends_stop_promptly_and_keeps_engine_in_step(self):
        eng, log_file, started_file = self._spawn_engine(
            info="all_cached=1 ephemeral_prefill=1 engine=0.1.66",
            extra_args=["--slow-prefill"],
        )
        cancel = _FastCancel()
        err: list[BaseException] = []

        def run_warm():
            try:
                for _ in eng.generate([1, 2, 3, 4], 0, {}, cancel, prefill_only=True, ephemeral=True):
                    pass
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                err.append(exc)

        t = threading.Thread(target=run_warm, daemon=True)
        t.start()
        deadline = time.monotonic() + 5.0
        while not started_file.exists() and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(started_file.exists(), "fake engine did not start slow prefill")

        t0 = time.monotonic()
        cancel.set()
        t.join(timeout=5.0)
        elapsed_s = time.monotonic() - t0

        self.assertFalse(t.is_alive(), "warm-up did not exit after cancel")
        self.assertEqual(err, [])
        # 15 ms fast-poll delivers STOP well under the 0.5 s normal poll interval.
        self.assertLess(elapsed_s, 0.25, f"fast-poll cancel took too long: {elapsed_s:.3f}s")

        wire_lines = log_file.read_text(encoding="utf-8").splitlines()
        self.assertIn("STOP", wire_lines)

        # Two following requests receive their own marker tokens (engine remains in lockstep).
        r2 = list(eng.generate([5, 6, 7], 4, {}, threading.Event()))
        r3 = list(eng.generate([8, 9, 10], 4, {}, threading.Event()))
        self.assertEqual(r2, [102, 102])
        self.assertEqual(r3, [103, 103])

    def test_cache_pin_preempted_race_when_flag_clears_during_gen_close(self):
        """Regression: if pin_preempt clears during gen.close() while last['finish']=='cancel'
        (or pin_preempt was observed during iteration), pin_prefix must return skipped=True/'preempted'."""
        tok = ByteTokenizer()

        class _PreemptRaceEngine(server.MockEngine):
            def __init__(self, svc_holder, mode):
                super().__init__(tok, "ok", max_context=CTX)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1}
                self._svc_holder = svc_holder
                self._mode = mode

            def generate(self, ids, max_new, sampling, cancel, embeddings=None,
                         prefill_only=False, ephemeral=False):
                svc = self._svc_holder[0]
                if self._mode == "cancel_finish":
                    # Engine noticed STOP and exited with finish="cancel", then preempt cleared before pin_prefix checks.
                    svc.pin_preempt.clear()
                    self.last = {"finish": "cancel", "reused": 0, "prompt_ms": 4.0}
                    return
                    yield  # pragma: no cover - make this a generator
                # Mode "preempt_cleared_on_close": pin_preempt is set while yielding, then cleared in gen.close().
                try:
                    svc.pin_preempt.set()
                    yield 1
                finally:
                    svc.pin_preempt.clear()
                    self.last = {"finish": "stop", "reused": 0, "prompt_ms": 4.0}

        for mode in ("cancel_finish", "preempt_cleared_on_close"):
            with self.subTest(mode=mode):
                holder: list = []
                eng = _PreemptRaceEngine(holder, mode)
                svc, base = self._start_http(eng)
                holder.append(svc)
                st, body = self._post(base, {
                    "model": "x",
                    "max_tokens": 1,
                    "messages": [{"role": "system", "content": "Layer-2 warm-up preempted mid-prefill."}],
                    "strata_pin": {"name": "room-l2-race", "resident": "cache", "prefill_only": True},
                })
                self.assertEqual(st, 200, body)
                self.assertIs(body["strata_pin"]["skipped"], True)
                self.assertEqual(body["strata_pin"]["reason"], "preempted")


if __name__ == "__main__":
    unittest.main()
