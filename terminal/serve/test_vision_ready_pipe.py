"""The picture reader's READY pipe (serve/server.py Vision._start_reader / _await_ready).

A crashing reader can start a debugger (ggml's abort path forks gdb) and the debugger writes to the reader's stdout, the pipe the server reads the
READY line from.  The first line of that pipe is then not READY.  The server used to kill the reader on any first line that was not READY, while the
debugger was still attached to it.  Now: READY and ERR lines are answers; any other line is a stray line, kept and logged, and the wait goes on with
ONE deadline.  A reader that is only printing is never killed.  A reader whose process has ended counts as ended after READY_GRACE_S even when a
debugger or a child still holds the pipe open.  The readers here are small Python scripts run as real processes.

    python -m serve.test_vision_ready_pipe
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import serve.server as server
from serve.frontend import ChatTemplate

ROOT = Path(__file__).resolve().parents[1]
FAKE_PNG = b"\x89PNG\r\n\x1a\n" + b"0123456789abcdef"


def plain_popen(what, args, **kw):                 # the real process, without the lifeline's anchor and watcher
    kw.pop("role", None)
    return subprocess.Popen(args, **kw)


class ReadyPipe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.procs = []
        self.addCleanup(self.stop_all)

    def stop_all(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait(timeout=10)
            for stream in (p.stdin, p.stdout):
                with contextlib.suppress(OSError, ValueError):
                    stream.close()

    def reader(self, body: str):
        """A Vision whose reader is a script with `body`; returns it (nothing started yet)."""
        script = Path(self.tmp.name) / ("reader%d.py" % len(list(Path(self.tmp.name).glob("reader*.py"))))
        script.write_text("import os, subprocess, sys, time\n" + textwrap.dedent(body), encoding="utf-8")
        v = server.Vision.__new__(server.Vision)
        v.spawn = ([sys.executable, "-u", str(script)], None, None)
        v.dir = Path(self.tmp.name)
        v.stopped, v.proc = True, None
        return v

    def start(self, v):
        """v._start_reader() with the process kept for cleanup; (the error or None, the text it printed, seconds taken)."""
        out, error, t0 = io.StringIO(), None, time.monotonic()
        real = plain_popen

        def keep(what, args, **kw):
            p = real(what, args, **kw)
            self.procs.append(p)
            return p

        with mock.patch.object(server, "popen", keep), contextlib.redirect_stdout(out):
            try:
                v._start_reader()
            except RuntimeError as e:
                error = e
        return error, out.getvalue(), time.monotonic() - t0

    def test_a_stray_line_before_READY_does_not_kill_the_reader(self):
        v = self.reader("""
            print("[New LWP 477206]", flush=True)
            time.sleep(1.0)
            print("READY 2560", flush=True)
            sys.stdin.readline()
        """)
        error, said, _ = self.start(v)
        self.assertIsNone(error)
        self.assertFalse(v.stopped)
        self.assertIsNone(v.proc.poll(), "a reader that was only printing is still running")
        self.assertIn("[New LWP 477206]", said)                      # logged
        self.assertIn("printed on its output", said)

    def test_the_encode_answers_after_READY_are_not_taken_by_the_start(self):
        v = self.reader("""
            print("noise", flush=True)
            print("READY 2560", flush=True)
            print("OK 7 1 1 1", flush=True)
            sys.stdin.readline()
        """)
        error, _, _ = self.start(v)
        self.assertIsNone(error)
        self.assertEqual(v._readline(5.0, "x"), "OK 7 1 1 1\n")

    def test_many_stray_lines_are_bounded_in_the_log_and_the_message(self):
        v = self.reader("""
            for i in range(200):
                print("stray %d" % i, flush=True)
            sys.exit(1)
        """)
        error, said, _ = self.start(v)
        self.assertIsNotNone(error)
        self.assertLessEqual(said.count("printed on its output"), server.Vision.STRAY_KEEP)
        self.assertIn("stray 199", str(error))                       # the last ones are in the message
        self.assertNotIn("stray 0 ", str(error) + " ")

    def test_a_stray_line_then_the_end_names_the_exit_and_the_line(self):
        v = self.reader("""
            print("[New LWP 5]", flush=True)
            sys.exit(1)
        """)
        error, _, took = self.start(v)
        self.assertIsNotNone(error)
        text = str(error)
        self.assertIn("did not start", text)
        self.assertIn("exit code 1", text)
        self.assertIn("[New LWP 5]", text)
        self.assertLess(took, 10)

    def test_a_stray_line_then_ERR_gives_the_ERR_line(self):
        v = self.reader("""
            print("[New LWP 5]", flush=True)
            print("ERR cannot load the vision encoder x.gguf", flush=True)
            sys.exit(1)
        """)
        error, _, _ = self.start(v)
        text = str(error)
        self.assertIn("ERR cannot load the vision encoder", text)
        self.assertIn("[New LWP 5]", text)

    def test_a_reader_that_only_prints_is_ended_at_the_deadline_with_its_lines_in_the_message(self):
        v = self.reader("""
            print("[New LWP 5]", flush=True)
            time.sleep(60)
        """)
        with mock.patch.object(server, "VISION_READY_S", 1.5):
            error, _, took = self.start(v)
        self.assertIsNotNone(error)
        self.assertIn("said nothing for", str(error))
        self.assertIn("[New LWP 5]", str(error))
        self.assertGreaterEqual(took, 1.4)
        self.assertLess(took, 8)
        self.assertIsNotNone(self.procs[-1].wait(timeout=10), "it was killed at the deadline (not before: the wait above took the whole deadline)")
        self.assertTrue(v.stopped)
        self.assertIsNone(v.proc)

    def test_a_reader_that_ended_while_a_child_holds_its_pipe_is_judged_after_the_grace(self):
        v = self.reader("""
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"], stdout=sys.stdout)     # the "debugger": holds the pipe
            print("[New LWP 5]", flush=True)
            os._exit(3)
        """)
        with mock.patch.object(server.Vision, "READY_GRACE_S", 0.5):
            error, _, took = self.start(v)
        self.assertIsNotNone(error)
        self.assertIn("exit code 3", str(error))
        self.assertLess(took, 4.5, "the pipe's end (5 s) is not waited for: the process's end is what counts")

    def test_a_silent_reader_that_dies_is_the_same_as_before(self):
        v = self.reader("""
            sys.exit(7)
        """)
        error, _, _ = self.start(v)
        self.assertIn("exit code 7", str(error))
        self.assertIn("without saying anything", str(error))

    def test_the_cause_in_a_stray_line_is_named(self):
        v = self.reader("""
            print("cudaMalloc failed: CUDA-capable device(s) is/are busy or unavailable", flush=True)
            sys.exit(1)
        """)
        error, _, _ = self.start(v)
        self.assertIn("Exclusive_Process", str(error))

    def test_no_deadline_means_wait_for_ever_not_fail_at_once(self):
        v = self.reader("""
            time.sleep(0.6)
            print("READY 2560", flush=True)
            sys.stdin.readline()
        """)
        with mock.patch.object(server, "VISION_READY_S", None):
            error, _, _ = self.start(v)
        self.assertIsNone(error)


class AsyncVisionStartup(unittest.TestCase):
    """Track 2A: async post-READY launch of non-elastic Vision, concurrent waiters, cancel, fallback, and shutdown."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.procs = []
        self.visions = []
        self.addCleanup(self.stop_all)

    def stop_all(self):
        for v in self.visions:
            with contextlib.suppress(Exception):
                v.close()
        for p in self.procs:
            if p.poll() is None:
                with contextlib.suppress(OSError):
                    p.kill()
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                p.wait(timeout=10)
            for stream in (p.stdin, p.stdout):
                with contextlib.suppress(OSError, ValueError):
                    if stream is not None:
                        stream.close()

    def write_script(self, body: str) -> list[str]:
        idx = len(list(Path(self.tmp.name).glob("async_reader*.py")))
        script = Path(self.tmp.name) / f"async_reader{idx}.py"
        script.write_text("import os, pathlib, sys, time\n" + textwrap.dedent(body), encoding="utf-8")
        return [sys.executable, "-u", str(script)]

    def make_vision(self, gpu_args: list[str], cpu_args: list[str] | None = None, *, elastic: bool = False) -> server.Vision:
        cfg = {
            "exe": gpu_args[0],
            "mmproj": str(Path(self.tmp.name) / "mmproj.gguf"),
            "model": str(Path(self.tmp.name) / "model.gguf"),
            "gpu": True,
            "elastic": elastic,
        }
        with mock.patch.object(server.Vision, "work_dir", return_value=Path(self.tmp.name)):
            v = server.Vision(cfg, lazy=True)
        v.spawn = (gpu_args, None, None)
        v.fallback = (cpu_args, None, None) if cpu_args is not None else None
        v.gpu_spawn, v.cpu_spawn = v.spawn, v.fallback
        self.visions.append(v)
        return v

    def _keep_popen(self, counter: list[int] | None = None):
        def keep(what, args, **kw):
            if counter is not None:
                counter.append(1)
            p = plain_popen(what, args, **kw)
            self.procs.append(p)
            return p
        return keep

    def _gated_encoder_script(self, gate: Path) -> list[str]:
        return self.write_script(f"""
            gate = pathlib.Path({str(gate)!r})
            while not gate.exists():
                time.sleep(0.02)
            print("READY 2560 own", flush=True)
            for line in sys.stdin:
                parts = line.strip().split()
                if not parts or parts[0] == "QUIT":
                    break
                if parts[0] == "ENC":
                    pathlib.Path(parts[2]).write_bytes(b"fake-sve-embeddings")
                    print("OK 4 2 2 1", flush=True)
        """)

    def _make_service(self, v: server.Vision) -> server.Service:
        tok = server.ByteTokenizer()
        eng = server.MockEngine(tok, ["hello text"])
        eng.max_context = 4096
        eng.loaded = True
        svc = server.Service(eng, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"), vision=v)
        return svc

    def test_async_non_elastic_returns_before_READY_and_text_does_not_block(self):
        gate = Path(self.tmp.name) / "go"
        v = self.make_vision(self._gated_encoder_script(gate))
        svc = self._make_service(v)

        with mock.patch.object(server, "popen", self._keep_popen()):
            t0 = time.monotonic()
            v.start_async()
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.5)
            self.assertTrue(v.is_starting())
            self.assertTrue(svc.has_vision())
            self.assertFalse(svc._vision_down())

            # Pure-text prepare + ensure_loaded must NOT block on in-flight Vision startup.
            t_txt = time.monotonic()
            svc.ensure_loaded()
            ids, _, _ = svc.prepare([{"role": "user", "content": "hi there"}], None, {})
            self.assertLess(time.monotonic() - t_txt, 0.5)
            self.assertTrue(ids)
            self.assertTrue(v.is_starting())

            gate.write_text("go", encoding="utf-8")
            v.wait_ready()
            self.assertFalse(v.is_starting())
            self.assertTrue(v.alive())

    def test_image_request_waits_for_async_vision_and_succeeds(self):
        gate = Path(self.tmp.name) / "go_img"
        v = self.make_vision(self._gated_encoder_script(gate))
        svc = self._make_service(v)
        img_path = Path(self.tmp.name) / "pic.png"
        img_path.write_bytes(FAKE_PNG)

        with mock.patch.object(server, "popen", self._keep_popen()):
            v.start_async()
            self.assertTrue(v.is_starting())

            def release_later():
                time.sleep(0.15)
                gate.write_text("go", encoding="utf-8")

            threading.Thread(target=release_later, daemon=True).start()
            t0 = time.monotonic()
            ids, _, _ = svc.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "describe"}, {"type": "image", "source": str(img_path)}]}],
                None,
                {},
            )
            self.assertGreaterEqual(time.monotonic() - t0, 0.12)
            self.assertTrue(ids)
            self.assertTrue(v.alive())
            # Also verify encode_prepared works after READY.
            out_path, ntok = v.encode_prepared(FAKE_PNG + b"extra", "a" * 32)
            self.assertEqual(ntok, 4)
            self.assertTrue(Path(out_path).exists())

    def test_concurrent_image_requests_share_single_spawn(self):
        gate = Path(self.tmp.name) / "go_conc"
        spawns: list[int] = []
        v = self.make_vision(self._gated_encoder_script(gate))
        svc = self._make_service(v)
        img_paths = []
        for i in range(3):
            p = Path(self.tmp.name) / f"pic_{i}.png"
            p.write_bytes(FAKE_PNG + bytes([i]))
            img_paths.append(p)

        results: list = [None] * 3
        errors: list = []
        ready_barrier = threading.Barrier(3, timeout=5.0)

        def worker(i: int):
            try:
                ready_barrier.wait()
                # Also call start_async() again to prove idempotency under contention.
                v.start_async()
                results[i] = svc.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": f"img {i}"}, {"type": "image", "source": str(img_paths[i])}]}],
                    None,
                    {},
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        with mock.patch.object(server, "popen", self._keep_popen(spawns)):
            v.start_async()
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
            for t in threads:
                t.start()
            time.sleep(0.15)
            gate.write_text("go", encoding="utf-8")
            for t in threads:
                t.join(timeout=10.0)
                self.assertFalse(t.is_alive())

        self.assertEqual(errors, [])
        self.assertEqual(len(spawns), 1, "concurrent image requests must share ONE Vision spawn")
        for r in results:
            self.assertIsNotNone(r)
            self.assertTrue(r[0])

    def test_client_cancel_while_waiting_raises_ClientGone_promptly(self):
        gate = Path(self.tmp.name) / "never_released"
        v = self.make_vision(self._gated_encoder_script(gate))
        svc = self._make_service(v)
        img_path = Path(self.tmp.name) / "cancel.png"
        img_path.write_bytes(FAKE_PNG)
        cancel = threading.Event()

        def cancel_soon():
            time.sleep(0.1)
            cancel.set()

        with mock.patch.object(server, "popen", self._keep_popen()):
            v.start_async()
            threading.Thread(target=cancel_soon, daemon=True).start()
            t0 = time.monotonic()
            with self.assertRaises(server.ClientGone):
                svc.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image", "source": str(img_path)}]}],
                    None,
                    {},
                    cancel=cancel,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.5)
            v.close()

    def test_gpu_failure_cpu_fallback_inside_async_start_succeeds(self):
        gpu_fail = self.write_script("""
            sys.stderr.write("cudaMalloc failed: out of memory\\n")
            sys.stderr.flush()
            print("ERR cudaMalloc failed", flush=True)
            sys.exit(1)
        """)
        cpu_ok = self.write_script("""
            time.sleep(0.1)
            print("READY 2560 own", flush=True)
            for line in sys.stdin:
                parts = line.strip().split()
                if not parts or parts[0] == "QUIT":
                    break
                if parts[0] == "ENC":
                    pathlib.Path(parts[2]).write_bytes(b"cpu-sve")
                    print("OK 4 2 2 1", flush=True)
        """)
        v = self.make_vision(gpu_fail, cpu_args=cpu_ok)
        svc = self._make_service(v)
        img_path = Path(self.tmp.name) / "fb.png"
        img_path.write_bytes(FAKE_PNG)

        with mock.patch.object(server, "popen", self._keep_popen()), \
             mock.patch.object(server, "card_free_mib", lambda index, amd=False: 128), \
             contextlib.redirect_stdout(io.StringIO()):
            v.start_async()
            ids, _, _ = svc.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "check"}, {"type": "image", "source": str(img_path)}]}],
                None,
                {},
            )
            self.assertTrue(ids)
            self.assertTrue(v.on_cpu)
            self.assertTrue(v.alive())
            self.assertIsNone(v._start_error)

    def test_complete_vision_failure_surfaces_error_without_hanging_and_text_works(self):
        fail_script = self.write_script("""
            time.sleep(0.08)
            print("ERR cannot open mmproj.gguf", flush=True)
            sys.exit(1)
        """)
        v = self.make_vision(fail_script, cpu_args=None)
        svc = self._make_service(v)
        img_path = Path(self.tmp.name) / "fail.png"
        img_path.write_bytes(FAKE_PNG)

        with mock.patch.object(server, "popen", self._keep_popen()), contextlib.redirect_stdout(io.StringIO()):
            v.start_async()
            # Waiting image request gets EngineDied (HTTP 503 path) and never hangs.
            with self.assertRaises(server.EngineDied) as cm:
                svc.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": "pic"}, {"type": "image", "source": str(img_path)}]}],
                    None,
                    {},
                )
            self.assertIn("cannot open mmproj.gguf", str(cm.exception))
            self.assertTrue(v._ready_event.is_set())
            self.assertFalse(v.is_starting())
            self.assertFalse(v.alive())

            # Text-only turns are NOT blocked or spin-looped by a failed background Vision start.
            self.assertFalse(svc._vision_down())
            with mock.patch.object(v, "restart", side_effect=AssertionError("must not spin-restart failed vision")):
                svc.ensure_loaded()
                ids, _, _ = svc.prepare([{"role": "user", "content": "text only"}], None, {})
                self.assertTrue(ids)

    def test_rapid_close_and_unload_during_async_start_leaves_no_orphan_processes(self):
        # Test 1: close() mid-start while child is sleeping before READY.
        slow = self.write_script("""
            time.sleep(60)
        """)
        v1 = self.make_vision(slow)
        with mock.patch.object(server, "popen", self._keep_popen()):
            v1.start_async()
            deadline = time.monotonic() + 3.0
            while v1.proc is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIsNotNone(v1.proc)
            spawned_proc = v1.proc
            t0 = time.monotonic()
            v1.close()
            self.assertLess(time.monotonic() - t0, 3.0)
            self.assertIsNotNone(spawned_proc.poll(), "aborted child process must be terminated")
            self.assertTrue(v1._ready_event.is_set())
            self.assertFalse(v1.is_starting())
            self.assertIsNone(v1.proc)
            if v1._start_thread is not None:
                self.assertFalse(v1._start_thread.is_alive())

        # Test 2: unload() mid-start, then restart() succeeds cleanly (resets _closing).
        gate = Path(self.tmp.name) / "go_restart"
        v2 = self.make_vision(self._gated_encoder_script(gate))
        with mock.patch.object(server, "popen", self._keep_popen()):
            v2.start_async()
            deadline = time.monotonic() + 3.0
            while v2.proc is None and time.monotonic() < deadline:
                time.sleep(0.01)
            proc2 = v2.proc
            v2.unload()
            self.assertIsNotNone(proc2.poll(), "unloaded mid-start process must be terminated")
            self.assertFalse(v2.alive())
            gate.write_text("go", encoding="utf-8")
            v2.restart()
            self.assertTrue(v2.alive())
            self.assertFalse(v2._closed)
            self.assertFalse(v2._stop_event.is_set())
            self.assertFalse(v2._start_aborted)

    def test_close_aborting_async_start_wakes_waiters_with_EngineDied_and_idle_elastic_unaffected(self):
        gate = Path(self.tmp.name) / "never_open"
        v = self.make_vision(self._gated_encoder_script(gate))
        svc = self._make_service(v)
        img_path = Path(self.tmp.name) / "abort_img.png"
        img_path.write_bytes(FAKE_PNG)

        direct_err: list[BaseException] = []
        prep_err: list[BaseException] = []
        entered_wait = threading.Barrier(3, timeout=5.0)

        def direct_waiter():
            entered_wait.wait()
            try:
                v.wait_ready()
            except BaseException as exc:  # noqa: BLE001
                direct_err.append(exc)

        def prepare_waiter():
            entered_wait.wait()
            try:
                svc.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": "pic"}, {"type": "image", "source": str(img_path)}]}],
                    None,
                    {},
                )
            except BaseException as exc:  # noqa: BLE001
                prep_err.append(exc)

        with mock.patch.object(server, "popen", self._keep_popen()):
            v.start_async()
            t1 = threading.Thread(target=direct_waiter)
            t2 = threading.Thread(target=prepare_waiter)
            t1.start()
            t2.start()
            entered_wait.wait()
            time.sleep(0.08)
            t0 = time.monotonic()
            v.close()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            self.assertLess(time.monotonic() - t0, 2.0)

        self.assertEqual(len(direct_err), 1)
        self.assertIsInstance(direct_err[0], server.EngineDied)
        self.assertEqual(len(prep_err), 1)
        self.assertIsInstance(prep_err[0], server.EngineDied)

        # Idle elastic reader that was unloaded (never had an aborted start_async) must NOT fail wait_ready().
        gate_el = Path(self.tmp.name) / "elastic_ready"
        gate_el.write_text("go", encoding="utf-8")
        v_el = self.make_vision(self._gated_encoder_script(gate_el), elastic=True)
        svc_el = self._make_service(v_el)
        with mock.patch.object(server, "popen", self._keep_popen()):
            v_el.unload()
            v_el.wait_ready()  # must return normally, not raise EngineDied
            ids, _, _ = svc_el.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "elastic"}, {"type": "image", "source": str(img_path)}]}],
                None,
                {},
            )
            self.assertTrue(ids)
            self.assertTrue(v_el.alive())

    def test_stale_start_thread_after_restart_cannot_uncancel_or_corrupt_new_proc_and_alive_snapshots_proc(self):
        class FakeProc:
            def __init__(self, tag: str):
                self.tag = tag
                self.killed = False
                self.returncode = None
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("READY 2560 own\n")

            def poll(self):
                return self.returncode

            def kill(self):
                self.killed = True
                self.returncode = -9

            def wait(self, timeout=None):
                return self.returncode if self.returncode is not None else 0

        stale_in_popen = threading.Event()
        release_stale = threading.Event()
        stale_proc = FakeProc("stale")
        new_proc = FakeProc("new")
        popen_calls: list[list[str]] = []

        def controlled_popen(what, args, **kw):
            popen_calls.append(list(args))
            if len(popen_calls) == 1:
                stale_in_popen.set()
                release_stale.wait(timeout=5.0)
                return stale_proc
            return new_proc

        v = self.make_vision(["/opt/gpu-reader"], cpu_args=["/opt/cpu-reader"])
        real_thread_join = threading.Thread.join

        def short_join_for_start(thread_self, timeout=None):
            if thread_self.name == "strata-vision-start" and not release_stale.is_set():
                return real_thread_join(thread_self, timeout=0.02)
            return real_thread_join(thread_self, timeout=timeout)

        with mock.patch.object(server, "popen", side_effect=controlled_popen), \
             mock.patch.object(threading.Thread, "join", short_join_for_start):
            v.start_async()
            self.assertTrue(stale_in_popen.wait(timeout=3.0))
            stale_thread = v._start_thread
            old_stop_ev = v._stop_event

            # restart() times out joining stale_thread and launches a fresh generation.
            v.restart()
            self.assertIs(v.proc, new_proc)
            self.assertTrue(v.alive())
            self.assertTrue(old_stop_ev.is_set())
            self.assertIsNot(v._stop_event, old_stop_ev)

            # Now let stale_thread unwind: it must kill stale_proc, NEVER touch new_proc, and NEVER spawn fallback.
            release_stale.set()
            real_thread_join(stale_thread, timeout=5.0)
            self.assertFalse(stale_thread.is_alive())

        self.assertTrue(stale_proc.killed, "stale attempt's child must be killed")
        self.assertFalse(new_proc.killed, "restart's new child must remain untouched")
        self.assertIs(v.proc, new_proc)
        self.assertTrue(v.alive())
        self.assertFalse(v.on_cpu)
        self.assertEqual(len(popen_calls), 2, "stale thread must not spawn CPU fallback or duplicate process")

        # alive() must snapshot self.proc so a concurrent clear to None never raises AttributeError.
        class RacyVision(server.Vision):
            def __init__(self, first_proc):
                self._reads = 0
                self._first = first_proc
                self.stopped = False

            @property
            def proc(self):
                self._reads += 1
                return self._first if self._reads == 1 else None

        rv = RacyVision(new_proc)
        self.assertTrue(rv.alive())
        self.assertEqual(rv._reads, 1, "alive() must read self.proc only once")

        # _start_gpu_reader retry sleep must wake immediately on stop_ev.set().
        v_retry = self.make_vision(["/opt/gpu-reader"], cpu_args=None)
        stop_ev = threading.Event()
        attempts = [0]

        def fail_once(stop_ev=None):
            attempts[0] += 1
            raise RuntimeError("cuda init busy")

        def cancel_soon():
            time.sleep(0.08)
            stop_ev.set()

        v_retry._start_reader = fail_once
        with mock.patch.object(server.vision_reader, "retry_gpu_start", return_value=True), \
             mock.patch.object(server.vision_reader, "CONTEXT_RETRY_WAIT_S", 10.0):
            threading.Thread(target=cancel_soon, daemon=True).start()
            t0 = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "closing"):
                v_retry._start_gpu_reader(stop_ev=stop_ev)
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertEqual(attempts[0], 1)

    def test_ensure_loaded_pauses_async_vision_before_engine_restart_and_resumes_after(self):
        gate = Path(self.tmp.name) / "go_ensure"
        v = self.make_vision(self._gated_encoder_script(gate))
        svc = self._make_service(v)
        svc.engine.loaded = False
        svc.engine.alive = lambda: svc.engine.loaded
        svc.engine.unloaded = False
        svc.engine.exit_code = lambda: 1

        events: list[str] = []
        orig_unload = v.unload
        orig_start_async = v.start_async

        def tracked_unload():
            events.append("vision_unload")
            return orig_unload()

        def tracked_start_async():
            events.append("vision_start_async")
            return orig_start_async()

        def fake_engine_restart():
            self.assertFalse(svc._vision_is_starting(), "Vision must not be starting during engine.restart()")
            self.assertFalse(v.alive(), "Vision must not be running during engine.restart()")
            events.append("engine_restart")
            svc.engine.loaded = True

        v.unload = tracked_unload
        v.start_async = tracked_start_async
        svc.engine.restart = fake_engine_restart

        with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
             mock.patch.object(server, "popen", self._keep_popen()), \
             contextlib.redirect_stdout(io.StringIO()):
            orig_start_async()
            self.assertTrue(svc._vision_is_starting())
            self.assertFalse(svc._vision_down())
            self.assertFalse(svc.loaded())

            svc.ensure_loaded()
            self.assertEqual(events, ["vision_unload", "engine_restart", "vision_start_async"])
            self.assertTrue(svc._vision_is_starting())

            gate.write_text("go", encoding="utf-8")
            v.wait_ready()
            self.assertTrue(v.alive())

        # Failure path: if engine.restart() fails while Vision was paused, Vision stays stopped.
        gate2 = Path(self.tmp.name) / "go_ensure_fail"
        v_fail = self.make_vision(self._gated_encoder_script(gate2))
        svc_fail = self._make_service(v_fail)
        svc_fail.engine.loaded = False
        svc_fail.engine.alive = lambda: svc_fail.engine.loaded
        svc_fail.engine.unloaded = False
        svc_fail.engine.exit_code = lambda: 1
        fail_events: list[str] = []
        orig_unload_f = v_fail.unload
        orig_start_async_f = v_fail.start_async
        v_fail.unload = lambda: (fail_events.append("vision_unload"), orig_unload_f())[1]
        v_fail.start_async = lambda: (fail_events.append("vision_start_async"), orig_start_async_f())[1]

        def failing_restart():
            fail_events.append("engine_restart_fail")
            raise RuntimeError("engine crashed on restart")

        svc_fail.engine.restart = failing_restart
        with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
             mock.patch.object(server, "popen", self._keep_popen()), \
             contextlib.redirect_stdout(io.StringIO()):
            orig_start_async_f()
            self.assertTrue(svc_fail._vision_is_starting())
            with self.assertRaisesRegex(RuntimeError, "engine crashed on restart"):
                svc_fail.ensure_loaded()
            self.assertEqual(fail_events, ["vision_unload", "engine_restart_fail"])
            self.assertFalse(svc_fail._vision_is_starting())
            self.assertFalse(v_fail.alive())

    def test_start_model_launches_non_elastic_vision_after_engine_ready_and_respects_rollback(self):
        events: list[str] = []
        real_elastic_of = server.Vision.elastic_of

        class FakeVision:
            def __init__(self, vcfg, log=None, env=None, lazy=False, allow_win8g_default=True):
                self.elastic = real_elastic_of(vcfg)
                self.lazy_arg = lazy
                events.append(f"vision_init(lazy={lazy},elastic={self.elastic})")

            def start_async(self):
                events.append("vision_start_async")

        class FakeEngine:
            info = {}
            spawn = (None, None, None)

        def fake_engine_start(*a, **kw):
            events.append("engine_start")
            return FakeEngine()

        cfg = {
            "exe": "/opt/strata-poly",
            "args": ["--model", "m.gguf"],
            "vision": {"exe": "/opt/strata-vision", "mmproj": "mm.gguf", "model": "m.gguf", "gpu": True, "elastic": False},
        }

        # Default (parallel ON): Vision created lazy=True, engine starts FIRST, then vision.start_async()!
        events.clear()
        with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
             mock.patch.object(server, "Vision", FakeVision), \
             mock.patch.object(server, "start_engine_or_fallback", side_effect=fake_engine_start), \
             contextlib.redirect_stdout(io.StringIO()):
            eng, vis, _, _, _ = server.start_model(cfg, tok=None, lazy=False)
        self.assertIsInstance(eng, FakeEngine)
        self.assertIsInstance(vis, FakeVision)
        self.assertEqual(events, ["vision_init(lazy=True,elastic=False)", "engine_start", "vision_start_async"])

        # Rollback (STRATA_SERVER_PARALLEL_STARTUP=0): Vision created lazy=False synchronously before engine!
        events.clear()
        with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "0"}, clear=False), \
             mock.patch.object(server, "Vision", FakeVision), \
             mock.patch.object(server, "start_engine_or_fallback", side_effect=fake_engine_start), \
             contextlib.redirect_stdout(io.StringIO()):
            server.start_model(cfg, tok=None, lazy=False)
        self.assertEqual(events, ["vision_init(lazy=False,elastic=False)", "engine_start"])

        # Elastic vision: never calls start_async() even when parallel startup is ON.
        events.clear()
        elastic_cfg = {**cfg, "vision": {**cfg["vision"], "elastic": True}}
        with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
             mock.patch.object(server, "Vision", FakeVision), \
             mock.patch.object(server, "start_engine_or_fallback", side_effect=fake_engine_start), \
             contextlib.redirect_stdout(io.StringIO()):
            server.start_model(elastic_cfg, tok=None, lazy=False)
        self.assertEqual(events, ["vision_init(lazy=False,elastic=True)", "engine_start"])


class ParallelTokenizerAndStartupProf(unittest.TestCase):
    """Track 2A: parallel load_tokenizer() + start_model(), error cleanup, rollback, and STRATA_STARTUP_PROF."""

    def _make_config_and_tok(self, td: str, *, exe: str = "/opt/strata-poly", extra_cfg: dict | None = None):
        root = Path(td)
        tok_dir = root / "tok"
        tok_dir.mkdir()
        (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (tok_dir / "tokenizer.json").write_text(json.dumps({"pre": "qwen4"}), encoding="utf-8")
        cfg = {
            "exe": exe,
            "args": ["--model", "qwen4.gguf"],
            "model_name": "qwen4",
            "tokenizer": str(tok_dir),
            **(extra_cfg or {}),
        }
        cfg_path = root / "strata-qwen4.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        return cfg_path, tok_dir

    def test_env_helper_parsing(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SERVER_PARALLEL_STARTUP", None)
            os.environ.pop("STRATA_STARTUP_PROF", None)
            self.assertTrue(server.server_parallel_startup_enabled())
            self.assertFalse(server.startup_prof_enabled())
        for off in ("0", "off", "OFF", " false ", "No"):
            with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": off}, clear=False):
                self.assertFalse(server.server_parallel_startup_enabled(), off)
        for on in ("1", "true", "ON", " yes "):
            with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": on, "STRATA_STARTUP_PROF": on}, clear=False):
                self.assertTrue(server.server_parallel_startup_enabled(), on)
                self.assertTrue(server.startup_prof_enabled(), on)

    def test_parallel_tokenizer_overlaps_with_start_model(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path, _ = self._make_config_and_tok(td)
            barrier = threading.Barrier(2, timeout=3.0)
            tok_inst = server.ByteTokenizer()
            seen_tok_arg = []

            def fake_load_tok(p):
                barrier.wait()  # only passes if start_model() -> start_engine_or_fallback() runs concurrently!
                return tok_inst

            def fake_engine_start(cfg, exe, effort_cli, env, lazy, tok, **kw):
                seen_tok_arg.append(tok)
                barrier.wait()
                eng = server.MockEngine(tok_inst, ["ok"])
                eng.max_context = 4096
                eng.info = {}
                eng.spawn = ("/opt/strata-poly", [], None)
                return eng

            dummy_httpd = SimpleNamespace(server_address=("127.0.0.1", 18095), shutdown=lambda: None)
            with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
                 mock.patch.object(server, "load_tokenizer", side_effect=fake_load_tok), \
                 mock.patch.object(server, "start_engine_or_fallback", side_effect=fake_engine_start), \
                 mock.patch.object(server, "Server", side_effect=lambda *a, **kw: mock.MagicMock()), \
                 mock.patch.object(server, "serve", return_value=dummy_httpd), \
                 mock.patch.object(server, "lifeline"), \
                 mock.patch.object(server.time, "sleep", side_effect=KeyboardInterrupt), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = server.main(["--engine", "strata", "--config", str(cfg_path), "--port", "0"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_tok_arg), 1)
            self.assertIsInstance(seen_tok_arg[0], server._DeferredTokenizer)

            # With STRATA_SERVER_PARALLEL_STARTUP=0: load_tokenizer finishes BEFORE start_model is called.
            order: list[str] = []
            seen_tok_arg.clear()

            def sync_load_tok(p):
                order.append("tok")
                return tok_inst

            def sync_start_model(cfg, tok, lazy=False):
                order.append("engine")
                seen_tok_arg.append(tok)
                eng = server.MockEngine(tok_inst, ["ok"])
                eng.max_context = 4096
                return eng, None, {}, None, []

            with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "0"}, clear=False), \
                 mock.patch.object(server, "load_tokenizer", side_effect=sync_load_tok), \
                 mock.patch.object(server, "start_model", side_effect=sync_start_model), \
                 mock.patch.object(server, "Server", side_effect=lambda *a, **kw: mock.MagicMock()), \
                 mock.patch.object(server, "serve", return_value=dummy_httpd), \
                 mock.patch.object(server, "lifeline"), \
                 mock.patch.object(server.time, "sleep", side_effect=KeyboardInterrupt), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = server.main(["--engine", "strata", "--config", str(cfg_path), "--port", "0"])
            self.assertEqual(rc, 0)
            self.assertEqual(order, ["tok", "engine"])
            self.assertIs(seen_tok_arg[0], tok_inst)

    def test_parallel_tokenizer_failure_closes_engine_and_vision(self):
        import strata_tokenizer as ST

        with tempfile.TemporaryDirectory() as td:
            cfg_path, _ = self._make_config_and_tok(td)
            closed = {"engine": 0, "vision": 0}

            class FakeEng:
                max_context = 4096
                info = {}

                def close(self):
                    closed["engine"] += 1

            class FakeVis:
                def shutdown(self):
                    closed["vision"] += 1

            def bad_tok(p):
                raise ST.UnknownPreTokenizer("qwen99")

            def fake_start_model(cfg, tok, lazy=False):
                return FakeEng(), FakeVis(), {}, None, []

            err = io.StringIO()
            with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
                 mock.patch.object(server, "load_tokenizer", side_effect=bad_tok), \
                 mock.patch.object(server, "start_model", side_effect=fake_start_model), \
                 mock.patch.object(server, "Server", side_effect=lambda *a, **kw: mock.MagicMock()), \
                 mock.patch.object(server, "lifeline"), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(err), \
                 self.assertRaises(SystemExit) as cm:
                server.main(["--engine", "strata", "--config", str(cfg_path), "--port", "0"])

            self.assertEqual(cm.exception.code, 2)
            self.assertEqual(closed, {"engine": 1, "vision": 1})
            self.assertIn("qwen99", err.getvalue())

    def test_keyboard_interrupt_during_parallel_tok_join_closes_engine_and_vision(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path, _ = self._make_config_and_tok(td)
            closed = {"engine": 0, "vision": 0}
            release_tok = threading.Event()

            class FakeEng:
                max_context = 4096
                info = {}

                def close(self):
                    closed["engine"] += 1

            class FakeVis:
                def shutdown(self):
                    closed["vision"] += 1

            def slow_tok(p):
                release_tok.wait(timeout=5.0)
                return server.ByteTokenizer()

            def fake_start_model(cfg, tok, lazy=False):
                return FakeEng(), FakeVis(), {}, None, []

            real_join = threading.Thread.join

            def interrupt_tok_join(thread_self, timeout=None):
                if thread_self.name == "strata-tok-load":
                    raise KeyboardInterrupt()
                return real_join(thread_self, timeout=timeout)

            try:
                with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
                     mock.patch.object(server, "load_tokenizer", side_effect=slow_tok), \
                     mock.patch.object(server, "start_model", side_effect=fake_start_model), \
                     mock.patch.object(server, "Server", side_effect=lambda *a, **kw: mock.MagicMock()), \
                     mock.patch.object(server, "lifeline"), \
                     mock.patch.object(threading.Thread, "join", interrupt_tok_join), \
                     contextlib.redirect_stdout(io.StringIO()), \
                     self.assertRaises(KeyboardInterrupt):
                    server.main(["--engine", "strata", "--config", str(cfg_path), "--port", "0"])
            finally:
                release_tok.set()

            self.assertEqual(closed, {"engine": 1, "vision": 1})

    def test_legacy_strata_effort_end_loads_tokenizer_synchronously(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path, _ = self._make_config_and_tok(
                td, exe="/opt/strata", extra_cfg={"effort_position": "end", "model_name": "qwen38"}
            )
            tok_inst = server.ByteTokenizer()
            seen_tok: list = []

            def fake_start_model(cfg, tok, lazy=False):
                seen_tok.append(tok)
                raise RuntimeError("stop-here")

            with mock.patch.dict(os.environ, {"STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
                 mock.patch.object(server, "load_tokenizer", return_value=tok_inst), \
                 mock.patch.object(server, "start_model", side_effect=fake_start_model), \
                 mock.patch.object(server, "Server", side_effect=lambda *a, **kw: mock.MagicMock()), \
                 mock.patch.object(server, "lifeline"), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaisesRegex(RuntimeError, "stop-here"):
                server.main(["--engine", "strata", "--config", str(cfg_path), "--port", "0"])

            self.assertEqual(seen_tok, [tok_inst], "legacy strata + effort_position=end must pass real tok")

    def test_startup_prof_emits_breakdown_to_stderr_when_on_and_silent_when_off(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path, _ = self._make_config_and_tok(td)
            tok_inst = server.ByteTokenizer()
            dummy_httpd = SimpleNamespace(server_address=("127.0.0.1", 18096), shutdown=lambda: None)

            def fake_start_model(cfg, tok, lazy=False):
                prof_box = server._start_options.get("_prof")
                if isinstance(prof_box, dict):
                    prof_box["vision_init_ms"] = 1.2
                    prof_box["vision_mode"] = "async"
                    prof_box["engine_start_ms"] = 12.3
                eng = server.MockEngine(tok_inst, ["ok"])
                eng.max_context = 4096
                return eng, None, {}, None, []

            # STRATA_STARTUP_PROF=1 -> emits server breakdown to stderr.
            err_on = io.StringIO()
            with mock.patch.dict(os.environ, {"STRATA_STARTUP_PROF": "1", "STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
                 mock.patch.object(server, "load_tokenizer", return_value=tok_inst), \
                 mock.patch.object(server, "start_model", side_effect=fake_start_model), \
                 mock.patch.object(server, "Server", side_effect=lambda *a, **kw: mock.MagicMock()), \
                 mock.patch.object(server, "serve", return_value=dummy_httpd), \
                 mock.patch.object(server, "lifeline"), \
                 mock.patch.object(server.time, "sleep", side_effect=KeyboardInterrupt), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(err_on):
                rc = server.main(["--engine", "strata", "--config", str(cfg_path), "--port", "0"])
            self.assertEqual(rc, 0)
            prof_line = err_on.getvalue()
            self.assertIn("[strata-startup-prof] server:", prof_line)
            for key in ("tok_ms=", "vision_init_ms=1.2", "vision_mode=async", "engine_start_ms=12.3", "tok_wait_ms=", "total_ready_ms="):
                self.assertIn(key, prof_line)

            # STRATA_STARTUP_PROF=0 -> emits nothing.
            err_off = io.StringIO()
            with mock.patch.dict(os.environ, {"STRATA_STARTUP_PROF": "0", "STRATA_SERVER_PARALLEL_STARTUP": "1"}, clear=False), \
                 mock.patch.object(server, "load_tokenizer", return_value=tok_inst), \
                 mock.patch.object(server, "start_model", side_effect=fake_start_model), \
                 mock.patch.object(server, "Server", side_effect=lambda *a, **kw: mock.MagicMock()), \
                 mock.patch.object(server, "serve", return_value=dummy_httpd), \
                 mock.patch.object(server, "lifeline"), \
                 mock.patch.object(server.time, "sleep", side_effect=KeyboardInterrupt), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(err_off):
                rc = server.main(["--engine", "strata", "--config", str(cfg_path), "--port", "0"])
            self.assertEqual(rc, 0)
            self.assertNotIn("[strata-startup-prof]", err_off.getvalue())

            # Also verify Vision._run_async_start profiling line when ON vs OFF.
            script = Path(td) / "v_prof.py"
            script.write_text('import sys\nprint("READY 2560 own", flush=True)\nsys.stdin.readline()\n', encoding="utf-8")
            procs = []

            def keep(what, args, **kw):
                p = plain_popen(what, args, **kw)
                procs.append(p)
                return p

            try:
                for val, expect in (("1", True), ("0", False)):
                    v = server.Vision.__new__(server.Vision)
                    v.spawn = ([sys.executable, "-u", str(script)], None, None)
                    v.fallback = None
                    v.dir = Path(td)
                    v.stopped, v.proc, v.on_cpu, v.elastic = True, None, False, False
                    err_v = io.StringIO()
                    with mock.patch.dict(os.environ, {"STRATA_STARTUP_PROF": val}, clear=False), \
                         mock.patch.object(server, "popen", keep), \
                         contextlib.redirect_stderr(err_v):
                        v.start_async()
                        v.wait_ready()
                        v.close()
                    if expect:
                        self.assertIn("[strata-startup-prof] vision_async_ready_ms=", err_v.getvalue())
                        self.assertIn("on_cpu=0 ok=1", err_v.getvalue())
                    else:
                        self.assertNotIn("[strata-startup-prof]", err_v.getvalue())
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.kill()
                    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                        p.wait(timeout=5)
                    for st in (p.stdin, p.stdout):
                        with contextlib.suppress(OSError, ValueError):
                            if st is not None:
                                st.close()


if __name__ == "__main__":
    unittest.main()
