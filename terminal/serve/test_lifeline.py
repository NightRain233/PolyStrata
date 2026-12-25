"""serve/lifeline.py: a process PolyStrata starts ends when the process that started it ends, however that ends.

    python -m unittest serve.test_lifeline

Each case runs a small "server" process (a fresh interpreter) that starts a sleeping child through
`lifeline.popen`, then ends that server the hard way (kill -9 / TerminateProcess), and checks that the child
is gone. The mechanism under test is Windows' job object, Linux's PR_SET_PDEATHSIG, or the portable watcher
(forced with STRATA_LIFELINE=watcher so it is proven on every POSIX box, not only on macOS).
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSIX = os.name == "posix"

SERVER = textwrap.dedent("""
    import os, sys, time, threading, subprocess
    sys.path.insert(0, {root!r})
    from serve import lifeline
    mode = sys.argv[1]
    sleeper = [sys.executable, "-c", "import time; time.sleep(600)"]
    out = {{"mechanism": lifeline.mechanism()}}
    if mode == "thread":                       # started on a request thread that ends at once
        box = []
        t = threading.Thread(target=lambda: box.append(lifeline.popen(sleeper, "engine")))
        t.start(); t.join()
        child = box[0]
    else:
        child = lifeline.popen(sleeper, "engine")
    out["child"] = child.pid
    out["server"] = os.getpid()
    print(__import__("json").dumps(out), flush=True)
    if mode == "exit":                         # ends normally, the child still running
        sys.exit(0)
    time.sleep(600)
""")


def alive(pid: int) -> bool:
    from strata_control import procs
    return procs.start_token(pid) is not None


class Lifeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="strata-lifeline-")
        self.addCleanup(self.temp.cleanup)
        self.env = {**os.environ, "LOCALAPPDATA": self.temp.name, "XDG_STATE_HOME": self.temp.name,
                    "PYTHONPATH": str(ROOT)}
        self.script = Path(self.temp.name) / "server.py"
        self.script.write_text(SERVER.format(root=str(ROOT)), encoding="utf-8")
        self.spawned = []
        self.addCleanup(self._reap)

    def _reap(self):
        for pid in self.spawned:
            if alive(pid):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass

    def launch(self, mode, **env):
        proc = subprocess.Popen([sys.executable, str(self.script), mode], stdout=subprocess.PIPE, text=True,
                                env={**self.env, **env})
        info = json.loads(proc.stdout.readline())
        self.spawned.append(info["child"])
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        return proc, info

    def wait_gone(self, pid, seconds=15):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if not alive(pid):
                return True
            time.sleep(0.1)
        return not alive(pid)

    def hard_kill(self, proc):
        if POSIX:
            os.kill(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait(timeout=10)

    def _killed_parent_takes_the_child(self, **env):
        proc, info = self.launch("sleep", **env)
        self.assertTrue(alive(info["child"]))
        self.hard_kill(proc)
        self.assertTrue(self.wait_gone(info["child"]), f"the child outlived a killed server ({info['mechanism']})")
        return info["mechanism"]

    def test_a_child_ends_when_its_server_is_killed(self):
        self.assertIn(self._killed_parent_takes_the_child(), ("job", "pdeathsig", "watcher"))

    @unittest.skipUnless(POSIX, "the portable watcher is the POSIX path")
    def test_the_portable_watcher_ends_the_child_when_the_server_is_killed(self):
        self.assertEqual(self._killed_parent_takes_the_child(STRATA_LIFELINE="watcher"), "watcher")

    @unittest.skipUnless(POSIX, "the portable watcher is the POSIX path")
    def test_the_watcher_token_does_not_change_with_the_child_state(self):
        """The watcher's token has to be the child's START TIME, and nothing that moves while it runs.

        The token used to come from `ps -o lstart=,stat=`, so it carried the state character as well.  A child
        is R (running) for the first milliseconds of its life and then settles to S (sleeping); the token is
        taken right after `popen`, so the watcher then compared 'S' against its 'R' token, decided the child
        was not the one it had been told about, and exited WITHOUT signalling it.  That is the "child outlived
        a killed server" failure, and it appeared or vanished depending on which state the spawn was sampled
        in - which is why it read as a flake.  Sampled while the child spins (R) and again while it sleeps
        (S), the token must be the same either way.
        """
        from serve import lifeline
        from unittest import mock
        # in-process popen() means procs.write_record() would use the REAL per-user state dir; setUp's env only
        # reaches subprocesses. Keep this test's launch record in the temp dir like the other cases.
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": self.temp.name, "LOCALAPPDATA": self.temp.name}):
            child = lifeline.popen([sys.executable, "-c",
                                    "import time\nend = time.time() + 1.5\nwhile time.time() < end:\n    pass\n"
                                    "time.sleep(30)"], "engine")
        self.spawned.append(child.pid)
        self.addCleanup(lambda: child.poll() is None and child.kill())

        def state():
            """The child's state character, read independently of the code under test ('R' running, 'S' asleep)."""
            out = subprocess.run(["ps", "-o", "stat=", "-p", str(child.pid)], capture_output=True, text=True).stdout
            return out.strip()[:1]

        while_spinning = lifeline._start_token(child.pid)
        spinning_state = state()
        time.sleep(2.0)                                        # asleep by now
        while_sleeping = lifeline._start_token(child.pid)
        sleeping_state = state()
        self.assertEqual((spinning_state, sleeping_state), ("R", "S"),
                         "the child did not go from running to sleeping, so this proves nothing about the token")
        self.assertTrue(while_spinning and while_sleeping, (while_spinning, while_sleeping))
        self.assertEqual(while_spinning, while_sleeping,
                         "the token moved with the child's state, so the watcher would skip the kill")

    @unittest.skipUnless(sys.platform.startswith("linux"), "PR_SET_PDEATHSIG is Linux")
    def test_a_child_started_on_a_request_thread_outlives_that_thread_but_not_the_server(self):
        proc, info = self.launch("thread")
        self.assertEqual(info["mechanism"], "pdeathsig")
        time.sleep(1.0)
        self.assertTrue(alive(info["child"]), "the request thread ended and took the child with it")
        self.hard_kill(proc)
        self.assertTrue(self.wait_gone(info["child"]))

    def test_a_server_that_exits_normally_leaves_nothing_behind(self):
        proc, info = self.launch("exit")
        proc.wait(timeout=15)
        self.assertTrue(self.wait_gone(info["child"]), "end_children at exit must stop what is still running")

    def test_the_child_is_recorded_while_it_runs_and_forgotten_after(self):
        from strata_control import paths, procs
        proc, info = self.launch("sleep")
        base = Path(self.temp.name) / (paths.XDG_NAME if POSIX else paths.APP_NAME) / "procs"
        record = base / f"{info['child']}.json"
        deadline = time.monotonic() + 5
        while not record.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        data = json.loads(record.read_text(encoding="utf-8"))
        self.assertEqual((data["pid"], data["role"], data["parent"]["pid"]), (info["child"], "engine", info["server"]))
        self.assertEqual(data["token"], procs.start_token(info["child"]))
        self.hard_kill(proc)
        self.assertTrue(self.wait_gone(info["child"]))


if __name__ == "__main__":
    unittest.main()


STUBBORN = (
    "import signal, sys, time\n"
    "if hasattr(signal, 'SIGTERM'): signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "print('READY 4096 stop', flush=True)\n"
    "time.sleep(600)\n"          # never reads QUIT, never answers STOP, ignores SIGTERM
)


class ClosedLog(unittest.TestCase):
    """#154: a log whose descriptor was closed under its file object (v0.2.19-poly.1's vision_log_tail) made the CPU
    picture reader's Popen raise OSError on Windows and ended the server.  The child starts, its output goes nowhere."""

    def test_a_child_starts_when_its_log_is_closed(self):
        from serve import lifeline
        from unittest import mock
        fd = os.open(os.devnull, os.O_WRONLY)
        os.close(fd)                                    # the number names no open file now, as the log's did

        class Log:
            def fileno(self):
                return fd
        with mock.patch.object(lifeline.procs, "write_record", return_value=None):   # no record in the user's state dir
            child = lifeline.popen([sys.executable, "-c", "print('read')"], "vision", stdout=subprocess.PIPE,
                                   stderr=Log(), text=True)
            out, _ = child.communicate(timeout=60)
        self.assertEqual((child.returncode, out.strip()), (0, "read"))

    def test_an_open_log_is_passed_as_it_is(self):
        from serve import lifeline
        with tempfile.TemporaryFile("w") as f:
            self.assertIs(lifeline._open_or_devnull(f, "engine"), f)
        for given in (None, subprocess.PIPE, subprocess.STDOUT, subprocess.DEVNULL):
            self.assertIs(lifeline._open_or_devnull(given, "engine"), given)


class HardFallback(unittest.TestCase):
    """The clean stop has a deadline: an engine that ignores STOP, QUIT and SIGTERM is killed, and close() returns."""

    def test_an_engine_that_ignores_everything_is_killed(self):
        from unittest import mock
        from serve import server
        engine = server.StrataEngine("missing-executable", [], lazy=True)
        engine.proc = subprocess.Popen([sys.executable, "-c", STUBBORN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        engine.proc.stdout.readline()
        victim = engine.proc
        t0 = time.monotonic()
        with mock.patch.object(server, "ENGINE_QUIT_WAIT_S", 1), mock.patch.object(server, "ENGINE_TERM_WAIT_S", 1), \
                mock.patch.object(server, "ENGINE_KILL_WAIT_S", 10):
            engine.close()
        self.assertLess(time.monotonic() - t0, 12)
        self.assertIsNotNone(victim.poll(), "the engine is still running after close()")
        self.assertIsNone(engine.proc)
        if os.name == "posix":
            self.assertEqual(victim.returncode, -signal.SIGKILL, "it ignored SIGTERM, so only the kill ended it")


class InheritedChildReaper(unittest.TestCase):
    """#1008: a background child left behind by a start wrapper across exec must be reaped without touching
    children spawned by the server itself."""

    def test_parse_proc_stat_ppid_handles_spaces_and_parens(self):
        from serve import lifeline
        self.assertEqual(lifeline._parse_proc_stat_ppid("1464643 (polystrata-star) Z 1464519 1464519 0"), 1464519)
        self.assertEqual(lifeline._parse_proc_stat_ppid("42 (weird (proc) name) S 999 999 0"), 999)
        self.assertIsNone(lifeline._parse_proc_stat_ppid("malformed"))
        self.assertIsNone(lifeline._parse_proc_stat_ppid("42 (only-state) Z"))
        self.assertIsNone(lifeline._parse_proc_stat_ppid("42 (bad-ppid) Z notanint 0"))

    def test_inherited_children_discovery_and_selective_reap(self):
        from serve import lifeline

        with tempfile.TemporaryDirectory(prefix="strata-proc-") as fake_proc:
            me = 5000
            entries = {
                "5000": "5000 (python3) S 1 5000 0",
                "5001": "5001 (wrapper-bg) Z 5000 5000 0",     # inherited zombie
                "5002": "5002 (warm-up) S 5000 5000 0",        # inherited still running
                "5003": "5003 (engine) S 5000 5000 0",         # tracked child (must be excluded)
                "6000": "6000 (other) S 1 6000 0",             # unrelated parent
            }
            for pid, line in entries.items():
                p = Path(fake_proc) / pid
                p.mkdir()
                (p / "stat").write_text(line, encoding="utf-8")
            (Path(fake_proc) / "self").mkdir()

            found = lifeline._inherited_children_pids(parent_pid=me, proc_root=fake_proc, exclude={5003})
            self.assertEqual(found, {5001, 5002})

            # First sweep: 5001 is reaped, 5002 is still running (returns 0).
            calls = []

            def fake_waitpid(pid, flags):
                calls.append((pid, flags))
                if pid == 5001:
                    return (5001, 0)
                return (0, 0)

            reaped = lifeline._reap_inherited(found, waitpid=fake_waitpid)
            self.assertEqual(reaped, [5001])
            self.assertEqual(found, {5002})
            self.assertNotIn(5003, [p for p, _ in calls])

            # Transient non-ECHILD OSError keeps pid tracked; ChildProcessError (ECHILD) drops it cleanly.
            def fake_waitpid_einval(pid, flags):
                raise PermissionError

            self.assertEqual(lifeline._reap_inherited(found, waitpid=fake_waitpid_einval), [])
            self.assertEqual(found, {5002})

            def fake_waitpid_echild(pid, flags):
                raise ChildProcessError

            self.assertEqual(lifeline._reap_inherited(found, waitpid=fake_waitpid_echild), [])
            self.assertEqual(found, set())

    def test_install_inherited_reaper_idempotent_chaining_and_sig_ign(self):
        from unittest import mock
        from serve import lifeline
        installed = []
        prev_calls = []

        def prev_handler(signum, frame):
            prev_calls.append(signum)

        sig_state = {"cur": prev_handler}

        def fake_getsignal(sig):
            return sig_state["cur"]

        def fake_signal(sig, handler):
            installed.append(handler)
            sig_state["cur"] = handler
            return prev_handler

        reap_state = {"ready": False}

        def fake_waitpid(pid, flags):
            return (pid, 0) if reap_state["ready"] else (0, 0)

        saved_pids = set(lifeline._inherited_pids)
        saved_handler = lifeline._inherited_handler
        saved_scanned = lifeline._inherited_scanned
        try:
            lifeline._inherited_pids.clear()
            lifeline._inherited_handler = None
            lifeline._inherited_scanned = False
            with mock.patch.object(lifeline, "LINUX", True), \
                    mock.patch.object(lifeline, "_inherited_children_pids", return_value={7001}), \
                    mock.patch.object(lifeline.os, "waitpid", fake_waitpid, create=True), \
                    mock.patch.object(lifeline.signal, "SIGCHLD", 17, create=True), \
                    mock.patch.object(lifeline.signal, "getsignal", fake_getsignal), \
                    mock.patch.object(lifeline.signal, "signal", fake_signal):
                # First call installs our handler; second call is a one-shot no-op (no re-scan, no wrapper stacking).
                self.assertEqual(lifeline.install_inherited_reaper(), {7001})
                self.assertEqual(len(installed), 1)
                self.assertEqual(lifeline.install_inherited_reaper(), set())
                self.assertEqual(len(installed), 1)

                # Once the child exits, SIGCHLD reaps it, restores prev_handler, and chains prev_handler.
                reap_state["ready"] = True
                sig_state["cur"](17, None)
                self.assertEqual(lifeline._inherited_pids, set())
                self.assertIs(sig_state["cur"], prev_handler)
                self.assertEqual(prev_calls, [17])
                self.assertIsNone(lifeline._inherited_handler)

                # SIG_IGN and None handlers are never overwritten.
                for untouched in (signal.SIG_IGN, None):
                    installed.clear()
                    reap_state["ready"] = False
                    sig_state["cur"] = untouched
                    lifeline._inherited_pids.clear()
                    lifeline._inherited_scanned = False
                    lifeline.install_inherited_reaper()
                    self.assertEqual(installed, [])
        finally:
            lifeline._inherited_pids.clear()
            lifeline._inherited_pids.update(saved_pids)
            lifeline._inherited_handler = saved_handler
            lifeline._inherited_scanned = saved_scanned

    @unittest.skipUnless(sys.platform.startswith("linux"), "live /proc zombie test requires Linux")
    def test_reaps_inherited_background_child_leaving_popen_untouched(self):
        script = textwrap.dedent(f"""
            import os, subprocess, sys, time
            sys.path.insert(0, {str(ROOT)!r})
            from serve import lifeline

            # 1) Pre-existing <defunct> zombie already exited before install_stop_handlers() runs.
            r_fd, w_fd = os.pipe()
            z_pid = os.fork()
            if z_pid == 0:
                os.close(r_fd)
                os.write(w_fd, b"x")
                os.close(w_fd)
                os._exit(0)
            os.close(w_fd)
            os.read(r_fd, 1)
            os.close(r_fd)
            time.sleep(0.05)  # let z_pid enter Z state before install_stop_handlers()

            # 2) Still-running background child that exits after install_stop_handlers() runs.
            bg_pid = os.fork()
            if bg_pid == 0:
                time.sleep(0.2)
                os._exit(0)

            lifeline.install_stop_handlers(lambda reason: None)

            # Spawn a server-owned child via Popen; the inherited reaper must NOT steal its exit status.
            owned = subprocess.Popen([sys.executable, "-c", "import sys, time; time.sleep(0.3); sys.exit(7)"])
            deadline = time.monotonic() + 5.0
            both_gone = False
            while time.monotonic() < deadline:
                if not os.path.exists(f"/proc/{{z_pid}}") and not os.path.exists(f"/proc/{{bg_pid}}"):
                    both_gone = True
                    break
                time.sleep(0.05)
            rc = owned.wait(timeout=5)
            print(f"{{int(both_gone)}} {{rc}}", flush=True)
        """)
        out = subprocess.check_output([sys.executable, "-c", script], text=True, timeout=15).strip()
        self.assertEqual(out, "1 7")
